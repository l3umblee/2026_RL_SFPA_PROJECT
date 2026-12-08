"""Source-free, reward-free online adaptation on a shifted target environment.

python -m sfpa.adapt <ckpt> --methods none pad bn_stats tent --modes color_hard video_easy --seeds 0 1 2

Constraint: the adapter only sees target observations and its own actions. Rewards are recorded
for evaluation but never passed to `Adapter.observe`.

Methods
  none     : source policy as is.
  pad      : PAD (Hansen et al. 2021). Each step, IDM loss on a batch of random-shift crops of the
             current transition (o_t, a_t, o_{t+1}); one Adam step on the scoped encoder params
             (+ IDM head with --pad_head). The original builds a fresh Adam at test time (its checkpoint
             loader restores weights only) -> `--resume_opt 0`; `--resume_opt 1` continues the training
             IDM Adam state instead (our variant). `--reset` restores the source policy every episode.
             BN uses running (source) statistics so the batch of crops does not define the stats.
  bn_stats : AdaBN-style. Each step, BN running statistics are updated with momentum from the
             current observation (batch = crops); no gradient updates.
  tent     : TENT (Wang et al. 2021) adapted to SAC: BN stats as in bn_stats, plus a gradient step on
             BN affine params (gamma, beta) minimizing the policy entropy estimate -log pi(a|o).
  gated_pad: Our source-free extension of PAD.  It rejects an IDM update when its loss is an outlier
             relative to an EMA of previously trusted target transitions, limiting unreliable updates.
  qmax     : TEMPO's critic-guided baseline (Alfarra et al. 2026): freeze encoder/critic and update
             only the actor to maximize Q on a FIFO target-observation memory.
  tempo_memory: TEMPO's score-based memory applied to the same scalar critic.  This is deliberately
             named separately: the full TEMPO objective also needs a *distributional* critic for its
             predictive-distribution entropy, which legacy SAC checkpoints in this project do not have.
  tempo    : full TEMPO: distributional-critic entropy plus score-based memory. Requires ``arch: tempo``.

  --restore_prob p : (pad; also gated_pad) Stochastic Restore PAD.  After every IDM step, each adapted
             weight is reset to its source value independently with probability p (CoTTA-style
             stochastic restoration, Wang et al. CVPR 2022, applied to reward-free RL deployment).
             Only the weights are restored; the optimizer state is left unchanged.  --restore_mode ema is
             the deterministic ablation theta <- (1-p) theta + p theta_0.  p = 0 is exactly PAD: the
             restore step returns before drawing any random numbers, and masks use a private
             generator, so the random-crop stream is identical to PAD.
"""
import argparse
import copy
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from sfpa.envs import DMCEnv  # sets rendering env vars first
from sfpa.agent import Agent
from sfpa.pad_agent import PADAgent
from sfpa.tempo_agent import TempoAgent


def load_agent(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)  # our own checkpoint
    cfg = ck['cfg']
    agent_opt_state = ck['opt']['opt_idm']
    env = DMCEnv(cfg['task'], 0, action_repeat=cfg['action_repeat'], frame_stack=cfg['frame_stack'], size=cfg['image_size'])
    agent_cls = {'pad': PADAgent, 'tempo': TempoAgent}.get(cfg.get('arch'), Agent)
    agent = agent_cls(env.obs_shape, env.action_dim, cfg, device)
    agent.load_state_dict(ck['agent'])
    agent.eval()
    agent.idm_opt_state = agent_opt_state
    return agent, cfg


def param_scope(encoder, scope):
    """Which encoder params are adapted: all | conv (conv stack incl. norms; = PAD's shared layers) |
    norm (BN/GN affine) | last (projection head)."""
    if scope == 'all':
        return list(encoder.parameters())
    if scope == 'conv':
        return list(encoder.convs.parameters())
    if scope == 'norm':
        return [p for n in encoder.norms for p in n.parameters()]
    if scope == 'last':
        return list(encoder.head.parameters())
    raise ValueError(scope)


class ObservationMemory:
    """Small CPU-resident observation memory used by QMax and TEMPO-style adaptation.

    ``prioritized=False`` implements the FIFO buffer of the QMax baseline.  With prioritization,
    this implements TEMPO Eqs. (3)--(4): retain observations with the largest inverse-Q score,
    and sample proportional to score minus the minimum score.  Scores are intentionally not
    refreshed, matching the paper's default algorithm.
    """
    def __init__(self, capacity, prioritized=False, eps=1e-6):
        self.capacity = capacity
        self.prioritized = prioritized
        self.eps = eps
        self.obs, self.scores = [], []

    def __len__(self):
        return len(self.obs)

    def add(self, obs, score=None):
        # Copy because DMC frame stacks reuse/replace their backing arrays after env.step.
        item = np.asarray(obs, dtype=np.uint8).copy()
        if not self.prioritized:
            if len(self.obs) == self.capacity:
                self.obs.pop(0)
            self.obs.append(item)
            return

        assert score is not None
        if len(self.obs) < self.capacity:
            self.obs.append(item)
            self.scores.append(float(score))
            return
        lowest = int(np.argmin(self.scores))
        if score > self.scores[lowest]:
            self.obs[lowest], self.scores[lowest] = item, float(score)

    def sample(self, batch):
        assert len(self.obs) >= batch
        if self.prioritized:
            scores = np.asarray(self.scores, dtype=np.float64)
            weights = scores - scores.min() + self.eps
            probs = weights / weights.sum()
            idx = np.random.choice(len(self.obs), batch, replace=False, p=probs)
        else:
            idx = np.random.choice(len(self.obs), batch, replace=False)
        return np.stack([self.obs[i] for i in idx])


class Adapter:
    def __init__(self, agent, method, lr, batch, scope, bn_momentum, pad_head=False, resume_opt=False,
                 tempo_memory=16000, tempo_batch=2000, tempo_interval=128, tempo_eps=1e-6, tempo_lambda=.5,
                 gate_multiplier=1.5, gate_warmup=32, gate_ema_decay=.05, gate_eps=1e-6,
                 restore_prob=0., restore_mode='bernoulli', restore_seed=0):
        self.agent, self.method, self.batch = agent, method, batch
        self.steps = 0
        self.gate_multiplier, self.gate_warmup = gate_multiplier, gate_warmup
        self.gate_ema_decay, self.gate_eps = gate_ema_decay, gate_eps
        self.gate_ema = None
        self.gate_accepted = self.gate_rejected = self.gate_steps = 0
        agent.eval()
        for p in agent.parameters():
            p.requires_grad_(False)
        if method in ('bn_stats', 'tent'):
            assert any(isinstance(n, nn.BatchNorm2d) for n in agent.encoder.norms), 'needs a BN encoder'
            for n in agent.encoder.norms:
                n.momentum = bn_momentum
        if method == 'tent' and scope != 'norm':
            print('[warn] TENT normally adapts norm params only; scope =', scope)
        params = param_scope(agent.encoder, scope) if method in ('pad', 'gated_pad', 'tent') else []
        if method in ('pad', 'gated_pad') and pad_head:
            params += list(agent.idm.parameters())
        if method in ('qmax', 'tempo_memory', 'tempo'):
            if isinstance(agent, PADAgent):
                raise ValueError('critic-guided methods currently support the shared Encoder SAC agent, not PADAgent')
            if method == 'tempo' and not isinstance(agent, TempoAgent):
                raise ValueError('full tempo needs an arch: tempo checkpoint with a distributional critic')
            # TEMPO updates the complete policy while leaving its observation encoder and critic frozen.
            params = list(agent.actor.parameters())
            self.memory = ObservationMemory(tempo_memory, prioritized=method in ('tempo_memory', 'tempo'), eps=tempo_eps)
            self.tempo_batch = tempo_batch
            self.tempo_interval = tempo_interval
            self.tempo_eps = tempo_eps
            self.tempo_lambda = tempo_lambda
        for p in params:
            p.requires_grad_(True)
        # Stochastic restore (pad / gated_pad).  theta_0 is kept for every PAD run (also p = 0) so that
        # parameter drift ||theta - theta_0|| is measured on the same basis for PAD and Restore PAD.
        assert restore_mode in ('bernoulli', 'ema'), restore_mode
        self.restore_prob, self.restore_mode = float(restore_prob), restore_mode
        self.restore_params = params if method in ('pad', 'gated_pad') else []
        self.restore_src = [p.detach().clone() for p in self.restore_params]   # theta_0 (source weights)
        self.restore_count = 0      # number of restored scalar weights (cumulative, log only)
        self.restore_gen = None
        if self.restore_params and self.restore_prob > 0 and self.restore_mode == 'bernoulli':
            # private generator: the global torch RNG (random crops) stays identical to PAD
            self.restore_gen = torch.Generator(device=self.restore_params[0].device)
            self.restore_gen.manual_seed(int(restore_seed))
        self.opt = None
        if method in ('pad', 'gated_pad') and resume_opt:
            # same param list/order as Agent.opt_idm, so the saved Adam moments line up; params outside
            # the scope keep requires_grad=False -> grad None -> Adam skips them.
            self.opt = torch.optim.Adam([*agent.encoder.parameters(), *agent.idm.parameters()], lr=lr)
            self.opt.load_state_dict(agent.idm_opt_state)
            for g in self.opt.param_groups:
                g['lr'] = lr
        elif params:
            self.opt = torch.optim.Adam(params, lr=lr)

    @torch.no_grad()
    def _stochastic_restore(self):
        """theta <- M * theta_0 + (1 - M) * theta, M ~ Bernoulli(p) elementwise; optimizer state is unchanged."""
        if self.restore_prob <= 0 or not self.restore_params:
            return  # p = 0: exact PAD, no RNG draw
        for p, p0 in zip(self.restore_params, self.restore_src):
            if self.restore_mode == 'ema':                     # deterministic ablation
                p.mul_(1. - self.restore_prob).add_(p0, alpha=self.restore_prob)
                continue
            mask = torch.rand(p.shape, device=p.device, generator=self.restore_gen) < self.restore_prob
            if not bool(mask.any()):
                continue
            p[mask] = p0[mask]
            self.restore_count += int(mask.sum())

    @torch.no_grad()
    def param_drift(self):
        """||theta - theta_0||_2 / ||theta_0||_2 over the adapted parameters (nan if not a PAD run)."""
        if not self.restore_params:
            return float('nan')
        num = sum(((p - p0) ** 2).sum() for p, p0 in zip(self.restore_params, self.restore_src))
        den = sum((p0 ** 2).sum() for p0 in self.restore_src)
        return (num / den).sqrt().item()

    def _crops(self, obs):
        x = torch.as_tensor(obs, device=self.agent.device).float().unsqueeze(0).repeat(self.batch, 1, 1, 1)
        return self.agent.augment(x)

    def _bn_train(self, on):
        for n in self.agent.encoder.norms:
            n.train(on)

    @torch.no_grad()
    def _value_score(self, obs):
        """TEMPO Eq. (3), evaluated with the current deterministic actor and frozen twin-Q critic."""
        x = torch.as_tensor(obs, device=self.agent.device).float().unsqueeze(0)
        z = self.agent.encoder(x)
        _, _, action = self.agent.actor(z)
        q1, q2 = self.agent.critic(z, action)
        q = torch.minimum(q1, q2).item()
        # The paper's locomotion values are positive.  Clamp preserves its inverse-Q ordering while
        # keeping a poorly calibrated legacy scalar critic numerically safe under a visual shift.
        return 1.0 / max(q, self.tempo_eps)

    def _qmax_update(self):
        x = torch.as_tensor(self.memory.sample(self.tempo_batch), device=self.agent.device).float()
        # actor-only update: frozen encoder features avoid storing an encoder graph; frozen critic
        # still passes its action gradient to the actor.
        with torch.no_grad():
            z = self.agent.encoder(x)
        _, _, action = self.agent.actor(z)
        q1, q2 = self.agent.critic(z, action)
        value = torch.minimum(q1, q2)
        if self.method == 'tempo':
            probs = self.agent.critic_distribution(z, action)
            entropy = -(probs * probs.clamp_min(self.tempo_eps).log()).sum(-1)
            loss = -(value + self.tempo_lambda * entropy).mean()
        else:
            loss = -value.mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return loss.item(), value.mean().item()

    def before_act(self, obs):
        """Uses o_t only (no future info). bn_stats/tent update running stats here."""
        if self.method == 'bn_stats':
            self._bn_train(True)
            with torch.no_grad():
                self.agent.encoder(self._crops(obs))
            self._bn_train(False)
        elif self.method == 'tent':
            self._bn_train(True)
            _, logp, _ = self.agent.actor(self.agent.encoder(self._crops(obs)))
            loss = logp.mean()  # = -entropy estimate
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self._bn_train(False)
        elif self.method in ('qmax', 'tempo_memory', 'tempo'):
            score = self._value_score(obs) if self.method in ('tempo_memory', 'tempo') else None
            self.memory.add(obs, score)
            self.steps += 1
            if self.steps % self.tempo_interval == 0 and len(self.memory) >= self.tempo_batch:
                loss, value = self._qmax_update()
                print(f'  {self.method} update step={self.steps} memory={len(self.memory)} '
                      f'loss={loss:.4f} Q={value:.3f}', flush=True)

    def observe(self, obs, action, next_obs):
        """Called after env.step; reward is deliberately not an argument."""
        if self.method in ('pad', 'gated_pad'):
            a = torch.as_tensor(action, device=self.agent.device).float().unsqueeze(0).repeat(self.batch, 1)
            loss = self.agent.idm_loss(self._crops(obs), self._crops(next_obs), a)
            if self.method == 'gated_pad':
                # Source-free trust signal: an IDM transition that is much less predictable than
                # recently trusted target transitions is likely to produce an unstable encoder
                # update under a severe visual/domain change.  The reference is updated only on
                # accepted transitions, so rejected outliers cannot relax the gate.
                value = loss.detach().item()
                self.gate_steps = getattr(self, 'gate_steps', 0) + 1
                ref = getattr(self, 'gate_ema', None)
                accept = (ref is None or self.gate_steps <= self.gate_warmup or
                          value <= self.gate_multiplier * ref + self.gate_eps)
                if not accept:
                    self.gate_rejected = getattr(self, 'gate_rejected', 0) + 1
                    return
                self.gate_accepted = getattr(self, 'gate_accepted', 0) + 1
                self.gate_ema = value if ref is None else (1 - self.gate_ema_decay) * ref + self.gate_ema_decay * value
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self._stochastic_restore()   # after the (accepted) update; no-op when restore_prob == 0


def run_episodes(agent, adapter, env, episodes, make=None):
    """make: optional () -> (agent, adapter); if given, called at every episode (= per-episode reset)."""
    rets = []
    for _ in range(episodes):
        if make:
            agent, adapter = make()
        obs, done, ret = env.reset(), False, 0.
        while not done:
            if adapter:
                adapter.before_act(obs)
            action = agent.act(obs, sample=False)
            next_obs, r, done = env.step(action)
            if adapter:
                adapter.observe(obs, action, next_obs)
            obs, ret = next_obs, ret + r
        rets.append(ret)
    return rets, agent, adapter


def run_sequence(agent, adapter, envs, sequence, episodes_per_shift):
    """Run one continuously adapting policy through an ordered shift sequence.

    Environments are retained by mode, so a repeated mode (for example,
    color -> video -> color) continues its own target-instance RNG rather than
    replaying the first episodes.  The policy and adapter are never reset at a
    shift boundary.
    """
    segments = []
    for mode in sequence:
        rets, agent, adapter = run_episodes(agent, adapter, envs[mode], episodes_per_shift)
        segments.append(rets)
    return segments, agent, adapter


def _restore_info(adapter):
    """Log suffix: relative parameter drift of the (last) adapter and number of restored weights."""
    if adapter is None or not adapter.restore_params:
        return ''
    return f' drift {adapter.param_drift():.5f} restored {adapter.restore_count}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('ckpt')
    p.add_argument('--methods', nargs='+', default=['none', 'pad', 'bn_stats', 'tent'])
    p.add_argument('--modes', nargs='+', default=['color_easy', 'color_hard', 'video_easy', 'video_hard'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--episodes', type=int, default=10, help='continual adaptation episodes per run')
    p.add_argument('--sequence', nargs='+', default=None,
                   help='ordered continual shift sequence, e.g. color_hard video_easy color_hard')
    p.add_argument('--sequence_episodes', type=int, default=5,
                   help='episodes in each sequence segment (default: 5)')
    p.add_argument('--source_episodes', type=int, default=3, help='episodes on the source env after adapting (forgetting)')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--scope', default=None, help='all|conv|norm|last (default: pad=conv, tent=norm)')
    p.add_argument('--reset', action='store_true', help='restore the source policy every episode (original PAD protocol)')
    p.add_argument('--pad_head', type=int, default=1, help='PAD also updates the IDM head (original: yes)')
    p.add_argument('--resume_opt', type=int, default=0, help='PAD continues the training IDM Adam state (original: no, fresh Adam)')
    p.add_argument('--video_order', default='random', choices=['random', 'sequential'],
                   help='background video per episode: seeded random draw, or original sequential cycling')
    p.add_argument('--tag', default='', help='free-form label stored in the csv')
    p.add_argument('--bn_momentum', type=float, default=0.05)
    p.add_argument('--tempo_lr', type=float, default=5e-6,
                   help='actor Adam LR for qmax/tempo_memory (TEMPO paper: 5e-6)')
    p.add_argument('--tempo_memory', type=int, default=16000,
                   help='target-observation memory capacity for qmax/tempo_memory (paper: 16000)')
    p.add_argument('--tempo_batch', type=int, default=2000,
                   help='actor-update batch size for qmax/tempo_memory (paper: 2000)')
    p.add_argument('--tempo_interval', type=int, default=128,
                   help='environment steps between qmax/tempo_memory updates (paper: 128)')
    p.add_argument('--tempo_eps', type=float, default=1e-6,
                   help='inverse-Q score numerical epsilon')
    p.add_argument('--tempo_lambda', type=float, default=.5,
                   help='distributional critic entropy weight for full tempo (paper: 0.5)')
    p.add_argument('--gate_multiplier', type=float, default=1.5,
                   help='gated_pad: accept IDM loss no greater than this multiple of trusted-loss EMA')
    p.add_argument('--gate_warmup', type=int, default=32,
                   help='gated_pad: initial target transitions accepted unconditionally')
    p.add_argument('--gate_ema_decay', type=float, default=.05,
                   help='gated_pad: trusted IDM-loss EMA update weight')
    p.add_argument('--restore_prob', type=float, default=0.,
                   help='stochastic restore (pad/gated_pad): per-step probability that each adapted weight is reset to its source value (0 = off = PAD)')
    p.add_argument('--restore_mode', default='bernoulli', choices=['bernoulli', 'ema'],
                   help='bernoulli = CoTTA-style random mask; ema = deterministic (1-p)*theta + p*theta0 (ablation)')
    p.add_argument('--out', default=None)
    args = p.parse_args()
    if args.sequence and args.reset:
        p.error('--reset is incompatible with --sequence; sequence experiments retain adaptation across shifts')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    source, cfg = load_agent(args.ckpt, device)
    def method_lr(method):
        return args.tempo_lr if method in ('qmax', 'tempo_memory', 'tempo') else args.lr
    out = args.out or os.path.join(os.path.dirname(os.path.dirname(args.ckpt)), 'adapt.csv')
    new = not os.path.exists(out)
    f = open(out, 'a', newline='')
    w = csv.writer(f)
    if new:
        if args.sequence:
            w.writerow(['ckpt', 'task', 'train_seed', 'sequence', 'method', 'tag', 'scope', 'lr', 'bn_momentum', 'tempo_memory', 'tempo_batch', 'tempo_interval', 'eval_seed',
                        'segment_returns', 'mean_return', 'last_return', 'source_return_after', 'sec'])
        else:
            w.writerow(['ckpt', 'task', 'train_seed', 'mode', 'method', 'tag', 'reset', 'scope', 'lr', 'bn_momentum', 'tempo_memory', 'tempo_batch', 'tempo_interval', 'eval_seed',
                        'episode_returns', 'mean_return', 'last_return', 'source_return_after', 'sec'])
    kw = dict(action_repeat=cfg['action_repeat'], frame_stack=cfg['frame_stack'], size=cfg['image_size'])
    if args.sequence:
        for seed in args.seeds:
            for method in args.methods:
                t = time.time()
                torch.manual_seed(seed)
                np.random.seed(seed)
                scope = args.scope or {'pad': 'conv', 'gated_pad': 'conv', 'tent': 'norm'}.get(method, '-')

                n_made = [0]

                def make():
                    agent = copy.deepcopy(source)
                    n_made[0] += 1
                    adapter = None if method == 'none' else Adapter(
                        agent, method, method_lr(method),
                        args.batch, scope, args.bn_momentum, args.pad_head, args.resume_opt,
                        args.tempo_memory, args.tempo_batch, args.tempo_interval, args.tempo_eps, args.tempo_lambda,
                        args.gate_multiplier, args.gate_warmup, args.gate_ema_decay,
                        restore_prob=args.restore_prob,
                        restore_mode=args.restore_mode, restore_seed=seed * 1000 + n_made[0])
                    return agent, adapter

                # Same eval seed and sequence -> identical target episodes for every method.
                # Repeated modes intentionally reuse their environment and advance its RNG.
                envs = {mode: DMCEnv(cfg['task'], 1000 + seed, mode=mode,
                                     video_order=args.video_order, **kw) for mode in set(args.sequence)}
                segments, agent, adapter = run_sequence(*make(), envs, args.sequence, args.sequence_episodes)
                rets = [r for segment in segments for r in segment]
                # forgetting: source env with the final adapted weights (with --reset: last episode's)
                src, _, _ = run_episodes(agent, None, DMCEnv(cfg['task'], 2000 + seed, **kw), args.source_episodes)
                segments_text = ';'.join(' '.join(f'{r:.1f}' for r in segment) for segment in segments)
                w.writerow([args.ckpt, cfg['task'], cfg['seed'], ' '.join(args.sequence), method, args.tag, scope, method_lr(method), args.bn_momentum,
                            args.tempo_memory, args.tempo_batch, args.tempo_interval, seed,
                            segments_text, f'{np.mean(rets):.1f}', f'{rets[-1]:.1f}',
                            f'{np.mean(src):.1f}', f'{time.time() - t:.0f}'])
                f.flush()
                segment_means = ' / '.join(f'{mode}:{np.mean(segment):.1f}' for mode, segment in zip(args.sequence, segments))
                print(f'{" -> ".join(args.sequence)} s{seed} {method:9s} {segment_means} '
                      f'| source after {np.mean(src):6.1f} ({time.time() - t:.0f}s){_restore_info(adapter)}', flush=True)
        return

    for mode in args.modes:
        for seed in args.seeds:
            for method in args.methods:
                t = time.time()
                torch.manual_seed(seed)
                np.random.seed(seed)
                scope = args.scope or {'pad': 'conv', 'gated_pad': 'conv', 'tent': 'norm'}.get(method, '-')

                n_made = [0]

                def make():
                    agent = copy.deepcopy(source)
                    n_made[0] += 1
                    adapter = None if method == 'none' else Adapter(
                        agent, method, method_lr(method),
                        args.batch, scope, args.bn_momentum, args.pad_head, args.resume_opt,
                        args.tempo_memory, args.tempo_batch, args.tempo_interval, args.tempo_eps, args.tempo_lambda,
                        args.gate_multiplier, args.gate_warmup, args.gate_ema_decay,
                        restore_prob=args.restore_prob,
                        restore_mode=args.restore_mode, restore_seed=seed * 1000 + n_made[0])
                    return agent, adapter

                # same eval seed -> same target episodes (colors/videos/initial states) for every method
                env = DMCEnv(cfg['task'], 1000 + seed, mode=mode, video_order=args.video_order, **kw)
                if args.reset:
                    rets, agent, adapter = run_episodes(None, None, env, args.episodes, make)
                else:
                    rets, agent, adapter = run_episodes(*make(), env, args.episodes)
                # forgetting: source env with the final adapted weights (with --reset: last episode's)
                src, _, _ = run_episodes(agent, None, DMCEnv(cfg['task'], 2000 + seed, **kw), args.source_episodes)
                w.writerow([args.ckpt, cfg['task'], cfg['seed'], mode, method, args.tag, int(args.reset), scope, method_lr(method), args.bn_momentum,
                            args.tempo_memory, args.tempo_batch, args.tempo_interval, seed,
                            ' '.join(f'{r:.1f}' for r in rets), f'{np.mean(rets):.1f}', f'{rets[-1]:.1f}',
                            f'{np.mean(src):.1f}', f'{time.time() - t:.0f}'])
                f.flush()
                print(f'{mode} s{seed} {method:9s} mean {np.mean(rets):6.1f} last {rets[-1]:6.1f} '
                      f'| source after {np.mean(src):6.1f} ({time.time() - t:.0f}s){_restore_info(adapter)}', flush=True)


if __name__ == '__main__':
    main()
