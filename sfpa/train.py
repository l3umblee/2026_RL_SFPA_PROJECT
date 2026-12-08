"""Source training.  python -m sfpa.train configs/walker_walk.yaml [key=value ...]"""
import csv
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

from sfpa.envs import DMCEnv  # sets MUJOCO_GL etc. before dm_control is imported
from sfpa.agent import Agent
from sfpa.pad_agent import PADAgent
from sfpa.tempo_agent import TempoAgent
from sfpa.replay import ReplayBuffer


METRIC_KEYS = ('critic_loss', 'q', 'actor_loss', 'alpha', 'entropy', 'idm_loss')


def load_cfg(argv):
    cfg = yaml.safe_load(open(argv[0]))
    for kv in argv[1:]:
        k, v = kv.split('=', 1)
        assert k in cfg or k in ('out', 'arch'), f'unknown key {k}'
        cfg[k] = yaml.safe_load(v)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CSVLog:
    def __init__(self, path):
        self.path, self.keys = path, None

    def write(self, row):
        if self.keys is None:
            self.keys = list(row)
            with open(self.path, 'w', newline='') as f:
                csv.writer(f).writerow(self.keys)
        with open(self.path, 'a', newline='') as f:
            csv.writer(f).writerow([row.get(k, '') for k in self.keys])


def evaluate(agent, env, episodes):
    returns = []
    for _ in range(episodes):
        obs, done, ret = env.reset(), False, 0.
        while not done:
            obs, r, done = env.step(agent.act(obs, sample=False))
            ret += r
        returns.append(ret)
    return float(np.mean(returns)), float(np.std(returns))


def save_ckpt(path, agent, cfg, step, frame):
    torch.save({'agent': agent.state_dict(), 'cfg': cfg, 'step': step, 'frame': frame,
                'opt': {k: getattr(agent, k).state_dict() for k in ('opt_critic', 'opt_actor', 'opt_alpha', 'opt_idm')}},
               path)


def main(argv):
    cfg = load_cfg(argv)
    name = {'pad': 'pad_arch', 'tempo': 'tempo'}.get(cfg.get('arch'), cfg['norm'])
    out = cfg.get('out') or f"runs/{cfg['task']}/{name}_s{cfg['seed']}"
    os.makedirs(f'{out}/ckpt', exist_ok=True)
    yaml.safe_dump(cfg, open(f'{out}/config.yaml', 'w'))
    set_seed(cfg['seed'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    kw = dict(action_repeat=cfg['action_repeat'], frame_stack=cfg['frame_stack'], size=cfg['image_size'])
    env = DMCEnv(cfg['task'], cfg['seed'], **kw)
    eval_env = DMCEnv(cfg['task'], cfg['seed'] + 10000, **kw)
    agent_cls = {'pad': PADAgent, 'tempo': TempoAgent}.get(cfg.get('arch'), Agent)
    agent = agent_cls(env.obs_shape, env.action_dim, cfg, device)
    buffer = ReplayBuffer(cfg['replay_capacity'], (3, cfg['image_size'], cfg['image_size']), env.action_dim,
                          cfg['frame_stack'], cfg['replay_device'] if device == 'cuda' else 'cpu')

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(f'{out}/tb')
    train_log, eval_log = CSVLog(f'{out}/train.csv'), CSVLog(f'{out}/eval.csv')
    total_steps = cfg['frames'] // cfg['action_repeat']
    eval_every = cfg['eval_every_frames'] // cfg['action_repeat']
    ckpt_every = cfg['ckpt_every_frames'] // cfg['action_repeat']

    obs = env.reset()
    buffer.add_first(obs)
    ep, ep_ret, ep_len = 0, 0., 0
    msum = {}  # per-episode sums/counts of update metrics (keys differ per step: actor/idm every 2 steps)
    t0 = t_ep = time.time()
    for step in range(total_steps + 1):
        frame = step * cfg['action_repeat']
        if step % eval_every == 0:
            te = time.time()
            mean, std = evaluate(agent, eval_env, cfg['eval_episodes'])
            eval_log.write({'frame': frame, 'step': step, 'return_mean': mean, 'return_std': std,
                            'wall_h': (time.time() - t0) / 3600})
            tb.add_scalar('eval/return', mean, frame)
            print(f'[eval] frame {frame} return {mean:.1f}+-{std:.1f} ({time.time() - te:.0f}s)', flush=True)
            t_ep += time.time() - te  # exclude eval time from training throughput
        if step > 0 and step % ckpt_every == 0:
            save_ckpt(f'{out}/ckpt/{frame}.pt', agent, cfg, step, frame)
        if step == total_steps:
            break

        action = np.random.uniform(-1, 1, env.action_dim) if step < cfg['init_steps'] else agent.act(obs, sample=True)
        if step >= cfg['init_steps']:
            for k, v in agent.update(buffer, step).items():
                s_, n_ = msum.get(k, (0., 0))
                msum[k] = (s_ + v, n_ + 1)
        obs, r, done = env.step(action)
        buffer.add(action, r, obs)
        ep_ret, ep_len = ep_ret + r, ep_len + 1

        if done:
            sps = ep_len / (time.time() - t_ep)
            row = {'frame': frame + cfg['action_repeat'], 'episode': ep, 'return': ep_ret, 'steps_per_sec': sps,
                   'fps': sps * cfg['action_repeat'], 'wall_h': (time.time() - t0) / 3600,
                   **{k: (msum[k][0] / msum[k][1] if k in msum else float('nan')) for k in METRIC_KEYS}}
            msum = {}
            train_log.write(row)
            for k, v in row.items():
                if k not in ('frame', 'episode') and v == v:  # skip NaN (before learning starts)
                    tb.add_scalar(f'train/{k}', v, row['frame'])
            if ep % cfg['log_every_episodes'] == 0:
                print(f"frame {row['frame']} ep {ep} R {ep_ret:.1f} {sps:.1f} steps/s", flush=True)
            obs = env.reset()
            buffer.add_first(obs)
            ep, ep_ret, ep_len, t_ep = ep + 1, 0., 0, time.time()

    save_ckpt(f'{out}/ckpt/final.pt', agent, cfg, total_steps, total_steps * cfg['action_repeat'])
    tb.close()
    print('done', out)


if __name__ == '__main__':
    main(sys.argv[1:])
