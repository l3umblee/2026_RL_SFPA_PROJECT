"""PAD architecture (Hansen et al., ICLR 2021), re-implemented for this project.

Layout (paper / authors' default args: 11 conv layers, 8 shared, feature dim 100, no BN):

    obs 100x100 --crop 84--> shared convs[0:8] --+--> critic convs[8:11] -> critic fc/LN/tanh -> Q1,Q2
                                                 |           \\--(detached)--> actor fc/LN/tanh -> pi
                                                 +--> ss convs[8:11] -> ss fc/LN/tanh -> IDM(h_t, h_t+1) -> a_t

The actor ties the critic's conv layers and only trains its own fc (SAC-AE convention). The IDM
branch shares the first 8 conv layers, so test-time IDM updates reach the policy only through them.
Training crops 84x84 at random from 100x100 renders; acting uses the center crop.

Interface matches `sfpa.agent.Agent` where `sfpa.adapt` needs it: `encoder` is the IDM branch
(= what PAD adapts), `idm`, `idm_loss`, `augment`, `act`, `opt_idm` over [*encoder, *idm] params.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from sfpa.agent import Actor, Critic, mlp, orthogonal_init, random_crop

CROP = 84


def conv_stack(n, c_in, ch, first_stride):
    layers = []
    for i in range(n):
        layers += [nn.Conv2d(c_in if i == 0 else ch, ch, 3, stride=first_stride if i == 0 else 1), nn.ReLU()]
    return nn.Sequential(*layers)


class Projection(nn.Module):
    def __init__(self, n_in, f):
        super().__init__()
        self.fc, self.ln = nn.Linear(n_in, f), nn.LayerNorm(f)

    def forward(self, h, detach=False):
        h = h.flatten(1)
        return torch.tanh(self.ln(self.fc(h.detach() if detach else h)))


class Branch(nn.Module):
    """shared convs (by reference) + own convs + projection."""

    def __init__(self, shared, top, proj, obs_offset):
        super().__init__()
        self.shared, self.top, self.proj, self.off = shared, top, proj, obs_offset
        self.norms = nn.ModuleList()  # no normalization layers in the PAD architecture

    def forward(self, obs):
        return self.proj(self.top(self.shared(obs / 255. - self.off)))


def delta_orthogonal_init(m):
    """Conv: orthogonal (ReLU gain) on the kernel centre tap, zeros elsewhere (Xiao et al. 2018), as in
    SAC-AE/PAD. Linear: orthogonal, zero bias."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        with torch.no_grad():
            m.weight.zero_()
            m.bias.zero_()
            mid = m.weight.shape[2] // 2
            nn.init.orthogonal_(m.weight[:, :, mid, mid], nn.init.calculate_gain('relu'))


class PADAgent(nn.Module):
    def __init__(self, obs_shape, action_dim, cfg, device):
        super().__init__()
        self.cfg, self.device = cfg, torch.device(device)
        c, ch, f, h = obs_shape[0], cfg['num_filters'], cfg['feature_dim'], cfg['hidden_dim']
        n_sh, n_top = cfg['num_shared_layers'], cfg['num_layers'] - cfg['num_shared_layers']
        self.shared = conv_stack(n_sh, c, ch, 2)
        self.critic_top = conv_stack(n_top, ch, ch, 1)
        self.ss_top = conv_stack(n_top, ch, ch, 1)
        with torch.no_grad():
            n_flat = self.critic_top(self.shared(torch.zeros(1, c, CROP, CROP))).numel()
        self.critic_proj, self.actor_proj, self.ss_proj = (Projection(n_flat, f) for _ in range(3))
        self.critic = Critic(f, action_dim, h)
        self.actor = Actor(f, action_dim, h, cfg.get('log_std_min', -10.), cfg.get('log_std_max', 2.))
        self.idm = mlp(2 * f, h, action_dim)
        # defaults reproduce our first PAD-arch runs; the original uses delta_orthogonal + obs/255 (offset 0)
        self.apply(delta_orthogonal_init if cfg.get('conv_init') == 'delta_orthogonal' else orthogonal_init)
        self.off = cfg.get('obs_offset', 0.5)
        self.encoder = Branch(self.shared, self.ss_top, self.ss_proj, self.off)  # IDM branch; what PAD adapts
        # target critic path: copies of shared + critic convs + critic projection + Q heads
        self.target_convs = copy.deepcopy(nn.Sequential(self.shared, self.critic_top))
        self.target_proj = copy.deepcopy(self.critic_proj)
        self.critic_target = copy.deepcopy(self.critic)
        self.log_alpha = nn.Parameter(torch.tensor(float(cfg['init_temperature'])).log())
        self.target_entropy = -float(action_dim)
        self.to(self.device)

        lr = cfg['lr']
        critic_params = [*self.shared.parameters(), *self.critic_top.parameters(), *self.critic_proj.parameters(),
                         *self.critic.parameters()]
        self.opt_critic = torch.optim.Adam(critic_params, lr=lr, betas=(cfg['critic_beta'], 0.999))
        self.opt_actor = torch.optim.Adam([*self.actor_proj.parameters(), *self.actor.parameters()], lr=lr,
                                          betas=(cfg['actor_beta'], 0.999))
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg['alpha_lr'], betas=(cfg['alpha_beta'], 0.999))
        # one Adam over (IDM branch, IDM head) == the original's two Adams with equal lr (Adam is per-param)
        self.opt_idm = torch.optim.Adam([*self.encoder.parameters(), *self.idm.parameters()], lr=cfg['idm_lr'])
        self.train()

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def augment(self, x):
        return random_crop(x, CROP)

    def _conv(self, obs):
        return self.critic_top(self.shared(obs / 255. - self.off))

    @torch.no_grad()
    def act(self, obs, sample):
        x = torch.as_tensor(obs, device=self.device).unsqueeze(0).float()
        o = (x.shape[-1] - CROP) // 2
        z = self.actor_proj(self._conv(x[..., o:o + CROP, o:o + CROP]))
        a, _, mu = self.actor(z)
        return (a if sample else mu)[0].cpu().numpy()

    def idm_loss(self, obs, next_obs, action):
        """obs/next_obs already cropped to 84. No tanh on the prediction (as in PAD)."""
        return F.mse_loss(self.idm(torch.cat([self.encoder(obs), self.encoder(next_obs)], -1)), action)

    def _soft_update(self, net, target, tau):
        with torch.no_grad():
            for p, tp in zip(net.parameters(), target.parameters()):
                tp.lerp_(p, tau)

    def update(self, buffer, step):
        cfg, m = self.cfg, {}
        obs, action, reward, next_obs = buffer.sample(cfg['batch_size'])
        obs, next_obs = self.augment(obs.to(self.device).float()), self.augment(next_obs.to(self.device).float())
        action, reward = action.to(self.device), reward.to(self.device)

        with torch.no_grad():
            a_next, logp_next, _ = self.actor(self.actor_proj(self._conv(next_obs)))
            z_t = self.target_proj(self.target_convs(next_obs / 255. - self.off))
            tq1, tq2 = self.critic_target(z_t, a_next)
            target = reward + cfg['discount'] * (torch.min(tq1, tq2) - self.alpha * logp_next)
        h = self._conv(obs)
        q1, q2 = self.critic(self.critic_proj(h), action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.opt_critic.step()
        m['critic_loss'], m['q'] = critic_loss.item(), q1.mean().item()

        if step % cfg['actor_update_freq'] == 0:
            z = self.actor_proj(h, detach=True)  # conv layers detached for the actor
            a, logp, _ = self.actor(z)
            aq1, aq2 = self.critic(self.critic_proj(h.detach()), a)
            actor_loss = (self.alpha.detach() * logp - torch.min(aq1, aq2)).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.opt_actor.step()
            alpha_loss = (self.alpha * (-logp.detach() - self.target_entropy)).mean()
            self.opt_alpha.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.opt_alpha.step()
            m.update(actor_loss=actor_loss.item(), alpha=self.alpha.item(), entropy=-logp.mean().item())

        if step % cfg['idm_update_freq'] == 0:
            idm_loss = self.idm_loss(obs, next_obs, action)
            self.opt_idm.zero_grad(set_to_none=True)
            idm_loss.backward()
            self.opt_idm.step()
            m['idm_loss'] = idm_loss.item()

        if step % cfg['target_update_freq'] == 0:
            self._soft_update(self.critic, self.critic_target, cfg['critic_tau'])
            self._soft_update(nn.Sequential(self.shared, self.critic_top), self.target_convs, cfg['encoder_tau'])
            self._soft_update(self.critic_proj, self.target_proj, cfg['encoder_tau'])
        return m
