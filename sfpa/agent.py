"""SAC + DrQ-style random-shift augmentation + inverse-dynamics (IDM) auxiliary head.

Written for this project (references for the design: Haarnoja et al. 2018 SAC; Kostrikov et al.
2020 DrQ; Hansen et al. 2021 PAD). Norm layers are isolated in `Encoder.norms` so adaptation
code can select them (see docs/DESIGN.md for the BN/GN choice).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def random_crop(x, size):
    """Independent random size x size crop per sample (integer offsets)."""
    b, c, h, w = x.shape
    oy = torch.randint(0, h - size + 1, (b, 1, 1), device=x.device)
    ox = torch.randint(0, w - size + 1, (b, 1, 1), device=x.device)
    rows = (oy + torch.arange(size, device=x.device).view(1, size, 1)).expand(b, size, size)
    cols = (ox + torch.arange(size, device=x.device).view(1, 1, size)).expand(b, size, size)
    bi = torch.arange(b, device=x.device).view(b, 1, 1).expand(b, size, size)
    return x.permute(0, 2, 3, 1)[bi, rows, cols].permute(0, 3, 1, 2)


def random_shift(x, pad=4):
    """DrQ augmentation: replicate-pad by `pad` and take a random crop of the original size."""
    return random_crop(F.pad(x, (pad,) * 4, mode='replicate'), x.shape[-1])


def make_norm(kind, c):
    if kind == 'bn':
        return nn.BatchNorm2d(c)
    if kind == 'gn':
        return nn.GroupNorm(8, c)
    assert kind == 'none', kind
    return nn.Identity()


class Encoder(nn.Module):
    """4x [conv3x3 -> norm -> ReLU] (stride 2 then 1, 32 ch, as in DrQ) -> Linear -> LayerNorm -> tanh."""

    def __init__(self, obs_shape, feature_dim=50, norm='bn', channels=32):
        super().__init__()
        layers, c_in = [], obs_shape[0]
        self.norms = nn.ModuleList()
        for i in range(4):
            n = make_norm(norm, channels)
            self.norms.append(n)
            layers += [nn.Conv2d(c_in, channels, 3, stride=2 if i == 0 else 1), n, nn.ReLU()]
            c_in = channels
        self.convs = nn.Sequential(*layers)
        with torch.no_grad():
            n_flat = self.convs(torch.zeros(2, *obs_shape)).flatten(1).shape[1]
        self.head = nn.Sequential(nn.Linear(n_flat, feature_dim), nn.LayerNorm(feature_dim), nn.Tanh())
        self.feature_dim = feature_dim

    def forward(self, obs):
        return self.head(self.convs(obs / 255. - 0.5).flatten(1))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Actor(nn.Module):
    def __init__(self, f, a, h, log_std_min=-10., log_std_max=2.):
        super().__init__()
        self.net, self.lo, self.hi = mlp(f, h, 2 * a), log_std_min, log_std_max

    def forward(self, z):
        """Returns (tanh-squashed sample, log_prob, tanh(mean))."""
        mu, log_std = self.net(z).chunk(2, -1)
        log_std = self.lo + 0.5 * (self.hi - self.lo) * (torch.tanh(log_std) + 1)
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * torch.log(torch.tensor(2 * torch.pi))).sum(-1)
        a = torch.tanh(u)
        logp = logp - torch.log(F.relu(1 - a ** 2) + 1e-6).sum(-1)  # tanh change of variables
        return a, logp, torch.tanh(mu)


class Critic(nn.Module):
    def __init__(self, f, a, h):
        super().__init__()
        self.q1, self.q2 = mlp(f + a, h, 1), mlp(f + a, h, 1)

    def forward(self, z, a):
        za = torch.cat([z, a], -1)
        return self.q1(za).squeeze(-1), self.q2(za).squeeze(-1)


def orthogonal_init(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(m.weight, nn.init.calculate_gain('relu') if isinstance(m, nn.Conv2d) else 1.)
        nn.init.zeros_(m.bias)


class Agent(nn.Module):
    def __init__(self, obs_shape, action_dim, cfg, device):
        super().__init__()
        self.cfg, self.device = cfg, torch.device(device)
        self.encoder = Encoder(obs_shape, cfg['feature_dim'], cfg['norm'])
        f, h = cfg['feature_dim'], cfg['hidden_dim']
        self.actor = Actor(f, action_dim, h)
        self.critic = Critic(f, action_dim, h)
        self.idm = mlp(2 * f, h, action_dim)  # (z_t, z_{t+1}) -> a_t
        self.apply(orthogonal_init)
        self.encoder_target = copy.deepcopy(self.encoder)
        self.critic_target = copy.deepcopy(self.critic)
        self.log_alpha = nn.Parameter(torch.tensor(float(cfg['init_temperature'])).log())
        self.target_entropy = -float(action_dim)
        self.to(self.device)

        lr = cfg['lr']
        self.opt_critic = torch.optim.Adam([*self.encoder.parameters(), *self.critic.parameters()], lr=lr)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg['alpha_lr'], betas=(cfg['alpha_beta'], 0.999))
        self.opt_idm = torch.optim.Adam([*self.encoder.parameters(), *self.idm.parameters()], lr=cfg['idm_lr'])
        self.train()

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def augment(self, x):
        return random_shift(x, self.cfg['image_pad'])

    @torch.no_grad()
    def act(self, obs, sample):
        """Uses norm running statistics (eval mode); training mode is restored afterwards."""
        was = self.training
        self.eval()
        z = self.encoder(torch.as_tensor(obs, device=self.device).unsqueeze(0).float())
        a, _, mu = self.actor(z)
        self.train(was)
        return (a if sample else mu)[0].cpu().numpy()

    def _soft_update(self, net, target, tau):
        with torch.no_grad():
            for p, tp in zip(net.parameters(), target.parameters()):
                tp.lerp_(p, tau)
            for b, tb in zip(net.buffers(), target.buffers()):  # BN running stats: copy
                tb.copy_(b)

    def update(self, buffer, step):
        """One gradient step. All forward passes here use batch statistics (train mode)."""
        cfg, m = self.cfg, {}
        obs, action, reward, next_obs = buffer.sample(cfg['batch_size'])
        obs, next_obs = obs.to(self.device).float(), next_obs.to(self.device).float()
        action, reward = action.to(self.device), reward.to(self.device)
        obs_a, next_a = random_shift(obs, cfg['image_pad']), random_shift(next_obs, cfg['image_pad'])

        # critic (+ encoder). DMC has no terminal states -> always bootstrap.
        with torch.no_grad():
            z_next = self.encoder_target(next_a)
            a_next, logp_next, _ = self.actor(z_next)
            tq1, tq2 = self.critic_target(z_next, a_next)
            target = reward + cfg['discount'] * (torch.min(tq1, tq2) - self.alpha * logp_next)
        z = self.encoder(obs_a)
        q1, q2 = self.critic(z, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.opt_critic.step()
        m['critic_loss'], m['q'] = critic_loss.item(), q1.mean().item()

        # actor + temperature (encoder frozen for the actor, as in SAC-AE/DrQ)
        if step % cfg['actor_update_freq'] == 0:
            zd = z.detach()
            a, logp, _ = self.actor(zd)
            aq1, aq2 = self.critic(zd, a)
            actor_loss = (self.alpha.detach() * logp - torch.min(aq1, aq2)).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.opt_actor.step()
            alpha_loss = (self.alpha * (-logp.detach() - self.target_entropy)).mean()
            self.opt_alpha.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.opt_alpha.step()
            m.update(actor_loss=actor_loss.item(), alpha=self.alpha.item(), entropy=-logp.mean().item())

        # inverse dynamics auxiliary task (PAD): trains the encoder too
        if step % cfg['idm_update_freq'] == 0:
            idm_loss = self.idm_loss(obs_a, next_a, action)
            self.opt_idm.zero_grad(set_to_none=True)
            idm_loss.backward()
            self.opt_idm.step()
            m['idm_loss'] = idm_loss.item()

        if step % cfg['target_update_freq'] == 0:
            self._soft_update(self.critic, self.critic_target, cfg['critic_tau'])
            self._soft_update(self.encoder, self.encoder_target, cfg['encoder_tau'])
        return m

    def idm_loss(self, obs, next_obs, action):
        pred = torch.tanh(self.idm(torch.cat([self.encoder(obs), self.encoder(next_obs)], -1)))
        return F.mse_loss(pred, action)
