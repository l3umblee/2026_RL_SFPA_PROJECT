"""Distributional SAC source agent for full TEMPO evaluation.

TEMPO requires a critic predictive distribution Z(o, a), whereas the legacy
Agent exposes only scalar twin-Q values.  This module retains the project's
SAC/DrQ encoder and actor, and replaces the critic with a categorical
distributional twin critic.  At deployment ``sfpa.adapt --methods tempo``
uses its expected Q and predictive entropy while keeping encoder/critic frozen.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from sfpa.agent import Agent, mlp, orthogonal_init, random_shift


class CategoricalCritic(nn.Module):
    def __init__(self, feature_dim, action_dim, hidden_dim, atoms, vmin, vmax):
        super().__init__()
        self.q1 = mlp(feature_dim + action_dim, hidden_dim, atoms)
        self.q2 = mlp(feature_dim + action_dim, hidden_dim, atoms)
        self.register_buffer('support', torch.linspace(vmin, vmax, atoms))

    def logits(self, z, action):
        za = torch.cat([z, action], -1)
        return self.q1(za), self.q2(za)

    def forward(self, z, action):
        logits1, logits2 = self.logits(z, action)
        support = self.support.to(logits1)
        q1 = (logits1.softmax(-1) * support).sum(-1)
        q2 = (logits2.softmax(-1) * support).sum(-1)
        return q1, q2

    def predictive_distribution(self, z, action):
        """The lower-valued twin head, a conservative distribution for TEMPO."""
        logits1, logits2 = self.logits(z, action)
        probs1, probs2 = logits1.softmax(-1), logits2.softmax(-1)
        support = self.support.to(logits1)
        q1, q2 = (probs1 * support).sum(-1), (probs2 * support).sum(-1)
        return torch.where((q1 <= q2).unsqueeze(-1), probs1, probs2)


class TempoAgent(Agent):
    """SAC + DrQ + IDM with a categorical distributional critic."""
    def __init__(self, obs_shape, action_dim, cfg, device):
        super().__init__(obs_shape, action_dim, cfg, device)
        self.atoms = int(cfg.get('num_atoms', 101))
        self.vmin, self.vmax = float(cfg.get('vmin', 0.0)), float(cfg.get('vmax', 1000.0))
        self.critic = CategoricalCritic(cfg['feature_dim'], action_dim, cfg['hidden_dim'],
                                        self.atoms, self.vmin, self.vmax).to(self.device)
        self.critic.apply(orthogonal_init)
        self.critic_target = copy.deepcopy(self.critic)
        self.opt_critic = torch.optim.Adam([*self.encoder.parameters(), *self.critic.parameters()], lr=cfg['lr'])

    def critic_distribution(self, z, action):
        return self.critic.predictive_distribution(z, action)

    def _project(self, probs, rewards, logp):
        """C51 projection of r + gamma * (Z - alpha log pi) onto fixed support."""
        support = self.critic_target.support
        delta = (self.vmax - self.vmin) / (self.atoms - 1)
        tz = (rewards[:, None] + self.cfg['discount'] *
              (support[None] - self.alpha.detach() * logp[:, None])).clamp(self.vmin, self.vmax)
        b = (tz - self.vmin) / delta
        lower, upper = b.floor().long(), b.ceil().long()
        target = torch.zeros_like(probs)
        offset = (torch.arange(probs.shape[0], device=probs.device) * self.atoms).unsqueeze(1)
        target.view(-1).scatter_add_(0, (lower + offset).view(-1),
                                     (probs * (upper.float() - b + (upper == lower))).view(-1))
        target.view(-1).scatter_add_(0, (upper + offset).view(-1),
                                     (probs * (b - lower.float())).view(-1))
        return target

    def update(self, buffer, step):
        cfg, m = self.cfg, {}
        obs, action, reward, next_obs = buffer.sample(cfg['batch_size'])
        obs, next_obs = obs.to(self.device).float(), next_obs.to(self.device).float()
        action, reward = action.to(self.device), reward.to(self.device)
        obs_a, next_a = random_shift(obs, cfg['image_pad']), random_shift(next_obs, cfg['image_pad'])

        with torch.no_grad():
            z_next = self.encoder_target(next_a)
            a_next, logp_next, _ = self.actor(z_next)
            target_probs = self.critic_target.predictive_distribution(z_next, a_next)
            target = self._project(target_probs, reward, logp_next)
        z = self.encoder(obs_a)
        logits1, logits2 = self.critic.logits(z, action)
        critic_loss = -(target * F.log_softmax(logits1, -1)).sum(-1).mean()
        critic_loss = critic_loss + -(target * F.log_softmax(logits2, -1)).sum(-1).mean()
        self.opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.opt_critic.step()
        q1, _ = self.critic(z.detach(), action)
        m['critic_loss'], m['q'] = critic_loss.item(), q1.mean().item()

        if step % cfg['actor_update_freq'] == 0:
            zd = z.detach()
            a, logp, _ = self.actor(zd)
            aq1, aq2 = self.critic(zd, a)
            actor_loss = (self.alpha.detach() * logp - torch.minimum(aq1, aq2)).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.opt_actor.step()
            alpha_loss = (self.alpha * (-logp.detach() - self.target_entropy)).mean()
            self.opt_alpha.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.opt_alpha.step()
            m.update(actor_loss=actor_loss.item(), alpha=self.alpha.item(), entropy=-logp.mean().item())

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
