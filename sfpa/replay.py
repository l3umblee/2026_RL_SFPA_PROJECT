"""Replay buffer storing single frames; frame stacks are rebuilt at sample time.

Layout: slot i holds one frame plus the (action, reward) that *produced* it, and `pos[i]`, its
step index inside the episode (0 = reset frame). A transition starting at slot i is
    obs      = frames[i-k+1 .. i]      (clamped to the episode start, like FrameStack at reset)
    action   = actions[i+1], reward = rewards[i+1]
    next_obs = frames[i-k+2 .. i+1]
Valid iff slot i+1 is the next step of the same episode and the k-1 older slots were not
overwritten. Storage is a torch tensor so the buffer can live on the GPU (saves host RAM,
which is this server's bottleneck: 100k x 3x84x84 uint8 = 2.1 GB).
"""
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, frame_shape, action_dim, frame_stack=3, device='cpu'):
        self.cap, self.k, self.device = capacity, frame_stack, torch.device(device)
        self.frames = torch.zeros((capacity, *frame_shape), dtype=torch.uint8, device=self.device)
        self.actions = torch.zeros((capacity, action_dim), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros(capacity, dtype=torch.float32, device=self.device)
        self.pos = np.full(capacity, -1, dtype=np.int64)  # step-in-episode, -1 = empty
        self.ptr, self.size = 0, 0
        self.c = frame_shape[0]

    def _put(self, frame, action, reward, step):
        self.frames[self.ptr] = torch.as_tensor(frame, device=self.device)
        if action is not None:
            self.actions[self.ptr] = torch.as_tensor(action, dtype=torch.float32, device=self.device)
            self.rewards[self.ptr] = float(reward)
        self.pos[self.ptr] = step
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def add_first(self, obs):
        """Call after env.reset(); obs is the stacked observation (only the last frame is stored)."""
        self._ep_step = 0
        self._put(obs[-self.c:], None, 0., 0)

    def add(self, action, reward, next_obs):
        self._ep_step += 1
        self._put(next_obs[-self.c:], action, reward, self._ep_step)

    def _valid(self, i):
        nxt = (i + 1) % self.cap
        age = (i - self.ptr) % self.cap  # 0 = oldest slot when full
        ok = (self.pos[nxt] == self.pos[i] + 1) & (self.pos[i] >= 0) & (nxt != self.ptr)
        if self.size == self.cap:
            ok &= age >= self.k - 1
        return ok

    def _stack(self, i):
        """i: (B,) slot ids -> (B, k*C, H, W) uint8, frames clamped at the episode start."""
        steps = self.pos[i]
        idx = [(i - np.minimum(j, steps)) % self.cap for j in range(self.k - 1, -1, -1)]
        idx = torch.as_tensor(np.stack(idx, 1), device=self.device)  # (B, k), oldest first
        f = self.frames[idx]  # (B, k, C, H, W)
        return f.flatten(1, 2)

    def sample(self, batch):
        i = np.empty(0, dtype=np.int64)
        while len(i) < batch:  # rejection sampling; invalid slots are ~1/episode_len + k/capacity
            c = np.random.randint(0, self.size, size=2 * batch)
            i = np.concatenate([i, c[self._valid(c)]])
        i = i[:batch]
        nxt = (i + 1) % self.cap
        t = torch.as_tensor(nxt, device=self.device)
        return self._stack(i), self.actions[t], self.rewards[t], self._stack(nxt)
