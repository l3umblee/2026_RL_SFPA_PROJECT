"""Pixel DMC environment: action repeat, 84x84 RGB, frame stack, optional DMC-GB shift."""
import os
import sys
from collections import deque

os.environ.setdefault('MUJOCO_GL', 'egl')
# This server's user is not in the video/render groups, so glvnd falls back to Mesa llvmpipe
# (CPU, ~25 env steps/s). Forcing the NVIDIA vendor library gives GPU EGL without /dev/dri.
os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', '/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
# EGL device ids are physical GPU ids (CUDA_VISIBLE_DEVICES is ignored by EGL): render on the same GPU.
if os.environ.get('CUDA_VISIBLE_DEVICES', '').isdigit():
    os.environ.setdefault('MUJOCO_EGL_DEVICE_ID', os.environ['CUDA_VISIBLE_DEVICES'])

import numpy as np
from dm_control import suite

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'third_party', 'dmcgb'))
from shifts import Shift, build_model  # noqa: E402

CAMERA = {'quadruped': 2}  # DMC-GB/DrQ convention: camera 0 except quadruped


class DMCEnv:
    """reset() -> obs, step(a) -> (obs, reward, done). obs: (3*k, H, W) uint8.

    DMC tasks have no terminal states; `done` only marks the time limit, so the agent always
    bootstraps (no `not done` mask in the TD target).
    """

    def __init__(self, task, seed, action_repeat=4, frame_stack=3, size=84, mode='train', video_order='random'):
        domain, name = task.split('_', 1)
        if domain == 'ball':  # ball_in_cup_catch
            domain, name = 'ball_in_cup', 'catch'
        self.domain, self.size, self.repeat, self.k = domain, size, action_repeat, frame_stack
        self.env = suite.load(domain, name, task_kwargs={'random': seed})
        self.shift = Shift(mode, seed, size, video_order)
        spec = self.env.action_spec()
        assert np.allclose(spec.minimum, -1) and np.allclose(spec.maximum, 1)
        self.action_dim = spec.shape[0]
        self.obs_shape = (3 * frame_stack, size, size)
        self.frames = deque(maxlen=frame_stack)
        self.t = 0

    def _render(self):
        img = self.env.physics.render(self.size, self.size, camera_id=CAMERA.get(self.domain, 0))
        return self.shift.apply(img, self.t).transpose(2, 0, 1).copy()

    def reset(self):
        setting = self.shift.episode_setting()
        if setting is not None:
            self.env.physics.reload_from_xml_string(*build_model(self.domain, setting))
        self.env.reset()
        self.t = 0
        f = self._render()
        for _ in range(self.k):
            self.frames.append(f)
        return np.concatenate(self.frames)

    def step(self, action):
        reward = 0.
        for _ in range(self.repeat):
            ts = self.env.step(action)
            reward += ts.reward or 0.
            if ts.last():
                break
        self.t += 1
        self.frames.append(self._render())
        return np.concatenate(self.frames), reward, ts.last()
