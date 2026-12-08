"""DMC-GB observation shifts (color_easy/hard, video_easy/hard), ported to dm_control>=1.0.

Port of the shift logic in https://github.com/nicklashansen/dmcontrol-generalization-benchmark
(src/env/wrappers.py, src/env/dm_control/dm_control/suite/common/settings.py; commit ff9c0aa, MIT,
see LICENSE in this folder). The original vendors a 2020 dm_control fork (py3.7, mujoco 2.0) that
does not run on python 3.11 / mujoco 4, so only the shift logic is re-implemented here:

  * color_*: per episode, pick one of 100 stored color settings (color_*.json, converted from the
    original color_*.pt) and rebuild the model with recolored skybox / floor grid / body ("self").
  * video_*: paint the skybox (and for video_hard also the floor) pure green, then replace green
    pixels by frames of a background video (same HSV thresholds as the original `do_green_screen`).

Differences from the original (documented in docs/DESIGN.md):
  * XML edited with xml.etree instead of xmltodict.
  * Green screen vectorized with numpy (same thresholds); the original loops over pixels in Python.
  * Video chosen at random with the shift RNG each episode by default; `video_order='sequential'`
    reproduces the original cycling order.
"""
import json
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from dm_control.suite import common

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ('train', 'color_easy', 'color_hard', 'video_easy', 'video_hard')
GREEN = (0.2, 0.8, 0.2)
NUM_VIDEOS = {'video_easy': 10, 'video_hard': 100}


def _rgb(v):
    return ' '.join(f'{x:.6f}' for x in v[:3])


def build_model(domain, setting):
    """Return (model_xml, assets) for `domain` with DMC-GB setting keys applied."""
    assets = dict(common.ASSETS)
    mat = ET.fromstring(assets['./common/materials.xml'])
    sky = ET.fromstring(assets['./common/skybox.xml'])
    grid = mat.find("./asset/texture[@name='grid']")
    self_mat = mat.find("./asset/material[@name='self']")
    sky_tex = sky.find("./asset/texture[@name='skybox']")
    edits = {
        'grid_rgb1': (grid, 'rgb1'), 'grid_rgb2': (grid, 'rgb2'), 'grid_markrgb': (grid, 'markrgb'),
        'skybox_rgb': (sky_tex, 'rgb1'), 'skybox_rgb2': (sky_tex, 'rgb2'), 'skybox_markrgb': (sky_tex, 'markrgb'),
    }
    for k, v in setting.items():
        if k == 'self_rgb':
            self_mat.set('rgba', _rgb(v) + ' 1')
        else:
            el, attr = edits[k]  # KeyError on unknown key is intended
            el.set(attr, _rgb(v))
    assets['./common/materials.xml'] = ET.tostring(mat)
    assets['./common/skybox.xml'] = ET.tostring(sky)
    xml = common.read_model(domain + '.xml')
    return (xml.decode() if isinstance(xml, bytes) else xml), assets


def green_mask(img):
    """img: (H,W,3) uint8 RGB -> bool mask of pixels in the original green-screen HSV range."""
    x = img.astype(np.float32) / 255.
    mx, mn = x.max(-1), x.min(-1)
    d = np.where(mx > mn, mx - mn, 1.)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    rc, gc, bc = (mx - r) / d, (mx - g) / d, (mx - b) / d
    h = np.where(r == mx, bc - gc, np.where(g == mx, 2. + rc - bc, 4. + gc - rc))
    h = (h / 6.) % 1. * 360.
    s = np.where(mx > 0, (mx - mn) / np.where(mx > 0, mx, 1.), 0.) * 255.
    v = mx * 255.
    h = np.where(mx > mn, h, 0.)
    return (h >= 100) & (h <= 185) & (s >= 80) & (v >= 70)


def load_video(path, size):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_LINEAR))
    cap.release()
    assert frames, f'could not read {path}'
    return np.stack(frames)


class Shift:
    """Holds the shift mode and its RNG. `episode_setting()` is called at every reset."""

    def __init__(self, mode, seed, size, video_order='random'):
        """video_order: 'random' (seeded draw per episode) or 'sequential' (original DMC-GB/PAD: the index
        is incremented before each episode, so episodes use video1, video2, ..., wrapping around)."""
        assert mode in MODES, mode
        assert video_order in ('random', 'sequential'), video_order
        self.mode, self.size, self.video_order, self.video_index = mode, size, video_order, 0
        self.rng = np.random.RandomState(seed)
        self.video = None
        if mode.startswith('color'):
            with open(os.path.join(HERE, f'{mode}.json')) as f:
                self.colors = json.load(f)

    def episode_setting(self):
        """Returns the XML setting for the next episode (None = default model) and loads a video."""
        if self.mode == 'train':
            return None
        if self.mode.startswith('color'):
            return self.colors[self.rng.randint(len(self.colors))]
        if self.video_order == 'sequential':
            self.video_index = (self.video_index + 1) % NUM_VIDEOS[self.mode]
            i = self.video_index
        else:
            i = self.rng.randint(NUM_VIDEOS[self.mode])
        self.video = load_video(os.path.join(HERE, 'data', self.mode, f'video{i}.mp4'), self.size)
        s = {'skybox_rgb': GREEN, 'skybox_rgb2': GREEN, 'skybox_markrgb': GREEN}
        if self.mode == 'video_hard':
            s.update(grid_rgb1=GREEN, grid_rgb2=GREEN, grid_markrgb=GREEN)
        return s

    def apply(self, img, t):
        """Composite the background video frame t onto an (H,W,3) render. No-op unless video mode."""
        if self.video is None:
            return img
        m = green_mask(img)
        out = img.copy()
        out[m] = self.video[t % len(self.video)][m]
        return out
