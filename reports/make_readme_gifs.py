"""README media: PAD random-crop augmentation, and no adaptation vs. gated PAD on shifted walker_walk.

Rollouts follow scripts_gated_pad_eval.sh for one episode: per-episode reset, eval env seed 1000+s,
sequential video order, gated PAD with lr 1e-3, scope all, IDM head updated, fresh Adam.
The shown eval seed is the one whose gated-PAD gain is closest to the reported mean gain, so the
clip is representative rather than the best case.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from sfpa.adapt import Adapter, load_agent
from sfpa.envs import DMCEnv
from sfpa.pad_agent import CROP

SCALE = 3
FONT = ImageFont.load_default(size=15)
SMALL = ImageFont.load_default(size=13)
CROP_COLORS = [(213, 42, 74), (24, 139, 139), (79, 149, 217)]
REPORTED_GAIN = {'color_hard': 59.1, 'video_easy': 17.7}  # README: gated PAD - no adaptation, mean


def rgb(obs):
    return np.transpose(obs[-3:], (1, 2, 0))  # newest frame of the 3-frame stack


def up(img):
    im = Image.fromarray(img)
    return im.resize((im.width * SCALE, im.height * SCALE), Image.NEAREST)


def make_env(cfg, mode, seed):
    return DMCEnv(cfg['task'], seed, action_repeat=cfg['action_repeat'], frame_stack=cfg['frame_stack'],
                  size=cfg['image_size'], mode=mode, video_order='sequential')


def save_gif(frames, path, fps):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f'{path}: {len(frames)} frames, {Path(path).stat().st_size / 2**20:.1f} MiB')


def augmentation_gif(agent, cfg, out, steps, rng):
    env = make_env(cfg, 'train', 10)
    obs, frames = env.reset(), []
    full = cfg['image_size']
    for _ in range(steps):
        img = rgb(obs)
        offsets = rng.integers(0, full - CROP + 1, size=(len(CROP_COLORS), 2))  # same law as random_crop
        big = up(img)
        d = ImageDraw.Draw(big)
        for (oy, ox), c in zip(offsets, CROP_COLORS):
            d.rectangle([ox * SCALE, oy * SCALE, (ox + CROP) * SCALE - 1, (oy + CROP) * SCALE - 1], outline=c, width=3)
        crops = []
        for (oy, ox), c in zip(offsets, CROP_COLORS):
            p = up(img[oy:oy + CROP, ox:ox + CROP])
            ImageDraw.Draw(p).rectangle([0, 0, p.width - 1, p.height - 1], outline=c, width=4)
            crops.append(p)
        gap, head = 8, 30
        w = big.width + len(crops) * (crops[0].width + gap) + gap
        canvas = Image.new('RGB', (w, big.height + head), 'white')
        d = ImageDraw.Draw(canvas)
        d.text((4, 7), f'Rendered {full}x{full} observation', fill='black', font=FONT)
        d.text((big.width + gap, 7), f'Random {CROP}x{CROP} crops (training and test-time IDM input)', fill='black', font=FONT)
        canvas.paste(big, (0, head))
        x = big.width + gap
        for p in crops:
            canvas.paste(p, (x, head + (big.height - p.height) // 2))
            x += p.width + gap
        frames.append(canvas)
        obs, _, done = env.step(agent.act(obs, sample=False))
        if done:
            break
    save_gif(frames, out, fps=10)


def rollout(source, cfg, mode, seed, gated, video):
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = copy.deepcopy(source)
    adapter = Adapter(agent, 'gated_pad', 1e-3, 32, 'all', .05, pad_head=1, resume_opt=0,
                      gate_multiplier=1.5, gate_warmup=32, gate_ema_decay=.05) if gated else None
    env = make_env(cfg, mode, 1000 + seed)
    if mode.startswith('video'):
        env.shift.video_index = video - 1  # sequential order increments before loading -> video{video}.mp4
    obs, done, ret, trace = env.reset(), False, 0., []
    while not done:
        if adapter:
            adapter.before_act(obs)
        action = agent.act(obs, sample=False)
        nxt, r, done = env.step(action)
        gate = None
        if adapter:
            rejected = adapter.gate_rejected
            adapter.observe(obs, action, nxt)
            gate = adapter.gate_rejected == rejected
        trace.append((rgb(obs), ret, gate))
        obs, ret = nxt, ret + r
    return trace, ret


def comparison_gif(none, gated, title, seed, out, stride):
    frames = []
    for (img_n, ret_n, _), (img_g, ret_g, acc) in list(zip(none, gated))[::stride]:
        a, b = up(img_n), up(img_g)
        gap, head, label = 10, 28, 26
        canvas = Image.new('RGB', (2 * a.width + gap, head + label + a.height), 'white')
        d = ImageDraw.Draw(canvas)
        d.text((4, 6), f'walker_walk | {title} | eval seed {seed} | one episode, per-episode reset', fill='black', font=FONT)
        d.text((4, head + 4), f'No adaptation   return {ret_n:4.0f}', fill='black', font=FONT)
        d.text((a.width + gap + 4, head + 4), f'Gated PAD (ours)   return {ret_g:4.0f}', fill='black', font=FONT)
        canvas.paste(a, (0, head + label))
        canvas.paste(b, (a.width + gap, head + label))
        badge, color = ('IDM update accepted', (24, 139, 139)) if acc else ('IDM update rejected', (213, 42, 74))
        bx, by = a.width + gap + 6, head + label + 6
        d.rectangle([bx, by, bx + 150, by + 20], fill=color)
        d.text((bx + 6, by + 3), badge, fill='white', font=SMALL)
        frames.append(canvas)
    save_gif(frames, out, fps=12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='runs/walker_walk/pad_arch2m_replay500k_v2_s0/ckpt/final.pt')
    p.add_argument('--outdir', default='reports/media')
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--stride', type=int, default=2, help='keep every n-th agent step in the comparison GIFs')
    p.add_argument('--video', type=int, default=7,
                   help='video_easy background shown (video1, the first in sequential order, is a night sky '
                        'that looks like the training skybox)')
    args = p.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    source, cfg = load_agent(args.checkpoint, 'cuda')
    augmentation_gif(source, cfg, out / 'walker_random_crop.gif', 60, np.random.default_rng(0))
    for mode, target in REPORTED_GAIN.items():
        runs, gain = {}, {}
        for s in args.seeds:
            none, rn = rollout(source, cfg, mode, s, False, args.video)
            gated, rg = rollout(source, cfg, mode, s, True, args.video)
            runs[s], gain[s] = (none, gated), rg - rn
            print(f'{mode} seed {s}: none {rn:.1f}  gated_pad {rg:.1f}  gain {rg - rn:+.1f}')
        s = min(gain, key=lambda k: abs(gain[k] - target))
        print(f'{mode}: showing seed {s} (gain {gain[s]:+.1f}, reported mean {target:+.1f})')
        title = f'{mode} (video{args.video})' if mode.startswith('video') else mode
        comparison_gif(*runs[s], title, s, out / f'walker_{mode}_gated_pad.gif', args.stride)


if __name__ == '__main__':
    main()
