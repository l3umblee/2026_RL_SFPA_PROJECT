"""Record the trained PAD policy walking under source and visual-shift observations."""
from pathlib import Path
import argparse

import cv2
import numpy as np

from sfpa.adapt import load_agent
from sfpa.envs import DMCEnv


def frame_from_obs(obs, label):
    # Last RGB frame of the three-frame policy input.  Upscaling is presentation-only.
    rgb = np.transpose(obs[-3:], (1, 2, 0))
    rgb = cv2.resize(rgb, (400, 400), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(rgb, (0, 0), (400, 35), (0, 0, 0), thickness=-1)
    cv2.putText(rgb, label, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def record(agent, cfg, mode, seed, steps, out):
    env = DMCEnv(cfg['task'], seed, action_repeat=cfg['action_repeat'], frame_stack=cfg['frame_stack'],
                 size=cfg['image_size'], mode=mode, video_order='sequential')
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), 12, (400, 400))
    if not writer.isOpened():
        raise RuntimeError(f'could not open video writer for {out}')
    obs = env.reset()
    total = 0.
    for _ in range(steps):
        writer.write(frame_from_obs(obs, f'walker_walk | {mode} | return {total:.0f}'))
        action = agent.act(obs, sample=False)
        obs, reward, done = env.step(action)
        total += reward
        if done:
            break
    writer.release()
    print(f'{out}: {total:.1f}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='runs/walker_walk/pad_arch2m_replay500k_v2_s0/ckpt/final.pt')
    p.add_argument('--steps', type=int, default=250)
    p.add_argument('--outdir', default='reports/media')
    args = p.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    agent, cfg = load_agent(args.checkpoint, 'cuda')
    for mode, seed in [('train', 10), ('color_easy', 11), ('color_hard', 12),
                       ('video_easy', 13), ('video_hard', 14)]:
        record(agent, cfg, mode, seed, args.steps, outdir / f'walker_{mode}.mp4')


if __name__ == '__main__':
    main()
