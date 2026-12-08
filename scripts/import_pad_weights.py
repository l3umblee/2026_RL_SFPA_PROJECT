"""Load the PAD authors' released cartpole_swingup weights into our PADAgent (validation of our PAD
implementation, not used for any result we claim as ours).

python scripts/import_pad_weights.py third_party/pad_weights/cartpole_swingup_inv_s0 runs/cartpole_swingup/pad_official_s0

Weights: github.com/nicklashansen/policy-adaptation-during-deployment, logs/cartpole_swingup/inv/0/model/*_500000.pt
(loaded with weights_only=True; only tensors are read).
"""
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sfpa.pad_agent import PADAgent  # noqa: E402


def main(src, out):
    load = lambda n: torch.load(f'{src}/{n}_500000.pt', weights_only=True, map_location='cpu')  # noqa: E731
    actor, critic, inv, ss = load('actor'), load('critic'), load('inv'), load('ss_encoder')
    cfg = yaml.safe_load(open('configs/walker_walk_pad.yaml'))
    # authors' cartpole settings (README/scripts) + original preprocessing; init is irrelevant (overwritten)
    cfg.update(task='cartpole_swingup', action_repeat=8, seed=0, obs_offset=0.0, conv_init='delta_orthogonal')
    agent = PADAgent((9, 100, 100), 1, cfg, 'cpu')

    # tied weights in the original must agree: actor convs == critic convs; ss convs[:8] == critic convs[:8]
    for i in range(11):
        assert torch.equal(actor[f'encoder.convs.{i}.weight'], critic[f'encoder.convs.{i}.weight'])
    for i in range(8):
        assert torch.equal(ss[f'convs.{i}.weight'], critic[f'encoder.convs.{i}.weight'])

    sd = {}
    for i in range(8):
        for p in ('weight', 'bias'):
            sd[f'shared.{2 * i}.{p}'] = critic[f'encoder.convs.{i}.{p}']
    for j in range(3):
        for p in ('weight', 'bias'):
            sd[f'critic_top.{2 * j}.{p}'] = critic[f'encoder.convs.{8 + j}.{p}']
            sd[f'ss_top.{2 * j}.{p}'] = ss[f'convs.{8 + j}.{p}']
    for ours, theirs, pre in (('critic_proj', critic, 'encoder.'), ('actor_proj', actor, 'encoder.'), ('ss_proj', ss, '')):
        for layer in ('fc', 'ln'):
            for p in ('weight', 'bias'):
                sd[f'{ours}.{layer}.{p}'] = theirs[f'{pre}{layer}.{p}']
    for k in (0, 2, 4):
        for p in ('weight', 'bias'):
            sd[f'actor.net.{k}.{p}'] = actor[f'trunk.{k}.{p}']
            sd[f'critic.q1.{k}.{p}'] = critic[f'Q1.trunk.{k}.{p}']
            sd[f'critic.q2.{k}.{p}'] = critic[f'Q2.trunk.{k}.{p}']
            sd[f'idm.{k}.{p}'] = inv[f'trunk.{k}.{p}']
    missing, unexpected = agent.load_state_dict(sd, strict=False)
    # only target copies, alpha and aliases (encoder.* = ss branch, already set via shared modules) may be missing
    assert not unexpected, unexpected
    assert all(k.startswith(('target_', 'critic_target', 'log_alpha', 'encoder.')) for k in missing), missing
    os.makedirs(f'{out}/ckpt', exist_ok=True)
    torch.save({'agent': agent.state_dict(), 'cfg': cfg, 'step': 500000, 'frame': 500000 * 8,
                'opt': {'opt_idm': agent.opt_idm.state_dict()}}, f'{out}/ckpt/final.pt')
    yaml.safe_dump(cfg, open(f'{out}/config.yaml', 'w'))
    print('saved', f'{out}/ckpt/final.pt')


if __name__ == '__main__':
    main(*sys.argv[1:])
