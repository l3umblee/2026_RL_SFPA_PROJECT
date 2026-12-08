"""CPU-only unit test of Stochastic Restore in stochastic_restore/adapt.py (no GPU, no environment rendering).

Run from the repository root:
    CUDA_VISIBLE_DEVICES= env/bin/python -m stochastic_restore.tests.test_restore_cpu
"""
import copy
import sys
import types
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
# No GPU / EGL in this test: stub the environment module so sfpa.adapt imports without dm_control.
sys.modules['sfpa.envs'] = types.SimpleNamespace(DMCEnv=None)
from stochastic_restore.adapt import Adapter  # noqa: E402
from sfpa.pad_agent import PADAgent  # noqa: E402

CKPT = REPO / 'runs/walker_walk/pad_replay500k/s0/final.pt'


def make_agent():
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    obs_shape = (3 * cfg['frame_stack'], cfg['image_size'], cfg['image_size'])
    agent = PADAgent(obs_shape, 6, cfg, 'cpu')  # walker: 6-dim action
    agent.load_state_dict(ck['agent'])
    agent.eval()
    agent.idm_opt_state = ck['opt']['opt_idm']
    return agent, obs_shape


def adapter(agent, **kw):
    return Adapter(agent, 'pad', 1e-3, 32, 'all', 0.05, pad_head=True, resume_opt=False, **kw)


def main():
    source, obs_shape = make_agent()
    rng = np.random.RandomState(0)
    obs = rng.randint(0, 256, obs_shape, dtype=np.uint8)
    nxt = rng.randint(0, 256, obs_shape, dtype=np.uint8)
    act = rng.uniform(-1, 1, 6).astype(np.float32)

    # 1. p = 0 : identical to PAD, and the restore step must not touch the global RNG
    torch.manual_seed(0)
    a0 = adapter(copy.deepcopy(source), restore_prob=0.)
    a0.observe(obs, act, nxt)
    state_before = torch.get_rng_state().clone()
    a0._stochastic_restore()
    assert torch.equal(state_before, torch.get_rng_state()), 'p=0 consumed RNG'
    assert a0.restore_count == 0 and a0.restore_gen is None
    drift0 = a0.param_drift()
    assert drift0 > 0, 'PAD step did not change parameters'

    # p = 0 must give bit-identical parameters to the unmodified PAD update sequence
    torch.manual_seed(0)
    ref = adapter(copy.deepcopy(source), restore_prob=0.)
    for _ in range(3):
        ref.observe(obs, act, nxt)
    torch.manual_seed(0)
    a0b = adapter(copy.deepcopy(source), restore_prob=0.)
    for _ in range(3):
        a0b.observe(obs, act, nxt)
    assert all(torch.equal(p, q) for p, q in zip(ref.restore_params, a0b.restore_params)), 'p=0 not deterministic'

    # 2. p = 0.5 : about half of the weights return to theta_0, the optimizer state is kept,
    #    and the global RNG stream (crops) is the same as for PAD
    torch.manual_seed(0)
    a5 = adapter(copy.deepcopy(source), restore_prob=0.5, restore_seed=123)
    a5.observe(obs, act, nxt)
    assert torch.equal(torch.get_rng_state(), state_before), 'p>0 changed the global RNG stream'
    n_tot = sum(p.numel() for p in a5.restore_params)
    frac = a5.restore_count / n_tot
    assert 0.45 < frac < 0.55, frac
    eq = sum(int((p == p0).sum()) for p, p0 in zip(a5.restore_params, a5.restore_src)) / n_tot
    assert eq > 0.45, eq
    kept = any(bool((a5.opt.state[p]['exp_avg'][p == p0] != 0).any()) for p, p0 in zip(a5.restore_params, a5.restore_src))
    assert kept, 'restore must not change the optimizer state'
    drift5 = a5.param_drift()
    assert drift5 < drift0, (drift5, drift0)

    # 3. ema mode : theta = (1-p) theta' + p theta_0, deterministic, no RNG
    torch.manual_seed(0)
    ae = adapter(copy.deepcopy(source), restore_prob=0.5, restore_mode='ema')
    ae.observe(obs, act, nxt)
    assert torch.equal(torch.get_rng_state(), state_before)
    assert ae.restore_count == 0 and ae.restore_gen is None
    # with p = .5 ema: drift should be exactly half of the PAD drift from the same step
    assert abs(ae.param_drift() - 0.5 * drift0) < 1e-6 * max(1., drift0), (ae.param_drift(), drift0)

    # 4. same restore_seed -> same mask; different seed -> different mask
    def masks(seed):
        torch.manual_seed(0)
        a = adapter(copy.deepcopy(source), restore_prob=0.5, restore_seed=seed)
        a.observe(obs, act, nxt)
        return [(p == p0) for p, p0 in zip(a.restore_params, a.restore_src)]
    m1, m2, m3 = masks(7), masks(7), masks(8)
    assert all(torch.equal(x, y) for x, y in zip(m1, m2))
    assert not all(torch.equal(x, y) for x, y in zip(m1, m3))

    print(f'all checks passed. params={n_tot}  drift PAD={drift0:.5f}  p=0.5 drift={drift5:.5f}  '
          f'restored frac={frac:.3f}  ema drift={ae.param_drift():.5f}')


if __name__ == '__main__':
    main()
