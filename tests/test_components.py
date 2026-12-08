"""Minimal component tests.  CUDA_VISIBLE_DEVICES=1 env/bin/python -m pytest -q tests"""
import numpy as np
import torch
import yaml

from sfpa.agent import Agent, random_shift
from sfpa.envs import DMCEnv
from sfpa.replay import ReplayBuffer
from sfpa import train

CFG = yaml.safe_load(open('configs/walker_walk.yaml'))


def test_env_shapes_all_modes():
    for mode in ('train', 'color_hard', 'video_easy'):
        env = DMCEnv('walker_walk', 0, mode=mode)
        o = env.reset()
        assert o.shape == (9, 84, 84) and o.dtype == np.uint8
        o2, r, d = env.step(np.zeros(env.action_dim))
        assert o2.shape == o.shape and not d
        assert (o2[:6] == o[3:]).all()  # frame stack shifts by one frame


def test_buffer_stacking_matches_env_stacking():
    """Frames are integers = global step id; rebuilt stacks must equal what a FrameStack would give,
    including clamping at episode starts and after wrap-around overwrites."""
    k, cap, ep_len = 3, 23, 5
    buf = ReplayBuffer(cap, (1, 1, 1), 1, k)
    truth = {}  # gid of next frame (= reward = action) -> (obs ids, next obs ids)
    gid = 0
    for ep in range(12):
        hist = [gid] * k
        buf.add_first(np.array(hist, np.uint8).reshape(k, 1, 1))
        for t in range(ep_len):
            gid += 1
            prev = list(hist)
            hist = hist[1:] + [gid]
            truth[gid] = (prev, list(hist))
            buf.add(np.array([gid], np.float32), gid, np.array(hist, np.uint8).reshape(k, 1, 1))
        gid += 1
    for _ in range(20):
        obs, act, rew, nxt = buf.sample(64)
        for o, a, r, n in zip(obs, act, rew, nxt):
            prev, hist = truth[int(r.item())]
            assert o.flatten().tolist() == prev and n.flatten().tolist() == hist and a.item() == r.item()


def test_random_shift():
    x = torch.arange(2 * 3 * 84 * 84, dtype=torch.float32).view(2, 3, 84, 84)
    y = random_shift(x, 4)
    assert y.shape == x.shape
    # every output is an integer translation of the replicate-padded input
    p = torch.nn.functional.pad(x, (4,) * 4, mode='replicate')
    for b in range(2):
        assert any(torch.equal(y[b], p[b, :, i:i + 84, j:j + 84]) for i in range(9) for j in range(9))
    assert not torch.equal(random_shift(x.repeat(8, 1, 1, 1), 4), x.repeat(8, 1, 1, 1))


def test_agent_shapes_and_update():
    cfg = dict(CFG, batch_size=8)
    agent = Agent((9, 84, 84), 6, cfg, 'cpu')
    buf = ReplayBuffer(50, (3, 84, 84), 6, 3)
    o = np.random.randint(0, 255, (9, 84, 84), dtype=np.uint8)
    buf.add_first(o)
    for _ in range(20):
        buf.add(np.random.uniform(-1, 1, 6), 1., o)
    a = agent.act(o, sample=True)
    assert a.shape == (6,) and np.all(np.abs(a) <= 1)
    m = agent.update(buf, 0)
    assert {'critic_loss', 'actor_loss', 'idm_loss'} <= set(m)
    assert all(np.isfinite(v) for v in m.values())


def test_smoke_run(tmp_path):
    train.main(['configs/walker_walk.yaml', 'frames=2000', 'init_steps=100', 'batch_size=16',
                'eval_every_frames=1000', 'eval_episodes=1', 'ckpt_every_frames=1000', f'out={tmp_path}'])
    assert (tmp_path / 'ckpt/final.pt').exists() and (tmp_path / 'eval.csv').exists()
    assert len(open(tmp_path / 'train.csv').readlines()) >= 2


def test_pad_arch_sharing_and_update():
    """PAD layout: IDM updates move the 8 shared conv layers (seen by the policy) but not the critic's own top."""
    from sfpa.pad_agent import PADAgent
    cfg = dict(yaml.safe_load(open('configs/walker_walk_pad.yaml')), batch_size=8)
    ag = PADAgent((9, 100, 100), 6, cfg, 'cpu')
    assert ag.encoder.shared is ag.shared and len(ag.shared) == 16 and len(ag.critic_top) == 6  # 8+3 convs (+ReLU)
    o = np.random.randint(0, 255, (9, 100, 100), dtype=np.uint8)
    assert ag.act(o, sample=False).shape == (6,)
    x = ag.augment(torch.as_tensor(o).float().unsqueeze(0).repeat(4, 1, 1, 1))
    assert x.shape == (4, 9, 84, 84)
    sh, top = ag.shared[0].weight.clone(), ag.critic_top[0].weight.clone()
    loss = ag.idm_loss(x, x, torch.zeros(4, 6))
    ag.opt_idm.zero_grad(); loss.backward(); ag.opt_idm.step()
    assert not torch.equal(sh, ag.shared[0].weight) and torch.equal(top, ag.critic_top[0].weight)
    buf = ReplayBuffer(50, (3, 100, 100), 6, 3)
    buf.add_first(o)
    for _ in range(20):
        buf.add(np.random.uniform(-1, 1, 6), 1., o)
    m = ag.update(buf, 0)
    assert {'critic_loss', 'actor_loss', 'idm_loss'} <= set(m) and all(np.isfinite(v) for v in m.values())


def test_pad_arch_smoke_train_and_adapt(tmp_path):
    train.main(['configs/walker_walk_pad.yaml', 'frames=1200', 'init_steps=100', 'batch_size=16',
                'eval_every_frames=1200', 'eval_episodes=1', 'ckpt_every_frames=1200', f'out={tmp_path}'])
    from sfpa import adapt
    import sys
    sys.argv = ['adapt', str(tmp_path / 'ckpt/final.pt'), '--methods', 'none', 'pad', '--modes', 'color_hard',
                '--seeds', '0', '--episodes', '1', '--source_episodes', '1', '--reset', '--scope', 'all',
                '--lr', '1e-3', '--out', str(tmp_path / 'a.csv')]
    adapt.main()
    assert len(open(tmp_path / 'a.csv').readlines()) == 3


def test_tempo_observation_memory():
    """TEMPO memory retains hard states and samples a batch without replacement."""
    from sfpa.adapt import ObservationMemory
    hard = ObservationMemory(3, prioritized=True)
    for value, score in enumerate((1., 3., 2., 4.)):
        hard.add(np.full((2, 2), value, dtype=np.uint8), score)
    assert sorted(hard.scores) == [2., 3., 4.]
    assert hard.sample(2).shape == (2, 2, 2)

    fifo = ObservationMemory(2)
    for value in range(3):
        fifo.add(np.array([value], dtype=np.uint8))
    assert [x.item() for x in fifo.obs] == [1, 2]


def test_distributional_tempo_agent_update():
    """Full TEMPO's source critic supplies normalized categorical predictions and SAC updates."""
    from sfpa.tempo_agent import TempoAgent
    cfg = dict(CFG, batch_size=4, num_atoms=11, vmin=0., vmax=1000.)
    agent = TempoAgent((9, 84, 84), 6, cfg, 'cpu')
    buf = ReplayBuffer(20, (3, 84, 84), 6, 3)
    o = np.random.randint(0, 255, (9, 84, 84), dtype=np.uint8)
    buf.add_first(o)
    for _ in range(8):
        buf.add(np.random.uniform(-1, 1, 6), 1., o)
    z = agent.encoder(torch.as_tensor(o).float().unsqueeze(0))
    p = agent.critic_distribution(z, torch.zeros(1, 6))
    assert p.shape == (1, 11) and torch.allclose(p.sum(-1), torch.ones(1))
    m = agent.update(buf, 0)
    assert {'critic_loss', 'actor_loss', 'idm_loss'} <= set(m)
    assert all(np.isfinite(v) for v in m.values())


def test_train_csv_logs_losses(tmp_path):
    train.main(['configs/walker_walk.yaml', 'frames=2400', 'init_steps=100', 'batch_size=16',
                'eval_every_frames=2400', 'eval_episodes=1', 'ckpt_every_frames=2400', f'out={tmp_path}'])
    import pandas as pd
    d = pd.read_csv(tmp_path / 'train.csv')
    assert {'critic_loss', 'idm_loss', 'actor_loss'} <= set(d.columns) and d.idm_loss.iloc[-1] > 0
