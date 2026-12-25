"""Block-batch sampler for the SIGReg kill test (docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md).

1. The default path (layouts=None) is bit-identical to the sampler before the change: same pixels, actions,
   and the same rng state afterwards.
2. layouts=G gives G distinct layouts, batch/G distinct episodes of each, all from the allowed episodes.
"""

import numpy as np
import torch

from icml27.diversity.data import FRAMESKIP, LENGTH, STEPS, Episodes


def fake(n_layouts=64, per=20, size=4, adim=2, seed=0):
    r = np.random.default_rng(seed)
    e = n_layouts * per
    ds = object.__new__(Episodes)
    ds.pixels = r.integers(0, 255, (e, LENGTH + 1, size, size, 3), dtype=np.uint8)
    ds.actions = r.standard_normal((e, LENGTH, adim)).astype(np.float32)
    ds.units = np.repeat(np.arange(n_layouts, dtype=np.int32), per)
    ds.mean = np.zeros(adim, np.float32)
    ds.std = np.ones(adim, np.float32)
    return ds


def legacy_sample(ds, rng, batch, episodes):
    """Verbatim copy of Episodes.sample before the block option was added."""
    span = FRAMESKIP * (STEPS - 1)
    ep = rng.choice(episodes, size=batch)
    t = rng.integers(0, LENGTH - span - FRAMESKIP + 1, size=batch)
    frames = t[:, None] + FRAMESKIP * np.arange(STEPS)
    order = np.argsort(ep, kind="stable")
    pix = np.empty((batch, STEPS) + ds.pixels.shape[2:], np.uint8)
    act = np.empty((batch, STEPS, FRAMESKIP * ds.actions.shape[-1]), np.float32)
    for i in order:
        pix[i] = ds.pixels[ep[i], frames[i]]
        blocks = ds.actions[ep[i], t[i] : t[i] + FRAMESKIP * STEPS]
        act[i] = ds.normalize(blocks).reshape(STEPS, -1)
    return torch.from_numpy(pix), torch.from_numpy(act)


def test_default_path_bit_identical():
    ds = fake()
    episodes = np.sort(np.random.default_rng(5).permutation(len(ds.units))[:1200])
    for seed in range(5):
        r1, r2 = np.random.default_rng(seed + 1), np.random.default_rng(seed + 1)
        for _ in range(3):
            p1, a1 = ds.sample(r1, 128, episodes)
            p2, a2 = legacy_sample(ds, r2, 128, episodes)
            assert torch.equal(p1, p2) and torch.equal(a1, a2)
        assert r1.bit_generator.state == r2.bit_generator.state


def test_block_structure():
    ds = fake()
    episodes = np.sort(np.random.default_rng(6).permutation(len(ds.units))[:1200])
    rng = np.random.default_rng(0)
    for G in (8, 16, 32):
        for _ in range(20):
            ep = ds.block_episodes(rng, 128, episodes, G)
            assert len(ep) == 128 and np.isin(ep, episodes).all()
            u, c = np.unique(ds.units[ep], return_counts=True)
            assert len(u) == G and (c == 128 // G).all()
            assert len(np.unique(ep)) == 128  # distinct episodes within each layout
        pix, act = ds.sample(rng, 128, episodes, layouts=G)
        assert pix.shape[0] == 128 and act.shape[0] == 128


def test_block_layouts_uniform():
    ds = fake()
    episodes = np.arange(len(ds.units))
    rng = np.random.default_rng(1)
    counts = np.zeros(64)
    for _ in range(2000):
        counts[np.unique(ds.units[ds.block_episodes(rng, 128, episodes, 8)])] += 1
    # each layout chosen with probability 8/64 per batch: 250 expected, sd about 14.8
    assert np.abs(counts - 250).max() < 75
