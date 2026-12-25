"""Item F arm losses: temporally centred SIGReg (arm e), per-layout SIGReg (arm f), sampler episode ids."""

import numpy as np
import torch

from icml27.diversity.lewm_module import SIGReg
from icml27.diversity.model import WorldModel, group_sigreg


def _model():
    torch.manual_seed(0)
    return WorldModel("conv", size=64, action_dim=10)


def test_default_loss_unchanged():
    m = _model().train()
    x = torch.randint(0, 255, (6, 4, 64, 64, 3), dtype=torch.uint8)
    a = torch.randn(6, 4, 10)
    torch.manual_seed(1)
    loss, pred, reg = m.loss(x, a)
    torch.manual_seed(1)
    z = m.encode(x)
    act = m.action_encoder(a)
    p = m.predict(z[:, :3], act[:, :3])
    pl = (p - z[:, 1:]).square().mean()
    torch.manual_seed(1)  # SIGReg draws its projections from the global generator
    m2 = _model().train()
    m2.load_state_dict(m.state_dict())
    torch.manual_seed(1)
    loss2, pred2, reg2 = m2.loss(x, a, reg_mode="batch")
    assert torch.allclose(loss, loss2) and torch.allclose(reg, reg2) and torch.allclose(pred, pl.detach())


def test_tc_is_sigreg_of_clip_centred_residuals_and_ignores_clip_constants():
    sig = SIGReg()
    z = torch.randn(32, 4, 16)
    torch.manual_seed(3)
    a = sig((z - z.mean(1, keepdim=True)).transpose(0, 1))
    shifted = z + torch.randn(32, 1, 16) * 10  # a per-clip constant (e.g. layout identity)
    torch.manual_seed(3)
    b = sig((shifted - shifted.mean(1, keepdim=True)).transpose(0, 1))
    assert torch.allclose(a, b, atol=1e-5)


def test_group_sigreg_single_group_equals_batch_sigreg():
    sig = SIGReg()
    z = torch.randn(24, 4, 16)
    torch.manual_seed(5)
    a = sig(z.transpose(0, 1))
    torch.manual_seed(5)
    b = group_sigreg(sig, z, torch.zeros(24, dtype=torch.long))
    assert torch.allclose(a, b)


def test_group_sigreg_weights_by_share_and_drops_singletons():
    sig = SIGReg()
    z = torch.randn(10, 4, 16)
    g = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 2])  # group 2 is a singleton
    torch.manual_seed(7)
    got = group_sigreg(sig, z, g)
    torch.manual_seed(7)
    want = sig(z[g == 0].transpose(0, 1)) * 0.6 + sig(z[g == 1].transpose(0, 1)) * 0.3
    assert torch.allclose(got, want)


def test_group_sigreg_penalises_within_group_collapse_that_batch_sigreg_misses():
    # 8 well-separated layout atoms, constant within each layout: the batch statistic is moderate; within-layout
    # point masses make the per-layout statistic large.
    torch.manual_seed(0)
    sig = SIGReg()
    atoms = torch.randn(8, 16)
    g = torch.arange(128) % 8
    z = atoms[g][:, None].repeat(1, 4, 1)
    healthy = torch.randn(128, 4, 16)
    torch.manual_seed(1)
    collapsed_group = group_sigreg(sig, z, g).item()
    torch.manual_seed(1)
    healthy_group = group_sigreg(sig, healthy, g).item()
    assert collapsed_group > 3 * healthy_group


def test_sample_return_eps_same_draws():
    from icml27.diversity.data import Episodes

    ds = Episodes("e2_K8_s0")
    eps = np.arange(0, 10000, 37)  # spans all 8 layouts
    r1, r2 = np.random.default_rng(9), np.random.default_rng(9)
    p1, a1 = ds.sample(r1, 16, eps)
    p2, a2, e2 = ds.sample(r2, 16, eps, return_eps=True)
    assert torch.equal(p1, p2) and torch.equal(a1, a2)
    assert r1.bit_generator.state == r2.bit_generator.state
    assert e2.shape == (16,) and np.isin(e2, eps).all()
    r3 = np.random.default_rng(9)
    _, _, e3 = ds.sample(r3, 16, eps, layouts=4, return_eps=True)
    assert len(set(ds.units[e3].tolist())) == 4
