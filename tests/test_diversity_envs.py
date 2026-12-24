import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("pymunk")

from icml27.diversity import e1, e2, e3, envs  # noqa: E402
from icml27.diversity.model import WorldModel  # noqa: E402


def test_e1_steps_stay_passable():
    rng = np.random.default_rng(0)
    for seed in range(309000, 309005):
        lay = e1.sample_layout(seed)
        pos = np.array([[60.0, 60.0]])
        while not e1.free(lay, pos[0]):
            pos = rng.uniform(30, 194, (1, 2))
        for _ in range(200):
            pos = e1.step(lay, pos, rng.uniform(-1, 1, (1, 2)))
            assert e1.passable(lay, pos[0])


def test_e2_mazes_follow_pldm_rules():
    for seed in range(319900, 319950):
        m = e2.sample_maze(seed)
        open_cells = (np.array(m.cells) == 0).sum()
        assert 8 <= open_cells <= 12
        assert e2.connected(np.array(m.cells) == 0)


def test_e2_ball_stays_in_open_cells_and_renders_consistently():
    m = envs.E2.NOMINAL
    s, _, f = e2.collect(m, 2, 40, np.random.default_rng(0))
    g = m.grid()
    assert all(g[e2.cell_of(q)] == 0 for q in s.reshape(-1, 4)[:, :2])
    again = envs.E2.render_many([m] * 41, s[0])
    assert np.abs(again.astype(int) - f[0]).max() <= 2


def test_e3_canonical_is_symmetry_invariant():
    cells = {(0, 0), (1, 0), (2, 0), (2, 1)}
    rotated = {(-y, x) for x, y in cells}
    mirrored = {(-x, y) for x, y in cells}
    assert e3.canonical(cells) == e3.canonical(rotated) == e3.canonical(mirrored)
    assert envs.E3.NOMINAL.symmetry == 1
    assert e3.Shape(e3.canonical({(0, 0), (0, 1), (1, 0), (1, 1)})).symmetry == 4


def test_e3_state_round_trip_is_exact():
    sim = e3.Sim(envs.E3.NOMINAL)
    rng = np.random.default_rng(1)
    s = e3.initial_state(envs.E3.NOMINAL, rng)
    sim.set(s)
    for _ in range(5):
        sim.step(rng.uniform(-1, 1, 2))
    mid = sim.get()
    a = rng.uniform(-1, 1, 2)
    direct = sim.step(a)
    sim2 = e3.Sim(envs.E3.NOMINAL)
    sim2.set(mid)
    np.testing.assert_allclose(sim2.step(a), direct, atol=1e-6)


def test_rollout_context_matches_shapes():
    m = WorldModel("conv", action_dim=10).eval()
    z0 = torch.randn(3, 192)
    acts = torch.randn(3, 5, 10)
    assert m.rollout(z0, acts).shape == (3, 5, 192)
    out = m.rollout(z0, acts, torch.randn(3, 2, 192), torch.randn(3, 2, 10))
    assert out.shape == (3, 5, 192)
