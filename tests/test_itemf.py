"""Item F runner: grid fairness, pools for new seeds, sealed-test guard, statistics helpers."""

import json
from pathlib import Path

import numpy as np
import pytest

from icml27.diversity import itemf as F
from icml27.diversity import pools


def test_every_tuned_arm_gets_the_same_number_of_configurations():
    assert set(F.GRID) == {"b", "c", "d", "e", "f"}
    assert {len(v) for v in F.GRID.values()} == {3}
    assert all(F.DEFAULT_CFG[a] == 1 for a in F.GRID)


def test_arm_kwargs():
    assert F.kwargs_of("b", 1) == {"layouts_per_batch": 8}
    assert F.kwargs_of("e", 1) == {"sigreg_mode": "tc", "sigreg_weight": 0.09}
    assert F.kwargs_of("f", 0) == {"sigreg_mode": "layout", "sigreg_weight": 0.03}
    assert F.kwargs_of("h", None) == {"batch": 512, "warmup": 125}
    assert F.k_of("g") == 8 and F.k_of("a") == 64
    # equal sequences: h sees 512 x 5,000 = 128 x 20,000
    assert 512 * F.steps_of("h") == 128 * F.steps_of("a")


@pytest.mark.parametrize("env", ["e2", "e3b"])
def test_existing_pools_unchanged_and_new_seed_pools_disjoint(env):
    for s in (0, 1):
        meta = json.loads(Path(f"/Users/Arjun/icml27_durable/data/{env}_K64_s{s}/meta.json").read_text())
        assert [u for u, _ in pools.pool(env, s, 64)] == meta["units"]
    sp = pools.splits(env, seeds=(0, 1, 2) + F.FINAL_SEEDS)
    test = {pools._key(env, u) for _, u in sp["test_interp"]}
    for s in F.FINAL_SEEDS:
        new = {pools._key(env, u) for _, u in sp[f"train_s{s}"]}
        assert len(new) == 64 and not (new & test)
        assert not (new & {pools._key(env, u) for _, u in sp["val"]})
        for t in (0, 1, 2):
            assert not (new & {pools._key(env, u) for _, u in sp[f"train_s{t}"]})


def test_collision_check_passes_without_opening():
    res = F.check()
    assert res["e2"]["overlap"] == 0 and res["e3b"]["overlap"] == 0
    assert not (F.OUT / "e2" / "sealed_goals.json").exists() and not (F.OUT / "e3b" / "sealed_goals.json").exists()


def test_sealed_goals_refuse_without_approval(monkeypatch):
    monkeypatch.delenv("ICML_OPEN_SEALED", raising=False)
    with pytest.raises(AssertionError):
        F.sealed_goals("e2")
    assert not (F.OUT / "e2" / "sealed_goals.json").exists()


def _rows(succ, units):
    return [{"goal_index": i, "unit": u, "success": s} for i, (s, u) in enumerate(zip(succ, units))]


def test_hier_contrast_paired_and_exact_point_estimate():
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(8), 6)
    A, B = {}, {}
    for s in (3, 4, 5):
        a = rng.random(48) < 0.6
        b = rng.random(48) < 0.3
        A[s], B[s] = _rows(a, units), _rows(b, units)
    r = F.hier_contrast({"A": A, "B": B}, "A", "B", draws=500)
    want = np.mean([np.mean([np.mean([float(x["success"]) - float(y["success"]) for x, y in zip(A[s], B[s]) if x["unit"] == u])
                             for u in range(8)]) for s in (3, 4, 5)]) * 100
    assert abs(r["est"] - want) < 1e-9 and r["ci"][0] <= r["est"] <= r["ci"][1]
    same = F.hier_contrast({"A": A, "B": A}, "A", "B", draws=200)
    assert same["est"] == 0 and same["ci"] == [0.0, 0.0]


def test_holm():
    h = F.holm({"x": 0.001, "y": 0.02, "z": 0.04})
    assert h["x"]["reject"] and h["y"]["reject"] is True and h["z"]["reject"] is True
    h = F.holm({"x": 0.001, "y": 0.03, "z": 0.04})
    assert h["x"]["reject"] and not h["y"]["reject"] and not h["z"]["reject"]
