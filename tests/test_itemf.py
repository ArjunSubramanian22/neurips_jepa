"""Item F runner: grid fairness, pools for new seeds, sealed-test guard, statistics helpers."""

import json
from pathlib import Path

import numpy as np
import pytest

from icml27.diversity import itemf as F
from icml27.diversity import pools


def test_every_tuned_arm_gets_the_same_number_of_configurations():
    """Three pre-registered configurations per tuned arm; amendment F2 appended one more to e and f (logged as added
    after the E2 scores), so the original indices 0-2 are unchanged."""
    assert set(F.GRID) == {"b", "c", "d", "e", "f"}
    assert {len(F.GRID[a]) for a in "bcd"} == {3} and len(F.GRID["e"]) == 4 and len(F.GRID["f"]) == 4
    assert all(F.DEFAULT_CFG[a] == 1 for a in F.GRID)
    assert F.ADDED_AFTER_E2_SCORES == {"e": [3], "f": [3], "devcheck": ["frx"]}


def test_arm_kwargs():
    assert F.kwargs_of("b", 1) == {"layouts_per_batch": 8}
    assert F.kwargs_of("e", 1) == {"sigreg_mode": "tc", "sigreg_weight": 0.09}
    assert F.kwargs_of("f", 0) == {"sigreg_mode": "layout", "sigreg_weight": 0.03, "layouts_per_batch": 8}
    assert [F.kwargs_of("f", c)["sigreg_weight"] for c in range(3)] == [0.03, 0.09, 0.27]
    assert F.kwargs_of("fr", None) == {"sigreg_mode": "layout", "sigreg_weight": 0.09}  # development-only check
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


def test_final_seeds_and_shared_seed_contrasts():
    assert F.final_seeds("e2", "a") == F.final_seeds("e2", "b") == F.final_seeds("e2", "g") == (3, 4, 5, 6, 7)
    assert F.final_seeds("e2", "c") == F.final_seeds("e3b", "a") == (3, 4, 5)
    rng = np.random.default_rng(1)
    units = np.repeat(np.arange(4), 6)
    A = {s: _rows(rng.random(24) < 0.5, units) for s in (3, 4, 5, 6, 7)}
    C = {s: _rows(rng.random(24) < 0.5, units) for s in (3, 4, 5)}
    r = F.hier_contrast({"A": A, "C": C}, "A", "C", draws=100)
    assert r["seeds"] == [3, 4, 5] and len(r["per_seed"]) == 3


def test_disk_delete_refuses_everything_outside_the_rule(tmp_path, monkeypatch):
    from icml27.diversity import itemf_disk as D

    for bad in ("e2_K64_s0", "e2_K64_s2", "e3b_K8_s1", "e2_K1_s3", "runs", "e2_K64_s3_rebuildcheck", "../e2_K64_s3"):
        with pytest.raises(AssertionError):
            D.delete(bad)
    monkeypatch.setattr(D, "RECORD", tmp_path / "none.json")
    with pytest.raises(AssertionError, match="rebuild check"):
        D.delete("e2_K64_s3")
    (tmp_path / "bad.json").write_text(json.dumps({"match": False}))
    monkeypatch.setattr(D, "RECORD", tmp_path / "bad.json")
    with pytest.raises(AssertionError, match="rebuild check"):
        D.delete("e2_K64_s3")
    (tmp_path / "ok.json").write_text(json.dumps({"match": True}))
    monkeypatch.setattr(D, "RECORD", tmp_path / "ok.json")
    with pytest.raises(AssertionError, match="verified done"):
        D.delete("e2_K64_s3")  # no final run exists yet


# ------------------------------------------------------------------------------- amendment F2 (26 December 2026)
def test_f2_added_configs_and_original_indices_unchanged():
    assert [F.kwargs_of("e", c)["sigreg_weight"] for c in range(4)] == [0.03, 0.09, 0.27, 0.81]
    assert all(F.kwargs_of("e", c)["sigreg_mode"] == "tc" for c in range(4))
    assert F.kwargs_of("f", 3) == {"sigreg_mode": "layout", "sigreg_weight": 0.72, "layouts_per_batch": 8}
    assert F.kwargs_of("fr", None) == {"sigreg_mode": "layout", "sigreg_weight": 0.09}
    assert F.kwargs_of("frx", None) == {"sigreg_mode": "layout", "sigreg_weight": 0.72}
    assert F.tag_of("f", 3) == "f3" and F.tag_of("frx", None) == "frx"


def test_f2_constant_code_price_ratio():
    """SIGReg is multiplied by sample size: a constant code costs e*n, so groups of 16 cost 8x less than a batch of
    128 at the same lambda; 0.72 = 0.09 x 128/16 matches the constant-code price of the original loss."""
    import torch
    from icml27.diversity.lewm_module import SIGReg
    from icml27.diversity.model import group_sigreg

    torch.manual_seed(0)
    S = SIGReg(17, 1024)
    p16, p128 = float(S(torch.zeros(4, 16, 192))), float(S(torch.zeros(4, 128, 192)))
    grp = float(group_sigreg(S, torch.zeros(128, 4, 192), np.repeat(np.arange(8), 16)))
    assert abs(p16 - 6.4328) < 1e-3 and abs(p128 - 51.462) < 1e-2 and abs(grp - p16) < 1e-5
    assert abs(p128 / p16 - 8) < 1e-4 and abs(0.72 * p16 - 0.09 * p128) < 1e-3


def _fake_tuning(tmp_path, monkeypatch, collapsed=(), unfinished=()):
    """Plan files for every tuned configuration in a temporary OUT; listed runs get a collapse-stop log instead."""
    from icml27.diversity import train as T

    out, runs = tmp_path / "out", tmp_path / "runs"
    monkeypatch.setattr(F, "OUT", out)
    monkeypatch.setattr(T, "RUNS", runs)
    out.mkdir()
    (out / "recipe.json").write_text(json.dumps({"recipe": "joint"}))
    rng = np.random.default_rng(1)
    for env in ("e2", "e3b"):
        (out / env).mkdir()
        cfgs = [("a", None)] + [(a, c) for a in F.GRID for c in range(len(F.GRID[a]))]
        for arm, cfg in cfgs:
            run = F.names(env, arm, cfg, 0)["enc"]
            if (env, arm, cfg) in collapsed or (env, arm, cfg) in unfinished:
                (runs / run).mkdir(parents=True)
                std = 9e-4 if (env, arm, cfg) in collapsed else 0.9
                (runs / run / "log.jsonl").write_text(json.dumps({"step": 7000, "loss": 0.19}) + "\n" +
                                                      json.dumps({"step": 7000, "val_pred": 1e-6, "latent_std": std}) + "\n")
                continue
            rows = [{"goal_index": i, "unit": int(u), "success": bool(x)}
                    for i, (x, u) in enumerate(zip(rng.random(16) < 0.5, np.repeat(np.arange(4), 4)))]
            (out / env / f"{F.tag_of(arm, cfg)}_joint_val_s0.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    return out, runs


def test_f2_collapsed_tuning_run_scores_zero(tmp_path, monkeypatch):
    _fake_tuning(tmp_path, monkeypatch, collapsed={("e2", "f", 0)})
    assert F.dev_result("e2", "f", 0) == (0.0, "collapsed")
    assert F.dev_result("e3b", "f", 0)[1] == "planned"
    res = F.select()
    row = res["arms"]["f"]["configs"][0]
    assert row["e2"] == 0.0 and row["status_e2"] == "collapsed" and row["status_e3b"] == "planned"
    assert res["arms"]["f"]["configs"][3]["added_after_e2_scores"] and not res["arms"]["f"]["configs"][1]["added_after_e2_scores"]
    assert (F.OUT / "selected.json").exists() and "selected_at_grid_edge" in res["arms"]["b"]


def test_f2_missing_file_without_collapse_stop_raises(tmp_path, monkeypatch):
    # no run directory at all
    out, _ = _fake_tuning(tmp_path, monkeypatch)
    (out / "e2" / "d1_joint_val_s0.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        F.dev_result("e2", "d", 1)
    with pytest.raises(FileNotFoundError):
        F.select()


def test_f2_unfinished_or_finished_run_is_not_collapsed(tmp_path, monkeypatch):
    _, runs = _fake_tuning(tmp_path, monkeypatch, unfinished={("e2", "c", 2)}, collapsed={("e2", "c", 0)})
    with pytest.raises(FileNotFoundError):  # log present but latent_std above the stop threshold
        F.dev_result("e2", "c", 2)
    (runs / F.names("e2", "c", 0, 0)["enc"] / "final.pt").write_bytes(b"")
    with pytest.raises(FileNotFoundError):  # a finished run with a missing plan file is an error, not a collapse
        F.dev_result("e2", "c", 0)


def test_f2_final_collapsed_seed_scores_zero_on_every_sealed_goal(tmp_path, monkeypatch):
    out, runs = _fake_tuning(tmp_path, monkeypatch)
    (out / "selected.json").write_text(json.dumps({"arms": {"f": {"selected": 3}}}))
    goals = [(u, 900 + u, None, np.zeros(4), np.ones(4), 0.5, 1) for u in range(3) for _ in range(2)]
    monkeypatch.setattr(F, "sealed_goals", lambda env: goals)

    def boom(*a, **k):
        raise FloatingPointError("collapsed latents at step 7000")

    monkeypatch.setattr(F, "plan", boom)
    run = runs / F.names("e2", "f", 3, 3)["enc"]
    run.mkdir(parents=True)
    (run / "log.jsonl").write_text(json.dumps({"step": 7000, "latent_std": 5e-4}) + "\n")
    p = F.final("e2", "f", 3)
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    assert p.name == "f3_joint_sealed_s3.jsonl" and len(rows) == len(goals)
    assert [r["goal_index"] for r in rows] == list(range(len(goals))) and not any(r["success"] for r in rows)
    assert {r["status"] for r in rows} == {"collapsed"}
    # a FloatingPointError without the logged collapse stop (e.g. nonfinite loss) is re-raised
    (run / "log.jsonl").write_text(json.dumps({"step": 7000, "latent_std": 0.8}) + "\n")
    p.unlink()
    with pytest.raises(FloatingPointError):
        F.final("e2", "f", 3)
