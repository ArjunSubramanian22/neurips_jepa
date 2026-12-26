"""Item F: closed-loop planning on unseen sealed layouts (protocol: docs/ICML_DIVERSITY_ITEMF_PROTOCOL.md).

Arms (E2 and E3b, original M1 model, 20,000-step schedule, batch 128 unless stated):
  a  original loss, random batches, K = 64
  b  block batches, G layouts x 128/G episodes (tuned G), K = 64
  c  original loss + inverse-dynamics MLP (tuned weight), K = 64
  d  original loss + PLDM across-time variance (tuned weight, margin 0.5), K = 64
  e  temporally centred SIGReg (TC-LeWM; tuned lambda), K = 64
  f  per-layout SIGReg (after wm-vit-sigreg; tuned lambda) on 8 x 16 block batches (our sampler), K = 64
     (development-only check "fr": the same loss on random batches, lambda 0.09, tuning seed only)
  g  8 training layouts, random batches, strongest 8-layout recipe from development data (J8), K = 8
  h  larger batch: random, N = 512, K = 64, 5,000 steps (same number of sequences as the others), warmup 125
Recipe for a-f and h: RECIPE (joint or staged), chosen from development data before the freeze (choose_recipe).

  python3.13 -m icml27.diversity.itemf tune   --env e2 --arm c --cfg 1 [--seed 0]     # development, val goals
  python3.13 -m icml27.diversity.itemf select                                          # tuning -> selected.json
  python3.13 -m icml27.diversity.itemf final  --env e2 --arm c --seed 3                # sealed goals (guarded)
  python3.13 -m icml27.diversity.itemf check                                           # collision check, no opening
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from icml27.diversity import pilot, pools, smoke
from icml27.diversity import step4_analysis as S4
from icml27.diversity import train as T

OUT = smoke.path(Path("reports/icml27/diversity/itemf"), "itemf")
TUNE_SEED = 0
FINAL_SEEDS = (3, 4, 5)
FINAL_SEEDS_E2_ABG = (3, 4, 5, 6, 7)  # user decision: five E2 seeds for arms a, b and g (power for (i) and (iii))
STEPS = smoke.pick(20000, 30)

# Tuning grid: three configurations per tuned arm (b-f), fixed before tuning. Index 1 is the source default.
GRID = {
    "b": [dict(layouts_per_batch=16), dict(layouts_per_batch=8), dict(layouts_per_batch=4)],
    "c": [dict(idm=0.1), dict(idm=0.3), dict(idm=1.0)],
    "d": [dict(time_var=0.1), dict(time_var=0.3), dict(time_var=1.0)],
    "e": [dict(sigreg_mode="tc", sigreg_weight=0.03), dict(sigreg_mode="tc", sigreg_weight=0.09),
          dict(sigreg_mode="tc", sigreg_weight=0.27)],
    "f": [dict(sigreg_mode="layout", sigreg_weight=w, layouts_per_batch=8) for w in (0.03, 0.09, 0.27)],
}
DEVCHECK = {"fr": dict(sigreg_mode="layout", sigreg_weight=0.09)}  # development only: per-layout SIGReg, random batches
# Amendment F2 (26 December 2026; user decision AFTER seeing the E2 tuning scores; protocol section 10). Added
# configurations, appended so indices 0-2 are unchanged; they enter selection like the others:
#   f3: per-layout SIGReg at lambda 0.72 = 0.09 x 128/16 (a constant code costs 6.43 x lambda in groups of 16
#       against 51.46 x lambda in a batch of 128; measured with the module's SIGReg), both environments;
#   e3: TC-SIGReg at lambda 0.81 (the E2 best, 0.27, sat at the grid edge), both environments;
#   frx: development check fr at lambda 0.72, E2 only.
GRID["f"].append(dict(sigreg_mode="layout", sigreg_weight=0.72, layouts_per_batch=8))
GRID["e"].append(dict(sigreg_mode="tc", sigreg_weight=0.81))
DEVCHECK["frx"] = dict(sigreg_mode="layout", sigreg_weight=0.72)
ADDED_AFTER_E2_SCORES = {"e": [3], "f": [3], "devcheck": ["frx"]}
COLLAPSE_STD = 1e-3  # train.py stops a run when validation latent_std falls below this (FloatingPointError)
FIXED = {"a": {}, "g": {}, "h": dict(batch=512, warmup=125)}
DEFAULT_CFG = {"b": 1, "c": 1, "d": 1, "e": 1, "f": 1}
E3B_GUARD = 10.0  # selection constraint: E3b development success >= arm a's minus this many points


def k_of(arm):
    return 8 if arm == "g" else 64


def steps_of(arm):
    return smoke.pick(5000, 8) if arm == "h" else STEPS


def kwargs_of(arm, cfg):
    if arm in DEVCHECK:
        return dict(DEVCHECK[arm])
    return dict(GRID[arm][cfg]) if arm in GRID else dict(FIXED[arm])


def final_seeds(env, arm):
    return FINAL_SEEDS_E2_ABG if env == "e2" and arm in ("a", "b", "g") else FINAL_SEEDS


def tag_of(arm, cfg):
    return f"{arm}{cfg}" if arm in GRID else arm


def recipe():
    p = OUT / "recipe.json"
    return json.loads(p.read_text())["recipe"] if p.exists() else None


def names(env, arm, cfg, seed):
    base = f"F_{env}_{tag_of(arm, cfg)}_s{seed}"
    return {"enc": base, "dyn": base + "_D", "cost": base + "_C"}


# Development runs already trained with the identical configuration (reused for tuning instead of retraining).
REUSE = {
    ("e2", "a", None, 0): {"enc": "e2_enc_K64_s0", "dyn": "e2_dyn_E64_D64_s0", "cost": "e2_cost_E64_C64_s0"},
    ("e3b", "a", None, 0): {"enc": "e3b_enc_K64_s0", "dyn": "e3b_dyn_E64_D64_s0", "cost": "e3b_cost_E64_C64_s0"},
    ("e2", "b", 1, 0): {"enc": "kill_e2_c2_s0", "dyn": "kill_e2_c2_s0_D64", "cost": "kill_e2_c2_s0_C64"},
    ("e3b", "b", 1, 0): {"enc": "kill_e3b_block_s0", "dyn": "kill_e3b_block_s0_D64", "cost": "kill_e3b_block_s0_C64"},
    ("e2", "g", None, 0): {"enc": "e2_enc_K8_s0", "dyn": "e2_dyn_E8_D8_s0", "cost": "e2_cost_E8_C8_s0"},
    ("e3b", "g", None, 0): {"enc": "e3b_enc_K8_s0", "dyn": "e3b_dyn_E8_D8_s0", "cost": "e3b_cost_E8_C8_s0"},
}


def build_models(env, arm, cfg, seed, rec):
    """Train what the recipe needs (idempotent: train() and fit_temporal() return early when DONE)."""
    from icml27.diversity.cost import fit_temporal

    key = (env, arm, cfg if arm in GRID else None, seed)
    if key in REUSE and not smoke.on():  # smoke tests train their own tiny models
        return REUSE[key]
    n = names(env, arm, cfg, seed)
    ds = pools.dataset_name(env, seed, k_of(arm))
    T.train(n["enc"], ds, steps_of(arm), seed=seed, **kwargs_of(arm, cfg))
    if rec == "staged":
        T.train(n["dyn"], ds, STEPS, seed=seed, frozen_encoder=n["enc"])
    fit_temporal(n["cost"], n["enc"], ds, seed=seed, **pilot.COST)
    return n


def plan(env, arm, cfg, seed, rec, goals_name, goal_rows=None):
    n = build_models(env, arm, cfg, seed, rec)
    run = n["enc"] if rec == "joint" else n["dyn"]
    label = f"{tag_of(arm, cfg)}_{rec}_{goals_name}"
    return pilot.evaluate(env, seed, ("J", k_of(arm)), override=(run, n["cost"], label, OUT), goal_rows=goal_rows)


def arm_recipe(arm):
    """g uses the strongest 8-layout recipe (J8: joint; chosen from pilot development data, see protocol)."""
    return "joint" if arm == "g" else recipe()


def tune(env, arm, cfg, seed=TUNE_SEED):
    assert seed == TUNE_SEED or smoke.on(), "tuning uses the development seed only"
    rec = arm_recipe(arm)
    assert rec in ("joint", "staged"), "recipe not chosen yet (choose_recipe)"
    return plan(env, arm, cfg, seed, rec, "val")


# ----------------------------------------------------------------------------------------------------------- recipe
def choose_recipe():
    """Rule (protocol §3): mean over E2/E3b x {K1, K8, K64 random, K64 block} of the two-seed mean (joint - staged)
    layout-mean success on development goals; joint if > 0, else staged."""
    P, X = pilot.OUT, Path("reports/icml27/diversity/explore")
    J = Path("reports/icml27/diversity/sigreg/jblock")
    load = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines()]
    pairs = {}
    for e in ("e2", "e3b"):
        for k in (1, 8, 64):
            pairs[f"{e}_K{k}"] = [(load(P / e / f"J{k}_s{s}.jsonl"), load(P / e / f"E{k}_D{k}_C{k}_s{s}.jsonl")) for s in (0, 1)]
        pairs[f"{e}_K64_block"] = [(load(J / e / f"Jblock64_s{s}.jsonl"),
                                    load(X / e / f"plan_kill_block_E64_D64_C64_val_s{s}.jsonl")) for s in (0, 1)]
    diffs = {k: float(np.mean([S4.raw(j)["S_unit_mean"] - S4.raw(st)["S_unit_mean"] for j, st in v]))
             for k, v in pairs.items()}
    m = float(np.mean(list(diffs.values())))
    res = {"pairs": diffs, "mean_joint_minus_staged": m, "recipe": "joint" if m > 0 else "staged"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recipe.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


# -------------------------------------------------------------------------------------------------------- selection
def collapse_stopped(run):
    """True only if the run's own training log shows train.py's collapsed-latents stop: no final.pt, and the last
    validation row has latent_std < COLLAPSE_STD (the exact condition under which train.py raises)."""
    d = T.RUNS / run
    if (d / "final.pt").exists() or not (d / "log.jsonl").exists():
        return False
    val = [r for r in map(json.loads, (d / "log.jsonl").read_text().splitlines()) if "latent_std" in r]
    return bool(val) and val[-1]["latent_std"] < COLLAPSE_STD


def dev_result(env, arm, cfg):
    """Development success (layout mean, %) and status. Amendment F2: a tuning run stopped for collapsed latents
    scores 0 in that environment and is listed as "collapsed". Any other missing plan file raises."""
    rec = arm_recipe(arm)
    p = OUT / env / f"{tag_of(arm, cfg)}_{rec}_val_s{TUNE_SEED}.jsonl"
    if not p.exists():
        run = names(env, arm, cfg, TUNE_SEED)["enc"]
        if collapse_stopped(run):
            return 0.0, "collapsed"
        raise FileNotFoundError(f"{p} missing and {run} shows no collapsed-latents stop")
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    return S4.raw(rows)["S_unit_mean"], "planned"


def dev_rate(env, arm, cfg):
    return dev_result(env, arm, cfg)[0]


def select():
    """Rule (protocol §4): per arm, the configuration with the highest mean of E2 and E3b development success among
    those with E3b >= arm a's E3b - E3B_GUARD (if none qualifies: the highest E3b); ties within 1e-9 go to the source
    default (index 1), then to the lower index. Secondary: best configuration per environment."""
    a_e3b = dev_rate("e3b", "a", None)
    res = {"a_e3b_dev": a_e3b, "guard": E3B_GUARD, "arms": {}, "added_after_e2_scores": ADDED_AFTER_E2_SCORES}
    for arm in GRID:
        rows = []
        for c in range(len(GRID[arm])):
            (e2, s2), (e3, s3) = dev_result("e2", arm, c), dev_result("e3b", arm, c)
            rows.append({"cfg": c, "kwargs": GRID[arm][c], "e2": e2, "e3b": e3, "status_e2": s2, "status_e3b": s3,
                         "added_after_e2_scores": c in ADDED_AFTER_E2_SCORES.get(arm, [])})
        for r in rows:
            r["mean"] = (r["e2"] + r["e3b"]) / 2
            r["qualifies"] = r["e3b"] >= a_e3b - E3B_GUARD
        pool = [r for r in rows if r["qualifies"]]
        key = (lambda r: (r["mean"], r["cfg"] == DEFAULT_CFG[arm], -r["cfg"])) if pool else \
              (lambda r: (r["e3b"], r["cfg"] == DEFAULT_CFG[arm], -r["cfg"]))
        best = max(pool or rows, key=key)
        res["arms"][arm] = {"configs": rows, "selected": best["cfg"], "selected_kwargs": GRID[arm][best["cfg"]],
                            "no_config_qualified": not pool,
                            "selected_at_grid_edge": best["cfg"] in (0, len(rows) - 1),
                            "secondary_best_e2": max(rows, key=lambda r: r["e2"])["cfg"],
                            "secondary_best_e3b": max(rows, key=lambda r: r["e3b"])["cfg"]}
    (OUT / "selected.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------------------------------------------ sealed test
APPROVAL = Path("docs/ICML_DIVERSITY_ITEMF_SEALED_APPROVAL.md")
TEST_GOAL_SEED = {"e2": 327900, "e3b": 347900}


def check():
    """Collision check without opening: sealed interpolation units are distinct from every unit used for training
    (seeds 0-5), validation and development, by key. Generates unit keys only; no goals, no rendering."""
    res = {}
    for env in ("e2", "e3b"):
        sp = pools.splits(env, seeds=(0, 1, 2) + (FINAL_SEEDS_E2_ABG if env == "e2" else FINAL_SEEDS))
        test = {pools._key(env, u) for _, u in sp["test_interp"]}
        used = {pools._key(env, u) for k, v in sp.items() if k != "test_interp" for _, u in v}
        used |= pools.development_keys(env)
        res[env] = {"test_units": len(test), "overlap": len(test & used)}
    print(json.dumps(res))
    assert all(v["overlap"] == 0 for v in res.values())
    return res


def sealed_goals(env):
    """Opens the sealed interpolation layouts: only with the written approval file AND the environment switch, and
    only once per environment (goal file hash recorded; a second call must reproduce it)."""
    assert not smoke.on(), "never open sealed layouts in a smoke test"
    assert APPROVAL.exists() and os.environ.get("ICML_OPEN_SEALED") == "itemf-final-approved", "sealed test not approved"
    from icml27.diversity import envs

    cache = OUT / env / "sealed_goals.json"
    units = pools.splits(env)["test_interp"]
    if not cache.exists():
        e = envs.get(env)
        rng = np.random.default_rng(TEST_GOAL_SEED[env])
        rows = []
        for ui, (useed, unit) in enumerate(units):
            for s, g, d, k in e.goals(unit, pilot.GOALS_PER_UNIT, rng):
                rows.append([ui, useed, np.asarray(s).tolist(), np.asarray(g).tolist(), float(d), int(k)])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows))
        with open(OUT / "sealed_opened.log", "a") as f:
            f.write(json.dumps({"env": env, "sha256": hashlib.sha256(cache.read_bytes()).hexdigest()}) + "\n")
    raw = json.loads(cache.read_text())
    return [(r[0], r[1], units[r[0]][1], np.array(r[2]), np.array(r[3]), r[4], r[5]) for r in raw]


def collapsed_rows(env, seed, label, goals):
    """Amendment F2, final runs: a seed whose training stops for collapsed latents scores 0 on every sealed goal of
    that environment. Same row keys as pilot.evaluate (goal_index, unit, ...), success False, status "collapsed"."""
    return [{"env": env, "seed": seed, "cell": label, "goal_index": i, "unit": g[0], "unit_seed": g[1],
             "difficulty": g[5], "stratum": g[6], "start": np.asarray(g[3]).tolist(),
             "target": np.asarray(g[4]).tolist(), "success": False, "status": "collapsed"}
            for i, g in enumerate(goals)]


def final(env, arm, seed):
    assert arm not in DEVCHECK and seed in final_seeds(env, arm), (env, arm, seed)
    sel = json.loads((OUT / "selected.json").read_text())
    cfg = sel["arms"][arm]["selected"] if arm in GRID else None
    goals = sealed_goals(env)
    try:
        return plan(env, arm, cfg, seed, arm_recipe(arm), "sealed", goal_rows=goals)
    except FloatingPointError:
        n = names(env, arm, cfg, seed)
        if not collapse_stopped(n["enc"]):
            raise  # any other failure (nonfinite loss, missing file) is a real error
        label = f"{tag_of(arm, cfg)}_{arm_recipe(arm)}_sealed"
        out = OUT / env / f"{label}_s{seed}.jsonl"
        rows = collapsed_rows(env, seed, label, goals)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".tmp").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        out.with_suffix(".tmp").replace(out)
        with open(OUT / "summary.jsonl", "a") as f:
            f.write(json.dumps({"env": env, "seed": seed, "cell": label, "run": n["enc"], "goals": len(rows),
                                "success": 0, "rate": 0.0, "status": "collapsed"}) + "\n")
        return out


# --------------------------------------------------------------------------------------------------------- analysis
def hier_contrast(rows_by_arm_seed, wa, wb, draws=10000, rng_seed=0):
    """Mean over seeds of (arm A - arm B) layout-mean success, paired by seed, layout and goal. Bootstrap: resample
    seeds, then layouts, then goals within layouts (same draws for both arms). Returns estimate, 95% CI, p."""
    seeds = sorted(set(rows_by_arm_seed[wa]) & set(rows_by_arm_seed[wb]))  # only seeds both arms share
    per_seed = []
    for s in seeds:
        A, B = rows_by_arm_seed[wa][s], rows_by_arm_seed[wb][s]
        assert [r["goal_index"] for r in A] == [r["goal_index"] for r in B]
        units = sorted({r["unit"] for r in A})
        unit_of = np.array([r["unit"] for r in A])
        d = np.array([float(a["success"]) - float(b["success"]) for a, b in zip(A, B)])
        per_seed.append([d[unit_of == u] for u in units])
    est = float(np.mean([np.mean([v.mean() for v in ps]) for ps in per_seed]))
    rng = np.random.default_rng(rng_seed)
    bs = np.empty(draws)
    for k in range(draws):
        vals = []
        for si in rng.integers(len(per_seed), size=len(per_seed)):
            ps = per_seed[si]
            vals.append(np.mean([ps[u][rng.integers(len(ps[u]), size=len(ps[u]))].mean()
                                 for u in rng.integers(len(ps), size=len(ps))]))
        bs[k] = np.mean(vals)
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return {"est": 100 * est, "ci": [100 * float(np.quantile(bs, 0.025)), 100 * float(np.quantile(bs, 0.975))],
            "p_two_sided": p, "seeds": seeds,
            "per_seed": [100 * float(np.mean([v.mean() for v in ps])) for ps in per_seed]}


def holm(pvals, alpha=0.05):
    order = sorted(pvals, key=pvals.get)
    out, stop = {}, False
    for i, k in enumerate(order):
        thr = alpha / (len(order) - i)
        stop = stop or pvals[k] > thr
        out[k] = {"p": pvals[k], "threshold": thr, "reject": not stop}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["tune", "select", "final", "check", "choose_recipe"])
    ap.add_argument("--env")
    ap.add_argument("--arm")
    ap.add_argument("--cfg", type=int)
    ap.add_argument("--seed", type=int, default=TUNE_SEED)
    a = ap.parse_args(argv)
    if a.op == "tune":
        tune(a.env, a.arm, a.cfg, a.seed)
    elif a.op == "select":
        select()
    elif a.op == "final":
        final(a.env, a.arm, a.seed)
    elif a.op == "check":
        check()
    else:
        choose_recipe()


if __name__ == "__main__":
    main()
