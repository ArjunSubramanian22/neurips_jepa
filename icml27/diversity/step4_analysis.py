"""Step-4 readout (docs/ICML_DIVERSITY_E2_REPAIR.md, step 4 and the amendments of 24 Dec 21:58 and 25 Dec 00:41).
Written before any step-4 planning output was opened.

  python3.13 -m icml27.diversity.step4_analysis --env e3b --N 1 --tag tv3idm
Refuses to run unless the T3 prediction for (env, tag) is in reports/icml27/diversity/theory/t3_step4.jsonl and
that file has no uncommitted changes (T3 must be committed before outputs are opened).

Contrasts are per goal (cells paired on the same goals); S = mean over units of the mean over goals in the unit.
95% CIs: bootstrap over units, then goals within units, 10,000 draws, rng 0 (as in explore.paired).
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from icml27.diversity import explore as X

T3 = Path("reports/icml27/diversity/theory/t3_step4.jsonl")
OUT = Path("reports/icml27/diversity/step4")
VALIDITY = {"e3b": {"1,1,1": 62, "64,64,64": 72}}  # counts out of 96 (amendments 21:58 and 00:41)
FLOOR = 0.249  # E2 floor rule: S(N,N,1) on val >= 24.9%
NARROW_GOALS = {1: "tr1", 8: "tr8"}


def load(e, s, tag, cell, goals):
    ke, kd, kc = cell.split(",")
    p = X.OUT / e / f"plan_R{tag}_E{ke}_D{kd}_C{kc}_{goals}_s{s}.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text().splitlines()]


def contrast(rows_by_cell, weights, draws=10000, rng_seed=0):
    """sum_i w_i S(cell_i), with its hierarchical paired bootstrap CI."""
    cells = list(weights)
    ref = rows_by_cell[cells[0]]
    for c in cells[1:]:
        assert [r["goal_index"] for r in rows_by_cell[c]] == [r["goal_index"] for r in ref], c
    units = sorted({r["unit"] for r in ref})
    per_goal = np.zeros(len(ref))
    for c, w in weights.items():
        per_goal += w * np.array([float(r["success"]) for r in rows_by_cell[c]])
    unit_of = np.array([r["unit"] for r in ref])
    d = [per_goal[unit_of == u] for u in units]
    est = float(np.mean([v.mean() for v in d]))
    rng = np.random.default_rng(rng_seed)
    bs = np.empty(draws)
    for k in range(draws):
        ui = rng.integers(len(d), size=len(d))
        bs[k] = np.mean([d[u][rng.integers(len(d[u]), size=len(d[u]))].mean() for u in ui])
    return {"est": 100 * est, "ci": [100 * float(np.quantile(bs, 0.025)), 100 * float(np.quantile(bs, 0.975))]}


def raw(rows):
    k = sum(bool(r["success"]) for r in rows)
    units = sorted({r["unit"] for r in rows})
    s = np.mean([np.mean([r["success"] for r in rows if r["unit"] == u]) for u in units])
    return {"success": k, "goals": len(rows), "S_unit_mean": 100 * float(s)}


def wilson_lo(k, n, z=1.96):
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def t3_prediction(e, tag, seed):
    dirty = subprocess.run(["git", "status", "--porcelain", str(T3)], capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"refusing: {T3} has uncommitted changes; commit T3 before opening outputs")
    rows = [json.loads(l) for l in T3.read_text().splitlines()] if T3.exists() else []
    preds = [r for r in rows if r.get("env") == e and r.get("tag") == tag and r.get("seed") == seed
             and "harm_prediction" in r]
    if not preds:
        raise SystemExit(f"refusing: no committed T3 prediction for {e} {tag} seed {seed}")
    return preds[-1]


def classify(h):
    if h["est"] <= -7 and h["ci"][1] < 0:
        return "SURVIVES"
    if h["ci"][0] > -7:
        return "VANISHES"
    return "INCONCLUSIVE"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--tag", default="tv3idm")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    e, N, tag, s = a.env, a.N, a.tag, a.seed
    pred = t3_prediction(e, tag, s)
    n, p = f"{N},{N},1", f"64,{N},1"
    want = {n: "val", p: "val", f"{N},64,1": "val", "64,64,1": "val", f"64,{N}p5,1": "val"}
    if e in VALIDITY:
        want["64,64,64"] = "val"
    rows = {c: load(e, s, tag, c, g) for c, g in want.items()}
    narrow_goals = {c: load(e, s, tag, c, NARROW_GOALS[N]) for c in (n, p)}
    res = {"env": e, "N": N, "tag": tag, "seed": s, "missing": [c for c, r in rows.items() if r is None],
           "raw": {c: raw(r) for c, r in rows.items() if r is not None},
           "raw_narrow_layout_goals": {c: raw(r) for c, r in narrow_goals.items() if r is not None}}
    # checks first
    checks = {}
    if e == "e2" and rows[n] is not None:  # the floor rule is committed for E2 only
        k, m = res["raw"][n]["success"], res["raw"][n]["goals"]
        checks["floor"] = {"cell": n, "rate": 100 * k / m, "need": 100 * FLOOR, "pass": k / m >= FLOOR}
    if e in VALIDITY:
        v = {}
        for c, need in VALIDITY[e].items():
            if rows.get(c) is not None:
                v[c] = {"success": res["raw"][c]["success"], "need": need, "pass": res["raw"][c]["success"] >= need}
        checks["validity"] = v
        checks["valid"] = len(v) == len(VALIDITY[e]) and all(x["pass"] for x in v.values())
    res["checks"] = checks
    have = lambda *cs: all(rows.get(c) is not None for c in cs)
    q = {}
    if have(p, n):
        q["harm"] = contrast(rows, {p: 1, n: -1})
    if have("64,64,1", p):
        q["rescue"] = contrast(rows, {"64,64,1": 1, p: -1})
    if have("64,64,1", f"{N},64,1", p, n):
        q["interaction"] = contrast(rows, {"64,64,1": 1, f"{N},64,1": -1, p: -1, n: 1})
    rem = f"64,{N}p5,1"
    if have(rem, p, "64,64,1"):
        q["remedy_gain"] = contrast(rows, {rem: 1, p: -1})
        # >= 0 iff the remedy recovers at least half the gap from (64,N,1) to (64,64,1)
        q["remedy_minus_half_gap"] = contrast(rows, {rem: 1, p: -0.5, "64,64,1": -0.5})
        gap = q["rescue"]["est"]
        q["remedy_recovered_fraction"] = q["remedy_gain"]["est"] / gap if gap else None
        q["remedy_works"] = gap > 0 and q["remedy_gain"]["est"] >= 0.5 * gap - 1e-9
    if all(r is not None for r in narrow_goals.values()):
        q["harm_on_narrow_layouts"] = contrast(narrow_goals, {p: 1, n: -1})
    res["quantities"] = q
    floor_ok = checks["floor"]["pass"] if "floor" in checks else True
    testable = floor_ok and checks.get("valid", True)
    if "harm" in q:
        if not floor_ok:
            res["verdict"] = f"untestable for harm at N = {N}"
        elif not checks.get("valid", True):
            res["verdict"] = f"{tag} invalid for {e}"
        else:
            res["verdict"] = classify(q["harm"])
    res["t3"] = {"prediction": pred}
    if "verdict" in res and testable and res["verdict"] in ("SURVIVES", "VANISHES"):
        hit = (pred["harm_prediction"] == "HARM") == (res["verdict"] == "SURVIVES")
        res["t3"]["harm_scored"] = "hit" if hit else "miss"
    elif "verdict" in res:
        res["t3"]["harm_scored"] = "not scored (" + res["verdict"] + ")"
    if "rescue" in q:
        res["t3"]["rescue_scored"] = "hit" if (pred["rescue_prediction"] == "RESCUE") == (q["rescue"]["est"] > 0) else "miss"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"step4_{e}_{tag}_N{N}_s{s}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
