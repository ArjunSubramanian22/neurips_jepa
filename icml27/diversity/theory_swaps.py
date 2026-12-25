"""Swap check for the theory track: does true dynamics remove the E3b encoder harm?

Arms (explore.swap_cell): LL learned dynamics + learned cost, TL true dynamics + learned cost.
For each seed:
  gap_L = S(E64_D1_C1, LL) - S(E1_D1_C1, LL)    harm with learned dynamics
  gap_T = S(E64_D1_C1, TL) - S(E1_D1_C1, TL)    harm with true dynamics (cost C1 kept)
  change = gap_T - gap_L                          how much of the harm the dynamics explains
and the same with E64_D1_C64 in place of E64_D1_C1 (cost C64). Paired on goals; 95% CI by
a bootstrap over units then goals within units (10,000 draws), as in explore.paired.
Run: python3.13 -m icml27.diversity.theory_swaps --seeds 0,1
"""

import json
from pathlib import Path

import numpy as np

EXP = Path("reports/icml27/diversity/explore/e3b")
OUT = Path("reports/icml27/diversity/theory")


def load(cell, s, arm):
    rows = [json.loads(l) for l in (EXP / f"swap_{cell}_s{s}_val_{arm}.jsonl").read_text().splitlines()]
    return sorted(rows, key=lambda r: r["goal_index"])


def unit_mean(vals, units):
    return float(np.mean([vals[units == u].mean() for u in np.unique(units)]))


def analyse(s, rich="E64_D1_C1", narrow="E1_D1_C1", draws=10000, rng_seed=0):
    arms = {(c, a): load(c, s, a) for c in (rich, narrow) for a in ("LL", "TL")}
    g = [r["goal_index"] for r in arms[(narrow, "LL")]]
    assert all([r["goal_index"] for r in v] == g for v in arms.values())
    units = np.array([r["unit"] for r in arms[(narrow, "LL")]])
    x = {k: np.array([float(r["success"]) for r in v]) for k, v in arms.items()}
    comps = {
        "S_narrow_LL": x[(narrow, "LL")], "S_rich_LL": x[(rich, "LL")],
        "S_narrow_TL": x[(narrow, "TL")], "S_rich_TL": x[(rich, "TL")],
        "gap_L": x[(rich, "LL")] - x[(narrow, "LL")],
        "gap_T": x[(rich, "TL")] - x[(narrow, "TL")],
        "change": (x[(rich, "TL")] - x[(narrow, "TL")]) - (x[(rich, "LL")] - x[(narrow, "LL")]),
        "rich_TL_minus_LL": x[(rich, "TL")] - x[(rich, "LL")],
        "narrow_TL_minus_LL": x[(narrow, "TL")] - x[(narrow, "LL")],
    }
    rng = np.random.default_rng(rng_seed)
    idx = {u: np.flatnonzero(units == u) for u in np.unique(units)}
    us = list(idx)
    boot = {k: np.empty(draws) for k in comps}
    for d in range(draws):
        pick = [idx[us[i]][rng.integers(len(idx[us[i]]), size=len(idx[us[i]]))] for i in rng.integers(len(us), size=len(us))]
        for k, v in comps.items():
            boot[k][d] = np.mean([v[p].mean() for p in pick])
    return {"seed": s, "rich": rich, "narrow": narrow, "goals": len(g),
            **{k: {"est": unit_mean(v, units), "ci": [float(np.quantile(boot[k], 0.025)), float(np.quantile(boot[k], 0.975))]}
               for k, v in comps.items()}}


def four_way(s, draws=10000, rng_seed=0):
    """Encoder harm with matched cost data in both arms, for every (dynamics, cost) combination:
      H[X, C] = S(E1_D1_C, X) - S(E64_D1_C, X),  X in {LL, TL}, C in {C1, C64}   (positive = harm)
    and the reductions from the baseline H0 = H[LL, C1]:
      dyn  = H0 - H[TL, C1]    cost = H0 - H[LL, C64]    both = H0 - H[TL, C64]
    plus dyn_at_C64 = H[LL, C64] - H[TL, C64] and cost_at_TL = H[TL, C1] - H[TL, C64].
    Paired on goals; bootstrap over units then goals within units, as analyse()."""
    arms = {(c, a): load(c, s, a) for c in ("E1_D1_C1", "E64_D1_C1", "E1_D1_C64", "E64_D1_C64") for a in ("LL", "TL")}
    g = [r["goal_index"] for r in arms[("E1_D1_C1", "LL")]]
    assert all([r["goal_index"] for r in v] == g for v in arms.values()) and len(g) == 96
    units = np.array([r["unit"] for r in arms[("E1_D1_C1", "LL")]])
    x = {k: np.array([float(r["success"]) for r in v]) for k, v in arms.items()}
    H = {(a, c): x[(f"E1_D1_{c}", a)] - x[(f"E64_D1_{c}", a)] for a in ("LL", "TL") for c in ("C1", "C64")}
    comps = {f"S_{c}_{a}": x[(c, a)] for (c, a) in arms}
    comps.update({f"H_{a}_{c}": v for (a, c), v in H.items()})
    comps.update({"red_dyn": H[("LL", "C1")] - H[("TL", "C1")], "red_cost": H[("LL", "C1")] - H[("LL", "C64")],
                  "red_both": H[("LL", "C1")] - H[("TL", "C64")], "dyn_at_C64": H[("LL", "C64")] - H[("TL", "C64")],
                  "cost_at_TL": H[("TL", "C1")] - H[("TL", "C64")]})
    rng = np.random.default_rng(rng_seed)
    idx = {u: np.flatnonzero(units == u) for u in np.unique(units)}
    us = list(idx)
    boot = {k: np.empty(draws) for k in comps}
    for d in range(draws):
        pick = [idx[us[i]][rng.integers(len(idx[us[i]]), size=len(idx[us[i]]))] for i in rng.integers(len(us), size=len(us))]
        for k, v in comps.items():
            boot[k][d] = np.mean([v[p].mean() for p in pick])
    out = {"seed": s, **{k: {"est": unit_mean(v, units), "ci": [float(np.quantile(boot[k], 0.025)),
                                                                 float(np.quantile(boot[k], 0.975))]}
                         for k, v in comps.items()}}
    out["verdict"] = classify(out)
    return out


def fixes(out, key, h0):
    """A change 'fixes' the harm if it removes at least half of H0 and its CI lies above 0."""
    return out[key]["est"] >= h0 / 2 and out[key]["ci"][0] > 0


def classify(out):
    """DYNAMICS: true dynamics fix it and C64 cost does not. COST: the reverse.
    BOTH: changing both fixes it and the single changes do not split as above (each alone fixes,
    or neither alone does). UNRESOLVED: no established harm (CI of H0 includes 0) or changing
    both does not fix it."""
    h0 = out["H_LL_C1"]["est"]
    if out["H_LL_C1"]["ci"][0] <= 0 or not fixes(out, "red_both", h0):
        return "UNRESOLVED"
    d, c = fixes(out, "red_dyn", h0), fixes(out, "red_cost", h0)
    if d and not c:
        return "DYNAMICS"
    if c and not d:
        return "COST"
    return "BOTH"


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--four-way", action="store_true")
    a = p.parse_args()
    if a.four_way:
        res = [four_way(int(v)) for v in a.seeds.split(",")]
        for r in res:
            print(json.dumps({k: (v if not isinstance(v, dict) else [round(100 * v["est"], 1)] +
                                  [round(100 * c, 1) for c in v["ci"]]) for k, v in r.items()}))
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"swaps_fourway_s{a.seeds.replace(',', '')}.json").write_text(json.dumps(res, indent=1))
        raise SystemExit
    res = []
    for s in (int(v) for v in a.seeds.split(",")):
        for rich in ("E64_D1_C1", "E64_D1_C64"):
            r = analyse(s, rich)
            res.append(r)
            print(json.dumps({k: (v if not isinstance(v, dict) else [round(100 * v["est"], 1)] +
                                  [round(100 * c, 1) for c in v["ci"]]) for k, v in r.items()}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"swaps_s{a.seeds.replace(',', '')}.json").write_text(json.dumps(res, indent=1))
