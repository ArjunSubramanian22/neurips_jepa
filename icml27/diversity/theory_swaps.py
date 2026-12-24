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


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1")
    a = p.parse_args()
    res = []
    for s in (int(v) for v in a.seeds.split(",")):
        for rich in ("E64_D1_C1", "E64_D1_C64"):
            r = analyse(s, rich)
            res.append(r)
            print(json.dumps({k: (v if not isinstance(v, dict) else [round(100 * v["est"], 1)] +
                                  [round(100 * c, 1) for c in v["ci"]]) for k, v in r.items()}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"swaps_s{a.seeds.replace(',', '')}.json").write_text(json.dumps(res, indent=1))
