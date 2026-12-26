"""Item F power analysis from development data only (pilot cells, planning follow-up; validation goals).

Model for an arm difference D on the sealed test, estimated as the mean over n training seeds of the per-seed
layout-mean success difference:
    Var(D_hat) = (sigma_seed_diff^2 + sigma_within_test^2) / n
- sigma_within: per-seed sampling SD of a difference over layouts and goals, from the hierarchical bootstrap on the
  16 validation layouts (6 goals each), scaled by sqrt(16/32) for the 32 sealed layouts per environment.
- sigma_seed_cell: seed-to-seed SD of one cell's success beyond within-seed sampling, pooled over every pilot cell
  with two seeds (12 cells, 12 df): var((s0 - s1) / sqrt 2) - within var, floored at 0.
- sigma_seed_diff^2 = 2 sigma_seed_cell^2 (arms' seed effects treated as independent: conservative).
Power (normal approximation) = Phi(|Delta| / SE - z), z = 1.96 for the primary test (two-sided 95% CI excludes 0 or
the margin) and z_{0.025/m} for the worst Holm step among m secondary tests. The hierarchical bootstrap over only
3 seeds is coarser than this approximation (anti-conservative); stated in the protocol.

  python3.13 -m icml27.diversity.itemf_power
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from icml27.diversity import step4_analysis as S4

PILOT = Path("reports/icml27/diversity/pilot")
EXPLORE = Path("reports/icml27/diversity/explore")
OUT = Path("reports/icml27/diversity/itemf/power.json")
CELLS = ("J1", "E1_D1_C1", "J8", "E8_D8_C8", "J64", "E64_D64_C64")
TEST_LAYOUTS, DEV_LAYOUTS = 32, 16


def load(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines()]


def rate(rows):
    return S4.raw(rows)["S_unit_mean"]


def within_sd(rows, draws=4000):
    """Bootstrap SD of one cell's layout-mean success (layouts, then goals within layouts)."""
    units = sorted({r["unit"] for r in rows})
    d = [np.array([float(r["success"]) for r in rows if r["unit"] == u]) for u in units]
    rng = np.random.default_rng(0)
    bs = [np.mean([d[u][rng.integers(len(d[u]), size=len(d[u]))].mean() for u in rng.integers(len(d), size=len(d))])
          for _ in range(draws)]
    return 100 * float(np.std(bs))


def components(env):
    seed_vars, within = [], []
    for c in CELLS:
        r0, r1 = load(PILOT / env / f"{c}_s0.jsonl"), load(PILOT / env / f"{c}_s1.jsonl")
        w = (within_sd(r0) ** 2 + within_sd(r1) ** 2) / 2
        within.append(w)
        seed_vars.append(((rate(r0) - rate(r1)) ** 2) / 2 - w)
    return {"sigma_seed_cell": float(np.sqrt(max(0.0, np.mean(seed_vars)))),
            "sigma_within_cell_dev": float(np.sqrt(np.mean(within))), "cells": len(CELLS)}


def power(delta, sd_seed_diff, sd_within_diff_test, n, z):
    se = np.sqrt((sd_seed_diff ** 2 + sd_within_diff_test ** 2) / n)
    return float(norm.cdf(abs(delta) / se - z)), float(se)


def main():
    res = {}
    dev = {  # development differences (two-seed values) that inform the effect sizes
        "e2": {"(i) b - a": [44.79 - 8.33, 43.23 - 7.81], "(iii) b - g": [44.79 - 43.75, 43.23 - 26.04]},
        "e3b": {"(i) b - a": [87.5 - 84.38, 83.33 - 85.42], "(iii) b - g": [87.5 - 78.13, 83.33 - 78.13]},
    }
    for env in ("e2", "e3b"):
        comp = components(env)
        sd_seed_diff = np.sqrt(2) * comp["sigma_seed_cell"]
        sd_w_test = np.sqrt(2) * comp["sigma_within_cell_dev"] * np.sqrt(DEV_LAYOUTS / TEST_LAYOUTS)
        out = {"components": comp, "sd_seed_diff": float(sd_seed_diff), "sd_within_diff_test": float(sd_w_test)}
        for name, vals in dev[env].items():
            delta = float(np.mean(vals))
            out[name] = {"dev_per_seed": vals, "delta_dev": delta}
            for n in (3, 5):
                if env == "e3b" and name.startswith("(i)"):
                    # non-inferiority: power that the lower CI bound exceeds -margin when the true difference is delta
                    for margin in (5.0, 8.0, 10.0):
                        se = np.sqrt((sd_seed_diff ** 2 + sd_w_test ** 2) / n)
                        out[name][f"n{n}_margin{margin:g}"] = {"power": float(norm.cdf((delta + margin) / se - 1.96)),
                                                               "se": float(se)}
                else:
                    p1, se = power(delta, sd_seed_diff, sd_w_test, n, 1.96)
                    p6, _ = power(delta, sd_seed_diff, sd_w_test, n, norm.ppf(1 - 0.025 / 6))
                    mde = float((1.96 + norm.ppf(0.8)) * se)
                    out[name][f"n{n}"] = {"se": se, "power_alpha05": p1, "power_holm_worst_m6": p6,
                                          "mde_80pct_alpha05": mde}
        res[env] = out
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
