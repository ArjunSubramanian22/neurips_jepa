"""Planner-budget non-inferiority analysis (protocol: docs/ICML_DIVERSITY_PLANNER_BUDGET.md)."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("reports/icml27/diversity/phase0")
PAIRS = [
    ("e1", "home_e1_home_conv_s0_e1_home_temporal_budget_full_c2_i30_s300.jsonl",
     "home_e1_home_conv_s0_e1_home_temporal_budget_reduced_c2_i10_s300.jsonl"),
    ("e2", "home_e2_home_conv_s0_e2_home_temporal_budget_full_c2_i30_s300.jsonl",
     "home_e2_home_conv_s0_e2_home_temporal_budget_reduced_c2_i10_s300.jsonl"),
]
MARGIN = -0.02
DRAWS = 20000


def load(name):
    return [json.loads(l) for l in open(ROOT / name)]


def main():
    rng = np.random.default_rng(0)
    diffs, per_env = [], {}
    for env, full, red in PAIRS:
        f, r = load(full), load(red)
        assert [x["target"] for x in f] == [x["target"] for x in r], "goals must be paired"
        sf = np.array([x["success"] for x in f], float)
        sr = np.array([x["success"] for x in r], float)
        per_env[env] = {"goals": len(sf), "full": int(sf.sum()), "reduced": int(sr.sum()),
                        "diff": float((sr - sf).mean()), "discordant": int((sr != sf).sum())}
        diffs.append(sr - sf)
    # Equal-weight average over environments; bootstrap goals within environment.
    boots = np.zeros(DRAWS)
    for d in diffs:
        idx = rng.integers(0, len(d), (DRAWS, len(d)))
        boots += d[idx].mean(1) / len(diffs)
    est = float(np.mean([d.mean() for d in diffs]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out = {"per_env": per_env, "pooled_diff": est, "ci95": [float(lo), float(hi)], "margin": MARGIN,
           "decision": "use_reduced" if lo >= MARGIN else "keep_full"}
    (ROOT / "budget_decision.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
