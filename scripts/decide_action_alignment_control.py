#!/usr/bin/env python3
"""Compare confirmation alignment with frozen-budget planning regret.

Reads coefficients.json, confirmation rows, and planning episodes.
Does not change the frozen weights.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics.action_alignment_control import (
    _paired_mean_interval,
    both_seeds,
    improvement_flag,
    variant_decision,
)

RUNS = ROOT / "experiments/runs/action_alignment_control_v1"
VARIANTS = ("direction", "magnitude", "direction_magnitude")


def _defined_cosine(rows: list[dict], name: str, seed: int) -> dict[int, float]:
    found = {}
    for row in rows:
        if row["name"] != name or int(row["seed"]) != seed or int(row["horizon"]) != 1:
            continue
        if row["cosine"] in ("", "None"):
            continue
        found[int(row["episode"])] = float(row["cosine"])
    return found


def _regret(rows: list[dict], family: str, seed: int) -> dict[tuple[str, int], float]:
    found = {}
    for row in rows:
        if row.get("family") != family or int(row.get("training_seed") or -1) != seed:
            continue
        if row.get("regret_vs_oracle") is None:
            continue
        found[(str(row["task"]), int(row["goal_seed"]))] = float(row["regret_vs_oracle"])
    return found


def _plot(payload: dict) -> None:
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["base", "direction", "magnitude", "direction+magnitude"]
    keys = ["base", "direction", "magnitude", "direction_magnitude"]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for axis, field, title, ylabel in (
        (axes[0], "cosine_difference", "Confirmation cosine minus base", "Mean of the two seeds"),
        (axes[1], "regret_reduction", "Regret reduction versus base", "Mean of the two seeds"),
    ):
        means = []
        lows = []
        highs = []
        for key in keys:
            if key == "base":
                means.append(0.0)
                lows.append(0.0)
                highs.append(0.0)
                continue
            item = next(row for row in payload["decisions"] if row["variant"] == key)
            # Average the two seeds' paired means. The interval shown is the wider of the two seed intervals.
            seed_means = [float(seed[field]["mean"]) for seed in item["seeds"] if seed[field].get("mean") is not None]
            seed_lows = [float(seed[field]["low"]) for seed in item["seeds"] if seed[field].get("low") is not None]
            seed_highs = [float(seed[field]["high"]) for seed in item["seeds"] if seed[field].get("high") is not None]
            means.append(sum(seed_means) / len(seed_means) if seed_means else 0.0)
            lows.append(min(seed_lows) if seed_lows else 0.0)
            highs.append(max(seed_highs) if seed_highs else 0.0)
        position = list(range(len(labels)))
        axis.bar(position, means, color=["#9e9e9e", "#4c78a8", "#54a24b", "#f58518"])
        axis.vlines(position[1:], lows[1:], highs[1:], color="#222222")
        axis.axhline(0.0, color="#222222", linewidth=0.8)
        axis.set_xlabel("Whiskers span the two seed intervals")
        axis.set_xticks(position, labels, rotation=15, ha="right")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
    figure.tight_layout()
    destination = ROOT / "figures" / "action_alignment" / "control_decision.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=140)
    figure.savefig(destination.with_suffix(".pdf"))
    plt.close(figure)


def main() -> None:
    chosen = json.loads((RUNS / "coefficients.json").read_text(encoding="utf-8"))
    confirmation = json.loads((RUNS / "confirmation" / "summary.json").read_text(encoding="utf-8"))
    if confirmation.get("role") != "confirmation":
        raise SystemExit("decision requires the confirmation summary.")
    episode_rows = list(csv.DictReader((RUNS / "confirmation" / "rows.csv").open(encoding="utf-8")))
    planning_rows = [
        json.loads(line)
        for line in (RUNS / "planning" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    decisions = []
    for variant in VARIANTS:
        alignment_flags = []
        control_flags = []
        details = []
        for seed in (42, 43):
            base = _defined_cosine(episode_rows, chosen["runs"]["base"], seed)
            other = _defined_cosine(episode_rows, chosen["runs"][variant], seed)
            keys = sorted(set(base) & set(other))
            cosine_interval = _paired_mean_interval([other[key] for key in keys], [base[key] for key in keys])
            alignment_flags.append(improvement_flag(cosine_interval, helpful_when_positive=True))
            base_regret = _regret(planning_rows, "base", seed)
            other_regret = _regret(planning_rows, variant, seed)
            goal_keys = sorted(set(base_regret) & set(other_regret))
            regret_interval = _paired_mean_interval(
                [base_regret[key] for key in goal_keys],
                [other_regret[key] for key in goal_keys],
            )
            control_flags.append(improvement_flag(regret_interval, helpful_when_positive=True))
            details.append(
                {
                    "seed": seed,
                    "cosine_difference": cosine_interval,
                    "regret_reduction": regret_interval,
                    "alignment": alignment_flags[-1],
                    "control": control_flags[-1],
                }
            )
        alignment = both_seeds(alignment_flags)
        control = both_seeds(control_flags)
        decisions.append(
            {
                "variant": variant,
                "alignment": alignment,
                "control": control,
                "decision": variant_decision(alignment, control),
                "seeds": details,
            }
        )
    payload = {
        "method_claim": False,
        "paired_effect_learning_already_exists": "Do-JEPA (Resani and Shi, arXiv:2609.37378)",
        "coefficients": chosen,
        "decisions": decisions,
        "confirmation_summary": confirmation["summary"],
        "retrieval": confirmation.get("retrieval"),
    }
    destination = RUNS / "decision.json"
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _plot(payload)
    print(destination)
    for item in decisions:
        print(item["variant"], item["decision"])


if __name__ == "__main__":
    main()
