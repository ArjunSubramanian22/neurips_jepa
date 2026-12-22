#!/usr/bin/env python3
"""Freeze alignment weights from the selection summary. Planning is not read."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_action_alignment_control import lambda_token
from src.metrics.action_alignment_control import select_coefficient

RUNS = ROOT / "experiments/runs/action_alignment_control_v1"
SELECTION = RUNS / "selection" / "summary.json"
DESTINATION = RUNS / "coefficients.json"


def main() -> None:
    if not SELECTION.is_file():
        raise SystemExit("selection summary is missing.")
    payload = json.loads(SELECTION.read_text(encoding="utf-8"))
    if payload.get("role") != "selection":
        raise SystemExit("refusing a summary whose role is not selection.")
    direction = select_coefficient(payload["summary"], "direction")
    magnitude = select_coefficient(payload["summary"], "magnitude")
    if direction["status"] != "selected_on_validation" or magnitude["status"] != "selected_on_validation":
        raise SystemExit(f"withholding coefficients: {direction['status']} {magnitude['status']}")
    frozen = {
        "direction": direction,
        "magnitude": magnitude,
        "direction_magnitude": {
            "lambda_dir": direction["selected"],
            "lambda_mag": magnitude["selected"],
            "name": (
                f"direction_magnitude_l{lambda_token(direction['selected'])}"
                f"_l{lambda_token(magnitude['selected'])}"
            ),
        },
        "planning_was_an_input": False,
        "confirmation_was_an_input": False,
        "runs": {
            "base": "base",
            "direction": f"direction_l{lambda_token(direction['selected'])}",
            "magnitude": f"magnitude_l{lambda_token(magnitude['selected'])}",
            "direction_magnitude": (
                f"direction_magnitude_l{lambda_token(direction['selected'])}"
                f"_l{lambda_token(magnitude['selected'])}"
            ),
        },
    }
    if DESTINATION.is_file():
        raise SystemExit(f"{DESTINATION} already exists.")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(DESTINATION)


if __name__ == "__main__":
    main()
