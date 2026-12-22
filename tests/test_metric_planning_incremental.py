"""Cosine is an extra predictor only. Undefined direction stays null."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODULE_PATH = ROOT / "analysis" / "metric_planning_relationship.py"
spec = importlib.util.spec_from_file_location("metric_planning_relationship", MODULE_PATH)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
sys.modules["metric_planning_relationship"] = module
spec.loader.exec_module(module)

from scripts.collect_planning_audit_pairs import _record
from src.metrics.counterfactual_direction import directional_contrast
from src.metrics.response_decomposition import decompose_response


def _pair(goal: int, *, cosine: float | None, regret: float, nve: float, status: str = "ok", rms: float = 0.1) -> dict:
    return {
        "task": "center_target" if goal % 2 == 0 else "bar_orientation",
        "goal_seed": goal,
        "family": "vicreg_action",
        "training_seed": 42,
        "horizon": 2 + (goal % 3) * 2,
        "regret_vs_oracle": regret,
        "normalized_vector_error": nve,
        "log_ratio_distance": 0.2,
        "rollout_mse": 0.3,
        "cosine": cosine,
        "cosine_status": status,
        "rms_pos": rms,
        "fraction_identical": 0.5,
        "visibility_mse": 0.01,
    }


class IncrementalCosineTests(unittest.TestCase):
    def test_undefined_cosine_is_excluded_and_not_filled(self) -> None:
        rows = []
        for goal in range(6):
            for _copy in range(3):
                rows.append(_pair(goal, cosine=0.2, regret=float(goal), nve=0.4))
        rows.append(_pair(9, cosine=None, regret=1.0, nve=0.4, status="undefined_zero_vector"))
        report = module.leave_one_goal_predictions(rows, with_cosine=True)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["n_excluded_undefined_cosine"], 1)
        self.assertTrue(all(row["goal_id"] != "center_target:9" for row in report["predictions"]))
        self.assertTrue(all(np.isfinite(row["predicted"]) for row in report["predictions"]))

    def test_held_out_goal_is_not_fit_on_its_own_regret(self) -> None:
        rows = []
        for goal in range(6):
            for _copy in range(4):
                rows.append(_pair(goal, cosine=0.1, regret=float(goal), nve=0.4))
        report = module.leave_one_goal_predictions(rows, with_cosine=False)
        held = [row for row in report["predictions"] if row["goal_id"] == "center_target:0"]
        self.assertTrue(held)
        self.assertGreater(min(row["predicted"] for row in held), 0.5)

    def test_ground_truth_columns_do_not_change_the_fit(self) -> None:
        base = [_pair(goal, cosine=float(goal) / 10.0, regret=float(goal) / 5.0, nve=0.2 + goal / 20.0) for goal in range(8)]
        shifted = [dict(row, rms_pos=100.0, fraction_identical=0.0, visibility_mse=9.0) for row in base]
        left = module.leave_one_goal_predictions(base, with_cosine=True)["predictions"]
        right = module.leave_one_goal_predictions(shifted, with_cosine=True)["predictions"]
        self.assertEqual([row["predicted"] for row in left], [row["predicted"] for row in right])
        module.assert_predictors_are_not_ground_truth()

    def test_redundant_cosine_does_not_reduce_error(self) -> None:
        rows = []
        for goal in range(8):
            for step in range(3):
                value = 0.15 * goal + 0.02 * step
                rows.append(_pair(goal, cosine=value, regret=value, nve=value))
        report = module.incremental_cosine_report(rows)
        self.assertEqual(report["status"], "ok")
        # A duplicate column changes ridge shrinkage slightly. It is not a new signal.
        self.assertLess(abs(report["mae_reduction"]["mean_mae_reduction"]), 0.02)
        self.assertFalse(report["mae_reduction"]["cosine_helps"])

    def test_unique_cosine_reduces_out_of_sample_error(self) -> None:
        rng = np.random.default_rng(0)
        rows = []
        for goal in range(12):
            for step in range(3):
                cosine = float(rng.normal())
                rows.append(
                    _pair(
                        goal,
                        cosine=cosine,
                        regret=cosine,
                        nve=float(rng.normal()),
                    )
                )
                rows[-1]["log_ratio_distance"] = float(rng.normal())
                rows[-1]["rollout_mse"] = float(abs(rng.normal()))
                rows[-1]["horizon"] = (2, 4, 6)[step]
        report = module.incremental_cosine_report(rows)
        self.assertEqual(report["status"], "ok")
        self.assertGreater(report["mae_reduction"]["mean_mae_reduction"], 0.2)
        self.assertTrue(report["mae_reduction"]["cosine_helps"])

    def test_zero_displacement_keeps_cosine_null(self) -> None:
        zero = np.zeros(6, dtype=np.float64)
        decomposed = decompose_response(zero, zero)
        contrast = directional_contrast(zero, zero)
        record = _record(
            {
                "family": "vicreg_noaction",
                "training_seed": 42,
                "task": "center_target",
                "goal_seed": 110,
                "horizon": 6,
                "success": False,
                "regret_vs_oracle": 0.4,
                "normalized_progress": 0.0,
                "final_distance": 0.2,
                "cumulative_cost": 1.0,
                "planning_runtime_s": 0.1,
            },
            decomposed,
            contrast,
            {"rms_pos": 0.01},
            {"fraction_identical": 0.2, "mse": 0.05},
            "jepa_target_encoder",
            0.0,
        )
        self.assertIsNone(record["cosine"])
        self.assertEqual(record["cosine_status"], "undefined_zero_vector")
        self.assertTrue(record["target_near_zero"])
        self.assertEqual(record["contrast_status"], "target_near_zero")
        self.assertFalse(record["features_passed_to_planner"])
        self.assertIsNone(record["normalized_vector_error"])
