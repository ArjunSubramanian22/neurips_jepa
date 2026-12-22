"""Alignment weights are chosen without planning, and null targets stay masked."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.action_alignment import action_alignment_losses, apply_action_alignment, combine_base_and_alignment
from src.metrics.action_alignment_control import (
    assert_train_cache,
    both_seeds,
    improvement_flag,
    select_coefficient,
    variant_decision,
)


def _row(kind: str, weight: float, cosine: float, ratio: float, nve: float) -> dict:
    return {
        "role": "selection",
        "seed": 42,
        "rollout_mode": "open_loop",
        "horizon": 1,
        "lambda_dir": weight if kind == "direction" else 0.0,
        "lambda_mag": weight if kind == "magnitude" else 0.0,
        "cosine_mean": cosine,
        "log_ratio_distance_mean": ratio,
        "normalized_vector_error_mean": nve,
        "n_cosine": 16,
        "regret_vs_oracle": -100.0,
    }


class AlignmentControlTests(unittest.TestCase):
    def test_null_targets_do_not_change_the_base_gradient(self) -> None:
        weight = torch.nn.Parameter(torch.tensor(2.0))
        delta_pred = weight * torch.ones(3, 4)
        base = weight ** 2
        parts = action_alignment_losses(delta_pred, torch.zeros_like(delta_pred))
        self.assertEqual(float(parts["n_valid"]), 0.0)
        loss = combine_base_and_alignment(base, parts, lambda_dir=1.0, lambda_mag=1.0, lambda_vec=1.0)
        loss.backward()
        self.assertAlmostEqual(float(weight.grad), 4.0)

    def test_target_encoder_sees_frames_and_not_actions(self) -> None:
        seen = []

        class _Encoder(torch.nn.Module):
            def forward(self, frame: torch.Tensor) -> torch.Tensor:
                seen.append(tuple(frame.shape))
                return frame

        predictor = torch.nn.Linear(4, 4)
        z = torch.randn(2, 4)
        action = torch.randn(2, 4)
        future = torch.randn(2, 4)
        loss, logs = apply_action_alignment(
            z.new_zeros(()),
            lambda latent, act: predictor(latent + act),
            z,
            z,
            z,
            action,
            future,
            _Encoder(),
            torch.ones(2),
            lambda_dir=1.0,
            lambda_mag=0.0,
            lambda_vec=0.0,
        )
        loss.backward()
        self.assertEqual(seen, [(2, 4)])
        self.assertIsNotNone(predictor.weight.grad)
        self.assertGreater(float(logs["cf_n_valid"]), 0.0)

    def test_train_cache_rejects_validation_episodes(self) -> None:
        assert_train_cache([0, 1439], 1440)
        with self.assertRaises(ValueError):
            assert_train_cache([1439, 1440], 1440)
        with self.assertRaises(ValueError):
            assert_train_cache([1620], 1440)

    def test_direction_weight_uses_cosine_and_ignores_regret(self) -> None:
        rows = [
            _row("direction", 0.25, 0.40, 0.2, 0.5),
            _row("direction", 1.0, 0.70, 0.2, 0.4),
            _row("direction", 4.0, 0.70, 0.2, 0.3),
        ]
        chosen = select_coefficient(rows, "direction")
        self.assertEqual(chosen["selected"], 4.0)
        self.assertFalse(chosen["planning_was_an_input"])

    def test_tied_cosine_prefers_the_smaller_weight_after_vector_error(self) -> None:
        rows = [
            _row("direction", 0.25, 0.50, 0.2, 0.2),
            _row("direction", 1.0, 0.50, 0.2, 0.2),
            _row("direction", 4.0, 0.50, 0.2, 0.2),
        ]
        self.assertEqual(select_coefficient(rows, "direction")["selected"], 0.25)

    def test_magnitude_weight_uses_log_ratio_not_cosine(self) -> None:
        rows = [
            _row("magnitude", 0.25, 0.95, 0.40, 0.2),
            _row("magnitude", 1.0, 0.10, 0.05, 0.2),
            _row("magnitude", 4.0, 0.99, 0.20, 0.2),
        ]
        self.assertEqual(select_coefficient(rows, "magnitude")["selected"], 1.0)

    def test_incomplete_grid_is_withheld(self) -> None:
        rows = [_row("direction", 1.0, 0.5, 0.1, 0.2)]
        self.assertEqual(select_coefficient(rows, "direction")["status"], "withheld_incomplete_grid")

    def test_alignment_without_control_is_a_negative_result(self) -> None:
        self.assertEqual(variant_decision("improved", "interval_includes_zero"), "no_go_alignment_without_control")
        self.assertEqual(variant_decision("improved", "improved"), "go_for_longer_replication")
        self.assertEqual(variant_decision("interval_includes_zero", "improved"), "no_go_alignment_not_improved")
        self.assertEqual(both_seeds(["improved", "worse"]), "seeds_disagree")
        self.assertEqual(variant_decision("seeds_disagree", "improved"), "no_go_alignment_not_improved")

    def test_protocol_does_not_select_on_test_or_planning(self) -> None:
        protocol = yaml.safe_load((ROOT / "configs/experiments/action_alignment_control_v1.yaml").read_text())
        self.assertFalse(protocol["select_on_test"])
        self.assertFalse(protocol["select_coefficients_on_planning"])
        self.assertEqual(protocol["train_episodes"], [0, 1440])
        self.assertEqual(protocol["confirmation"]["dump_seed"], 2)
        self.assertLess(protocol["selection_episodes"][1], 1620)
        source = yaml.safe_load((ROOT / protocol["source_protocol"]).read_text())
        names = [row["name"] for row in source["ablations"]]
        self.assertEqual(names[:4], ["base", "direction", "magnitude", "direction_magnitude"])


class _FlagTests(unittest.TestCase):
    def test_interval_flag(self) -> None:
        self.assertEqual(improvement_flag({"status": "ok", "low": 0.1, "high": 0.2}, helpful_when_positive=True), "improved")
        self.assertEqual(improvement_flag({"status": "ok", "low": -0.1, "high": 0.2}, helpful_when_positive=True), "interval_includes_zero")
        self.assertEqual(improvement_flag({"status": "too_few"}, helpful_when_positive=True), "not_measured")


if __name__ == "__main__":
    unittest.main()
