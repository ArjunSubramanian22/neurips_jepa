"""Matched-information planning checks. No validation goal is scored here."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_planning_benchmark_v2_learned import main
from src.config import ModelConfig
from src.models.rssm import CompactRSSM
from src.planning_v2 import normalize_actions
from src.planning_v2_learned import (
    checkpoint_family_ok,
    choose_qualitative_episode,
    encode_planning_frame,
    jepa_rollout,
    paired_bootstrap,
    rssm_stochastic_cost,
    select_family_highlight,
)


class EncoderAndCostTests(unittest.TestCase):
    def test_jepa_goal_uses_the_target_encoder_and_normalized_actions(self) -> None:
        seen = {"target": [], "actions": None}

        class Model(torch.nn.Module):
            def encode(self, frames: torch.Tensor, *, target: bool = False) -> torch.Tensor:
                seen["target"].append(bool(target))
                value = 2.0 if target else 1.0
                return torch.full((frames.shape[0], 3), value)

            def rollout(self, latent: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
                seen["actions"] = actions.detach().cpu().numpy()
                return latent[:, None, :].expand(-1, actions.shape[1], -1).contiguous()

        frame = np.zeros((3, 8, 8), dtype=np.uint8)
        context = encode_planning_frame(Model(), frame, torch.device("cpu"), target=False)
        goal = encode_planning_frame(Model(), frame, torch.device("cpu"), target=True)
        self.assertTrue(np.allclose(context.detach().cpu().numpy(), 1.0))
        self.assertTrue(np.allclose(goal.detach().cpu().numpy(), 2.0))
        sequences = np.ones((2, 1, 2), dtype=np.float64)
        jepa_rollout(Model(), context, normalize_actions(sequences, [0.0, 0.0], [1.0, 1.0]))
        self.assertEqual(seen["target"], [False, True])
        self.assertTrue(np.allclose(seen["actions"], sequences))

    def test_rssm_goal_image_does_not_receive_goal_actions(self) -> None:
        cfg = ModelConfig(img_size=16, rssm_deter=8, rssm_stoch=4, rssm_embed=8, rssm_channels=4, action_dim=4)
        model = CompactRSSM(cfg).eval()
        seen = []
        original = model.observe

        def observe(deter, stochastic, action, frame):
            seen.append(None if action is None else tuple(action.detach().shape))
            return original(deter, stochastic, action, frame)

        model.observe = observe
        frame = np.zeros((3, 16, 16), dtype=np.uint8)
        current = encode_planning_frame(model, frame, torch.device("cpu"), target=False)
        goal = encode_planning_frame(model, frame + 3, torch.device("cpu"), target=True)
        sequences = np.zeros((2, 3, 4), dtype=np.float32)
        costs = rssm_stochastic_cost(model, current, goal, sequences)
        self.assertEqual(costs.shape, (2,))
        self.assertTrue(np.all(np.isfinite(costs)))
        self.assertEqual(seen, [None, None])


class SelectionTests(unittest.TestCase):
    def test_highlight_uses_validation_progress_when_success_is_zero(self) -> None:
        rows = []
        for family, progress in (("vicreg_action", 0.2), ("mse_action", 0.6), ("vicreg_noaction", 0.9), ("rssm", 0.4)):
            rows.append(
                {
                    "split_role": "validation",
                    "family": family,
                    "horizon": 6,
                    "task": "center_target",
                    "goal_seed": 110,
                    "scored": True,
                    "success": False,
                    "normalized_progress": progress,
                    "final_distance": 1.0 - progress,
                }
            )
        chosen = select_family_highlight(rows, eligible=["vicreg_action", "mse_action", "rssm"], horizon=6)
        self.assertEqual(chosen["highlight"], "mse_action")
        self.assertFalse(chosen["highlight_clears_success"])
        self.assertNotIn("vicreg_noaction", {item["family"] for item in chosen["candidates"]})
        with self.assertRaises(ValueError):
            select_family_highlight(rows + [{**rows[0], "split_role": "final"}], eligible=["mse_action"], horizon=6)

    def test_qualitative_episode_follows_the_predeclared_order(self) -> None:
        ready = {("configuration", 110), ("center_target", 111)}
        order = [["center_target", 110], ["configuration", 110], ["center_target", 111]]
        chosen = choose_qualitative_episode(ready, order)
        self.assertEqual((chosen["task"], chosen["seed"]), ("configuration", 110))

    def test_paired_bootstrap_keeps_goals_aligned(self) -> None:
        left = {("center_target", 110): 0.4, ("region_target", 110): 0.8}
        right = {("center_target", 110): 0.1, ("region_target", 110): 0.2}
        result = paired_bootstrap(left, right, draws=200, seed=0)
        self.assertEqual(result["n_goals"], 2)
        self.assertAlmostEqual(result["mean_difference"], 0.45)
        self.assertLessEqual(result["low"], result["mean_difference"])
        self.assertGreaterEqual(result["high"], result["mean_difference"])

    def test_checkpoint_audit_rejects_the_wrong_dataset(self) -> None:
        config = {
            "model": {"condition_on_action": True},
            "training": {"loss_type": "vicreg"},
            "data": {"normalize_actions": True, "split_version": "legacy_v1", "dataset_path": "outputs/physics_mpm"},
        }
        problems = checkpoint_family_ok(config, {"loss_type": "vicreg", "condition_on_action": True})
        self.assertTrue(any("fresh_pool_v2" in problem for problem in problems))
        self.assertTrue(any("high-excitation" in problem for problem in problems))

    def test_final_role_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            main(["--role", "final"])


if __name__ == "__main__":
    unittest.main()
