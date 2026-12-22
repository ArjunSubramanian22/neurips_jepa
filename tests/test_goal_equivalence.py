"""Decision rules for equivalent goal images. The simulator check is one seed."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.goal_equivalence import (
    PROTOCOL,
    ArmScene,
    assert_seed_ranges,
    build_state,
    confirm,
    decide,
    embedding_cost,
    nearest_color_masks,
    paired_effect,
    physical_regret,
    prediction_supported,
    protocol_hash,
    public_row,
    quat_angle,
    score_costs,
    tolerances_from_measurement,
    xml_palette,
)


def _method(mean: float, low: float, n_states: int = 32) -> dict:
    return {
        "n_states": n_states,
        "paired_effect": {"mean": mean, "ci_low": low, "ci_high": max(mean, low)},
    }


def _summary(object_methods: dict, arm_methods: dict, *, n_object: int = 32, n_arm: int = 32) -> dict:
    return {
        "tasks": {
            "object_xy": {
                "n_feasible": n_object,
                "oracle_sensitivity": 1.0,
                "methods": object_methods,
            },
            "arm_joints": {
                "n_feasible": n_arm,
                "oracle_sensitivity": 1.0,
                "methods": arm_methods,
            },
        }
    }


class GoalEquivalenceRuleTests(unittest.TestCase):
    def test_seed_ranges_and_protocol_hash_are_stable(self) -> None:
        assert_seed_ranges()
        self.assertEqual(protocol_hash(), protocol_hash())
        self.assertNotIn(3, PROTOCOL["task_horizons"])
        self.assertEqual(PROTOCOL["support_check_horizon"], 3)

    def test_regret_is_zero_inside_the_tie_tolerance(self) -> None:
        distances = np.array([0.0, 0.004, 0.03])
        self.assertEqual(physical_regret(distances, 1, 0.005), 0.0)
        self.assertAlmostEqual(physical_regret(distances, 2, 0.005), 0.03)
        self.assertAlmostEqual(paired_effect([0.0, 0.02, 0.04, 0.06]), 0.04)

    def test_quaternion_sign_is_the_same_rotation(self) -> None:
        quat = np.array([0.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(quat_angle(quat, quat), 0.0)
        self.assertAlmostEqual(quat_angle(quat, -quat), 0.0)

    def test_equal_costs_keep_the_earlier_candidate(self) -> None:
        costs = np.ones((4, 3), dtype=np.float64)
        distances = np.array([0.2, 0.0, 0.2])
        scored = score_costs(costs, distances, tolerance=0.005, success_limit=0.02)
        self.assertEqual(scored["chosen"], [0, 0, 0, 0])
        self.assertAlmostEqual(scored["paired_effect"], 0.0)
        self.assertAlmostEqual(scored["worst_regret"], 0.2)

    def test_embedding_cost_ranks_the_matching_row(self) -> None:
        candidates = np.array([[1.0, 0.0], [0.0, 1.0]])
        goals = np.array([[0.0, 1.0], [1.0, 0.0]])
        costs = embedding_cost(candidates, goals)
        self.assertEqual(costs.shape, (2, 2))
        self.assertLess(costs[0, 1], costs[0, 0])
        self.assertLess(costs[1, 0], costs[1, 1])

    def test_nearest_xml_color_finds_the_object(self) -> None:
        color = xml_palette()["object"]
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[2:6, 2:6] = np.rint(color).astype(np.uint8)
        masks = nearest_color_masks(image, xml_palette())
        self.assertGreater(int(masks["object"].sum()), 8)
        self.assertEqual(int(masks["robot"].sum()), 0)

    def test_rest_drift_keeps_the_floor_and_rejects_a_large_drift(self) -> None:
        floors = tolerances_from_measurement({"xy": 0.0, "z": 0.0, "angle": 0.0, "arm": 0.0, "speed": 0.0})
        self.assertAlmostEqual(floors["xy"], PROTOCOL["equiv_xy_floor_m"])
        self.assertAlmostEqual(floors["arm"], PROTOCOL["equiv_arm_floor_rad"])
        with self.assertRaises(ValueError):
            tolerances_from_measurement({"xy": 0.05, "z": 0.0, "angle": 0.0, "arm": 0.0, "speed": 0.0})

    def test_prediction_at_the_task_horizon_is_outside_training(self) -> None:
        self.assertFalse(prediction_supported("jepa", 8))
        self.assertFalse(prediction_supported("rssm", 8))
        self.assertTrue(prediction_supported("jepa", 1))
        self.assertTrue(prediction_supported("rssm", 3))
        self.assertFalse(prediction_supported("rssm", 4))

    def test_two_families_and_a_null_mask_pass_the_gate(self) -> None:
        rising = _method(0.02, 0.01)
        flat = _method(0.0, 0.0)
        gate = decide(
            _summary(
                {
                    "pixel_full": rising,
                    "mse_s42_visual": rising,
                    "mse_s43_visual": rising,
                    "rssm_s42_visual": flat,
                    "rssm_s43_visual": flat,
                    "task_crop": flat,
                    "task_color_mask": flat,
                },
                {"crop_object": _method(0.08, 0.04), "crop_robot": flat},
            )
        )
        self.assertEqual(gate["families"], ["pixel_full", "mse"])
        self.assertTrue(gate["positive_pilot"])
        self.assertTrue(gate["masks_remove"])
        self.assertEqual(gate["status"], "positive_masks_remove_effect")
        self.assertFalse(gate["prediction_scores_used"])

    def test_one_family_and_an_unscored_mask_do_not_pass(self) -> None:
        rising = _method(0.02, 0.01)
        gate = decide(
            _summary(
                {"pixel_full": rising, "task_crop": _method(0.0, 0.0, n_states=4)},
                {"crop_object": _method(0.08, 0.04), "crop_robot": _method(0.0, 0.0)},
            )
        )
        self.assertFalse(gate["object_effect"])
        self.assertFalse(gate["masks_remove"])
        self.assertFalse(gate["positive_pilot"])
        self.assertFalse(gate["run_replication"])

    def test_confirmation_keeps_only_families_that_pass_twice(self) -> None:
        checked = confirm(
            {"families": ["pixel_full", "mse"], "distractor_control": True, "masks_remove": True, "masks_fail": False},
            {"families": ["pixel_full", "rssm"], "distractor_control": True, "masks_remove": False, "masks_fail": False},
        )
        self.assertEqual(checked["families"], ["pixel_full"])
        self.assertFalse(checked["positive_pilot_confirmed"])
        self.assertFalse(checked["masks_remove_confirmed"])


class GoalEquivalenceSceneTests(unittest.TestCase):
    def test_floor_contact_is_not_arm_penetration(self) -> None:
        scene = ArmScene()
        try:
            scene.env.reset_campaign(10_000)
            scene.mujoco.mj_forward(scene.env.model, scene.env.data)
            self.assertFalse(scene.arm_penetration())
        finally:
            scene.close()

    def test_one_timing_seed_has_equivalent_goals_and_a_fixed_oracle(self) -> None:
        scene = ArmScene()
        try:
            tolerances = tolerances_from_measurement({"xy": 0.0, "z": 0.0, "angle": 0.0, "arm": 0.0, "speed": 0.0})
            problem = build_state(scene, 10_000, 8, tolerances)
        finally:
            scene.close()
        self.assertTrue(problem["identity_exact"])
        for task in ("object_xy", "arm_joints"):
            block = problem["tasks"][task]
            self.assertEqual(block["status"], "ok", block.get("reason"))
            self.assertEqual(len(block["goal_names"]), 4)
            self.assertEqual(block["goal_names"][0], "reference")
            self.assertAlmostEqual(block["methods"]["physical_oracle"]["paired_effect"], 0.0)
            self.assertIn("pixel_full", block["methods"])
            self.assertIn("privileged_task_mask", block["methods"])
        object_task = problem["tasks"]["object_xy"]
        self.assertLessEqual(object_task["goal_match_error_max"], tolerances["xy"])
        self.assertGreaterEqual(object_task["irrelevant_span"], PROTOCOL["arm_diversity_rad"])
        self.assertGreaterEqual(object_task["changed_target_regret"], PROTOCOL["changed_target_min_object_m"])
        row = public_row(problem)
        self.assertNotIn("goal_images", row["tasks"]["object_xy"])
        self.assertNotIn("initial", row)
