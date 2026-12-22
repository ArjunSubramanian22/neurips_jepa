"""RGB appearance is not a stand-in for the velocity raster, and test episodes stay closed."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_trajectories import render_rgb
from scripts.run_intervention_decomposition import _intervene
from src.envs.arm_campaign import reflect_actions, rollout
from src.envs.mujoco_arm import PUSH, MujocoArm
from src.rgb_action_effect import finger_object_contacts
from src.rgb_action_effect import (
    appearance_frame,
    arm_color_fractions,
    as_model_image,
    assert_arm_pilot_episodes,
    assert_mpm_pilot_episodes,
    matched_raster,
    observation_effect,
    velocity_ablated_raster,
)
from src.rgb_render import preset


class RGBActionEffectTests(unittest.TestCase):
    def test_velocity_changes_the_raster_and_not_the_appearance(self) -> None:
        positions = np.array([[0.45, 0.50], [0.55, 0.52], [0.50, 0.58]], dtype=np.float32)
        still = np.zeros_like(positions)
        moving = np.array([[1.2, -0.4], [0.2, 0.8], [-0.7, 0.3]], dtype=np.float32)
        self.assertFalse(np.array_equal(matched_raster(positions, still), matched_raster(positions, moving)))
        np.testing.assert_array_equal(appearance_frame(positions, still, preset(64)), appearance_frame(positions, moving, preset(64)))
        np.testing.assert_array_equal(velocity_ablated_raster(positions), render_rgb(positions, still, 64, 1.35))

    def test_physical_state_is_not_an_image(self) -> None:
        with self.assertRaises(ValueError):
            as_model_image(np.zeros(7, dtype=np.float64))
        image = as_model_image(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertEqual(image.shape, (3, 64, 64))

    def test_identical_images_have_no_direction(self) -> None:
        frame = np.zeros((3, 16, 16), dtype=np.float32)
        effect = observation_effect(frame, frame)
        self.assertEqual(effect["direction_status"], "undefined_identical_image")
        self.assertFalse(effect["physical_state_in_this_record"])

    def test_validation_ranges_reject_test_episodes(self) -> None:
        self.assertEqual(assert_mpm_pilot_episodes([1440, 1443]), [1440, 1443])
        self.assertEqual(assert_arm_pilot_episodes([480, 485]), [480, 485])
        with self.assertRaises(ValueError):
            assert_mpm_pilot_episodes([1619, 1620])
        with self.assertRaises(ValueError):
            assert_arm_pilot_episodes([599, 600])

    def test_protocol_keeps_appearance_rgb_out_of_the_mpm_model(self) -> None:
        protocol = yaml.safe_load((ROOT / "configs/experiments/rgb_action_effect_pilot_v1.yaml").read_text())
        self.assertNotIn("appearance_rgb", protocol["mpm"]["model_input_views"])
        self.assertIn("appearance_rgb", protocol["mpm"]["audit_only_views"])
        self.assertEqual(protocol["arm"]["model_input_views"], ["side_camera_rgb"])
        self.assertFalse(protocol["select_on_test"])

    def test_restore_matches_the_camera_and_the_reflected_action_is_paired(self) -> None:
        env = MujocoArm("push_object")
        env.reset(1)
        env.step(PUSH)
        saved = env.get_state()
        frame = env.render().copy()
        env.step(PUSH)
        env.set_state(saved)
        restored = env.get_state()
        self.assertTrue(np.array_equal(saved["qpos"], restored["qpos"]))
        self.assertTrue(np.array_equal(saved["qvel"], restored["qvel"]))
        image = env.render()
        self.assertTrue(np.array_equal(image, env.render()))
        # The offscreen camera is not byte-identical after a restore. Physics is.
        self.assertLessEqual(int(np.max(np.abs(frame.astype(np.int16) - image.astype(np.int16)))), 2)
        played = rollout(env, 480, 4)
        reflected = reflect_actions(env, played["actions"])
        self.assertFalse(np.allclose(played["actions"], reflected))
        other = rollout(env, 480, 4, reflected)
        self.assertFalse(np.array_equal(np.stack(played["frames"]), np.stack(other["frames"])))
        env.reset_campaign(480)
        for action in played["actions"]:
            env.step(action)
        self.assertGreaterEqual(finger_object_contacts(env), 0)
        env.close()
        action = np.array([0.2, 0.4, 0.5, -0.3], dtype=np.float32)
        flipped = _intervene(action, "force_reversal")
        self.assertTrue(np.allclose(flipped[:2], action[:2]))
        self.assertTrue(np.allclose(flipped[2:], -action[2:]))

    def test_color_counts_see_a_green_object(self) -> None:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame[0, 0] = (10, 180, 20)
        fractions = arm_color_fractions(frame)
        self.assertGreater(fractions["object_fraction"], 0.0)
        self.assertEqual(fractions["robot_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
