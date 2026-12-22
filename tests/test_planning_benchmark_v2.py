"""Planning benchmark v2 checks. No learned checkpoint and no sealed seed is scored."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_trajectories import MLSMPM2D, apply_action_frames, sample_geometry
from scripts.run_planning_benchmark_v2 import main, seeds_for_role
from src.environments import environment_from_dict
from src.mpc import oracle_sequence_cost
from src.planning_tasks import designated_region, task_distance
from src.planning_v2 import (
    assert_disjoint_splits,
    classify_goal,
    make_benchmark_goal,
    normalize_actions,
    planner_view,
    replay_scripted,
    select_oracle_development_config,
    train_action_moments,
)


def _high_env():
    payload = yaml.safe_load((ROOT / "configs/environments/mpm_high_excitation.yaml").read_text(encoding="utf-8"))
    return environment_from_dict(payload)


class SnapshotTests(unittest.TestCase):
    def test_restore_puts_back_particle_state(self) -> None:
        env = _high_env()
        sim = MLSMPM2D(env.mpm)
        rng = np.random.default_rng(0)
        sim.reset(sample_geometry("disk", env.mpm.particle_spacing, rng), 70.0)
        snap = sim.snapshot()
        apply_action_frames(sim, np.array([0.5, 0.45, 0.6, 0.1], dtype=np.float32), 1)
        self.assertFalse(np.allclose(sim.x, snap["x"]))
        sim.restore(snap)
        for key in ("x", "v", "C", "F"):
            self.assertTrue(np.allclose(getattr(sim, key), snap[key]))
        self.assertEqual(sim.mu, snap["mu"])
        self.assertEqual(sim.lam, snap["lam"])


class ActionScaleTests(unittest.TestCase):
    def test_moments_use_the_train_prefix_only(self) -> None:
        actions = np.zeros((6, 2, 4), dtype=np.float64)
        actions[4:] = 10.0
        mean, std = train_action_moments(actions, 4, sealed_start=5)
        self.assertTrue(np.allclose(mean, 0.0))
        self.assertTrue(np.all(std >= 1e-6))
        with self.assertRaises(ValueError):
            train_action_moments(actions, 5, sealed_start=5)

    def test_normalization_matches_the_training_zscore(self) -> None:
        raw = np.array([[1.0, 3.0], [2.0, 5.0]], dtype=np.float64)
        normalized = normalize_actions(raw, mean=[1.0, 1.0], std=[0.5, 2.0])
        self.assertTrue(np.allclose(normalized, [[0.0, 1.0], [2.0, 2.0]]))


class GoalTests(unittest.TestCase):
    def _goal(self, task: str, seed: int, steps: int = 1) -> dict:
        env = _high_env()
        return make_benchmark_goal(
            task,
            seed,
            mpm=env.mpm,
            scripted_steps=steps,
            goal_hold=1,
            bar_contact_offset=0.12,
            min_initial_distance=0.0,
            boundary_limit=0.5,
            action_lower=[0.08, 0.08, -1.2, -1.2],
            action_upper=[0.92, 0.92, 1.2, 1.2],
        )

    def test_goal_is_deterministic_reachable_and_hides_the_script(self) -> None:
        first = self._goal("center_target", 100)
        second = self._goal("center_target", 100)
        other = self._goal("center_target", 101)
        self.assertTrue(np.allclose(first["goal_positions"], second["goal_positions"]))
        self.assertFalse(np.allclose(first["goal_positions"], other["goal_positions"]))
        self.assertTrue(np.allclose(replay_scripted(first), first["goal_positions"]))
        self.assertNotIn("scripted_actions", planner_view(first))
        self.assertTrue(np.all(first["scripted_actions"][:, :2] >= 0.08))
        self.assertTrue(np.all(first["scripted_actions"][:, :2] <= 0.92))
        self.assertTrue(np.all(np.abs(first["scripted_actions"][:, 2:]) <= 1.2))

    def test_material_cycle_covers_stiffness_and_bar_geometry(self) -> None:
        stiffnesses = {self._goal("center_target", seed)["stiffness"] for seed in (100, 101, 102)}
        self.assertEqual(stiffnesses, {18.0, 70.0, 220.0})
        self.assertEqual(self._goal("bar_orientation", 100)["geometry"], "bar")

    def test_status_priority(self) -> None:
        self.assertEqual(
            classify_goal(
                initial_distance=0.2,
                ambiguous=True,
                nonfinite=True,
                boundary_fraction=0.0,
                min_distance=0.01,
                boundary_limit=0.5,
            ),
            "simulation_nonfinite",
        )
        self.assertEqual(
            classify_goal(
                initial_distance=1e-6,
                ambiguous=True,
                nonfinite=False,
                boundary_fraction=0.0,
                min_distance=0.01,
                boundary_limit=0.5,
            ),
            "observationally_ambiguous",
        )
        self.assertEqual(
            classify_goal(
                initial_distance=1e-4,
                ambiguous=False,
                nonfinite=False,
                boundary_fraction=0.1,
                min_distance=0.01,
                boundary_limit=0.5,
            ),
            "goal_motion_below_floor",
        )
        self.assertEqual(
            classify_goal(
                initial_distance=0.05,
                ambiguous=False,
                nonfinite=False,
                boundary_fraction=0.0,
                min_distance=0.01,
                boundary_limit=0.5,
            ),
            "ready",
        )


class OracleScoreTests(unittest.TestCase):
    def test_scripted_action_beats_zero_force_and_the_state_returns(self) -> None:
        env = _high_env()
        sim = MLSMPM2D(env.mpm)
        rng = np.random.default_rng(1)
        sim.reset(sample_geometry("disk", env.mpm.particle_spacing, rng), 70.0)
        action = np.array([0.5, 0.45, 0.8, 0.2], dtype=np.float32)
        start = sim.snapshot()

        class World:
            def __init__(self, simulator: MLSMPM2D) -> None:
                self.sim = simulator

            def snapshot(self) -> dict:
                return self.sim.snapshot()

            def restore(self, snap: dict) -> None:
                self.sim.restore(snap)

            def step_action(self, command: np.ndarray) -> None:
                apply_action_frames(self.sim, np.asarray(command, dtype=np.float32), 1)

        branch = sim.clone()
        apply_action_frames(branch, action, 1)
        goal = branch.x.copy()
        region = designated_region(sim.x)
        sequences = np.stack([np.zeros((1, 4)), action.reshape(1, 4)], axis=0)
        world = World(sim)
        costs = oracle_sequence_cost(
            world,
            sequences,
            lambda item: task_distance("center_target", item.sim.x, goal, region),
        )
        self.assertLess(float(costs[1]), float(costs[0]))
        self.assertLess(float(costs[1]), 1e-6)
        self.assertTrue(np.allclose(sim.x, start["x"]))
        self.assertTrue(np.allclose(sim.v, start["v"]))


class SelectionTests(unittest.TestCase):
    def _row(self, config: str, success: bool, error: float, cost: float, population: int, iterations: int, role: str = "development") -> dict:
        return {
            "split_role": role,
            "controller": "oracle",
            "config": config,
            "scored": True,
            "success": success,
            "normalized_final_error": error,
            "normalized_progress": 1.0 - error,
            "cumulative_cost": cost,
            "population": population,
            "n_iterations": iterations,
        }

    def test_selection_uses_development_oracle_only(self) -> None:
        rows = [
            self._row("search_v1", False, 0.8, 1.0, 24, 3),
            self._row("search_wider", True, 0.2, 0.4, 48, 4),
        ]
        chosen = select_oracle_development_config(rows)
        self.assertEqual(chosen["selected_config"], "search_wider")
        self.assertTrue(chosen["oracle_clears_any_development_goal"])
        self.assertFalse(chosen["validation_rows_read"])
        self.assertFalse(chosen["final_rows_read"])
        with self.assertRaises(ValueError):
            select_oracle_development_config(rows + [self._row("search_v1", True, 0.0, 0.0, 24, 3, role="final")])
        with self.assertRaises(ValueError):
            select_oracle_development_config(rows + [self._row("search_v1", True, 0.0, 0.0, 24, 3, role="validation")])

    def test_zero_success_still_freezes_the_better_search(self) -> None:
        rows = [
            self._row("search_v1", False, 0.9, 1.2, 24, 3),
            self._row("search_wider", False, 0.4, 0.8, 48, 4),
        ]
        chosen = select_oracle_development_config(rows)
        self.assertEqual(chosen["selected_config"], "search_wider")
        self.assertFalse(chosen["oracle_clears_any_development_goal"])
        self.assertEqual(chosen["selection_status"], "selected_on_development_oracle")

    def test_equal_scores_prefer_the_smaller_budget(self) -> None:
        rows = [
            self._row("search_wider", True, 0.2, 0.4, 48, 4),
            self._row("search_v1", True, 0.2, 0.4, 24, 3),
        ]
        chosen = select_oracle_development_config(rows)
        self.assertEqual(chosen["selected_config"], "search_v1")

    def test_protocol_splits_are_disjoint_and_final_is_refused(self) -> None:
        protocol = yaml.safe_load((ROOT / "configs/experiments/planning_benchmark_v2.yaml").read_text(encoding="utf-8"))
        assert_disjoint_splits(protocol["splits"])
        with self.assertRaises(ValueError):
            assert_disjoint_splits(
                {"smoke": [1], "development": [1], "validation": [2], "final": [3]}
            )
        with self.assertRaises(SystemExit):
            seeds_for_role(protocol, "final")
        with self.assertRaises(SystemExit):
            main(["--role", "final"])
        with self.assertRaises(SystemExit):
            main(["--role", "validation"])


if __name__ == "__main__":
    unittest.main()
