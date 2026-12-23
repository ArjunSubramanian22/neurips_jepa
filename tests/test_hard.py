import unittest

import numpy as np
import torch

from icml27.hard import distance, plan
from icml27.hard_results import analyze_pair, estimate, pose
from icml27.hard_room import MOVES, TwoRoomEnv, layout, move, reset


class HardTests(unittest.TestCase):
    def test_landmarks(self):
        y = np.array([0.0, 1.0, 2.0, 3.0, 0.2])
        z = y.copy()
        z[2:4] += [3, 4]
        self.assertAlmostEqual(distance(z, y), 5.0)
        z[4] += np.pi / 2
        self.assertAlmostEqual(distance(z, y), pose(z, y))
        self.assertGreater(pose(z, y), 50)

    def test_bootstrap(self):
        self.assertTrue(np.allclose(estimate([[1, 1, 1], [3, 3, 3]]), [2, 2, 2]))

    def test_two_stage(self):
        def advance(x, a):
            return x[:, -1] + a[:, -1, 0, None, None]

        z = torch.zeros(2, 1, 1)
        moves = torch.tensor([[-1.0, 0], [0, 0], [1, 0]])
        i, c, _ = plan(
            advance, z, torch.zeros(2), torch.tensor([[2.0]]), moves, False, 1
        )
        self.assertEqual(i, 2)
        self.assertEqual(len(c), 9)
        self.assertEqual(c.argmin(), 8)

    def test_cost_replay(self):
        b = {}
        for arm in ["unit", "mse"]:
            b[arm + "_actions"] = np.array([1, 0])
            b[arm + "_states"] = np.zeros((2, 2))
            b[arm + "_costs"] = np.array(
                [[1.0, 2.0, 0.0, 4.0], [0.0, 3.0, np.nan, np.nan]]
            )
        self.assertEqual(len(analyze_pair(b, 2)), 2)
        b["unit_actions"][0] = 0
        with self.assertRaises(AssertionError):
            analyze_pair(b, 2)

    def test_feasibility(self):
        torch.set_num_threads(1)
        env = TwoRoomEnv()
        for seed in range(96700, 96732):
            for k in [0, 1]:
                start, goal, w = layout(seed, k)
                reset(env, seed, start, goal)
                self.assertLessEqual(len(w), 14)
                for a in w:
                    self.assertIn(list(a), MOVES.tolist())
                    p = move(env, a)
                np.testing.assert_allclose(p, goal, atol=0.001)
