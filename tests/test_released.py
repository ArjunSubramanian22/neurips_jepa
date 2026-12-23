"""Numerical and feedback checks for the released Push-T experiment."""

import unittest

import numpy as np
import torch

from icml27.released_control import TEST, TRAIN, adapt, chase, costs, solve
from icml27.released_tune import schedule


class ReleasedTests(unittest.TestCase):
    def test_history(self):
        first = np.ones((14, 8))
        second = np.ones((12, 8))
        second[1] = 0
        second[4] = 0
        # First selected sequence 01, then replan from node 2 and choose 0.
        np.testing.assert_array_equal(chase(first, second, "mpc"), np.full(8, 8))
        np.testing.assert_array_equal(chase(first, second, "commit"), np.full(8, 10))
        second[8:] = -20
        np.testing.assert_array_equal(chase(first, second, "mpc"), np.full(8, 8))
        first[7] = 0
        np.testing.assert_array_equal(chase(first, second, "mpc"), np.full(8, 9))

    def test_spread_solution(self):
        x = torch.tensor([1.0, 2.0], dtype=torch.double)
        y = torch.tensor([2.0, 0.0], dtype=torch.double)
        vx = torch.tensor([4.0, 1.0], dtype=torch.double)
        cov = torch.tensor([0.4, -1.5], dtype=torch.double)
        floor = torch.ones_like(x)
        for weight in [0.0, 0.1, 1.0, 4.0]:
            a, b = solve(x, y, vx, floor * 4, cov, weight, floor)
            torch.testing.assert_close(a * x + b, y)

            def obj(s, weight=weight):
                return (
                    vx * s**2
                    - 2 * cov * s
                    + weight * (floor - s.abs() * vx.sqrt()).relu()
                )

            grid = torch.linspace(-3, 3, 12001, dtype=torch.double)[:, None]
            self.assertTrue((obj(a) <= obj(grid).amin(0) + 1e-9).all())

    def test_unchanged_proprio(self):
        x = torch.randn(4, 10, 400)
        params = torch.stack([torch.ones(384), torch.zeros(384)])[None]
        torch.testing.assert_close(adapt(x, params)[0], x)
        changed = adapt(x, params + 1)
        torch.testing.assert_close(changed[0, :, :, 384:], x[:, :, 384:])
        torch.testing.assert_close(
            torch.tensor(costs(x, x)),
            torch.cdist(x[:, :, :384].flatten(1), x[:, :, :384].flatten(1)).square()
            / (384 * 256),
            atol=1e-5,
            rtol=1e-4,
        )

    def test_pairs(self):
        items = schedule().reshape(-1, 2)
        self.assertEqual(len(np.unique(items, axis=0)), 192)
        self.assertEqual(set(items[:, 0]), set(TRAIN))
        self.assertFalse(set(TRAIN) & set(TEST))
        self.assertTrue(np.all(np.bincount(items[:, 0] - min(TRAIN)) == 4))

    def test_pusher_ignores_block(self):
        from icml27.released_shortcut import pusher

        rng = np.random.default_rng(76)
        s = rng.normal(size=(16, 7))
        u = rng.normal(size=(16, 2))
        w = rng.normal(size=(5, 4))
        expected = pusher(s, u, w)
        s[:, 2:5] *= -500
        np.testing.assert_array_equal(pusher(s, u, w), expected)

    def test_pairing(self):
        import pandas as pd

        from icml27.released_audit import contrast

        a = pd.Series([1.0, 3.0, 2.0])
        r = contrast("example", "a", "b", "pixels", a, a + 1)
        self.assertEqual((r["delta"], r["lo"], r["hi"]), (-1.0, -1.0, -1.0))
        with self.assertRaises(AssertionError):
            contrast("example", "a", "b", "pixels", a, a.iloc[::-1])
