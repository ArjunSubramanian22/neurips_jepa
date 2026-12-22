import unittest
import pandas as pd
from icml27.test_summarize_goal_choice import grid
from icml27.goal_uncertainty import intervals

class IntervalTest(unittest.TestCase):
    def test_paired_episode_resampling(self):
        a = intervals(grid(), draws=2, reps=2000, seed=7)
        b = intervals(grid().sample(frac=1, random_state=3), draws=2, reps=2000, seed=7)
        pd.testing.assert_frame_equal(a, b)
        a = a.set_index("contrast")
        self.assertAlmostEqual(a.loc["error_minus_true_accuracy", "mean"], 0)
        self.assertEqual(a.loc["error_minus_true_accuracy", "low"], -0.5)
        self.assertEqual(a.loc["error_minus_true_accuracy", "high"], 0.5)
        self.assertAlmostEqual(a.loc["error_minus_random_accuracy", "mean"], 0.25)
        self.assertEqual(a.loc["error_minus_random_accuracy", "low"], 0)
        self.assertEqual(a.loc["error_minus_random_accuracy", "high"], 0.5)
    def test_rejects_bad_grid_and_reps(self):
        with self.assertRaises(ValueError):
            intervals(grid().iloc[:-1], draws=2)
        with self.assertRaises(ValueError):
            intervals(grid(), draws=2, reps=99)
if __name__ == "__main__":
    unittest.main()
