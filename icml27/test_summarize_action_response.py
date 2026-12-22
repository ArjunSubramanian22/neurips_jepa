import unittest
import pandas as pd
from icml27.summarize_action_response import summarize

def grid():
    rows = []
    for e in range(2):
        for h in range(1, 6):
            for s in (0.5, 1.0, 2.0):
                for kind, draw, ratio in [("error", -1, 4.0 + e), ("random", 0, 1.0 + e), ("random", 1, 2.0 + e)]:
                    rows.append(dict(episode=e, horizon=h, scale=s, kind=kind, draw=draw, u_norm=s, response_norm=s * ratio, ratio=ratio))
    return pd.DataFrame(rows)

class TestSummary(unittest.TestCase):
    def test_paired_draw_mean(self):
        s = summarize(grid(), draws=2, n_episodes=2)
        self.assertEqual(len(s), 15)
        self.assertTrue((s.n == 2).all())
        self.assertTrue((s.gap_mean == 2.5).all())
        self.assertTrue((s.gap_median == 2.5).all())

    def test_invalid_grid_and_norm(self):
        d = grid()
        for bad in (d.iloc[:-1], pd.concat([d, d.iloc[:1]])):
            with self.assertRaises(ValueError):
                summarize(bad, draws=2, n_episodes=2)
        d.loc[0, "u_norm"] *= 2
        d.loc[0, "response_norm"] *= 2
        with self.assertRaises(ValueError):
            summarize(d, draws=2, n_episodes=2)

if __name__ == "__main__":
    unittest.main()
