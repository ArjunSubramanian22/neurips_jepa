import unittest
import pandas as pd
from icml27.summarize_goal_choice import summarize

def grid():
    rows = []
    for e, accs in enumerate(((1.0, 0.5, 0.0, 1.0), (0.5, 1.0, 0.5, 0.5))):
        for (kind, draw), acc in zip([("true", -1), ("error", -1), ("random", 0), ("random", 1)], accs):
            gap = 2.0
            rows.append(dict(episode=e, kind=kind, draw=draw, accuracy=acc, regret=gap*(1-acc), physical_gap=gap, pixel_gap=1-e, response_norm=0 if kind=="true" else 1, u_norm=0 if kind=="true" else 2, margin0=0.0, margin1=0.0))
    return pd.DataFrame(rows)

class SummaryTest(unittest.TestCase):
    def test_paired_and_visibility(self):
        s = summarize(grid().sample(frac=1, random_state=1), draws=2).set_index("subset")
        self.assertEqual(s.loc["all", "n"], 2)
        self.assertAlmostEqual(s.loc["all", "error_minus_true_accuracy"], 0)
        self.assertAlmostEqual(s.loc["all", "error_minus_random_accuracy"], 0.25)
        self.assertEqual(s.loc["visible_nonzero", "n"], 1)
        self.assertAlmostEqual(s.loc["visible_nonzero", "error_minus_true_accuracy"], -0.5)
    def test_missing_duplicate_and_norm(self):
        d = grid()
        for bad in (d.iloc[:-1], pd.concat([d, d.iloc[:1]])):
            with self.assertRaises(ValueError):
                summarize(bad, draws=2)
        d.loc[d.kind == "error", "u_norm"] = 5
        with self.assertRaises(ValueError):
            summarize(d, draws=2)
if __name__ == "__main__":
    unittest.main()
