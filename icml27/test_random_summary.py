import unittest
import numpy as np
import pandas as pd
from icml27.summarize_random_control import summarize, validate_pairs

class SummaryTest(unittest.TestCase):
    def setUp(self):
        rows = []
        for e in (0, 1):
            for v, x in [("center", 0), ("contrast", 2 + 2 * e)]:
                rows.append((e, -1, v, x))
            for d in (0, 1):
                for v, x in [("random_center", 0), ("random_contrast", 1 + 2 * d)]:
                    rows.append((e, d, v, x))
        self.df = pd.DataFrame(rows, columns=["episode", "draw", "variant", "cos"])

    def test_draws_are_averaged_within_episode(self):
        validate_pairs(self.df, False)
        result = summarize(self.df, "cos")
        self.assertEqual((result["n_valid"], result["draws"]), (2, 2))
        self.assertAlmostEqual(result["fixed_mean"], 3)
        self.assertAlmostEqual(result["random_mean"], 2)
        self.assertAlmostEqual(result["excess_mean"], 1)

    def test_missing_and_nonfinite(self):
        with self.assertRaises(ValueError):
            validate_pairs(self.df.iloc[:-1], False)
        missing = self.df[~((self.df.episode == 0) & (self.df.draw == 0))]
        with self.assertRaises(ValueError):
            summarize(missing, "cos")
        df = self.df.copy()
        df.loc[(df.episode == 0) & (df.draw == 0) & (df.variant == "random_contrast"), "cos"] = np.nan
        self.assertEqual(summarize(df, "cos")["n_valid"], 1)

if __name__ == "__main__":
    unittest.main()
