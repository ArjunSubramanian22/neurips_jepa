import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from icml27.force_match import force_score
from icml27.match_audit import summarize
from icml27.temporal_force_baseline import weighted_score, bind

class TestTemporalForce(unittest.TestCase):
    def fixture(self):
        x = np.zeros((1, 4, 3, 3, 3))
        x[0, 2, 0, 1, 2] = 1
        x[0, 3, 0, 1, 0] = 1
        a = np.zeros((1, 2, 5, 4))
        a[0, 0, 0, 2], a[0, 0, 4, 2] = 1, -1
        a[0, 1] = a[0, 0, ::-1]
        return x, a

    def test_order_and_swaps(self):
        x, a = self.fixture()
        original = a.copy()
        self.assertEqual(force_score(x, a)[0], 0)
        s = weighted_score(x, a)[0]
        self.assertGreater(s, 0)
        self.assertAlmostEqual(weighted_score(x, a[:, ::-1])[0], -s)
        y = x.copy()
        y[:, 2:4] = y[:, [3, 2]]
        self.assertAlmostEqual(weighted_score(y, a)[0], -s)
        self.assertAlmostEqual(weighted_score(y, a[:, ::-1])[0], s)
        np.testing.assert_array_equal(a, original)
        with self.assertRaises(ValueError):
            weighted_score(x, a[:, :, :4])

    def test_paired_bind(self):
        x, a = self.fixture()
        rows = [dict(episode=0, kind=k, draw=(0 if k == "random" else -1), match_score=0., match_credit=.5, physical_gap=.4, match_regret=.2) for k in ("error", "true", "random", "force_centroid")]
        table = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache.npz"
            np.savez(cache, episode=[0], physical_gap=[.4], frames=x, suffix=a)
            d = bind(cache, table, 1)
            self.assertEqual(d.loc[d.kind == "force_centroid", "match_credit"].iloc[0], 1)
            s = summarize(d, 1, 100)
            r = s[(s.metric == "match_credit") & (s.comparison == "error-minus-force_centroid")].iloc[0]
            self.assertAlmostEqual(r["mean"], -.5)
            bad = table.copy()
            bad["physical_gap"] = .7
            with self.assertRaises(ValueError):
                bind(cache, bad, 1)

if __name__ == "__main__":
    unittest.main()
