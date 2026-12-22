import unittest
import numpy as np
import pandas as pd
from icml27.order_sensitivity import analyze, summarize, NAMES
from icml27.order_rank import rank_summary
def frame(e):
    return pd.DataFrame([dict(state=1, step=1, h=1, valid=True, **{f"e{i}": v for i, v in enumerate(e)})])
class OrderSensitivityTest(unittest.TestCase):
    def test_additive(self):
        t = analyze(frame([0, 1, 2, 3, 3, 4, 5, 6]), "additive")
        for name, weight in zip(NAMES.values(), [1, 2, 3]):
            np.testing.assert_allclose(t[[f"{name}_{i}" for i in range(6)]], weight)
    def test_interaction_changes_sign(self):
        s = summarize(analyze(frame([0, 1, 1, -1, 0, 1, 1, -1]), "interaction")).set_index("component")
        self.assertEqual(s.loc["center", "sign_flip"], 1.0)
    def test_bad_tables_rejected(self):
        d = frame([0, 1, 2, 3, 3, 4, 5, 6])
        with self.assertRaises(ValueError):
            analyze(pd.concat([d, d]), "duplicate")
        with self.assertRaises(ValueError):
            analyze(d.drop(columns="e1"), "missing")
    def test_two_step_closure_and_indices(self):
        base = np.array([0, 1, 2, 3, 3, 4, 5, 6], dtype=float)
        a = frame(base + 6)
        b = frame(base + 6).assign(h=2)
        c = frame(base).assign(step=2, h=2)
        d = pd.concat([a, b, c], ignore_index=True)
        t = analyze(d, "two-step")
        for name, weight in zip(NAMES.values(), [2, 4, 6]):
            np.testing.assert_allclose(t[[f"{name}_{i}" for i in range(6)]], weight)
        bad = d.copy()
        bad.loc[0, "step"] = 0
        with self.assertRaises(ValueError):
            analyze(bad, "invalid triangle")
        bad = d.copy()
        bad.loc[1, "e0"] += 1
        with self.assertRaises(ValueError):
            analyze(bad, "broken closure")
        bad = d.copy()
        bad["state"] = np.nan
        with self.assertRaises(ValueError):
            analyze(bad, "missing key")
    def test_rank_partition(self):
        cols = {}
        for i in range(6):
            cols[f"center_{i}"] = [1, 1 if i % 2 == 0 else -1, 0]
            cols[f"length_{i}"] = [0, 0, 0]
            cols[f"angle_{i}"] = [-2, -2, 0]
        t = pd.DataFrame(cols)
        row = rank_summary(t).set_index("pair").loc["center-length"]
        np.testing.assert_allclose([row.a_always_above, row.reversal, row.ties_or_boundary], [1/3, 1/3, 1/3])
        self.assertEqual(row.b_always_above, 0)
        self.assertEqual(rank_summary(t, rtol=1).set_index("pair").loc["center-length", "ties_or_boundary"], 1)
        with self.assertRaises(ValueError):
            rank_summary(t, -1)
        t.loc[0, "center_0"] = np.nan
        with self.assertRaises(ValueError):
            rank_summary(t)
if __name__ == "__main__":
    unittest.main()
