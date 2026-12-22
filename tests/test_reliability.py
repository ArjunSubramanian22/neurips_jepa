"""Unit tests and optional checks of the saved selective-ranking experiments."""

import unittest

import numpy as np
import pandas as pd
import torch

from icml27.reliability import (
    DEST,
    calibrate,
    decision,
    fit_train_context_stats,
    frozen,
    mask,
)
from icml27.reliability_transfer import physical
from icml27.transport import adjust, center


class Reliability(unittest.TestCase):
    def test_frozen_threshold_no_test_label_access(self):
        a = np.linspace(0, 1, 16)
        d = pd.DataFrame(
            {"seed": 42, "disagreement": a, "gap": a - 1, "ensemble": 0.1, "regret": a}
        )
        cal = calibrate(d)
        x = d.copy()
        y = d.assign(regret=a[::-1])
        frozen(x, cal)
        frozen(y, cal)
        self.assertEqual(x.keep_disagreement.sum(), 8)
        for key in ("keep_gap", "keep_disagreement"):
            np.testing.assert_array_equal(x[key], y[key])

    def test_spatial_mask(self):
        stats = fit_train_context_stats(np.array([[[0.1, 0.2, 0.3]]]))
        x = torch.ones(2, 3, 2, 8)
        y = mask(x, stats)
        self.assertTrue(
            (x == 1).all()
            and (y[:, :, :, :2] == 1).all()
            and (y[:, :, :, 6:] == 1).all()
        )
        torch.testing.assert_close(
            y[:, :, :, 2:6],
            torch.tensor([0.1, 0.2, 0.3])[None, :, None, None].expand(2, 3, 2, 4),
        )

    def test_permutation_and_scale(self):
        a = np.random.default_rng(7).normal(size=(5, 40, 24))
        p = np.random.default_rng(3).permutation(24)
        b, d, g, e = decision(a)
        bb, dd, gg, ee = decision(a[:, :, p] * 3 + 8)
        np.testing.assert_array_equal(p[bb], b)
        np.testing.assert_array_equal(p[ee], e)
        np.testing.assert_allclose(d, dd)
        np.testing.assert_allclose(g, gg)

    def test_consensus_certificate(self):
        a = (
            np.random.default_rng(8).normal(size=(1, 120, 4))
            + np.random.default_rng(4).normal(size=(5, 120, 4)) * 0.4
        )
        b, d, _, e = decision(a)
        certified = d * 12 < 2.5
        self.assertTrue(certified.any() and (~certified).any())
        self.assertTrue(((b == e) | ~certified).all())
        # 3 votes against 2. Focal score is 3/12, beyond the sufficient bound.
        a = np.array([[[0.0, 1.0, 2.0, 3.0]]] * 2 + [[[1.0, 0.0, 2.0, 3.0]]] * 3)
        b, d, _, e = decision(a)
        self.assertAlmostEqual(d[0, 0], 0.25)
        self.assertNotEqual(b[0, 0], e[0])

    def test_transport(self):
        z = torch.arange(12, dtype=torch.double).reshape(1, 4, 3)
        y = z.square()
        torch.testing.assert_close(adjust(z, y, z + 4), y)
        torch.testing.assert_close(adjust(z, y, 0 * z), y)
        result = adjust(z, y, 3 * z)
        torch.testing.assert_close(result.mean(1), y.mean(1))
        torch.testing.assert_close(result - center(z), y - center(3 * z))

    def test_physical_ties(self):
        x = np.array([[[0, 0], [0, 0], [3, 4], [1, 0]]])
        np.testing.assert_array_equal(physical(x)[0], [0, 0, 5, 1])

    @unittest.skipUnless(
        (DEST / "transfer_outcomes.csv").exists(), "requires stored panels"
    )
    def test_saved_grids(self):
        for name, panels, n, base in [
            ("", 2, 240, 75000),
            ("transfer_", 3, 1024, 88000),
        ]:
            q = pd.read_csv(DEST / (name + "outcomes.csv"))
            self.assertEqual(len(q), panels * n * 5 * 2)
            self.assertTrue(q.state.between(base, base + (255 if name else 63)).all())
            self.assertTrue(
                q.groupby(["family", "state", "task", "seed"])
                .condition.nunique()
                .eq(2)
                .all()
            )
            self.assertTrue(
                q.groupby(["family", "state", "task", "condition"])
                .seed.nunique()
                .eq(5)
                .all()
            )
            cert = q[(q.family != "jepa") & (q.keep_disagreement == 1)]
            self.assertTrue(cert.choice.eq(cert.consensus).all())
            if name:
                keys = ["state", "task", "seed", "condition"]
                by = q.set_index(keys).sort_index()
                for col in ["choice", "disagreement", "keep_disagreement"]:
                    np.testing.assert_array_equal(
                        by[by.family == "pusher"][col], by[by.family == "block"][col]
                    )


class PortableAudit(unittest.TestCase):
    def test_independent_splits(self):
        from icml27.selective import audit

        rng = np.random.default_rng(5)

        def bank(start):
            return {
                "scores": rng.random((3, 50, 8)),
                "costs": rng.random((50, 8)),
                "resets": np.arange(start, start + 50),
            }

        a, b = bank(0), bank(60)
        with self.assertRaises(ValueError):
            audit(a, a)
        c, curves, d = audit(a, b)
        self.assertEqual((len(c), len(curves), len(d)), (6, 30, 150))
        _, _, other = audit(a, dict(b, costs=1 - b["costs"]))
        for field in ["choice", "keep_disagreement", "keep_gap"]:
            np.testing.assert_array_equal(d[field], other[field])


if __name__ == "__main__":
    unittest.main()
