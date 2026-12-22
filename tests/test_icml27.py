import json
import unittest
from pathlib import Path

import numpy as np
import torch

from icml27.statistics import crossed
from icml27.visual import OUT, metrics


class Audit(unittest.TestCase):
    def test_angular_and_radial_repairs(self):
        from icml27.geometry import repairs

        gen = torch.Generator().manual_seed(2027)
        x, y = [
            torch.randn(18, 2, 14, generator=gen, dtype=torch.double) for _ in range(2)
        ]
        r = repairs(x, y)
        for v in r.values():
            torch.testing.assert_close(v.mean(1), x.mean(1))
        torch.testing.assert_close(
            metrics(r["direction"], x)["ratio"], torch.ones(18, dtype=torch.double)
        )
        torch.testing.assert_close(
            metrics(r["direction"], y)["cos"], torch.ones(18, dtype=torch.double)
        )
        torch.testing.assert_close(
            metrics(r["length"], y)["ratio"], torch.ones(18, dtype=torch.double)
        )
        torch.testing.assert_close(
            metrics(r["length"], x)["cos"], torch.ones(18, dtype=torch.double)
        )
        torch.testing.assert_close(
            (r["angle_partial"] - x).flatten(1).norm(dim=1),
            (r["length_partial"] - x).flatten(1).norm(dim=1),
        )

    def test_directions_and_nulls(self):
        a = torch.zeros(5, 2, 2)
        b = a.clone()
        a[:, 1] = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, 0], [1, 0]])
        b[:4, 1, 0] = 1
        s = metrics(a, b)
        np.testing.assert_allclose(s["cos"], [1, 0, -1, np.nan, np.nan], equal_nan=True)
        np.testing.assert_allclose(s["nve"], [0, 2, 4, 1, np.nan], equal_nan=True)
        self.assertEqual(s["ratio"][3], 0)

    def test_assignment_identity(self):
        gen = torch.Generator().manual_seed(8)
        x, y = [
            torch.randn(80, 2, 18, generator=gen, dtype=torch.double) for _ in range(2)
        ]
        m = metrics(x, y)
        diff = (x - y.flip(1)).square().sum((1, 2)) - (x - y).square().sum((1, 2))
        torch.testing.assert_close(
            diff, 2 * m["cos"] * m["pred_norm"] * m["target_norm"]
        )
        torch.testing.assert_close(
            m["nve"], 1 + m["ratio"] ** 2 - 2 * m["cos"] * m["ratio"]
        )

    def test_deadline(self):
        # Exact minimizer of effort among plans satisfying terminal x=1.
        for policy, expected in [("fixed", 1 - (5 / 6) ** 6), ("remaining", 1.0)]:
            x = 0
            for k in range(6):
                x += (1 - x) / (6 if policy == "fixed" else 6 - k)
            self.assertAlmostEqual(x, expected)
            self.assertEqual(abs(1 - x) <= 0.25, policy == "remaining")

    def test_crossed(self):
        self.assertEqual(crossed(np.ones((9, 3))), [1, 1, 1])

    @unittest.skipUnless((OUT / "oracle").exists(), "requires validation replays")
    def test_planning_integrity(self):
        rows = [json.loads(p.read_text()) for p in (OUT / "oracle").glob("*.json")]
        self.assertEqual(len(rows), 80)
        for r in rows:
            self.assertIn(r["seed"], range(110, 114))
            self.assertEqual(
                r["success"], r["final_distance"] <= 0.25 * r["initial_distance"]
            )
            for i, t in enumerate(r["trace"]):
                self.assertEqual(t["horizon"], 6 if r["mode"] == "fixed" else 6 - i)
                np.testing.assert_allclose(t["sequence"][0], r["actions"][i])

    @unittest.skipUnless(
        Path("outputs/icml27/push_evaluation.npz").exists(),
        "requires generated RGB data",
    )
    def test_pairs(self):
        for env in ("push", "pend_clean"):
            seen = set()
            for split in ("train", "pilot", "evaluation"):
                d = np.load(f"outputs/icml27/{env}_{split}.npz")
                self.assertFalse(seen.intersection(d["seed"]))
                seen.update(d["seed"])
                self.assertFalse(d["end"].any())
                if split != "train":
                    self.assertTrue(np.all(d["x"][:, :, 0] == d["x"][:, :1, 0]))
                    np.testing.assert_allclose(d["u"][:, ::2], -d["u"][:, 1::2])
