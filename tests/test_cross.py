import unittest

import torch

from icml27.cross_policy import center, proxy
from icml27.predict_harm import local_scores


class Cross(unittest.TestCase):
    def test_affine(self):
        torch.manual_seed(5)
        z = torch.randn(10, 2, 4, dtype=torch.double)
        x = torch.randn_like(z)
        base, actual, stats = local_scores(lambda t, u: t * 2 + u, z, x, z)
        torch.testing.assert_close(base[:, 1] - base[:, 0], actual[:, 1] - actual[:, 0])
        torch.testing.assert_close(
            stats["derivative"], torch.zeros(10, dtype=torch.double)
        )

    def test_nonlinear(self):
        z = torch.tensor([[[1.0], [2.0]]], dtype=torch.double)
        x = z + 1.0
        _, _, stats = local_scores(lambda t, u: t**2, z, x, z)
        self.assertAlmostEqual(stats["derivative"].item(), 12.0)
        self.assertAlmostEqual(stats["secant"].item(), 12.0)

    def test_reordering(self):
        z = torch.randn(6, 24, 4, dtype=torch.double)
        p = torch.randperm(24)
        d = torch.randn(6, 1, 4, dtype=torch.double)
        a, b, s = proxy(torch.sin, z, d)
        aa, bb, ss = proxy(torch.sin, z[:, p], d)
        torch.testing.assert_close(s, ss)
        torch.testing.assert_close(b[:, p], bb)
        torch.testing.assert_close(a[:, p], aa)
        torch.testing.assert_close(center(z + d), center(z))
