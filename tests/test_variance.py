import unittest

import numpy as np
import torch

from icml27.variance_goals import position
from icml27.variance_transfer import Dynamics, score
from src.losses import variance_loss


class VarianceTests(unittest.TestCase):
    def test_floor(self):
        x = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(variance_loss(x).item(), 0.495, places=6)
        self.assertEqual(variance_loss(x, gamma=x.std(0)).item(), 0.0)

    def test_acrobot_links(self):
        a = np.array([[1, 0, 1, 0], [1, 0, -1, 0], [0, 1, 1, 0]])
        np.testing.assert_allclose(position("acro", a), [[0, -2], [0, 0], [2, 0]])

    def test_recurrent_prefix(self):
        torch.manual_seed(91)
        model = Dynamics("gru", 2).eval()
        z = torch.randn(6, 7, 48)
        a = torch.randn(6, 2)
        orig, h = model(z[:, :3], a)
        seq = model(torch.cat([z[:, :3], orig[:, -1:]], 1), a)[0]
        torch.testing.assert_close(model(orig[:, -1:], a, h)[0], seq[:, -1:])
        d = score(model, z, a, np.arange(3))
        z[:, 4:6] += 100.0
        other = score(model, z, a, np.arange(3))
        np.testing.assert_array_equal(d.harm, other.harm)

    def test_affine_null(self):
        def step(x, a, h=None):
            return 2 * x + a[:, None, :], None

        z = torch.randn(6, 7, 48, dtype=torch.double)
        data = score(step, z, torch.randn(6, 48, dtype=torch.double), np.arange(3))
        np.testing.assert_allclose(data.harm, 0, atol=1e-10)
