import unittest
import torch
from icml27.identity_null import random_split
from icml27.visual import metrics

class IdentityNullTest(unittest.TestCase):
    def test_exchange_geometry_and_mse(self):
        g = torch.Generator().manual_seed(41)
        truth = torch.randn(3, 2, 5, generator=g, dtype=torch.float64)
        error = torch.randn(3, 2, 5, generator=g, dtype=torch.float64)
        center = error.mean(1, keepdim=True).expand_as(error)
        contrast = error - center
        rc, rt = random_split(center, contrast, g)
        mid = truth - error
        delta = lambda x: x[:, 1] - x[:, 0]
        torch.testing.assert_close(delta(mid + center), delta(mid))
        torch.testing.assert_close(delta(mid + contrast), delta(truth))
        norm = lambda x: x.flatten(1).norm(dim=1).view(-1, 1, 1)
        radius = torch.minimum(norm(center), norm(contrast))
        for fixed, random in ((center, rc), (contrast, rt)):
            for scale in (torch.ones_like(radius), radius / norm(fixed)):
                a = metrics(mid + scale * fixed, truth)["mse"]
                b = metrics(mid + scale * random, truth)["mse"]
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)

if __name__ == "__main__":
    unittest.main()
