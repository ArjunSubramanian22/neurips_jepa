import unittest
import torch
from icml27.random_control import random_split

class RandomControlTest(unittest.TestCase):
    def test_geometry_and_reproducibility(self):
        z = torch.randn(8, 2, 12, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
        c = z.mean(1, keepdim=True).expand_as(z)
        t = z - c
        a, b = random_split(c, t, torch.Generator().manual_seed(3))
        a2, b2 = random_split(c, t, torch.Generator().manual_seed(3))
        torch.testing.assert_close(a + b, z, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(a.flatten(1).norm(dim=1), c.flatten(1).norm(dim=1))
        torch.testing.assert_close(b.flatten(1).norm(dim=1), t.flatten(1).norm(dim=1))
        torch.testing.assert_close((a * b).flatten(1).sum(1), torch.zeros(8, dtype=z.dtype), atol=1e-12, rtol=0)
        torch.testing.assert_close(a, a2, atol=0, rtol=0)
        torch.testing.assert_close(b, b2, atol=0, rtol=0)
        a3, _ = random_split(c, t, torch.Generator().manual_seed(4))
        self.assertFalse(torch.equal(a, a3))

    def test_zero_and_invalid(self):
        z = torch.zeros(3, 2, 4)
        a, b = random_split(z, z, torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(a, z) and torch.equal(b, z))
        with self.assertRaises(ValueError):
            random_split(torch.ones_like(z), torch.ones_like(z), torch.Generator().manual_seed(1))
        with self.assertRaises(ValueError):
            random_split(z, z[:, :, :2], torch.Generator().manual_seed(1))

if __name__ == "__main__":
    unittest.main()
