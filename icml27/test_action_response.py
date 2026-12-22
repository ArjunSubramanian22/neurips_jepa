import unittest
import torch
from icml27.action_response import interaction, matched_direction

class ActionResponseTest(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([[1., 2.], [3., -1.]], dtype=torch.float64)
        self.u = torch.tensor([[.5, -.25], [1., 2.]], dtype=torch.float64)
        self.a = torch.tensor([[[1.], [2.]], [[0.], [3.]]], dtype=torch.float64)
        self.b = torch.tensor([[[0.], [4.]], [[2.], [1.]]], dtype=torch.float64)

    def test_additive_null_and_bilinear_value(self):
        z, u, a, b = self.z, self.u, self.a, self.b
        additive = lambda x, act: x[:, None, :] + act
        bilinear = lambda x, act: x[:, None, :] * (1 + act)
        torch.testing.assert_close(interaction(additive, z, u, a, b), torch.zeros(2, 2, 2, dtype=z.dtype))
        got = interaction(bilinear, z, u, a, b)
        torch.testing.assert_close(got, u[:, None, :] * (a - b))
        torch.testing.assert_close(interaction(bilinear, z, u, b, a), -got)
        torch.testing.assert_close(interaction(bilinear, z, u, a, a), torch.zeros_like(got))
        torch.testing.assert_close(interaction(bilinear, z, torch.zeros_like(u), a, b), torch.zeros_like(got))

    def test_matched_direction(self):
        u = torch.cat((self.u, torch.zeros(1, 2, dtype=self.u.dtype)))
        x = matched_direction(u, torch.Generator().manual_seed(17))
        y = matched_direction(u, torch.Generator().manual_seed(17))
        torch.testing.assert_close(x, y)
        torch.testing.assert_close(x.norm(dim=1), u.norm(dim=1))
        self.assertTrue(torch.isfinite(x).all())
        with self.assertRaises(ValueError):
            matched_direction(torch.tensor([[float("nan"), 0.]]), torch.Generator())

    def test_invalid_shape(self):
        with self.assertRaises(ValueError):
            interaction(lambda x, a: x, self.z, self.u[:1], self.a, self.b)

if __name__ == "__main__":
    unittest.main()
