import unittest
import numpy as np
from icml27.contact_advection import score, credit

class ContactAdvectionTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[0:21, 0:21]
        rho = 200 * np.exp(-((x - 10)**2 + (y - 10)**2) / 25)
        self.f = np.zeros((1, 4, 3, 21, 21))
        self.f[0, 1, 0] = rho
        self.f[0, 2, 0] = np.roll(rho, 1, axis=1)
        self.f[0, 3, 0] = rho
        self.a = np.zeros((1, 2, 5, 4))
        self.a[:, :, :, :2] = 0.5
        self.a[:, 0, :, 2] = 1

    def test_sign_and_swaps(self):
        s = score(self.f, self.a)
        self.assertGreater(s[0], 0)
        np.testing.assert_allclose(score(self.f, self.a[:, ::-1]), -s)
        f = self.f.copy()
        f[:, [2, 3]] = f[:, [3, 2]]
        np.testing.assert_allclose(score(f, self.a), -s)
        np.testing.assert_allclose(score(f, self.a[:, ::-1]), s)
        self.assertEqual(credit(s)[0], 1)

    def test_ties_and_invalid(self):
        a = self.a.copy()
        a[:, 1] = a[:, 0]
        self.assertEqual(credit(score(self.f, a))[0], 0.5)
        f = self.f.copy()
        f[:, 2] = f[:, 3]
        self.assertEqual(credit(score(f, self.a))[0], 0.5)
        with self.assertRaises(ValueError):
            score(self.f, self.a[:, :, :4])
        with self.assertRaises(ValueError):
            score(np.zeros_like(self.f), self.a)
        a[0, 0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            score(self.f, a)

if __name__ == '__main__':
    unittest.main()
