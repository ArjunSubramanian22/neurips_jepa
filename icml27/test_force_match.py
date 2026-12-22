import unittest
import numpy as np
from icml27.force_match import credit, force_score

class ForceMatchTest(unittest.TestCase):
    def test_direction_label_swap_and_tie(self):
        x = np.zeros((1, 4, 3, 5, 5))
        x[0, 2, 0, 2, 3] = 255
        x[0, 3, 0, 2, 1] = 255
        a = np.zeros((1, 2, 5, 4))
        a[0, 0, :, 2] = 1
        a[0, 1, :, 2] = -1
        self.assertEqual(credit(force_score(x, a))[0], 1)
        self.assertEqual(credit(force_score(x[:, [0, 1, 3, 2]], a))[0], 0)
        self.assertEqual(credit(force_score(x, a[:, ::-1]))[0], 0)
        self.assertEqual(credit(force_score(x, np.zeros_like(a)))[0], 0.5)
    def test_invalid(self):
        with self.assertRaises(ValueError):
            force_score(np.zeros((1, 4, 3, 5, 5)), np.zeros((1, 2, 5, 4)))
        with self.assertRaises(ValueError):
            credit([np.nan])
if __name__ == "__main__":
    unittest.main()
