import unittest
import torch
from icml27.goal_choice import choice_credit

class GoalChoiceTest(unittest.TestCase):
    def test_perfect_reverse_and_tie(self):
        goal = torch.tensor([[[0.0], [2.0]]])
        perfect, _ = choice_credit(goal, goal)
        reverse, _ = choice_credit(goal.flip(1), goal)
        tied, _ = choice_credit(torch.ones_like(goal), goal)
        torch.testing.assert_close(perfect, torch.ones_like(perfect))
        torch.testing.assert_close(reverse, torch.zeros_like(reverse))
        torch.testing.assert_close(tied, torch.full_like(tied, 0.5))

    def test_swap_and_invalid(self):
        pred = torch.tensor([[[0.3, 1.0], [1.1, 0.0]]])
        goal = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])
        a, _ = choice_credit(pred, goal)
        b, _ = choice_credit(pred.flip(1), goal.flip(1))
        torch.testing.assert_close(a.flip(1), b)
        with self.assertRaises(ValueError):
            choice_credit(pred[:, :1], goal)
        with self.assertRaises(ValueError):
            choice_credit(torch.full_like(pred, float("nan")), goal)

if __name__ == "__main__":
    unittest.main()
