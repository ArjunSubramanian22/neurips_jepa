"""Effective gradients for the VICReg term ablation. No training."""

from __future__ import annotations

import unittest

import torch

from src.losses import INCLUDED_COMPONENTS, component_gradient_norms, prediction_objective


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    base = torch.linspace(-0.15, 0.15, 32).unsqueeze(1)
    noise = torch.randn(32, 8, generator=generator) * 0.02
    online = (base + noise).requires_grad_(True)
    target = (online.detach() + 0.25).detach()
    return online, target


class LossComponentGradientTests(unittest.TestCase):
    def test_each_included_term_has_a_gradient_and_excluded_terms_do_not_enter_the_sum(self) -> None:
        online, target = _batch()
        for loss_type, included in INCLUDED_COMPONENTS.items():
            report = component_gradient_norms(online, target, loss_type)
            self.assertTrue(report["matches_loss"], loss_type)
            self.assertFalse(report["target_receives_grad"])
            for name in ("invariance", "variance", "covariance"):
                self.assertEqual(report[f"{name}_included"], name in included)
                if name in included:
                    self.assertGreater(float(report[f"{name}_grad_norm"]), 1e-6, f"{loss_type} {name}")
            loss, terms = prediction_objective(online, target.detach(), loss_type=loss_type)
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(tuple(terms["invariance"].shape), ())

    def test_unweighted_mse_is_not_the_weighted_invariance_term(self) -> None:
        online, target = _batch()
        mse, _ = prediction_objective(online, target, loss_type="mse", sim_coeff=25.0)
        weighted, _ = prediction_objective(online, target, loss_type="vicreg_inv", sim_coeff=25.0)
        self.assertTrue(torch.allclose(weighted, 25.0 * mse))

    def test_inactive_variance_hinge_has_zero_gradient(self) -> None:
        online = (torch.randn(64, 8) * 3.0).requires_grad_(True)
        target = torch.randn(64, 8)
        report = component_gradient_norms(online, target, "vicreg")
        self.assertEqual(report["variance_grad_norm"], 0.0)
        self.assertTrue(report["variance_included"])
        self.assertGreater(float(report["invariance_grad_norm"]), 0.0)


if __name__ == "__main__":
    unittest.main()
