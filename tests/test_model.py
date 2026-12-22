"""Sanity checks for the AC-JEPA encoder, predictor, EMA target, and VICReg loss."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DataConfig, ModelConfig
from src.dataset import generate_dummy_batch
from src.losses import (
    VICRegLoss,
    covariance_loss,
    invariance_loss,
    prediction_objective,
    variance_loss,
    vicreg_loss,
)
from src.models.ac_jepa import ACJEPA, ActionPredictor, ResNetEncoder, VisionTransformerEncoder
from src.models.pixel_ae import PixelSpaceAutoencoder


def _tiny_cfg(**overrides: object) -> ModelConfig:
    payload: dict[str, object] = {
        "in_channels": 3,
        "img_size": 32,
        "patch_size": 8,
        "embed_dim": 64,
        "encoder_depth": 2,
        "encoder_num_heads": 4,
        "mlp_ratio": 2.0,
        "action_dim": 4,
        "action_embed_dim": 32,
        "predictor_embed_dim": 64,
        "predictor_depth": 2,
        "predictor_num_heads": 4,
        "latent_dim": 0,
        "ema_momentum": 0.996,
        "dropout": 0.0,
        "drop_path": 0.0,
        "backbone": "vit",
        "fuse_mode": "concat",
    }
    payload.update(overrides)
    return ModelConfig(**payload)  # type: ignore[arg-type]


def _dummy_batch(
    batch_size: int = 4, cfg: ModelConfig | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    cfg = cfg if cfg is not None else _tiny_cfg()
    x_t = torch.randn(batch_size, cfg.in_channels, cfg.img_size, cfg.img_size)
    a_t = torch.randn(batch_size, cfg.action_dim)
    x_tp1 = torch.randn(batch_size, cfg.in_channels, cfg.img_size, cfg.img_size)
    return x_t, a_t, x_tp1


def _named_params_require_grad(module: torch.nn.Module, enabled: bool) -> None:
    for name, param in module.named_parameters():
        if param.requires_grad is not enabled:
            raise AssertionError(
                f"{name}: requires_grad={param.requires_grad}, expected {enabled}."
            )


class VICRegLossTests(unittest.TestCase):
    def test_invariance_zero_when_equal(self) -> None:
        z = torch.randn(16, 8)
        self.assertEqual(invariance_loss(z, z).item(), 0.0)

    def test_variance_hinge_penalizes_collapse(self) -> None:
        collapsed = torch.ones(32, 8)
        spread = torch.randn(32, 8) * 3.0
        self.assertGreater(variance_loss(collapsed).item(), 0.9)
        self.assertEqual(variance_loss(spread).item(), 0.0)

    def test_covariance_penalizes_duplicate_features(self) -> None:
        torch.manual_seed(0)
        independent = torch.randn(128, 8)
        duplicated = independent[:, :1].expand(-1, 8).contiguous()
        self.assertGreater(covariance_loss(duplicated).item(), covariance_loss(independent).item())
        self.assertGreaterEqual(covariance_loss(independent).item(), 0.0)

    def test_vicreg_weighted_sum_and_stopgrad_target(self) -> None:
        z_hat = torch.randn(8, 16, requires_grad=True)
        z_target = torch.randn(8, 16, requires_grad=True)
        loss, terms = vicreg_loss(z_hat, z_target.detach(), sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0)
        expected = 25.0 * terms["invariance"] + 25.0 * terms["variance"] + 1.0 * terms["covariance"]
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertIsNotNone(z_hat.grad)
        self.assertIsNone(z_target.grad)

    def test_criterion_module_matches_functional(self) -> None:
        torch.manual_seed(1)
        z_hat = torch.randn(6, 10)
        z_target = torch.randn(6, 10)
        criterion = VICRegLoss(sim_coeff=2.0, std_coeff=3.0, cov_coeff=4.0)
        loss_mod, _ = criterion(z_hat, z_target)
        loss_fn, _ = vicreg_loss(z_hat, z_target, sim_coeff=2.0, std_coeff=3.0, cov_coeff=4.0)
        self.assertTrue(torch.allclose(loss_mod, loss_fn))

    def test_vicreg_no_cov_drops_covariance_from_gradient(self) -> None:
        torch.manual_seed(0)
        z_hat = torch.randn(8, 16, requires_grad=True)
        z_target = torch.randn(8, 16)
        loss, terms = prediction_objective(z_hat, z_target, loss_type="vicreg_no_cov")
        expected = 25.0 * terms["invariance"] + 25.0 * terms["variance"]
        self.assertTrue(torch.allclose(loss, expected))
        full, _ = prediction_objective(z_hat, z_target, loss_type="vicreg")
        self.assertFalse(torch.allclose(loss, full))

    def test_mse_is_invariance_only(self) -> None:
        torch.manual_seed(0)
        z_hat = torch.randn(8, 16, requires_grad=True)
        z_target = torch.randn(8, 16)
        mse_loss, mse_terms = prediction_objective(z_hat, z_target, loss_type="mse")
        self.assertTrue(torch.allclose(mse_loss, mse_terms["invariance"]))
        vic_loss, vic_terms = prediction_objective(z_hat, z_target, loss_type="vicreg")
        expected = (
            25.0 * vic_terms["invariance"]
            + 25.0 * vic_terms["variance"]
            + 1.0 * vic_terms["covariance"]
        )
        self.assertTrue(torch.allclose(vic_loss, expected))
        self.assertFalse(torch.allclose(mse_loss, vic_loss))

    def test_variance_hinge_is_relu_one_minus_std(self) -> None:
        torch.manual_seed(0)
        z = torch.zeros(16, 4)
        z[:, 0] = torch.linspace(-2.0, 2.0, 16)
        hinge = variance_loss(z, gamma=1.0)
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        expected = torch.relu(1.0 - std).mean()
        self.assertTrue(torch.allclose(hinge, expected))
        collapsed = torch.ones(16, 8)
        self.assertGreater(float(variance_loss(collapsed).item()), 0.9)

    def test_variance_hinge_is_zero_for_a_single_sample(self) -> None:
        single = torch.ones(1, 4)
        hinge = variance_loss(single)
        self.assertEqual(tuple(hinge.shape), ())
        self.assertTrue(torch.isfinite(hinge))
        self.assertEqual(float(hinge), 0.0)


class PixelSpaceAutoencoderTests(unittest.TestCase):
    def test_decode_and_rollout_shapes(self) -> None:
        cfg = _tiny_cfg()
        model = PixelSpaceAutoencoder(cfg)
        x_t, a_t, x_tp1 = _dummy_batch(4, cfg)
        out = model(x_t, a_t, x_tp1)
        recon = model.decode(out.z_hat_tp1)
        self.assertEqual(tuple(recon.shape), tuple(x_t.shape))
        actions = torch.randn(4, 5, cfg.action_dim)
        rolled = model.rollout(out.z_t, actions)
        self.assertEqual(tuple(rolled.shape), (4, 5, cfg.effective_latent_dim))

    def test_decoder_receives_gradients(self) -> None:
        cfg = _tiny_cfg()
        model = PixelSpaceAutoencoder(cfg)
        model.train()
        x_t, a_t, x_tp1 = _dummy_batch(4, cfg)
        z_t = model.encode(x_t)
        z_hat = model.predictor(z_t, a_t)
        loss = torch.nn.functional.mse_loss(model.decode(z_hat), x_tp1)
        loss.backward()
        decoder_grads = [p.grad for p in model.decoder.parameters()]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in decoder_grads))
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))


class ACJEPAModelTests(unittest.TestCase):
    def test_vit_forward_shapes(self) -> None:
        cfg = _tiny_cfg(backbone="vit")
        model = ACJEPA(cfg)
        x_t, a_t, x_tp1 = _dummy_batch(4, cfg)
        out = model(x_t, a_t, x_tp1)
        dim = cfg.effective_latent_dim
        self.assertEqual(tuple(out.z_t.shape), (4, dim))
        self.assertEqual(tuple(out.z_hat_tp1.shape), (4, dim))
        assert out.z_tp1 is not None
        self.assertEqual(tuple(out.z_tp1.shape), (4, dim))
        self.assertIsInstance(model.encoder, VisionTransformerEncoder)

    def test_resnet_forward_shapes(self) -> None:
        cfg = _tiny_cfg(backbone="cnn")
        model = ACJEPA(cfg)
        x_t, a_t, x_tp1 = _dummy_batch(4, cfg)
        out = model(x_t, a_t, x_tp1)
        dim = cfg.effective_latent_dim
        self.assertEqual(tuple(out.z_hat_tp1.shape), (4, dim))
        self.assertIsInstance(model.encoder, ResNetEncoder)
        self.assertIsInstance(model.target_encoder, ResNetEncoder)

    def test_predictor_fuse_modes(self) -> None:
        x_t, a_t, x_tp1 = _dummy_batch(3, _tiny_cfg())
        for fuse in ("concat", "film", "gate", "cross_attn", "token"):
            model = ACJEPA(_tiny_cfg(fuse_mode=fuse))
            out = model(x_t, a_t, x_tp1)
            self.assertEqual(tuple(out.z_hat_tp1.shape), (3, 64), msg=fuse)
            self.assertIsInstance(model.predictor, ActionPredictor)

    def test_target_matches_online_at_init(self) -> None:
        model = ACJEPA(_tiny_cfg())
        for online, target in zip(
            model.encoder.parameters(), model.target_encoder.parameters(), strict=True
        ):
            self.assertTrue(torch.equal(online, target))
            self.assertFalse(target.requires_grad)

    def test_gradients_skip_target_and_flow_online(self) -> None:
        cfg = _tiny_cfg()
        model = ACJEPA(cfg)
        model.train()
        x_t, a_t, x_tp1 = _dummy_batch(8, cfg)
        out = model(x_t, a_t, x_tp1)
        assert out.z_tp1 is not None
        self.assertTrue(out.z_t.requires_grad)
        self.assertTrue(out.z_hat_tp1.requires_grad)
        self.assertFalse(out.z_tp1.requires_grad)

        loss, _ = vicreg_loss(out.z_hat_tp1, out.z_tp1)
        loss.backward()

        _named_params_require_grad(model.target_encoder, enabled=False)
        for name, param in model.target_encoder.named_parameters():
            self.assertIsNone(param.grad, msg=name)

        online_grads = [p.grad for p in model.encoder.parameters() if p.requires_grad]
        pred_grads = [p.grad for p in model.predictor.parameters() if p.requires_grad]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in online_grads))
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in pred_grads))
        self.assertTrue(all(g is not None for g in online_grads))
        self.assertTrue(all(g is not None for g in pred_grads))

    def test_ema_update_follows_momentum_rule(self) -> None:
        tau = 0.996
        model = ACJEPA(_tiny_cfg(ema_momentum=tau))
        with torch.no_grad():
            for param in model.encoder.parameters():
                param.add_(0.25)
        online_after = [p.detach().clone() for p in model.encoder.parameters()]
        target_before = [p.detach().clone() for p in model.target_encoder.parameters()]
        model.update_target_encoder()
        for online, before, after in zip(
            online_after, target_before, model.target_encoder.parameters(), strict=True
        ):
            expected = tau * before + (1.0 - tau) * online
            self.assertTrue(torch.allclose(after, expected, atol=1e-6, rtol=1e-5))

    def test_optimizer_step_does_not_move_target(self) -> None:
        cfg = _tiny_cfg()
        model = ACJEPA(cfg)
        model.train()
        opt = torch.optim.AdamW(list(model.trainable_parameters()), lr=1e-2)
        x_t, a_t, x_tp1 = _dummy_batch(8, cfg)
        out = model(x_t, a_t, x_tp1)
        assert out.z_tp1 is not None
        loss, _ = vicreg_loss(out.z_hat_tp1, out.z_tp1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        target_before = [p.detach().clone() for p in model.target_encoder.parameters()]
        opt.step()
        for before, after in zip(target_before, model.target_encoder.parameters(), strict=True):
            self.assertTrue(torch.equal(before, after))

    def test_target_encoder_stays_in_eval(self) -> None:
        model = ACJEPA(_tiny_cfg(backbone="cnn"))
        model.train()
        self.assertTrue(model.encoder.training)
        self.assertTrue(model.predictor.training)
        self.assertFalse(model.target_encoder.training)
        model.eval()
        self.assertFalse(model.target_encoder.training)

    def test_forward_without_future_frame(self) -> None:
        cfg = _tiny_cfg()
        model = ACJEPA(cfg)
        x_t, a_t, _ = _dummy_batch(2, cfg)
        out = model(x_t, a_t)
        self.assertIsNone(out.z_tp1)
        self.assertEqual(tuple(out.z_hat_tp1.shape), (2, cfg.effective_latent_dim))

    def test_forward_on_synthetic_dataset_batch(self) -> None:
        data_cfg = DataConfig(
            n_episodes=4,
            episode_length=3,
            img_size=32,
            n_grid=4,
            action_dim=4,
            in_channels=3,
            seed=0,
            val_fraction=0.0,
        )
        x_t, a_t, x_tp1 = generate_dummy_batch(4, data_cfg)
        model = ACJEPA(_tiny_cfg())
        out = model(x_t, a_t, x_tp1)
        loss, terms = vicreg_loss(out.z_hat_tp1, out.z_tp1)
        self.assertEqual(tuple(x_t.shape), (4, 3, 32, 32))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(terms["invariance"]))
        self.assertGreaterEqual(terms["variance"].item(), 0.0)
        self.assertGreaterEqual(terms["covariance"].item(), 0.0)


class NoActionPredictorTests(unittest.TestCase):
    def test_unconditional_predictor_ignores_action(self) -> None:
        cfg = _tiny_cfg(condition_on_action=False)
        model = ACJEPA(cfg)
        x_t, a_t, _ = _dummy_batch(4, cfg)
        z_t = model.encode(x_t)
        z_a = model.predictor(z_t, a_t)
        z_b = model.predictor(z_t, torch.randn_like(a_t))
        self.assertTrue(torch.allclose(z_a, z_b, atol=1e-5))
        self.assertFalse(model.predictor.condition_on_action)


class ParticleGNNTests(unittest.TestCase):
    def test_reuses_edge_list_and_predicts_next_positions(self) -> None:
        from src.dataset import _edge_list
        from src.models.particle_gnn import ParticleGraphWorldModel

        data = DataConfig(
            n_grid=4,
            spatial_dims=2,
            n_episodes=2,
            episode_length=4,
            img_size=32,
            action_dim=4,
            in_channels=3,
        )
        model = ParticleGraphWorldModel(_tiny_cfg(), data, hidden_dim=32, message_steps=2)
        edges = _edge_list(4, 2)
        self.assertEqual(int(model.edge_src.numel()), int(edges.shape[0]) * 2)
        batch, particles, dims = 3, data.n_particles, 2
        pos = torch.rand(batch, particles, dims)
        vel = torch.zeros(batch, particles, dims)
        act = torch.rand(batch, 4)
        pred_pos, pred_vel, latent = model.step(pos, vel, act)
        self.assertEqual(tuple(pred_pos.shape), (batch, particles, dims))
        self.assertEqual(tuple(pred_vel.shape), (batch, particles, dims))
        self.assertEqual(tuple(latent.shape), (batch, model.latent_dim))
        z_hat, z_tgt = model.rollout_from_particles(
            pos.unsqueeze(1).expand(batch, 3, particles, dims).contiguous(),
            vel.unsqueeze(1).expand(batch, 3, particles, dims).contiguous(),
            act.unsqueeze(1).expand(batch, 2, 4).contiguous(),
            k_max=2,
            batch_size=2,
        )
        self.assertEqual(tuple(z_hat.shape), (batch, 2, 64))
        self.assertEqual(tuple(z_tgt.shape), (batch, 2, 64))


if __name__ == "__main__":
    unittest.main()
