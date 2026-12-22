"""Training entry point must keep explicit data-pipeline flags."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import DataConfig, ExperimentConfig, ModelConfig
from src.train import apply_dataset_path


class ApplyDatasetPathTests(unittest.TestCase):
    def test_explicit_augment_and_normalization_flags_survive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / "observations.npy", np.zeros((4, 4, 3, 8, 8), dtype=np.uint8))
            np.save(root / "actions.npy", np.zeros((4, 3, 2), dtype=np.float32))
            cfg = ExperimentConfig(
                model=ModelConfig(action_dim=2),
                data=DataConfig(
                    dataset_path=str(root),
                    img_size=64,
                    in_channels=3,
                    action_dim=2,
                    augment=False,
                    normalize_actions=False,
                )
            )
            updated = apply_dataset_path(cfg, str(root), num_workers=0)
        self.assertFalse(updated.data.augment)
        self.assertFalse(updated.data.normalize_actions)
        self.assertEqual(updated.data.n_episodes, 4)
        self.assertEqual(updated.data.episode_length, 4)
        self.assertEqual(updated.model.action_dim, 2)
        self.assertEqual(updated.training.num_workers, 0)


if __name__ == "__main__":
    unittest.main()
