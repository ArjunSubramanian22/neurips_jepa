"""Evaluation-time context corruptions. Targets are never modified.

Masks and noise are disease-agnostic. Fill values and noise scales use
training-side context statistics from the same held-out fold (train split only).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

Kind = Literal["clean", "temporal_mask", "channel_drop", "noise"]

CATASTROPHIC_NMSE_RATIO = 2.0
NOISE_LOW_SCALE = 0.25
NOISE_MEDIUM_SCALE = 1.0
FILL_USES_TRAIN_CHANNEL_MEAN = True


@dataclass(frozen=True)
class Condition:
    name: str
    kind: Kind
    fraction: float | None = None
    noise_scale: float | None = None


CONDITIONS: tuple[Condition, ...] = (
    Condition("CLEAN", "clean"),
    Condition("TEMPORAL_MASK_25", "temporal_mask", fraction=0.25),
    Condition("TEMPORAL_MASK_50", "temporal_mask", fraction=0.50),
    Condition("TEMPORAL_MASK_75", "temporal_mask", fraction=0.75),
    Condition("CHANNEL_DROP_25", "channel_drop", fraction=0.25),
    Condition("CHANNEL_DROP_50", "channel_drop", fraction=0.50),
    Condition("CHANNEL_DROP_75", "channel_drop", fraction=0.75),
    Condition("RANDOM_NOISE_LOW", "noise", noise_scale=NOISE_LOW_SCALE),
    Condition("RANDOM_NOISE_MEDIUM", "noise", noise_scale=NOISE_MEDIUM_SCALE),
)

CONDITION_BY_NAME = {c.name: c for c in CONDITIONS}


def condition_code(name: str) -> int:
    return int.from_bytes(hashlib.blake2s(name.encode("utf-8"), digest_size=4).digest(), "little")


def condition_rng(base_seed: int, fold: int, condition: str) -> np.random.Generator:
    """Independent stream per (seed, fold, condition). Window order must be window_id-sorted."""
    ss = np.random.SeedSequence([int(base_seed), int(fold) + 1, condition_code(condition)])
    return np.random.default_rng(ss)


def n_channel_drop(n_channels: int, fraction: float) -> int | None:
    """Dropped channel count, or None if the percentage is not meaningful."""
    n_channels = int(n_channels)
    n_keep = int(round(n_channels * (1.0 - float(fraction))))
    n_drop = n_channels - n_keep
    if n_drop < 1 or n_drop >= n_channels:
        return None
    return n_drop


def block_length(n_time: int, fraction: float) -> int:
    length = int(round(int(n_time) * float(fraction)))
    return int(min(n_time, max(0, length)))


@dataclass(frozen=True)
class TrainContextStats:
    """Per-channel moments of scaled train-split context. Never fitted on test."""

    channel_mean: np.ndarray
    channel_std: np.ndarray
    n_windows: int
    n_time: int
    n_channels: int

    def fill_value(self) -> np.ndarray:
        return np.asarray(self.channel_mean, dtype=np.float32)


def fit_train_context_stats(context_train: np.ndarray) -> TrainContextStats:
    x = np.asarray(context_train, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected (N, T, C) train context, got {x.shape}")
    n, t, c = x.shape
    flat = x.reshape(-1, c)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0, ddof=0)
    std = np.maximum(std, 1e-8)
    return TrainContextStats(
        channel_mean=mean.astype(np.float32),
        channel_std=std.astype(np.float32),
        n_windows=int(n),
        n_time=int(t),
        n_channels=int(c),
    )


def apply_temporal_block_mask(
    context: np.ndarray,
    *,
    fraction: float,
    rng: np.random.Generator,
    fill: np.ndarray,
) -> np.ndarray:
    """Zero (fill) one contiguous time block per window. Same length for every example."""
    x = np.asarray(context, dtype=np.float32)
    n, t, c = x.shape
    length = block_length(t, fraction)
    out = np.array(x, copy=True, dtype=np.float32)
    if length <= 0:
        return out
    fill_v = np.asarray(fill, dtype=np.float32).reshape(1, 1, c)
    max_start = t - length
    starts = rng.integers(0, max_start + 1, size=n, dtype=np.int32)
    time = np.arange(t, dtype=np.int32)[None, :]
    mask = (time >= starts[:, None]) & (time < starts[:, None] + length)
    return np.where(mask[:, :, None], fill_v, out).astype(np.float32, copy=False)


def apply_channel_drop(
    context: np.ndarray,
    *,
    fraction: float,
    rng: np.random.Generator,
    fill: np.ndarray,
) -> np.ndarray | None:
    x = np.asarray(context, dtype=np.float32)
    n, t, c = x.shape
    n_drop = n_channel_drop(c, fraction)
    if n_drop is None:
        return None
    scores = rng.random((n, c))
    drop_idx = np.argpartition(scores, kth=n_drop - 1, axis=1)[:, :n_drop]
    chan_mask = np.zeros((n, c), dtype=bool)
    chan_mask[np.arange(n)[:, None], drop_idx] = True
    fill_v = np.asarray(fill, dtype=np.float32).reshape(1, 1, c)
    return np.where(chan_mask[:, None, :], fill_v, x).astype(np.float32, copy=False)


def apply_random_noise(
    context: np.ndarray,
    *,
    scale: float,
    rng: np.random.Generator,
    channel_std: np.ndarray,
) -> np.ndarray:
    x = np.asarray(context, dtype=np.float32)
    std = np.asarray(channel_std, dtype=np.float32).reshape(1, 1, x.shape[2])
    noise = rng.standard_normal(size=x.shape).astype(np.float32) * (float(scale) * std)
    return x + noise


def perturb_context(
    context: np.ndarray,
    condition: Condition,
    *,
    rng: np.random.Generator,
    stats: TrainContextStats,
) -> np.ndarray | None:
    """Return perturbed context, or None if the condition is not meaningful for this C."""
    if condition.kind == "clean":
        return np.array(context, copy=True, dtype=np.float32)
    fill = stats.fill_value()
    if condition.kind == "temporal_mask":
        return apply_temporal_block_mask(context, fraction=float(condition.fraction), rng=rng, fill=fill)
    if condition.kind == "channel_drop":
        return apply_channel_drop(context, fraction=float(condition.fraction), rng=rng, fill=fill)
    if condition.kind == "noise":
        return apply_random_noise(
            context, scale=float(condition.noise_scale), rng=rng, channel_std=stats.channel_std
        )
    raise ValueError(f"unknown condition kind {condition.kind}")
