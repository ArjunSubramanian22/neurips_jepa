"""Separate a rendering change from a representation change.

The density/velocity raster is the MPM model's training observation.
``velocity_ablated_raster`` keeps that renderer and drops velocity.
``appearance_rgb`` is a different image and is not a model input for those
checkpoints. Arm checkpoints see the side-camera RGB they were trained on.
Physical state stays in the audit record.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.counterfactual_study import HIGH_TEST_START, HIGH_VAL_START
from src.envs.mujoco_arm import post_visible_fraction
from src.rgb_render import RGBRenderConfig, render_rgb_image

ARM_VAL_START = 480
ARM_TEST_START = 600
MPM_MODEL_VIEWS = ("matched_raster", "velocity_ablated_raster")
MPM_AUDIT_VIEWS = ("appearance_rgb", "appearance_rgb_shifted_camera")


def assert_mpm_pilot_episodes(episodes: Sequence[int]) -> list[int]:
    ids = [int(episode) for episode in episodes]
    if not ids:
        raise ValueError("episode list is empty.")
    if any(episode < HIGH_VAL_START or episode >= HIGH_TEST_START for episode in ids):
        raise ValueError("MPM pilot episodes must stay inside validation 1440-1619.")
    return ids


def assert_arm_pilot_episodes(episodes: Sequence[int]) -> list[int]:
    ids = [int(episode) for episode in episodes]
    if not ids:
        raise ValueError("episode list is empty.")
    if any(episode < ARM_VAL_START or episode >= ARM_TEST_START for episode in ids):
        raise ValueError("arm pilot episodes must stay inside validation 480-599.")
    return ids


def velocity_ablated_raster(positions: np.ndarray, *, img_size: int = 64, sigma: float = 1.35) -> np.ndarray:
    """Same splat as the training raster, with velocity set to zero."""
    from scripts.generate_trajectories import render_rgb

    zeros = np.zeros_like(np.asarray(positions), dtype=np.float32)
    return render_rgb(positions, zeros, img_size, sigma)


def matched_raster(positions: np.ndarray, velocities: np.ndarray, *, img_size: int = 64, sigma: float = 1.35) -> np.ndarray:
    from scripts.generate_trajectories import render_rgb

    return render_rgb(positions, velocities, img_size, sigma)


def appearance_frame(positions: np.ndarray, velocities: np.ndarray, cfg: RGBRenderConfig) -> np.ndarray:
    """Float RGB. Velocity is accepted and ignored by rgb_v1."""
    return render_rgb_image(positions, velocities, cfg)


def as_model_image(frame: np.ndarray) -> np.ndarray:
    """Float ``(3, H, W)`` in ``[0, 1]``. Physical state vectors are refused."""
    array = np.asarray(frame)
    if array.ndim != 3:
        raise ValueError(f"model input must be an image, got shape {array.shape}.")
    if array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        image = array
    elif array.shape[-1] in (1, 3):
        image = np.transpose(array, (2, 0, 1))
    else:
        raise ValueError(f"model input must be CHW or HWC, got {array.shape}.")
    if image.shape[0] != 3:
        raise ValueError(f"model input must have 3 channels, got {image.shape[0]}.")
    out = image.astype(np.float32)
    if np.issubdtype(array.dtype, np.integer) or float(np.max(out)) > 1.5:
        out = out / 255.0
    if not np.all(np.isfinite(out)):
        raise ValueError("model input has a non-finite pixel.")
    return out


def observation_effect(reference: np.ndarray, alternate: np.ndarray) -> dict[str, Any]:
    """Magnitude of an image change. Identical frames have no direction."""
    from src.rgb_metrics import frame_visibility

    metrics = frame_visibility(as_model_image(reference), as_model_image(alternate))
    identical = float(metrics["pixel_mse"]) == 0.0
    return {
        "pixel_mse": metrics["pixel_mse"],
        "fraction_affected_pixels": metrics["fraction_affected_pixels"],
        "ssim": metrics["ssim"],
        "direction_status": "undefined_identical_image" if identical else "visible_change",
        "physical_state_in_this_record": False,
    }


def arm_color_fractions(image: np.ndarray) -> dict[str, float]:
    """Coarse color counts. These are not a segmentation model."""
    frame = np.asarray(image)
    if frame.ndim != 3:
        raise ValueError("arm visibility expects an RGB image.")
    if frame.shape[0] in (1, 3) and frame.shape[-1] not in (1, 3):
        frame = np.transpose(frame, (1, 2, 0))
    if np.issubdtype(frame.dtype, np.floating) and float(np.max(frame)) <= 1.5:
        frame = np.clip(np.rint(frame * 255.0), 0, 255).astype(np.uint8)
    red = frame[:, :, 0].astype(np.int16)
    green = frame[:, :, 1].astype(np.int16)
    blue = frame[:, :, 2].astype(np.int16)
    object_green = (green > 100) & (red < 80) & (blue < 80)
    robot_orange = (red > 150) & (green < 100) & (blue < 80)
    robot_blue = (blue > 120) & (red < 80) & (green < 100)
    robot_yellow = (red > 180) & (green > 120) & (blue < 100)
    robot = robot_orange | robot_blue | robot_yellow
    return {
        "object_fraction": float(np.mean(object_green)),
        "robot_fraction": float(np.mean(robot)),
        "post_fraction": post_visible_fraction(frame),
    }


def finger_object_contacts(env: Any) -> int:
    """Contacts between the finger geom and the object geom. Floor contact is excluded."""
    finger = int(env._mujoco.mj_name2id(env.model, env._mujoco.mjtObj.mjOBJ_GEOM, "finger"))
    obj = int(env._mujoco.mj_name2id(env.model, env._mujoco.mjtObj.mjOBJ_GEOM, "object_geom"))
    count = 0
    for index in range(int(env.data.ncon)):
        contact = env.data.contact[index]
        pair = {int(contact.geom1), int(contact.geom2)}
        if pair == {finger, obj}:
            count += 1
    return count
