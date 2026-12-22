#!/usr/bin/env python3
"""Pilot: action-effect metrics without privileged velocity channels.

Appearance RGB is rendered and measured. It is not passed to an MPM model.
Arm models receive only the side-camera image. Physical state is stored as
an audit field.

    python3.13 scripts/run_rgb_action_effect_pilot.py
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_trajectories import MLSMPM2D, apply_action_frames, replay_episode
from scripts.run_intervention_decomposition import _intervene
from src.config import DataConfig
from src.dataset import DeformablePhysicsDataset
from src.envs.arm_campaign import kind_for, reflect_actions, rollout
from src.envs.mujoco_arm import MujocoArm
from src.environments import environment_from_dict
from src.metrics.response_decomposition import decompose_response, log_ratio_distance
from src.models.rssm import CompactRSSM
from src.rgb_action_effect import (
    MPM_AUDIT_VIEWS,
    MPM_MODEL_VIEWS,
    appearance_frame,
    arm_color_fractions,
    as_model_image,
    assert_arm_pilot_episodes,
    assert_mpm_pilot_episodes,
    finger_object_contacts,
    matched_raster,
    observation_effect,
    velocity_ablated_raster,
)
from src.rgb_figures import save_counterfactual_figure
from src.rgb_render import load_rgb_config
from src.train import load_model_from_checkpoint

PROTOCOL = ROOT / "configs/experiments/rgb_action_effect_pilot_v1.yaml"
OUT = ROOT / "experiments/runs/rgb_action_effect_pilot_v1"


def _range(pair: list[int]) -> list[int]:
    return list(range(int(pair[0]), int(pair[1])))


def _moments(dataset: str, split_version: str, action_dim: int) -> tuple[np.ndarray, np.ndarray]:
    cfg = DataConfig(
        dataset_path=str(ROOT / dataset),
        img_size=64,
        augment=False,
        split_version=split_version,
        normalize_actions=True,
        action_dim=action_dim,
        episode_length=16,
    )
    train = DeformablePhysicsDataset(cfg, split="train")
    ids = list(train.global_episode_ids)
    if split_version == "fresh_pool_v2" and (min(ids) < 0 or max(ids) >= 1440):
        raise SystemExit("MPM action moments left the train prefix.")
    if split_version == "arm_campaign_v1" and (min(ids) < 0 or max(ids) >= 480):
        raise SystemExit("arm action moments left the train prefix.")
    mean = train.action_mean.numpy().astype(np.float32)
    std = train.action_std.numpy().astype(np.float32)
    return mean, std


def _norm(actions: np.ndarray, mean: np.ndarray, std: np.ndarray, device: torch.device) -> torch.Tensor:
    raw = torch.as_tensor(np.asarray(actions, dtype=np.float32), device=device)
    return (raw - torch.as_tensor(mean, device=device)) / torch.as_tensor(std, device=device)


def _image(frame: np.ndarray, device: torch.device) -> torch.Tensor:
    array = as_model_image(frame)
    return torch.as_tensor(array, dtype=torch.float32, device=device)


def _score_jepa(model, now, future_a, future_b, actions_a, actions_b, horizon: int) -> dict:
    index = int(horizon) - 1
    z0 = model.encode(now.unsqueeze(0), target=False)
    pred_a = model.rollout(z0, actions_a[:horizon].unsqueeze(0))[0, index]
    pred_b = model.rollout(z0, actions_b[:horizon].unsqueeze(0))[0, index]
    tgt_a = model.encode(future_a[index].unsqueeze(0), target=True)[0]
    tgt_b = model.encode(future_b[index].unsqueeze(0), target=True)[0]
    return _contrast(pred_a, pred_b, tgt_a, tgt_b)


def _score_rssm(model, now, future_a, future_b, actions_a, actions_b, horizon: int) -> dict:
    def branch(future, actions):
        deter, stochastic = model.initial_state(1, now.device)
        deter, stochastic, _ = model.observe(deter, stochastic, None, now.unsqueeze(0))
        pred = tgt = None
        td, ts = deter, stochastic
        for step in range(horizon):
            deter, stochastic, pred = model.imagine(deter, stochastic, actions[step].unsqueeze(0))
            td, ts, tgt = model.observe(td, ts, actions[step].unsqueeze(0), future[step].unsqueeze(0))
        return pred[0, model.deter :], tgt[0, model.deter :]

    pred_a, tgt_a = branch(future_a, actions_a)
    pred_b, tgt_b = branch(future_b, actions_b)
    return _contrast(pred_a, pred_b, tgt_a, tgt_b)


def _contrast(pred_a, pred_b, tgt_a, tgt_b) -> dict:
    scored = decompose_response((pred_b - pred_a).detach().cpu().numpy(), (tgt_b - tgt_a).detach().cpu().numpy())
    status = str(scored["cosine_status"][0])
    ratio = None if not np.isfinite(scored["response_ratio"][0]) else float(scored["response_ratio"][0])
    return {
        "cosine": None if status != "ok" else float(scored["cosine"][0]),
        "cosine_status": status,
        "response_ratio": ratio,
        "log_ratio_distance": None if ratio is None or ratio <= 0.0 else log_ratio_distance(ratio),
        "normalized_vector_error": None
        if not np.isfinite(scored["normalized_vector_error"][0])
        else float(scored["normalized_vector_error"][0]),
        "layer": "predicted_latent",
    }


def _blank_latent() -> dict:
    return {
        "cosine": None,
        "cosine_status": "not_a_model_input",
        "response_ratio": None,
        "log_ratio_distance": None,
        "normalized_vector_error": None,
        "layer": "observation_only",
    }


def _mpm(protocol: dict, device: torch.device) -> tuple[list[dict], dict]:
    block = protocol["mpm"]
    episodes = assert_mpm_pilot_episodes(_range(block["episodes"]))
    spec = environment_from_dict(yaml.safe_load((ROOT / block["environment"]).read_text(encoding="utf-8")))
    if spec.environment_id != "mpm_high_excitation":
        raise SystemExit("MPM pilot must use the high-excitation actuator.")
    mean, std = _moments(block["dump"], "fresh_pool_v2", 4)
    appearance = load_rgb_config(ROOT / block["appearance"])
    shift = block["shifted_camera"]
    shifted = replace(
        appearance,
        camera_center=tuple(shift["camera_center"]),
        camera_scale=float(shift["camera_scale"]),
    )
    horizons = [int(item) for item in block["horizons"]]
    branch = int(block["branch_time"])
    rows = []
    showcase = None
    best = -1.0
    for episode in episodes:
        replay = replay_episode(int(episode), dump_seed=0, episode_length=16, mpm=spec.mpm, hold=int(spec.command_hold))
        recorded = replay["actions"][branch : branch + max(horizons)].astype(np.float32)
        other = np.stack([_intervene(step, "force_reversal") for step in recorded])
        start = replay["snapshots"][branch]
        reproduced = matched_raster(*_snapshot_particles(start), sigma=float(spec.mpm.render_sigma))
        if not np.array_equal(reproduced, replay["frames"][branch]):
            raise SystemExit(f"matched raster diverged from the replay frame at episode {episode}.")

        def states(actions):
            sim = MLSMPM2D(spec.mpm)
            sim.restore(start)
            out = []
            for action in actions:
                apply_action_frames(sim, action, 1)
                out.append((sim.x.copy(), sim.v.copy()))
            return out

        factual = states(recorded)
        reversed_states = states(other)
        start_pos = replay["snapshots"][branch]
        # The snapshot stores the particle state. Render views from the rolled particles.
        views = {}
        for label, renderer in (
            ("matched_raster", lambda pos, vel: matched_raster(pos, vel, sigma=float(spec.mpm.render_sigma))),
            ("velocity_ablated_raster", lambda pos, vel: velocity_ablated_raster(pos, sigma=float(spec.mpm.render_sigma))),
            ("appearance_rgb", lambda pos, vel: appearance_frame(pos, vel, appearance)),
            ("appearance_rgb_shifted_camera", lambda pos, vel: appearance_frame(pos, vel, shifted)),
        ):
            views[label] = (
                [renderer(*pair) for pair in factual],
                [renderer(*pair) for pair in reversed_states],
            )
        del start_pos
        physical = []
        for index in range(max(horizons)):
            delta = factual[index][0] - reversed_states[index][0]
            physical.append(float(np.sqrt(np.mean(np.sum(delta ** 2, axis=-1)))))
        actions_a = _norm(recorded, mean, std, device)
        actions_b = _norm(other, mean, std, device)
        for view, (left, right) in views.items():
            for horizon in horizons:
                effect = observation_effect(left[horizon - 1], right[horizon - 1])
                if view == "appearance_rgb" and horizon == 1 and effect["fraction_affected_pixels"] > best:
                    best = effect["fraction_affected_pixels"]
                    showcase = (episode, left[0], right[0])
                rows.append(
                    {
                        "domain": "mpm",
                        "episode": int(episode),
                        "horizon": int(horizon),
                        "view": view,
                        "model_input": view in MPM_MODEL_VIEWS,
                        "physical_rms": physical[horizon - 1],
                        "physical_used_as_model_input": False,
                        "cosine_status": "not_a_model_input" if view in MPM_AUDIT_VIEWS else "observation_record",
                        **effect,
                    }
                )
        pending = []
        for spec_model in block["models"]:
            for seed in block["seeds"]:
                path = ROOT / spec_model["path"].format(seed=int(seed))
                pending.append((spec_model["family"], int(seed), path, actions_a, actions_b))
        for family, seed, path, actions_a, actions_b in pending:
            if not path.is_file():
                print(f"missing {path}", flush=True)
                continue
            model, _loaded = load_model_from_checkpoint(path, device)
            model.eval()
            with torch.no_grad():
                for view in MPM_MODEL_VIEWS:
                    left, right = views[view]
                    now = _image(_render_start(view, replay, branch, spec, appearance, shifted), device)
                    future_a = torch.stack([_image(frame, device) for frame in left], dim=0)
                    future_b = torch.stack([_image(frame, device) for frame in right], dim=0)
                    if isinstance(model, CompactRSSM):
                        for horizon in horizons:
                            scored = _score_rssm(model, now, future_a, future_b, actions_a, actions_b, horizon)
                            rows.append(_latent_row("mpm", episode, horizon, view, family, seed, physical[horizon - 1], scored))
                    else:
                        for horizon in horizons:
                            scored = _score_jepa(model, now, future_a, future_b, actions_a, actions_b, horizon)
                            rows.append(_latent_row("mpm", episode, horizon, view, family, seed, physical[horizon - 1], scored))
            del model
            print(f"mpm {family} s{seed} episode {episode}", flush=True)
    return rows, {"showcase": showcase}


def _render_start(view, replay, branch, spec, appearance, shifted):
    snap = replay["snapshots"][branch]
    # replay_episode stores positions in the snapshot under the simulator's keys.
    pos, vel = _snapshot_particles(snap)
    if view == "matched_raster":
        return matched_raster(pos, vel, sigma=float(spec.mpm.render_sigma))
    if view == "velocity_ablated_raster":
        return velocity_ablated_raster(pos, sigma=float(spec.mpm.render_sigma))
    if view == "appearance_rgb":
        return appearance_frame(pos, vel, appearance)
    return appearance_frame(pos, vel, shifted)


def _snapshot_particles(snap: dict) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(snap.get("x", snap.get("positions")), dtype=np.float32)
    vel = np.asarray(snap.get("v", snap.get("velocities")), dtype=np.float32)
    return pos, vel


def _latent_row(domain, episode, horizon, view, family, seed, physical, scored) -> dict:
    return {
        "domain": domain,
        "episode": int(episode),
        "horizon": int(horizon),
        "view": view,
        "family": family,
        "seed": int(seed),
        "model_input": True,
        "physical_rms": physical,
        "physical_used_as_model_input": False,
        **scored,
    }


def _arm(protocol: dict, device: torch.device) -> list[dict]:
    block = protocol["arm"]
    episodes = assert_arm_pilot_episodes(_range(block["episodes"]))
    mean, std = _moments(block["dataset"], "arm_campaign_v1", 2)
    horizons = [int(item) for item in block["horizons"]]
    rows = []
    env = MujocoArm("push_object")
    cameras = [env._mujoco.mj_id2name(env.model, env._mujoco.mjtObj.mjOBJ_CAMERA, index) for index in range(env.model.ncam)]
    if cameras != ["side"]:
        env.close()
        raise SystemExit(f"refusing an arm XML whose cameras are {cameras}.")
    try:
        prepared = []
        for episode in episodes:
            played = rollout(env, episode, 16)
            reflected = reflect_actions(env, played["actions"])
            other = rollout(env, episode, 16, reflected)
            contacts = _contact_trace(env, episode, played["actions"])
            colors = arm_color_fractions(played["frames"][0])
            prepared.append((episode, played, other, contacts, colors))
        for spec_model in block["models"]:
            for seed in block["seeds"]:
                path = ROOT / spec_model["path"].format(seed=int(seed))
                if not path.is_file():
                    print(f"missing {path}", flush=True)
                    continue
                model, _loaded = load_model_from_checkpoint(path, device)
                model.eval()
                with torch.no_grad():
                    for episode, played, other, contacts, colors in prepared:
                        actions_a = _norm(played["actions"], mean, std, device)
                        actions_b = _norm(other["actions"], mean, std, device)
                        future_a = torch.stack([_image(frame, device) for frame in played["frames"][1:]], dim=0)
                        future_b = torch.stack([_image(frame, device) for frame in other["frames"][1:]], dim=0)
                        now = _image(played["frames"][0], device)
                        for horizon in horizons:
                            if isinstance(model, CompactRSSM):
                                scored = _score_rssm(model, now, future_a, future_b, actions_a, actions_b, horizon)
                            else:
                                scored = _score_jepa(model, now, future_a, future_b, actions_a, actions_b, horizon)
                            effect = observation_effect(played["frames"][horizon], other["frames"][horizon])
                            delta = played["xy"][horizon] - other["xy"][horizon]
                            rows.append(
                                {
                                    "domain": "arm",
                                    "episode": int(episode),
                                    "kind": kind_for(episode),
                                    "horizon": int(horizon),
                                    "view": "side_camera_rgb",
                                    "family": spec_model["family"],
                                    "seed": int(seed),
                                    "model_input": True,
                                    "physical_rms": float(np.linalg.norm(delta)),
                                    "physical_used_as_model_input": False,
                                    "finger_object_contacts": int(contacts),
                                    **colors,
                                    **effect,
                                    **scored,
                                    "layer": "predicted_latent",
                                }
                            )
                del model
                print(f"arm {spec_model['family']} s{seed}", flush=True)
    finally:
        env.close()
    return rows


def _contact_trace(env: MujocoArm, episode: int, actions: np.ndarray) -> int:
    env.reset_campaign(episode)
    total = 0
    for action in actions:
        env.step(action)
        total += finger_object_contacts(env)
    return total


def _summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row.get("cosine_status") == "not_a_model_input":
            continue
        groups.setdefault((row["domain"], row.get("family"), row.get("view"), row["horizon"]), []).append(row)
    summary = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0])):
        defined = [row["cosine"] for row in group if row.get("cosine") is not None]
        ratios = [row["log_ratio_distance"] for row in group if row.get("log_ratio_distance") is not None]
        nve = [row["normalized_vector_error"] for row in group if row.get("normalized_vector_error") is not None]
        summary.append(
            {
                "domain": key[0],
                "family": key[1],
                "view": key[2],
                "horizon": key[3],
                "n": len(group),
                "n_cosine": len(defined),
                "n_cosine_undefined": len(group) - len(defined),
                "cosine_median": None if not defined else float(np.median(defined)),
                "log_ratio_distance_median": None if not ratios else float(np.median(ratios)),
                "normalized_vector_error_median": None if not nve else float(np.median(nve)),
                "physical_rms_median": float(np.median([row["physical_rms"] for row in group])),
            }
        )
    return summary


def _plot(rows: list[dict], showcase) -> None:
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.6, 4.4))
    labels = []
    values = []
    for family, view in (
        ("vicreg_action", "matched_raster"),
        ("vicreg_action", "velocity_ablated_raster"),
        ("mse_action", "matched_raster"),
        ("mse_action", "velocity_ablated_raster"),
    ):
        chosen = [
            row["cosine"]
            for row in rows
            if row.get("domain") == "mpm"
            and row.get("family") == family
            and row.get("view") == view
            and int(row.get("horizon")) == 1
            and row.get("cosine") is not None
        ]
        labels.append(f"{family}\n{view.replace('_', ' ')}")
        values.append(float(np.median(chosen)) if chosen else np.nan)
    axis.bar(range(len(labels)), values, color=["#4c78a8", "#f58518", "#4c78a8", "#f58518"])
    axis.axhline(0.0, color="#222222", linewidth=0.8)
    axis.set_xticks(range(len(labels)), labels, fontsize=8)
    axis.set_ylabel("Median horizon-1 cosine")
    axis.set_ylim(-0.25, 1.05)
    figure.tight_layout()
    destination = ROOT / "figures" / "rgb_action_effect" / "mpm_cosine_by_view.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=140)
    figure.savefig(destination.with_suffix(".pdf"))
    plt.close(figure)
    if showcase is not None:
        episode, left, right = showcase
        save_counterfactual_figure(
            left,
            right,
            ROOT / "figures" / "rgb_action_effect" / "appearance_rgb_difference.png",
            f"Appearance RGB, validation episode {episode}, horizon 1. Not a model input.",
        )


def main() -> None:
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("select_on_test"):
        raise SystemExit("refusing a pilot that selects on test.")
    if OUT.joinpath("manifest.json").is_file():
        raise SystemExit(f"{OUT} already has a manifest. Refusing to overwrite the pilot.")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    mpm_rows, extra = _mpm(protocol, device)
    arm_rows = _arm(protocol, device)
    rows = mpm_rows + arm_rows
    OUT.mkdir(parents=True, exist_ok=True)
    observation_rows = [row for row in rows if row.get("cosine_status") == "not_a_model_input" or "fraction_affected_pixels" in row and "family" not in row]
    latent_rows = [row for row in rows if row.get("layer") == "predicted_latent"]
    fieldnames = sorted({key for row in rows for key in row})
    with (OUT / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            stored = {key: row.get(key) for key in fieldnames}
            for key, value in list(stored.items()):
                if value is None:
                    stored[key] = ""
            writer.writerow(stored)
    summary = _summarize(latent_rows)
    (OUT / "summary.json").write_text(json.dumps({"summary": summary, "test_episodes_read": False}, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "experiment_id": protocol["experiment_id"],
        "test_episodes_read": False,
        "original_arm_results_written": False,
        "mpm_episodes": _range(protocol["mpm"]["episodes"]),
        "arm_episodes": _range(protocol["arm"]["episodes"]),
        "mpm_model_input_views": list(MPM_MODEL_VIEWS),
        "mpm_audit_only_views": list(MPM_AUDIT_VIEWS),
        "arm_model_input_views": protocol["arm"]["model_input_views"],
        "arm_audit_only_fields": protocol["arm"]["audit_only_fields"],
        "physical_state_passed_to_model": False,
        "appearance_rgb_passed_to_mpm_model": False,
        "n_observation_rows": len(observation_rows),
        "n_latent_rows": len(latent_rows),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _plot(latent_rows, extra.get("showcase"))
    print(OUT / "manifest.json")


if __name__ == "__main__":
    main()
