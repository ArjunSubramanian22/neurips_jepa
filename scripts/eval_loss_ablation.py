#!/usr/bin/env python3
"""Directional metrics for the loss ablation. Validation, then a new dump seed.

Does not read high-excitation test episodes 1620-1799.

    python3.13 scripts/eval_loss_ablation.py --role validation
    python3.13 scripts/eval_loss_ablation.py --role confirmation
    python3.13 scripts/eval_loss_ablation.py --role historical
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_trajectories import MLSMPM2D, apply_action_frames, render_rgb, replay_episode
from scripts.run_intervention_decomposition import _intervene
from src.config import DataConfig
from src.dataset import DeformablePhysicsDataset
from src.environments import environment_from_dict
from src.eval import effective_rank
from src.metrics.response_decomposition import decompose_response, median_or_none
from src.train import load_model_from_checkpoint

PROTOCOL = ROOT / "configs/experiments/loss_ablation_v1.yaml"
HORIZONS = (1, 5, 10)


def _video(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(frames), dtype=torch.float32, device=device) / 255.0


def _norm(actions: np.ndarray, mean: np.ndarray, std: np.ndarray, device: torch.device) -> torch.Tensor:
    raw = torch.as_tensor(actions, dtype=torch.float32, device=device)
    return (raw - torch.as_tensor(mean, dtype=torch.float32, device=device)) / torch.as_tensor(std, dtype=torch.float32, device=device)


def _score(model, frame_now, future_a, future_b, actions_a, actions_b) -> tuple[list[dict], dict[str, list[torch.Tensor]]]:
    now = frame_now.unsqueeze(0)
    z0 = model.encode(now, target=False)
    open_a = model.rollout(z0, actions_a.unsqueeze(0))[0]
    open_b = model.rollout(z0, actions_b.unsqueeze(0))[0]
    target_a = model.encode(future_a, target=True)
    target_b = model.encode(future_b, target=True)
    rows = []
    banks: dict[str, list[torch.Tensor]] = {"pred": [], "target": []}
    for mode in ("open_loop", "teacher_forced"):
        for horizon in HORIZONS:
            index = int(horizon) - 1
            if mode == "open_loop":
                pred_a = open_a[index]
                pred_b = open_b[index]
            else:
                state_a_frame = now if horizon == 1 else future_a[index - 1].unsqueeze(0)
                state_b_frame = now if horizon == 1 else future_b[index - 1].unsqueeze(0)
                state_a = model.encode(state_a_frame, target=False)
                state_b = model.encode(state_b_frame, target=False)
                pred_a = model.predictor(state_a, actions_a[index].unsqueeze(0))[0]
                pred_b = model.predictor(state_b, actions_b[index].unsqueeze(0))[0]
            scored = decompose_response((pred_b - pred_a).detach().cpu().numpy(), (target_b[index] - target_a[index]).detach().cpu().numpy())
            rollout_error = float(torch.mean((pred_a - target_a[index]) ** 2).item())
            rows.append(
                {
                    "rollout_mode": mode,
                    "horizon": horizon,
                    "cosine": None if scored["cosine_status"][0] != "ok" else float(scored["cosine"][0]),
                    "cosine_status": str(scored["cosine_status"][0]),
                    "response_ratio": None if not np.isfinite(scored["response_ratio"][0]) else float(scored["response_ratio"][0]),
                    "normalized_vector_error": None
                    if not np.isfinite(scored["normalized_vector_error"][0])
                    else float(scored["normalized_vector_error"][0]),
                    "rollout_mse": rollout_error,
                    "pred_std_mean": float(pred_a.detach().std(unbiased=False).item()),
                    "target_std_mean": float(target_a[index].detach().std(unbiased=False).item()),
                }
            )
            banks["pred"].append(pred_a.detach().cpu())
            banks["target"].append(target_a[index].detach().cpu())
    return rows, banks


def _episodes(protocol: dict, role: str) -> tuple[int, range]:
    if role == "validation":
        start, stop = protocol["validation_episodes"]
        if int(start) < 1440 or int(stop) > 1620:
            raise SystemExit("validation scoring must stay inside episodes 1440-1619.")
        return 0, range(int(start), int(stop))
    if role == "confirmation":
        block = protocol["confirmation"]
        if int(block["dump_seed"]) == 0:
            raise SystemExit("confirmation must use a new dump seed, not the training dump.")
        start, stop = block["episodes"]
        return int(block["dump_seed"]), range(int(start), int(stop))
    if role == "historical":
        start, stop = protocol["validation_episodes"]
        return 0, range(int(start), int(stop))
    raise SystemExit(f"unknown role {role}.")


def _checkpoints(protocol: dict, role: str) -> list[tuple[str, int, Path]]:
    if role == "historical":
        found = []
        for seed in protocol["seeds"]:
            found.append(("historical_mse", int(seed), ROOT / f"outputs/mpm_high_runs/mse_s{seed}/last.pt"))
            found.append(("historical_vicreg", int(seed), ROOT / f"outputs/mpm_high_runs/jepa_s{seed}/last.pt"))
        return found
    root = ROOT / protocol["output_root"]
    found = []
    for variant in protocol["variants"]:
        for seed in protocol["seeds"]:
            path = root / f"{variant}_s{seed}" / "last.pt"
            found.append((variant, int(seed), path))
    return found


def _summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["variant"], row["seed"], row["rollout_mode"], row["horizon"]), []).append(row)
    summary = []
    for key, group in sorted(groups.items()):
        defined = [row["cosine"] for row in group if row["cosine_status"] == "ok"]
        summary.append(
            {
                "variant": key[0],
                "seed": key[1],
                "rollout_mode": key[2],
                "horizon": key[3],
                "n_rows": len(group),
                "n_cosine": len(defined),
                "n_cosine_undefined": len(group) - len(defined),
                "cosine_median": median_or_none(defined),
                "response_ratio_median": median_or_none([row["response_ratio"] for row in group]),
                "normalized_vector_error_median": median_or_none(
                    [row["normalized_vector_error"] for row in group if row["cosine_status"] == "ok"]
                ),
                "rollout_mse_mean": float(np.mean([row["rollout_mse"] for row in group])),
                "pred_std_mean": float(np.mean([row["pred_std_mean"] for row in group])),
                "target_std_mean": float(np.mean([row["target_std_mean"] for row in group])),
                "pred_effective_rank": group[0]["pred_effective_rank"],
                "target_effective_rank": group[0]["target_effective_rank"],
                "pred_per_dim_var_mean": group[0]["pred_per_dim_var_mean"],
                "target_per_dim_var_mean": group[0]["target_per_dim_var_mean"],
            }
        )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the loss ablation on directional contrasts.")
    parser.add_argument("--role", choices=("validation", "confirmation", "historical"), required=True)
    args = parser.parse_args(argv)
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    dump_seed, episodes = _episodes(protocol, args.role)
    if dump_seed == 0 and any(episode >= 1620 for episode in episodes):
        raise SystemExit("refusing test episodes 1620-1799.")
    spec = environment_from_dict(yaml.safe_load((ROOT / "configs/environments/mpm_high_excitation.yaml").read_text(encoding="utf-8")))
    cfg = DataConfig(
        dataset_path=str(ROOT / "outputs/physics_mpm_high"),
        img_size=64,
        augment=False,
        split_version="fresh_pool_v2",
        normalize_actions=True,
    )
    train = DeformablePhysicsDataset(cfg, split="train")
    mean = train.action_mean.numpy().astype(np.float32)
    std = train.action_std.numpy().astype(np.float32)
    del train
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rows: list[dict] = []
    banks: dict[tuple, dict[str, list[torch.Tensor]]] = {}
    for variant, seed, path in _checkpoints(protocol, args.role):
        if not path.is_file():
            print(f"missing {path}", flush=True)
            continue
        model, _loaded = load_model_from_checkpoint(path, device)
        model.eval()
        for episode in episodes:
            replay = replay_episode(episode, dump_seed=dump_seed, episode_length=16, mpm=spec.mpm, hold=8)
            branch = int(protocol["branch_time"])
            recorded = replay["actions"][branch : branch + 10].astype(np.float32)
            other = np.stack([_intervene(step, "force_reversal") for step in recorded])
            snapshot = replay["snapshots"][branch]
            sim = MLSMPM2D(spec.mpm)
            sim.restore(snapshot)
            frames = []
            for action in other:
                apply_action_frames(sim, action, 1)
                frames.append(render_rgb(sim.x, sim.v, spec.mpm.img_size, spec.mpm.render_sigma))
            frame_now = _video(replay["frames"][branch : branch + 1], device)[0]
            future_rec = _video(replay["frames"][branch + 1 : branch + 11], device)
            future_other = _video(np.stack(frames), device)
            actions_rec = _norm(recorded, mean, std, device)
            actions_other = _norm(other, mean, std, device)
            with torch.no_grad():
                scored, collected = _score(model, frame_now, future_rec, future_other, actions_rec, actions_other)
            for item in scored:
                item.update({"variant": variant, "seed": seed, "episode": int(episode), "dump_seed": dump_seed, "role": args.role})
                key = (variant, seed, item["rollout_mode"], item["horizon"])
                banks.setdefault(key, {"pred": [], "target": []})
                rows.append(item)
            for item, pred, target in zip(scored, collected["pred"], collected["target"], strict=True):
                key = (variant, seed, item["rollout_mode"], item["horizon"])
                banks[key]["pred"].append(pred)
                banks[key]["target"].append(target)
            print(f"{args.role} {variant} s{seed} episode {episode}", flush=True)
        del model
    for row in rows:
        key = (row["variant"], row["seed"], row["rollout_mode"], row["horizon"])
        pred = torch.stack(banks[key]["pred"], dim=0)
        target = torch.stack(banks[key]["target"], dim=0)
        row["pred_effective_rank"] = effective_rank(pred)["participation_ratio"]
        row["target_effective_rank"] = effective_rank(target)["participation_ratio"]
        row["pred_per_dim_var_mean"] = float(pred.var(dim=0, unbiased=False).mean())
        row["target_per_dim_var_mean"] = float(target.var(dim=0, unbiased=False).mean())
    out = ROOT / "experiments/runs/loss_ablation_v1" / args.role
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        summary = _summarize(rows)
        (out / "summary.json").write_text(
            json.dumps({"role": args.role, "dump_seed": dump_seed, "test_episodes_read": False, "summary": summary}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(out / "summary.json")
    else:
        print("no checkpoints scored")


if __name__ == "__main__":
    main()
