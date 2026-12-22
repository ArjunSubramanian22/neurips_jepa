#!/usr/bin/env python3
"""Open-loop force-reversal metrics for the alignment control runs.

Selection scoring uses validation episodes 1440-1455 only. Confirmation uses
dump seed 2. Neither role reads test episodes 1620-1799.

    python3.13 scripts/eval_action_alignment_control.py --role selection
    python3.13 scripts/eval_action_alignment_control.py --role confirmation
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
from scripts.run_action_alignment_control import lambda_token, load_protocol
from scripts.run_intervention_decomposition import _intervene
from src.config import DataConfig
from src.dataset import DeformablePhysicsDataset
from src.envs.fork_audit import retrieval
from src.environments import environment_from_dict
from src.eval import effective_rank
from src.metrics.response_decomposition import decompose_response, log_ratio_distance
from src.train import load_model_from_checkpoint

RUNS = ROOT / "experiments/runs/action_alignment_control_v1"


def _video(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(frames), dtype=torch.float32, device=device) / 255.0


def _norm(actions: np.ndarray, mean: np.ndarray, std: np.ndarray, device: torch.device) -> torch.Tensor:
    raw = torch.as_tensor(actions, dtype=torch.float32, device=device)
    return (raw - torch.as_tensor(mean, dtype=torch.float32, device=device)) / torch.as_tensor(std, dtype=torch.float32, device=device)


def _runs(protocol: dict, role: str) -> list[dict]:
    output = ROOT / protocol["output_root"]
    if role == "selection":
        from scripts.run_action_alignment_control import grid_runs

        specs = grid_runs(protocol)
    else:
        frozen = RUNS / "coefficients.json"
        if not frozen.is_file():
            raise SystemExit("confirmation scoring requires frozen coefficients.")
        chosen = json.loads(frozen.read_text(encoding="utf-8"))
        direction = float(chosen["direction"]["selected"])
        magnitude = float(chosen["magnitude"]["selected"])
        names = [
            ("base", 0.0, 0.0),
            (f"direction_l{lambda_token(direction)}", direction, 0.0),
            (f"magnitude_l{lambda_token(magnitude)}", 0.0, magnitude),
            (
                f"direction_magnitude_l{lambda_token(direction)}_l{lambda_token(magnitude)}",
                direction,
                magnitude,
            ),
        ]
        specs = []
        for seed in (int(protocol["seeds"]["selection"]), int(protocol["seeds"]["confirmation"])):
            for name, lam_dir, lam_mag in names:
                specs.append({"name": name, "lambda_dir": lam_dir, "lambda_mag": lam_mag, "seed": seed})
    found = []
    for spec in specs:
        path = output / f"{spec['name']}_s{int(spec['seed'])}" / "last.pt"
        if path.is_file():
            found.append({**spec, "path": path})
    return found


def _episodes(protocol: dict, role: str) -> tuple[int, range]:
    if role == "selection":
        start, stop = protocol["selection_episodes"]
        if int(start) < 1440 or int(stop) > 1620:
            raise SystemExit("selection scoring must stay inside validation episodes 1440-1619.")
        return 0, range(int(start), int(stop))
    block = protocol["confirmation"]
    if int(block["dump_seed"]) == 0:
        raise SystemExit("confirmation must use a new dump seed.")
    start, stop = block["episodes"]
    return int(block["dump_seed"]), range(int(start), int(stop))


def _score_horizons(model, frame_now, future_a, future_b, actions_a, actions_b, horizons: list[int]) -> list[dict]:
    now = frame_now.unsqueeze(0)
    z0 = model.encode(now, target=False)
    open_a = model.rollout(z0, actions_a.unsqueeze(0))[0]
    open_b = model.rollout(z0, actions_b.unsqueeze(0))[0]
    target_a = model.encode(future_a, target=True)
    target_b = model.encode(future_b, target=True)
    rows = []
    for horizon in horizons:
        index = int(horizon) - 1
        pred_a = open_a[index]
        pred_b = open_b[index]
        scored = decompose_response(
            (pred_b - pred_a).detach().cpu().numpy(),
            (target_b[index] - target_a[index]).detach().cpu().numpy(),
        )
        ratio = None if not np.isfinite(scored["response_ratio"][0]) else float(scored["response_ratio"][0])
        rows.append(
            {
                "horizon": int(horizon),
                "cosine": None if scored["cosine_status"][0] != "ok" else float(scored["cosine"][0]),
                "cosine_status": str(scored["cosine_status"][0]),
                "response_ratio": ratio,
                "log_ratio_distance": None if ratio is None or ratio <= 0.0 else log_ratio_distance(ratio),
                "normalized_vector_error": None
                if not np.isfinite(scored["normalized_vector_error"][0])
                else float(scored["normalized_vector_error"][0]),
                "rollout_mse": float(torch.mean((pred_a - target_a[index]) ** 2).item()),
                "pred": pred_b.detach().cpu(),
                "target": target_b[index].detach().cpu(),
            }
        )
    return rows


def _summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["name"], row["seed"], row["horizon"]), []).append(row)
    summary = []
    for key, group in sorted(groups.items()):
        defined = [row["cosine"] for row in group if row["cosine"] is not None]
        ratios = [row["log_ratio_distance"] for row in group if row["log_ratio_distance"] is not None]
        nve = [row["normalized_vector_error"] for row in group if row["normalized_vector_error"] is not None]
        pred = torch.stack([row["pred"] for row in group], dim=0)
        target = torch.stack([row["target"] for row in group], dim=0)
        summary.append(
            {
                "name": key[0],
                "seed": key[1],
                "horizon": key[2],
                "rollout_mode": "open_loop",
                "lambda_dir": group[0]["lambda_dir"],
                "lambda_mag": group[0]["lambda_mag"],
                "n_rows": len(group),
                "n_cosine": len(defined),
                "n_cosine_undefined": len(group) - len(defined),
                "cosine_mean": None if not defined else float(np.mean(defined)),
                "log_ratio_distance_mean": None if not ratios else float(np.mean(ratios)),
                "normalized_vector_error_mean": None if not nve else float(np.mean(nve)),
                "rollout_mse_mean": float(np.mean([row["rollout_mse"] for row in group])),
                "pred_effective_rank": effective_rank(pred)["participation_ratio"],
                "target_effective_rank": effective_rank(target)["participation_ratio"],
            }
        )
    return summary


def _retrieval(rows: list[dict]) -> list[dict]:
    """Nearest counterfactual latent among the scored episodes, horizon 1 only."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if int(row["horizon"]) != 1:
            continue
        groups.setdefault((row["name"], row["seed"]), []).append(row)
    reports = []
    for (name, seed), group in sorted(groups.items()):
        futures = {str(row["episode"]): row["target"].numpy() for row in group}
        predicted = {str(row["episode"]): row["pred"].numpy() for row in group}
        score = retrieval(futures, lambda item: predicted[item])
        reports.append({"name": name, "seed": int(seed), "retrieval_top1": score["top1"], "retrieval_status": score["status"]})
    return reports


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score alignment checkpoints on held-aside states.")
    parser.add_argument("--role", choices=("selection", "confirmation"), required=True)
    args = parser.parse_args(argv)
    protocol = load_protocol()
    dump_seed, episodes = _episodes(protocol, args.role)
    if dump_seed == 0 and any(int(episode) >= 1620 for episode in episodes):
        raise SystemExit("refusing test episodes 1620-1799.")
    spec = environment_from_dict(yaml.safe_load((ROOT / protocol["environment"]).read_text(encoding="utf-8")))
    data = DataConfig(
        dataset_path=str(ROOT / "outputs/physics_mpm_high"),
        img_size=64,
        augment=False,
        split_version="fresh_pool_v2",
        normalize_actions=True,
    )
    train = DeformablePhysicsDataset(data, split="train")
    mean = train.action_mean.numpy().astype(np.float32)
    std = train.action_std.numpy().astype(np.float32)
    del train
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    horizons = [int(item) for item in protocol["horizons"]]
    branch = int(protocol["branch_time"])
    rows: list[dict] = []
    for run in _runs(protocol, args.role):
        model, _loaded = load_model_from_checkpoint(run["path"], device)
        model.eval()
        for episode in episodes:
            replay = replay_episode(
                int(episode),
                dump_seed=dump_seed,
                episode_length=16,
                mpm=spec.mpm,
                hold=int(spec.command_hold),
            )
            recorded = replay["actions"][branch : branch + max(horizons)].astype(np.float32)
            other = np.stack([_intervene(step, "force_reversal") for step in recorded])
            sim = MLSMPM2D(spec.mpm)
            sim.restore(replay["snapshots"][branch])
            frames = []
            for action in other:
                apply_action_frames(sim, action, 1)
                frames.append(render_rgb(sim.x, sim.v, spec.mpm.img_size, spec.mpm.render_sigma))
            with torch.no_grad():
                scored = _score_horizons(
                    model,
                    _video(replay["frames"][branch : branch + 1], device)[0],
                    _video(replay["frames"][branch + 1 : branch + 1 + max(horizons)], device),
                    _video(np.stack(frames), device),
                    _norm(recorded, mean, std, device),
                    _norm(other, mean, std, device),
                    horizons,
                )
            for item in scored:
                item.update(
                    {
                        "role": args.role,
                        "name": run["name"],
                        "seed": int(run["seed"]),
                        "lambda_dir": float(run["lambda_dir"]),
                        "lambda_mag": float(run["lambda_mag"]),
                        "episode": int(episode),
                        "dump_seed": dump_seed,
                        "rollout_mode": "open_loop",
                    }
                )
                rows.append(item)
            print(f"{args.role} {run['name']} s{run['seed']} episode {episode}", flush=True)
        del model
    out = RUNS / args.role
    out.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SystemExit("no checkpoints scored")
    fieldnames = [key for key in rows[0] if key not in ("pred", "target")]
    with (out / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in fieldnames} for row in rows])
    summary = _summarize(rows)
    for item in summary:
        item["role"] = args.role
    payload = {
        "role": args.role,
        "dump_seed": dump_seed,
        "test_episodes_read": False,
        "summary": summary,
        "retrieval": _retrieval(rows),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(out / "summary.json")


if __name__ == "__main__":
    main()
