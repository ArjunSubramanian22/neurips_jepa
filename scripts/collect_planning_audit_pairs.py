#!/usr/bin/env python3
"""Pair v2 planning regret with a force-reversal audit on the same goal.

The planner is not given these features. Particle response and raster
visibility are stored and are not model inputs.

    python3.13 scripts/collect_planning_audit_pairs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_intervention_decomposition import _intervene, _norm_actions, _simulate
from scripts.run_planning_benchmark_v2 import _goal, load_protocol, verify_consistency
from src.metrics.cascade import observation_visibility, physical_response
from src.metrics.counterfactual_direction import directional_contrast
from src.metrics.response_decomposition import decompose_response, log_ratio_distance
from src.models.rssm import CompactRSSM
from src.registry import to_jsonable
from src.train import load_model_from_checkpoint

PLANNING = ROOT / "experiments/runs/planning_benchmark_v2/learned_validation/episodes.jsonl"
LEARNED = ROOT / "configs/experiments/planning_benchmark_v2_learned.yaml"
OUT = ROOT / "experiments/runs/planning_benchmark_v2/audit_pairs/pairs.jsonl"
LEARNED_FAMILIES = ("vicreg_action", "mse_action", "vicreg_noaction", "rssm")


def _branch(goal: dict, actions: np.ndarray):
    frames, positions = _simulate(goal["start_snapshot"], actions, goal["sim"].cfg)
    return frames, positions


def _latent_contrast(model, frame_now, future_a, future_b, actions_a, actions_b, horizon: int):
    index = int(horizon) - 1
    now = frame_now.unsqueeze(0)
    if isinstance(model, CompactRSSM):
        device = frame_now.device
        deter, stochastic = model.initial_state(1, device)
        deter, stochastic, _ = model.observe(deter, stochastic, None, now)
        pred_a = pred_b = None
        tgt_a = tgt_b = None
        da, sa = deter, stochastic
        db, sb = deter, stochastic
        ta, tsa = deter, stochastic
        tb, tsb = deter, stochastic
        for step in range(horizon):
            da, sa, pred_a = model.imagine(da, sa, actions_a[step].unsqueeze(0))
            db, sb, pred_b = model.imagine(db, sb, actions_b[step].unsqueeze(0))
            ta, tsa, tgt_a = model.observe(ta, tsa, actions_a[step].unsqueeze(0), future_a[step].unsqueeze(0))
            tb, tsb, tgt_b = model.observe(tb, tsb, actions_b[step].unsqueeze(0), future_b[step].unsqueeze(0))
        pred_a = pred_a[0, model.deter :]
        pred_b = pred_b[0, model.deter :]
        tgt_a = tgt_a[0, model.deter :]
        tgt_b = tgt_b[0, model.deter :]
        space = "rssm_stochastic_posterior"
    else:
        z0 = model.encode(now, target=False)
        pred_a = model.rollout(z0, actions_a[:horizon].unsqueeze(0))[0, index]
        pred_b = model.rollout(z0, actions_b[:horizon].unsqueeze(0))[0, index]
        tgt_a = model.encode(future_a[index].unsqueeze(0), target=True)[0]
        tgt_b = model.encode(future_b[index].unsqueeze(0), target=True)[0]
        space = "jepa_target_encoder"
    rollout_mse = float(torch.mean((pred_a - tgt_a) ** 2).item())
    decomposed = decompose_response((pred_b - pred_a).detach().cpu().numpy(), (tgt_b - tgt_a).detach().cpu().numpy())
    contrast = directional_contrast((pred_b - pred_a).detach().cpu().numpy(), (tgt_b - tgt_a).detach().cpu().numpy())
    return decomposed, contrast, rollout_mse, space


def _record(planning: dict, decomposed: dict, contrast: dict, physical: dict, visible: dict, space: str, rollout_mse: float) -> dict:
    cosine_status = str(decomposed["cosine_status"][0])
    cosine = None if cosine_status != "ok" else float(decomposed["cosine"][0])
    ratio = None if not np.isfinite(decomposed["response_ratio"][0]) else float(decomposed["response_ratio"][0])
    gain = None if not np.isfinite(decomposed["parallel_gain"][0]) else float(decomposed["parallel_gain"][0])
    nve = None if not np.isfinite(decomposed["normalized_vector_error"][0]) else float(decomposed["normalized_vector_error"][0])
    log_distance = None
    if ratio is not None and ratio > 0.0:
        log_distance = log_ratio_distance(ratio)
    return {
        "family": planning["family"],
        "training_seed": planning.get("training_seed"),
        "task": planning["task"],
        "goal_seed": int(planning["goal_seed"]),
        "horizon": int(planning["horizon"]),
        "success": planning.get("success"),
        "regret_vs_oracle": planning.get("regret_vs_oracle"),
        "normalized_progress": planning.get("normalized_progress"),
        "final_distance": planning.get("final_distance"),
        "cumulative_cost": planning.get("cumulative_cost"),
        "planning_runtime_s": planning.get("planning_runtime_s"),
        "cosine": cosine,
        "cosine_status": cosine_status,
        "contrast_status": str(contrast["contrast_status"][0]),
        "target_near_zero": bool(contrast["target_near_zero"][0]),
        "response_ratio": ratio,
        "log_ratio_distance": log_distance,
        "parallel_gain": gain,
        "normalized_vector_error": nve,
        "rollout_mse": rollout_mse,
        "cosine_space": space,
        "rms_pos": physical["rms_pos"],
        "fraction_identical": visible["fraction_identical"],
        "visibility_mse": visible["mse"],
        "features_passed_to_planner": False,
        "intervention": "force_reversal",
        "rollout_mode": "open_loop",
    }


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. Refusing to overwrite paired records.")
    parent = load_protocol()
    learned = yaml.safe_load(LEARNED.read_text(encoding="utf-8"))
    planning_rows = [
        json.loads(line)
        for line in PLANNING.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    learned_rows = [
        row
        for row in planning_rows
        if row.get("family") in LEARNED_FAMILIES and row.get("scored") and row.get("training_seed") is not None
    ]
    _consistency, env_spec, action_mean, action_std = verify_consistency(parent)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    goals = {}
    for row in learned_rows:
        key = (row["task"], int(row["goal_seed"]))
        if key not in goals:
            goals[key] = _goal(parent, env_spec, row["task"], int(row["goal_seed"]))
    physics = {}
    for (task, goal_seed), goal in goals.items():
        script = np.asarray(goal["scripted_actions"], dtype=np.float32)
        for horizon in (2, 4, 6):
            factual = script[:horizon]
            reversed_actions = np.stack([_intervene(step, "force_reversal") for step in factual])
            frames_a, pos_a = _branch(goal, factual)
            frames_b, pos_b = _branch(goal, reversed_actions)
            physics[(task, goal_seed, horizon)] = {
                "frames_a": frames_a,
                "frames_b": frames_b,
                "pos_a": pos_a[-1],
                "pos_b": pos_b[-1],
                "actions_a": _norm_actions(factual, action_mean, action_std, device),
                "actions_b": _norm_actions(reversed_actions, action_mean, action_std, device),
                "frame_now": torch.as_tensor(goal["start_frame"], dtype=torch.float32, device=device) / 255.0,
                "future_a": torch.as_tensor(frames_a, dtype=torch.float32, device=device) / 255.0,
                "future_b": torch.as_tensor(frames_b, dtype=torch.float32, device=device) / 255.0,
                "physical": physical_response(pos_a[-1], pos_b[-1]),
                "visible": observation_visibility(frames_a[-1], frames_b[-1]),
            }
    by_checkpoint: dict[tuple[str, int], list[dict]] = {}
    for row in learned_rows:
        by_checkpoint.setdefault((row["family"], int(row["training_seed"])), []).append(row)
    written = []
    for (family, seed), group in sorted(by_checkpoint.items()):
        path = ROOT / learned["families"][family]["path"].format(seed=seed)
        model, _loaded = load_model_from_checkpoint(path, device)
        model.eval()
        with torch.no_grad():
            for row in group:
                block = physics[(row["task"], int(row["goal_seed"]), int(row["horizon"]))]
                decomposed, contrast, rollout_mse, space = _latent_contrast(
                    model,
                    block["frame_now"],
                    block["future_a"],
                    block["future_b"],
                    block["actions_a"],
                    block["actions_b"],
                    int(row["horizon"]),
                )
                written.append(_record(row, decomposed, contrast, block["physical"], block["visible"], space, rollout_mse))
        del model
        print(f"paired {family} s{seed} n={len(group)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(to_jsonable(row)) + "\n" for row in written), encoding="utf-8")
    print(OUT, len(written))


if __name__ == "__main__":
    main()
