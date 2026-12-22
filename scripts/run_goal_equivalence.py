#!/usr/bin/env python3
"""Score task-equivalent goal images. The probe records feasibility, not regret."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.goal_equivalence import (
    PROTOCOL,
    TASKS,
    ArmScene,
    assert_seed_ranges,
    attach_embedding_method,
    build_state,
    confirm,
    count_qualified_object_moves,
    measure_rest_drift,
    prediction_supported,
    protocol_hash,
    public_row,
    replay_exact,
    summarize_rows,
    timing_seeds,
    tolerances_from_measurement,
    xml_palette,
)
from src.registry import to_jsonable, utc_now
from src.train import load_model_from_checkpoint

OUT = ROOT / "experiments" / "runs" / "goal_equivalence_v1"


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n", encoding="utf-8")


def _device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def _action_moments() -> tuple[np.ndarray, np.ndarray]:
    meta = json.loads((ROOT / "outputs" / "mujoco_arm_campaign" / "metadata.json").read_text(encoding="utf-8"))
    actions = np.load(ROOT / "outputs" / "mujoco_arm_campaign" / "actions.npy").astype(np.float32)
    train = actions[: int(meta["n_train"])]
    flat = train.reshape(-1, train.shape[-1])
    return flat.mean(axis=0), np.maximum(flat.std(axis=0), 1e-6).astype(np.float32)


def _images_tensor(images: np.ndarray, device: torch.device) -> torch.Tensor:
    array = np.asarray(images, dtype=np.float32) / 255.0
    if array.ndim == 3:
        array = array[None, ...]
    tensor = torch.from_numpy(np.transpose(array, (0, 3, 1, 2))).to(device)
    return tensor.contiguous()


def _embed(model, family: str, images: np.ndarray, device: torch.device, *, target: bool) -> np.ndarray:
    frames = _images_tensor(images, device)
    with torch.no_grad():
        if family == "rssm":
            encoded = model.encode(frames)
        else:
            encoded = model.encode(frames, target=target)
    return encoded.detach().cpu().numpy()


def _predict(model, family: str, initial: np.ndarray, actions: np.ndarray, mean: np.ndarray, std: np.ndarray, device: torch.device) -> np.ndarray:
    frames = _images_tensor(initial, device)
    normalized = (np.asarray(actions, dtype=np.float32) - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    act = torch.from_numpy(np.ascontiguousarray(normalized)).to(device)
    with torch.no_grad():
        if family == "rssm":
            latent = model.encode(frames)
        else:
            latent = model.encode(frames, target=False)
        latent = latent.expand(act.shape[0], -1).contiguous()
        predicted = model.rollout(latent, act)[:, -1]
    return predicted.detach().cpu().numpy()


def _resnet(device: torch.device):
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()
    return model.to(device)


def _resnet_embed(model, images: np.ndarray, device: torch.device) -> np.ndarray:
    frames = _images_tensor(images, device)
    frames = torch.nn.functional.interpolate(
        frames,
        size=(int(PROTOCOL["resnet_resize"]), int(PROTOCOL["resnet_resize"])),
        mode="bilinear",
        align_corners=False,
    )
    mean = frames.new_tensor(PROTOCOL["imagenet_mean"])[None, :, None, None]
    std = frames.new_tensor(PROTOCOL["imagenet_std"])[None, :, None, None]
    with torch.no_grad():
        encoded = model((frames - mean) / std)
    return encoded.detach().cpu().numpy()


def _status_line(problem: dict) -> str:
    parts = []
    for task in TASKS:
        block = problem["tasks"][task]
        reason = block.get("reason") or "ok"
        parts.append(f"{task}={reason}")
    return f"seed {problem['seed']} " + " ".join(parts)


def _build(seeds: list[int], horizon: int, tolerances: dict, palette: dict) -> list[dict]:
    scene = ArmScene()
    problems = []
    try:
        for seed in seeds:
            problem = build_state(scene, int(seed), int(horizon), tolerances, palette)
            problems.append(problem)
            print(_status_line(problem), flush=True)
    finally:
        scene.close()
    return problems


def _both_ok(problem: dict) -> bool:
    return all(problem["tasks"][task].get("status") == "ok" for task in TASKS)


def _color_ratio(problems: list[dict], seg_key: str, color_key: str) -> float | None:
    ratios = []
    for problem in problems:
        block = problem["tasks"]["object_xy"]
        if block.get("status") != "ok":
            continue
        segmented = float(block[seg_key])
        if segmented <= 0.0:
            continue
        ratios.append(float(block[color_key]) / segmented)
    if not ratios:
        return None
    return float(np.median(ratios))


def _score_models(problems: list[dict], device: torch.device, *, use_resnet: bool) -> dict:
    mean, std = _action_moments()
    timed = {}
    for name, relative, family in PROTOCOL["checkpoints"]:
        path = ROOT / relative
        if not path.is_file():
            timed[name] = {"status": "missing"}
            print(f"{name} missing", flush=True)
            continue
        started = time.perf_counter()
        model, _cfg = load_model_from_checkpoint(path, device)
        model.eval()
        for problem in problems:
            goals = {}
            predicted_goals = {}
            for task in TASKS:
                block = problem["tasks"][task]
                if block.get("status") != "ok":
                    continue
                encoded = _embed(model, family, block["goal_images"], device, target=True)
                goals[task] = encoded
                predicted_goals[task] = encoded
            if problem["tasks"]["object_xy"].get("status") == "ok" or problem["tasks"]["arm_joints"].get("status") == "ok":
                visual = _embed(model, family, problem["candidate_images"], device, target=True)
                attach_embedding_method(problem, f"{name}_visual", visual, goals)
                predicted = _predict(model, family, problem["initial"], problem["candidate_actions"], mean, std, device)
                attach_embedding_method(problem, f"{name}_predicted", predicted, predicted_goals)
        del model
        timed[name] = {
            "status": "scored",
            "seconds": time.perf_counter() - started,
            "within_training_support": prediction_supported(family, int(problems[0]["horizon"])),
        }
        print(f"{name} scored in {timed[name]['seconds']:.1f}s", flush=True)
    if use_resnet:
        started = time.perf_counter()
        model = _resnet(device)
        for problem in problems:
            goals = {}
            for task in TASKS:
                block = problem["tasks"][task]
                if block.get("status") != "ok":
                    continue
                goals[task] = _resnet_embed(model, block["goal_images"], device)
            visual = _resnet_embed(model, problem["candidate_images"], device)
            attach_embedding_method(problem, "resnet18_visual", visual, goals)
        del model
        timed["resnet18"] = {"status": "scored", "seconds": time.perf_counter() - started, "within_training_support": False}
        print(f"resnet18 scored in {timed['resnet18']['seconds']:.1f}s", flush=True)
    return timed


def _save_figure(problem: dict, path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 4, figsize=(8.0, 4.2))
    for row, task in enumerate(TASKS):
        images = problem["tasks"][task]["goal_images"]
        for column in range(4):
            axes[row, column].imshow(images[column])
            axes[row, column].set_axis_off()
        axes[row, 0].set_title(task, loc="left", fontsize=9)
    figure.suptitle(f"first feasible development seed {problem['seed']}")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _write_rows(problems: list[dict], path: Path) -> list[dict]:
    rows = [public_row(problem) for problem in problems]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(to_jsonable(row)) + "\n")
    return rows


def _load_probe() -> dict:
    path = OUT / "probe.json"
    if not path.is_file():
        raise SystemExit("probe.json is missing. Run the probe before scoring.")
    probe = json.loads(path.read_text(encoding="utf-8"))
    if probe.get("protocol_hash") != protocol_hash():
        raise SystemExit("probe.json was written under a different protocol hash.")
    if probe.get("status") != "ready":
        raise SystemExit(f"probe status is {probe.get('status')}, not ready.")
    return probe


def probe(device: torch.device) -> None:
    assert_seed_ranges()
    started = time.perf_counter()
    scene = ArmScene()
    try:
        exact = replay_exact(scene, timing_seeds()[0])
        if not all(exact.values()):
            raise RuntimeError(f"simulator replay was not exact: {exact}")
        drift = measure_rest_drift(scene, timing_seeds())
        tolerances = tolerances_from_measurement(drift)
        support = {
            str(seed): count_qualified_object_moves(scene, seed, int(PROTOCOL["support_check_horizon"]), tolerances)
            for seed in timing_seeds()
        }
    finally:
        scene.close()
    chosen = None
    chosen_problems = None
    attempts = {}
    for horizon in PROTOCOL["task_horizons"]:
        began = time.perf_counter()
        problems = _build(timing_seeds(), int(horizon), tolerances, xml_palette())
        attempts[str(horizon)] = {
            "seconds": time.perf_counter() - began,
            "feasible": sum(_both_ok(problem) for problem in problems),
            "reasons": [_status_line(problem) for problem in problems],
        }
        if all(_both_ok(problem) for problem in problems):
            chosen = int(horizon)
            chosen_problems = problems
            break
    payload = {
        "created": utc_now(),
        "protocol_hash": protocol_hash(),
        "replay": exact,
        "rest_drift": drift,
        "tolerances": tolerances,
        "support_horizon": int(PROTOCOL["support_check_horizon"]),
        "support_qualified_counts": support,
        "horizon_attempts": attempts,
        "palette_source": "xml",
        "resnet18": "not_attempted",
    }
    if chosen is None or chosen_problems is None:
        payload["status"] = "infeasible"
        _write(OUT / "probe.json", payload)
        print("no task horizon made all four timing states feasible", flush=True)
        return
    object_ratio = _color_ratio(chosen_problems, "reference_seg_object_fraction", "reference_color_object_fraction")
    robot_ratio = _color_ratio(chosen_problems, "reference_seg_robot_fraction", "reference_color_robot_fraction")
    payload["color_object_over_seg"] = object_ratio
    payload["color_robot_over_seg"] = robot_ratio
    if object_ratio is None or object_ratio < 0.5 or robot_ratio is None or robot_ratio < 0.5:
        payload["status"] = "color_mask_failed"
        payload["horizon"] = chosen
        _write(OUT / "probe.json", payload)
        print("the XML color mask does not cover the segmented object or arm", flush=True)
        return
    encode_started = time.perf_counter()
    path = ROOT / PROTOCOL["checkpoints"][0][1]
    model, _cfg = load_model_from_checkpoint(path, device)
    images = np.concatenate([problem["candidate_images"] for problem in chosen_problems], axis=0)
    _embed(model, PROTOCOL["checkpoints"][0][2], images, device, target=True)
    encode_seconds = time.perf_counter() - encode_started
    del model
    resnet_status = "unavailable"
    if PROTOCOL["attempt_resnet18"]:
        try:
            resnet = _resnet(device)
            _resnet_embed(resnet, images[:4], device)
            del resnet
            resnet_status = "available"
        except Exception as exc:
            resnet_status = f"unavailable: {type(exc).__name__}: {exc}"
    construction = float(attempts[str(chosen)]["seconds"])
    n_timing = len(timing_seeds())
    scale = len(PROTOCOL["development_seeds"]) / n_timing
    projected = scale * construction + scale * encode_seconds * len(PROTOCOL["checkpoints"])
    if resnet_status == "available":
        projected += scale * encode_seconds
    payload.update(
        {
            "status": "ready",
            "horizon": chosen,
            "timing_encode_seconds": encode_seconds,
            "projected_develop_seconds": projected,
            "resnet18": resnet_status,
            "device": str(device),
            "probe_seconds": time.perf_counter() - started,
        }
    )
    for problem in chosen_problems:
        for block in problem["tasks"].values():
            block.pop("methods", None)
    _write(OUT / "probe.json", payload)
    print(
        f"ready horizon {chosen}; support counts {support}; projected develop {projected:.1f}s",
        flush=True,
    )


def _run_phase(phase: str, seeds: list[int], device: torch.device) -> dict:
    probe_record = _load_probe()
    if float(probe_record["projected_develop_seconds"]) > float(PROTOCOL["max_projected_seconds"]):
        raise SystemExit("projected runtime exceeds the predeclared cap.")
    tolerances = {key: float(value) for key, value in probe_record["tolerances"].items()}
    horizon = int(probe_record["horizon"])
    started = time.perf_counter()
    problems = _build(seeds, horizon, tolerances, xml_palette())
    model_times = _score_models(problems, device, use_resnet=probe_record.get("resnet18") == "available")
    rows = _write_rows(problems, OUT / f"{phase}_rows.jsonl")
    summary = summarize_rows(rows)
    feasible = next((problem for problem in problems if _both_ok(problem)), None)
    if phase == "develop" and feasible is not None:
        _save_figure(feasible, OUT / "example_goals.png")
    summary.update(
        {
            "created": utc_now(),
            "phase": phase,
            "protocol_hash": protocol_hash(),
            "horizon": horizon,
            "tolerances": tolerances,
            "seeds": [int(seed) for seed in seeds],
            "model_times": model_times,
            "seconds": time.perf_counter() - started,
            "prediction_note": (
                "Open-loop scores use the same candidate library. They are outside the "
                "one-step JEPA objective and the RSSM window of three transitions, so the gate ignores them."
            ),
            "support_qualified_counts": probe_record.get("support_qualified_counts"),
        }
    )
    _write(OUT / f"{phase}_summary.json", summary)
    print(json.dumps(to_jsonable(summary["gate"]), indent=2), flush=True)
    return summary


def develop(device: torch.device) -> None:
    _run_phase("develop", list(PROTOCOL["development_seeds"]), device)


def replicate(device: torch.device) -> None:
    develop_path = OUT / "develop_summary.json"
    if not develop_path.is_file():
        raise SystemExit("develop_summary.json is missing.")
    development = json.loads(develop_path.read_text(encoding="utf-8"))
    if development.get("protocol_hash") != protocol_hash():
        raise SystemExit("the development summary does not match the current protocol.")
    if not development.get("gate", {}).get("run_replication"):
        print("replication was not indicated by the development gate", flush=True)
        return
    replication = _run_phase("replicate", list(PROTOCOL["replication_seeds"]), device)
    checked = confirm(development["gate"], replication["gate"])
    _write(
        OUT / "confirmation.json",
        {"created": utc_now(), "protocol_hash": protocol_hash(), "confirmation": checked},
    )
    print(json.dumps(to_jsonable(checked), indent=2), flush=True)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"probe", "develop", "replicate"}:
        raise SystemExit("usage: scripts/run_goal_equivalence.py {probe,develop,replicate} [--device auto|cpu|mps]")
    requested = "cpu"
    if "--device" in sys.argv:
        requested = sys.argv[sys.argv.index("--device") + 1]
    device = _device(requested)
    phase = sys.argv[1]
    if phase == "probe":
        probe(device)
    elif phase == "develop":
        develop(device)
    else:
        replicate(device)


if __name__ == "__main__":
    main()
