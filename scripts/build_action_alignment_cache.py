#!/usr/bin/env python3
"""Train-split force-reversal forks for the alignment control comparison.

Validation, confirmation, and test episodes are not written. The planner
never reads this file.

    python3.13 scripts/build_action_alignment_cache.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.action_alignment import CounterfactualCache, fork_episode
from src.environments import environment_from_dict
from src.metrics.action_alignment_control import assert_train_cache

PROTOCOL = ROOT / "configs/experiments/action_alignment_control_v1.yaml"


def main() -> None:
    protocol = yaml.safe_load(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("select_on_test"):
        raise SystemExit("refusing a protocol that selects on test.")
    start, stop = protocol["train_episodes"]
    if int(start) != 0 or int(stop) != 1440:
        raise SystemExit("the train cache must be episodes 0:1440.")
    destination = ROOT / protocol["cache"]
    if destination.is_file():
        raise SystemExit(f"{destination} already exists.")
    spec = environment_from_dict(yaml.safe_load((ROOT / protocol["environment"]).read_text(encoding="utf-8")))
    if spec.environment_id != "mpm_high_excitation":
        raise SystemExit("the control cache must use the high-excitation actuator.")
    episodes: list[np.ndarray] = []
    times: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    for episode in range(int(start), int(stop)):
        cache = fork_episode(
            episode,
            list(range(15)),
            "force_reversal",
            dump_seed=0,
            episode_length=16,
            mpm=spec.mpm,
            hold=int(spec.command_hold),
        )
        episodes.append(cache.episode)
        times.append(cache.time)
        actions.append(cache.action_prime)
        frames.append(cache.frame_prime)
        if episode % 40 == 0:
            print(f"forked train episode {episode}", flush=True)
    merged = CounterfactualCache(
        "force_reversal",
        np.concatenate(episodes),
        np.concatenate(times),
        np.concatenate(actions),
        np.concatenate(frames),
    )
    assert_train_cache(merged.episode.tolist(), 1440)
    destination.parent.mkdir(parents=True, exist_ok=True)
    merged.save(destination)
    sidecar = {
        "family": "force_reversal",
        "environment_id": spec.environment_id,
        "command_hold": int(spec.command_hold),
        "action_gain": float(spec.mpm.action_gain),
        "episodes": [int(start), int(stop)],
        "includes_validation": False,
        "includes_test": False,
        "n_pairs": len(merged),
    }
    destination.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(destination, len(merged))


if __name__ == "__main__":
    main()
