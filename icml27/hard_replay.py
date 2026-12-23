"""Replay saved control sequences in the simulator without evaluating any network."""

import time

import numpy as np
import torch
from stable_worldmodel.envs.two_room.env import TwoRoomEnv

from icml27.dino import module
from icml27.hard import OUT, SEEDS, step_block, task
from icml27.hard_room import MOVES, move, reset


def replay_push(env, seed):
    restart, cmds, _, task_data = task(env, seed)
    memo = {}
    for name in ["jepa", "dino", "lewm"]:
        for arm in ["released", "mse", "unit"]:
            folder = name + "_released" if arm == "released" else name
            with np.load(OUT / folder / f"{seed}.npz") as b:
                for key, value in task_data.items():
                    np.testing.assert_array_equal(value, b[key])
                np.testing.assert_array_equal(b["commands"], cmds)
                actions = tuple(b[arm + "_actions"])
                if actions not in memo:
                    restart()
                    memo[actions] = np.stack(
                        [step_block(env, cmds[i])[1] for i in actions]
                    )
                np.testing.assert_array_equal(memo[actions], b[arm + "_states"])
    return len(memo)


def replay_room(env, seed, k):
    memo = {}
    for name in ["room", "room_greedy"]:
        with np.load(OUT / name / f"{seed}_{k}.npz") as b:
            reset(env, seed, b["start"], b["goal"])
            for u in b["witness"]:
                goal = move(env, u)
            np.testing.assert_allclose(goal, b["goal"], atol=0.001)
            for arm in ["released", "mse", "unit"]:
                actions = tuple(b[arm + "_actions"])
                if actions not in memo:
                    reset(env, seed, b["start"], b["goal"])
                    memo[actions] = np.stack([move(env, MOVES[i]) for i in actions])
                np.testing.assert_array_equal(memo[actions], b[arm + "_states"])
                if name == "room_greedy":
                    c = b[arm + "_costs"]
                    assert np.isnan(c[:, 8:]).all() and np.isfinite(c[:, :8]).all()
                    np.testing.assert_array_equal(c[:, :8].argmin(1), actions)
    return len(memo)


def run():
    torch.set_num_threads(1)
    env = module("evals/simu_env_planning/envs/pusht_env/pusht_env.py").PushTEnv(
        with_velocity=True, with_target=True
    )
    room = TwoRoomEnv()
    tasks = [("push", s, 0) for s in SEEDS] + [
        ("room", s, k) for s in range(96700, 96732) for k in (0, 1)
    ]
    while tasks:
        done = []
        for name, s, k in tasks:
            if name == "push":
                if not all(
                    (OUT / f / f"{s}.npz").exists()
                    for f in [
                        "dino",
                        "jepa",
                        "lewm",
                        "dino_released",
                        "jepa_released",
                        "lewm_released",
                    ]
                ):
                    continue
                n = replay_push(env, s)
            else:
                if not all(
                    (OUT / f / f"{s}_{k}.npz").exists() for f in ["room", "room_greedy"]
                ):
                    continue
                n = replay_room(room, s, k)
            print("verified", name, s, k, n, flush=True)
            done.append((name, s, k))
        tasks = [t for t in tasks if t not in done]
        if not done:
            time.sleep(10)


if __name__ == "__main__":
    run()
