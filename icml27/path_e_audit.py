"""Verify saved policy trajectories in the simulator and spot-check model scoring."""

import argparse

import numpy as np
import pandas as pd
import torch

from icml27.dino import module
from icml27.hard_room import TwoRoomEnv
from icml27.path_e import (
    BANK_SEEDS,
    FEATURES,
    OUT,
    SPLITS,
    Evaluator,
    wall_environment,
)


def replay(name):
    obj = Evaluator.__new__(Evaluator)
    obj.domain = name.split("_")[0]
    if obj.domain == "room":
        obj.env = TwoRoomEnv()
    elif obj.domain == "wall":
        obj.env, obj.observe = wall_environment()
    else:
        obj.env = module(
            "evals/simu_env_planning/envs/pusht_env/pusht_env.py"
        ).PushTEnv(with_velocity=True, with_target=True)
    folder = OUT / name
    count = 0
    states = 0
    for seed in SPLITS[name]:
        ep = obj.episode(seed)
        trace = pd.read_csv(folder / f"{seed}_trace.csv", float_precision="round_trip")
        labels = pd.read_csv(folder / f"{seed}.csv", float_precision="round_trip").iloc[
            0
        ]
        assert labels.condition == ep.condition and labels.threshold == ep.threshold
        for arm, group in trace.groupby("arm"):
            ep.restart()
            for row in group.itertuples(index=False):
                _, state = ep.execute(ep.commands[row.action])
                np.testing.assert_allclose(
                    state,
                    [getattr(row, f"state{i}") for i in range(len(state))],
                    atol=1e-6,
                )
                np.testing.assert_allclose(ep.error(state), row.error, atol=1e-6)
                states += 1
            assert len(group) == ep.budget or group.error.iloc[-1] < ep.threshold
            np.testing.assert_allclose(
                labels[f"{arm}_error"], group.error.iloc[-1], atol=1e-6
            )
            count += 1
    print(name, count, "replayed policy trajectories", states, "verified commands")


@torch.inference_mode()
def recompute(name):
    folder = OUT / name
    evaluator = Evaluator(name, folder)
    for seed in [SPLITS[name].start, SPLITS[name].start + 2]:
        row, paths = evaluator.trial(name, seed)
        labels = pd.read_csv(folder / f"{seed}.csv", float_precision="round_trip").iloc[
            0
        ]
        np.testing.assert_allclose(
            row[8:], labels[list(FEATURES)].to_numpy(dtype=float), rtol=1e-5, atol=1e-6
        )
        prior = pd.read_csv(folder / f"{seed}_trace.csv", float_precision="round_trip")
        np.testing.assert_array_equal([r[4] for r in paths], prior.action)
        np.testing.assert_allclose([r[5] for r in paths], prior.error, atol=1e-6)
    print(name, "initial features, choices and outcomes match on 2 goals")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", choices=SPLITS)
    cli.add_argument("--recompute", action="store_true")
    args = cli.parse_args()
    goals = [s for group in SPLITS.values() for s in group]
    refs = [s for group in BANK_SEEDS.values() for s in group]
    assert len(goals) == len(set(goals)) and not set(goals) & set(refs)
    torch.set_num_threads(1)
    if args.recompute:
        recompute(args.panel)
    else:
        replay(args.panel)
