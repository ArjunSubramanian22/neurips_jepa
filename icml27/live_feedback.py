"""Online audit without reading the action tree while choosing controls."""

import sys

import numpy as np
import pandas as pd
import torch

from icml27.released import OUT, load
from icml27.released_control import adapt, bank, costs


def step_block(env, command):
    for _ in range(5):
        obs, _, done, info = env.step(command)
        assert not done
    return obs, info["state"]


@torch.no_grad()
def run(name):
    # A single predeclared audit goal. No additional sample in inference.
    seed = 95248
    goal = 11
    env, encode, advance = load(name)
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    pos = rng.uniform(198, 314, 2)
    env.reset_to_state = np.r_[
        pos + rot @ np.array([rng.uniform(-35, 35), -31.0]), pos, angle, 0, 0
    ]
    commands = np.array([[-0.15, 0.17], [0.15, 0.17]]) @ rot.T
    env.seed(seed)
    env.reset()
    step_block(env, np.zeros(2))
    for bit in [goal >> 2, goal >> 1, goal]:
        target, _ = step_block(env, commands[bit % 2])

    def feature(obs):
        return encode(np.stack([obs["visual"]]), np.stack([obs["proprio"]]))[0]

    target = feature(target)[None]
    params = pd.read_csv(OUT / f"{name}_calibration.csv")
    rows = []
    for arm in ["released", "mse", "unit"]:
        param = torch.tensor(
            params[[arm + "_gain", arm + "_bias"]].values.T, dtype=torch.float
        )[None]
        env.seed(seed)
        obs, _ = env.reset()
        last = feature(obs)
        previous = np.zeros(2)
        obs, state = step_block(env, previous)
        node = 1
        for t in range(3):
            current = feature(obs)
            context = torch.stack([last, current])[None].expand(2, -1, -1, -1)
            acts = torch.tensor(
                np.stack([np.tile(previous, (2, 1)), commands], axis=1),
                dtype=torch.float,
            )
            y = adapt(advance(context, acts), param)[0]
            if t < 2:
                h = torch.stack([current.expand_as(y), y], 1).repeat_interleave(2, 0)
                a = torch.tensor(
                    np.stack([commands.repeat(2, 0), np.tile(commands, (2, 1))], 1),
                    dtype=torch.float,
                )
                y = adapt(advance(h, a), param)[0]
            action = int(costs(y, target).argmin()) // (2 if t < 2 else 1)
            previous = commands[action]
            last = current
            node = node * 2 + action
            obs, state = step_block(env, previous)
            rows.append([seed, goal, arm, t + 1, action, node, *state[2:4]])
    df = pd.DataFrame(
        rows,
        columns=[
            "seed",
            "goal",
            "arm",
            "stage",
            "action",
            "node",
            "block_x",
            "block_y",
        ],
    )
    cached = pd.read_csv(OUT / name / f"{seed}.csv")
    truth = bank(name, seed)["y"].numpy()
    for row in df.itertuples():
        np.testing.assert_allclose(
            [row.block_x, row.block_y], truth[row.node, 2:4], atol=1e-5
        )
        expected = int(
            cached[
                (cached.goal == goal)
                & (cached.arm == row.arm)
                & (cached.policy == "mpc")
            ].leaf.item()
        )
        assert row.node == expected >> (3 - row.stage)
    print(df.to_string(index=False))
    df.to_csv(OUT / f"{name}_live.csv", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
