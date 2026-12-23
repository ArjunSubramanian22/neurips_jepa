"""Paired doorway navigation in Stable Worldmodel's TwoRoom-v1."""

import copy
import sys

import numpy as np
import torch
from stable_worldmodel.envs.two_room.env import TwoRoomEnv

from icml27.hard import OUT
from icml27.hard_lewm import setup, tune
from icml27.released import CACHE

MOVES = torch.tensor(
    [[x, y] for x in (-1.0, 0.0, 1.0) for y in (-1.0, 0.0, 1.0) if (x, y) != (0.0, 0.0)]
)
SEEDS = range(96700, 96732)


def reset(env, seed, start, target):
    env.reset(
        seed=seed, options={"variation": [], "state": start, "target_state": target}
    )
    return env.render()


def move(env, u):
    for _ in range(5):
        env.step(u)
    return env.agent_position.numpy().copy()


def layout(seed, detour):
    rng = np.random.default_rng(seed)
    direction = 1 if seed % 2 else -1
    x = 112 - direction * rng.uniform(40, 70)
    n = int(np.ceil((abs(x - 112) + rng.uniform(38, 60)) / 25))
    k = int(rng.integers(2, 5)) if detour else 0
    y = 49 + rng.uniform(-2, 2) + k * 25
    return (
        [x, y],
        [x + direction * 25 * n, y],
        [(0, -1)] * k + [(direction, 0)] * n + [(0, 1)] * k,
    )


def train(env, encode, step):
    rng = np.random.default_rng(20261223)
    obs, acts = [], []
    for seed in range(96000, 96192):
        start = [rng.uniform(32, 95), rng.uniform(32, 190)]
        if seed % 2:
            start[0] = 224 - start[0]
        obs.append(reset(env, seed, start, [60, 49]))
        pair = MOVES[rng.integers(8, size=2)]
        for u in pair:
            move(env, u)
            obs.append(env.render())
        acts.append(pair)
    z = encode(obs).reshape(192, 3, 1, -1)
    tune("room", step, z[:, :2], torch.stack(acts), z[:, 2])


def plan(step, h, prev, goal, remaining):
    a = torch.stack([prev.expand_as(MOVES), MOVES], 1)
    first = step(h.expand(8, -1, -1, -1), a)
    y = first
    if remaining >= 2:
        x = torch.stack([h[-1].expand_as(y), y], 1).repeat_interleave(8, 0)
        u = MOVES.repeat(8, 1)
        y = step(x, torch.stack([MOVES.repeat_interleave(8, 0), u], 1))
        if remaining >= 3:
            y = step(torch.stack([x[:, 1], y], 1), torch.stack([u, u], 1))
    cost = (y - goal).square().mean((1, 2))
    assert torch.isfinite(cost).all()
    return int(cost.argmin()) // (8 if remaining >= 2 else 1), cost.numpy(), first


@torch.no_grad()
def evaluate(env, encode, step, weights, seed, detour, greedy=False):
    start, target, witness = layout(seed, detour)
    reset(env, seed, start, target)
    assert len(witness) <= 14
    for u in witness:
        end = move(env, u)
    np.testing.assert_allclose(end, target, atol=0.001)
    goal = encode([env.render()])[0]
    data = {"start": start, "goal": target, "witness": witness}
    features = {}
    for arm, w in weights.items():
        step.predictor.load_state_dict(w)
        first = reset(env, seed, start, target)
        h = encode([first]).expand(2, -1, -1)
        prev = torch.zeros(2)
        actions, states, costs = [], [], []
        for t in range(14):
            i, c, pred = plan(step, h, prev, goal, 1 if greedy else 14 - t)
            if arm.endswith("_mask") and actions:
                scores = c.reshape(8, -1).min(1)
                reverse = int(torch.where((MOVES == -prev).all(1))[0].item())
                scores[reverse] = np.inf
                i = int(scores.argmin())
            actions.append(i)
            costs.append(np.pad(c, (0, 64 - len(c)), constant_values=np.nan))
            prev = MOVES[i]
            pos = move(env, prev)
            states.append(pos)
            key = tuple(actions)
            if key not in features:
                features[key] = encode([env.render()])[0]
            if not t:
                j = (
                    i
                    if arm == next(iter(weights))
                    else data[next(iter(weights)) + "_actions"][0]
                )
                data[arm + "_paired_mse"] = float(
                    (pred[j] - features[(j,)]).square().mean()
                )
            h = torch.stack([h[-1], features[key]])
            if np.linalg.norm(pos - target) < 16:
                break
        data[arm + "_actions"] = actions
        data[arm + "_states"] = states
        data[arm + "_costs"] = costs
    return data


def run(greedy=False):
    _, encode, step = setup("room")
    env = TwoRoomEnv()
    folder = OUT / ("room_greedy" if greedy else "room")
    folder.mkdir(exist_ok=True)
    weights = {"released": copy.deepcopy(step.predictor.state_dict())}
    if not all((CACHE / f"tuned_room_{a}.pt").exists() for a in ["mse", "unit"]):
        train(env, encode, step)
    for a in ["mse", "unit"]:
        weights[a] = torch.load(CACHE / f"tuned_room_{a}.pt", weights_only=True)
    for seed in SEEDS:
        for detour in [0, 1]:
            path = folder / f"{seed}_{detour}.npz"
            if path.exists():
                continue
            data = evaluate(env, encode, step, weights, seed, detour, greedy)
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(path)
            print(
                seed,
                detour,
                *[
                    round(np.linalg.norm(data[a + "_states"][-1] - data["goal"]), 2)
                    for a in weights
                ],
                flush=True,
            )


if __name__ == "__main__":
    run("greedy" in sys.argv)
