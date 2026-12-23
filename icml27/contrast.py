"""Local action-cost contrasts on an empirical transition graph."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse.csgraph import shortest_path

from icml27.hard_results import estimate
from icml27.hard_room import CACHE, MOVES, TwoRoomEnv, layout, move, reset, setup

OUT = Path("reports/icml27/contrast")
ARMS = ["direct", "waypoint", "corrected", "edge", "empirical"]


def predict(step, z):
    x = z[:, None, None, :].expand(-1, 2, 1, -1)
    a = torch.stack([torch.zeros_like(MOVES), MOVES], 1)
    return step(x.repeat_interleave(8, 0), a.repeat(len(z), 1, 1)).reshape(
        len(z), 8, -1
    )


def cost(z, g):
    return (z - g).square().mean(-1)


def centered(x):
    return x - x.mean(-1, keepdim=True)


def scores(pred, real, bank_pred, w, goal):
    raw = cost(pred, goal)
    empirical = w @ cost(real, goal)
    adjustment = centered(empirical - w @ cost(bank_pred, goal))
    return raw, raw + adjustment, empirical


@torch.no_grad()
def bank(env, encode, step):
    path = OUT / "bank.npz"
    if not path.exists():
        rng = np.random.default_rng(20270219)
        rows = []
        for i in range(256):
            start = [rng.uniform(24, 98), rng.uniform(24, 200)]
            if i % 2:
                start[0] = 224 - start[0]
            obs = []
            for a in MOVES:
                first = reset(env, 98000 + i, start, [60, 49])
                move(env, a)
                obs.append(env.render())
            rows.append(encode([first, *obs])[:, 0])
            if i % 32 == 31:
                print("bank", i + 1, flush=True)
        z = torch.stack(rows)
        pred = torch.cat([predict(step, t) for t in z[:, 0].split(16)])
        np.savez_compressed(path, z=z.numpy(), pred=pred.numpy())
    with np.load(path) as f:
        z, pred = torch.tensor(f["z"]), torch.tensor(f["pred"])
    keys = z[:, 0]
    dist, idx = torch.cdist(z[:, 1:].flatten(0, 1), keys).min(1)
    graph = np.full((len(z), len(z)), np.inf)
    edge = np.full(graph.shape, -1, dtype=int)
    for i, (row, gap) in enumerate(zip(idx.reshape(-1, 8), dist.reshape(-1, 8))):
        for a, j in enumerate(row.tolist()):
            weight = 1 + float(gap[a]) / float(dist.median())
            if weight < graph[i, j]:
                graph[i, j] = weight
                edge[i, j] = a
    # Reverse graph so predecessor is the next hop towards the goal.
    _, route = shortest_path(graph.T.copy(), directed=True, return_predecessors=True)
    return keys, z[:, 1:], pred, edge, route


@torch.no_grad()
def run(confirm=False):
    folder = OUT / "confirm" if confirm else OUT
    folder.mkdir(exist_ok=True)
    _, encode, step = setup("room")
    step.predictor.load_state_dict(
        torch.load(CACHE / "tuned_room_mse.pt", weights_only=True)
    )
    env = TwoRoomEnv()
    keys, real, bpred, edge, route = bank(env, encode, step)
    rows = []
    traces = []
    for seed in range(97200, 97328) if confirm else range(97100, 97132):
        start, target, witness = layout(seed, 1)
        reset(env, seed, start, target)
        for a in witness:
            end = move(env, a)
        np.testing.assert_allclose(end, target, atol=0.001)
        goal = encode([env.render()])[0, 0]
        dest = int(cost(keys, goal).argmin())
        cache = {}
        for arm in ARMS:
            obs = reset(env, seed, start, target)
            for t in range(14):
                key = obs.tobytes()
                if key not in cache:
                    x = encode([obs])[:, 0]
                    pred = predict(step, x)[0]
                    d, ids = cost(keys, x).topk(4, largest=False)
                    w = 1 / (d + 1e-8)
                    w = w / w.sum()
                    node = int(ids[0])
                    j = route[dest, node]
                    a = edge[node, j] if j >= 0 else -1
                    local = real[node, a] if a >= 0 else goal
                    raw, corr, emp = scores(pred, real[ids], bpred[ids], w, local)
                    replay = a if a >= 0 else int(cost(real[node], goal).argmin())
                    cache[key] = (
                        node,
                        j,
                        replay,
                        dict(
                            zip(
                                ARMS,
                                [
                                    cost(pred, goal),
                                    raw,
                                    corr,
                                    cost(real[node], local),
                                    emp,
                                ],
                            )
                        ),
                    )
                node, j, replay, cs = cache[key]
                act = int(replay if arm == "edge" else cs[arm].argmin())
                pos = move(env, MOVES[act])
                dist = np.linalg.norm(pos - target)
                traces.append(
                    [seed, arm, t, node, j, act, *pos, dist, *cs[arm].tolist()]
                )
                if dist < 16:
                    break
                obs = env.render()
            rows.append([seed, arm, t + 1, dist, int(dist < 16)])
        print(seed, [round(r[3], 1) for r in rows[-5:]], flush=True)
    d = pd.DataFrame(rows, columns=["seed", "arm", "steps", "pixels", "success"])
    d.to_csv(folder / "episodes.csv", index=False)
    pd.DataFrame(
        traces,
        columns=[
            "seed",
            "arm",
            "stage",
            "node",
            "next",
            "action",
            "x",
            "y",
            "distance",
            *[f"cost{i}" for i in range(8)],
        ],
    ).to_csv(folder / "trace.csv", index=False)
    out = []
    for metric in ["success", "pixels"]:
        v = d.pivot(index="seed", columns="arm", values=metric)
        for ref in ARMS:
            out.append([metric, ref, v[ref].mean(), *estimate(v.corrected - v[ref])])
    report = pd.DataFrame(
        out,
        columns=[
            "metric",
            "reference",
            "mean_reference",
            "corrected_minus_reference",
            "lo",
            "hi",
        ],
    )
    report.to_csv(folder / "summary.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    run("confirm" in sys.argv)
