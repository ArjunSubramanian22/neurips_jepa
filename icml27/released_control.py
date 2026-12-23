"""Closed-loop selection with observed histories. No test labels enter model scoring."""

import sys
import time

import numpy as np
import pandas as pd
import torch

from icml27.released import CACHE, OUT, load

TRAIN = range(95200, 95248)
TEST = range(95248, 95344)
ARMS = ["released", "mse", "unit", "weak", "target"]


def bank(name, seed):
    path = CACHE / name / f"{seed}.pt"
    for _ in range(300):
        if path.exists():
            b = torch.load(path, weights_only=True)
            if b["out"].shape == b["z"][2:].shape:
                return b
        time.sleep(2)
    raise TimeoutError(path)


def solve(mx, my, vx, vy, cov, weight, floor):
    sx = vx.sqrt()
    assert (sx > 0).all()
    optimum = cov.abs() / sx
    fitted = torch.maximum(optimum, torch.minimum(floor, optimum + weight / 2))
    gain = torch.where(cov < 0, -1.0, 1.0) * fitted / sx
    return gain, my - gain * mx


def calibrate(name):
    stats = torch.zeros(5, 384, dtype=torch.double)
    n = 0
    for seed in TRAIN:
        b = bank(name, seed)
        x, y = [v[:, :, :384].flatten(0, 1).double() for v in (b["out"], b["z"][2:])]
        stats += torch.stack([t.sum(0) for t in (x, y, x * x, y * y, x * y)])
        n += len(x)
    mx, my, xx, yy, xy = stats / n
    vx, vy, cov = xx - mx**2, yy - my**2, xy - mx * my
    params = {"released": (torch.ones_like(mx), torch.zeros_like(mx))}
    for arm, weight in [("mse", 0.0), ("unit", 1.0), ("weak", 0.1), ("target", 1.0)]:
        params[arm] = solve(
            mx,
            my,
            vx,
            vy,
            cov,
            weight,
            vy.sqrt() if arm == "target" else torch.ones_like(mx),
        )
    table = pd.DataFrame(
        {"mean_x": mx, "mean_y": my, "var_x": vx, "var_y": vy, "cov": cov}
    )
    for key, (g, b) in params.items():
        table[key + "_gain"] = g
        table[key + "_bias"] = b
    table.to_csv(OUT / f"{name}_calibration.csv", index=False)
    print(
        name, "active", int((params["unit"][0] != params["mse"][0]).sum()), flush=True
    )
    return torch.stack([torch.stack(params[k]) for k in ARMS]).float()


def adapt(y, params):
    visual = y[None, :, :, :384] * params[:, 0, None, None] + params[:, 1, None, None]
    return torch.cat([visual, y[None, :, :, 384:].expand(len(params), -1, -1, -1)], -1)


def chase(first, second, policy):
    # Each cost array has candidate nodes as rows and eight terminal goals as columns.
    goal = np.arange(8)
    node = np.ones(8, dtype=int)
    for t in range(3):
        if t < 2 and policy != "greedy":
            candidates = 4 * node[:, None] + np.arange(4)
            best = second[candidates - 4, goal[:, None]].argmin(1)
            if policy == "commit":
                node = 4 * node + best
                break
            node = node * 2 + best // 2
        else:
            options = 2 * node[:, None] + np.arange(2)
            node = node * 2 + first[options - 2, goal[:, None]].argmin(1)
    if policy == "commit":
        options = 2 * node[:, None] + np.arange(2)
        node = node * 2 + first[options - 2, goal[:, None]].argmin(1)
    return node


def costs(y, goals):
    return (
        torch.cdist(
            y[..., :384].flatten(-2),
            goals[:, :, :384].flatten(1),
            compute_mode="use_mm_for_euclid_dist",
        )
        .square()
        .div(384 * 256)
        .numpy()
    )


@torch.no_grad()
def evaluate(data, advance, params, seed):
    z, u, y = data["z"], data["u"], data["y"]
    first = adapt(data["out"], params)
    # For each possible grandchild 4..15, restore measured node 1,2 or 3,
    # append its predicted child and pass the next two action blocks.
    k = torch.arange(4, 16)
    context = torch.stack(
        [z[k // 4].expand(len(params), -1, -1, -1), first[:, k // 2 - 2]], 2
    )
    acts = u[torch.stack([k // 2, k], 1)].expand(len(params), -1, -1, -1)
    outputs = torch.cat(
        [
            advance(h, a)
            for h, a in zip(context.flatten(0, 1).split(6), acts.flatten(0, 1).split(6))
        ]
    )
    second = (
        outputs.reshape(len(params), 12, 256, -1)[..., :384] * params[:, 0, None, None]
        + params[:, 1, None, None]
    )
    c1, c2 = costs(first, z[8:]), costs(second, z[8:])
    assert np.isfinite(c1).all() and np.isfinite(c2).all()
    pos = y[:, 2:4].double().numpy()
    dist = np.linalg.norm(pos[:, None] - pos[None, 8:], axis=-1)
    rows = []
    for j, arm in enumerate(ARMS + ["oracle"]):
        if arm == "oracle":
            a, b = dist[2:], dist[4:]
        else:
            a, b = c1[j], c2[j]
        for policy in ["mpc", "greedy", "commit"]:
            leaf = chase(a, b, policy)
            for i, l in enumerate(leaf):
                rows.append(
                    [
                        seed,
                        arm,
                        policy,
                        i + 8,
                        l,
                        dist[l, i] / 512,
                        float(dist[l, i] < 10),
                        dist[1, i] / 512,
                    ]
                )
    for i in range(8):
        rows.append(
            [
                seed,
                "random",
                "mpc",
                i + 8,
                -1,
                dist[8:, i].mean() / 512,
                (dist[8:, i] < 10).mean(),
                dist[1, i] / 512,
            ]
        )
    return (
        pd.DataFrame(
            rows,
            columns=[
                "seed",
                "arm",
                "policy",
                "goal",
                "leaf",
                "error",
                "success",
                "initial",
            ],
        ),
        c1,
        c2,
    )


def run(name):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    params = calibrate(name)
    _, _, advance = load(name)
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    for seed in TEST:
        path = folder / f"{seed}.csv"
        if path.exists():
            continue
        result, c1, c2 = evaluate(bank(name, seed), advance, params, seed)
        np.savez_compressed(folder / f"{seed}.npz", first=c1, second=c2)
        result.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(name, seed, time.time(), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
