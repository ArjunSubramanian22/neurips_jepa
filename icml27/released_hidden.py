"""Exploratory test of pusher information in the terminal image. No training."""

import copy
import sys
import time

import numpy as np
import torch

from icml27.released import CACHE, OUT, load, tree
from icml27.released_control import TEST, bank, costs


@torch.no_grad()
def run(name):
    folder = OUT / (name + "_hidden")
    folder.mkdir(exist_ok=True)
    env, encode, advance = load(name)
    torch.set_num_threads(2)
    models = {}
    for arm in ["mse", "unit"]:
        model = copy.deepcopy(advance.predictor)
        model.load_state_dict(
            torch.load(CACHE / f"tuned_{name}_{arm}.pt", weights_only=True)
        )
        models[arm] = model.state_dict()
    for seed in TEST[-32:]:
        path = folder / f"{seed}.npz"
        if path.exists():
            continue
        for _ in range(300):
            if all(
                (OUT / f"{name}_tuned_{arm}" / f"{seed}.npz").exists() for arm in models
            ):
                break
            time.sleep(2)
        b = bank(name, seed)
        images, p, states, _ = tree(env, seed, hide_goal_agent=True)
        np.testing.assert_array_equal(states, b["y"].numpy())
        goals = encode(images[8:], np.zeros_like(p[8:]))
        z, u = b["z"], b["u"]
        result = {}
        for arm, weights in models.items():
            advance.predictor.load_state_dict(weights)
            k = torch.arange(2, 16)
            x = z[torch.stack([k // 4, k // 2], 1)]
            a = u[torch.stack([k // 2, k], 1)]
            first = torch.cat([advance(t, v) for t, v in zip(x.split(7), a.split(7))])
            k = torch.arange(4, 16)
            h = torch.stack([z[k // 4], first[k // 2 - 2]], 1)
            second = torch.cat(
                [advance(t, v) for t, v in zip(h.split(6), a[2:].split(6))]
            )
            with np.load(OUT / f"{name}_tuned_{arm}" / f"{seed}.npz") as check:
                for key, y in [("first", first), ("second", second)]:
                    np.testing.assert_allclose(costs(y, z[8:]), check[key], atol=1e-5)
                    result[arm + "_" + key] = costs(y, goals)
                    assert np.isfinite(result[arm + "_" + key]).all()
        np.savez_compressed(path, **result)
        print(name, seed, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
