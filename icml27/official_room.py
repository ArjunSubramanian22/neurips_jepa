"""Replay the released LeWorldModel TwoRoom evaluation configuration."""

import argparse
from pathlib import Path
from time import perf_counter

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
import torch

from icml27.hard_lewm import setup
from icml27.hard_room import TwoRoomEnv, reset

OUT = Path("reports/icml27/stage1")
SAMPLE_COUNT, ELITE_COUNT, ITERATIONS = 300, 30, 30
HORIZON, BLOCK, BUDGET = 5, 5, 50


def normalized(images):
    x = torch.tensor(np.array(images)).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (x - mean) / std


def latent(model, pixels):
    return model.encode({"pixels": pixels[:, None]})["emb"][:, 0]


def pred_cost(model, state, goal, actions):
    # Same truncated history as JEPA.rollout. Encode images once per MPC query.
    embedded = model.action_encoder(actions)
    hist = state.expand(len(actions), 1, -1)
    for t in range(actions.shape[1]):
        x = model.predict(hist[:, -3:], embedded[:, max(0, t - 2) : t + 1])[:, -1:]
        hist = torch.cat([hist, x], 1)
    return (hist[:, -1] - goal).square().sum(1)


def cem(model, state, goal, generator, iterations=ITERATIONS):
    mean = torch.zeros(HORIZON, 2 * BLOCK)
    std = torch.ones_like(mean)
    for _ in range(iterations):
        actions = mean + std * torch.randn(
            SAMPLE_COUNT, HORIZON, 2 * BLOCK, generator=generator
        )
        actions[0] = mean
        costs = pred_cost(model, state, goal, actions)
        assert torch.isfinite(costs).all()
        elite = actions[costs.topk(ELITE_COUNT, largest=False).indices]
        mean = elite.mean(0)
        std = elite.std(0)
    return mean.numpy().reshape(-1, 2)


def data_rows(data):
    episode = data["ep_idx"][:]
    last = data["ep_len"][:][episode] - 26
    valid = np.flatnonzero(data["step_idx"][:] <= last)
    sample = np.random.default_rng(42).choice(len(valid) - 1, size=50, replace=False)
    idx = np.sort(valid[sample])
    np.testing.assert_array_equal(episode[idx], episode[idx + 25])
    return idx


def parity(model, x, g):
    action = torch.randn(
        17, HORIZON, BLOCK * 2, generator=torch.Generator().manual_seed(7)
    )
    ours = pred_cost(model, latent(model, x), latent(model, g), action)
    info = {
        "pixels": x[None, None].expand(1, 17, -1, -1, -1, -1),
        "goal": g[None, None].expand(1, 17, -1, -1, -1, -1),
        "action": action[None],
    }
    theirs = model.get_cost(info, action[None])[0]
    torch.testing.assert_close(ours, theirs, rtol=2e-5, atol=2e-4)
    return float((ours - theirs).abs().max())


@torch.no_grad()
def run(path, pilot, shard=0, shards=1):
    _, _, advance = setup("room")
    torch.set_num_threads(4)
    model = advance.world_model
    env = TwoRoomEnv()
    name = "official_pilot" if pilot else "official"
    directory = OUT / name
    directory.mkdir(parents=True, exist_ok=True)
    with h5py.File(path) as f:
        rows = data_rows(f)
        all_actions = f["action"][:]
        finite = all_actions[np.isfinite(all_actions).all(1)]
        center, scale = finite.mean(0), finite.std(0)
        print("action mean", center, "sd", scale, "data rows", len(all_actions))
        generator = torch.Generator().manual_seed(42)
        for num, row in enumerate(rows[:2] if pilot else rows):
            if num % shards != shard:
                continue
            # Per-episode seed keeps the trials restartable. The official solver
            # advances one device generator across batches and solves.
            generator.manual_seed(42 + num)
            save = directory / f"{num:02}.csv"
            if save.exists():
                continue
            start, goal = f["proprio"][row], f["proprio"][row + 25]
            x, g = normalized([f["pixels"][row], f["pixels"][row + 25]]).split(1)
            parity_error = parity(model, x, g) if num == 0 else np.nan
            native_image = reset(env, num, start, goal)
            image_mae = np.abs(native_image.astype(float) - f["pixels"][row]).mean()
            goal_z = latent(model, g)
            dist = float(np.linalg.norm(start - goal))
            start_distance = dist
            start_clock = perf_counter()
            trace = []
            iterations = 2 if pilot else ITERATIONS
            for step in range(0, BUDGET, HORIZON * BLOCK):
                state = latent(model, x if step == 0 else normalized([env.render()]))
                actions = (
                    cem(model, state, goal_z, generator, iterations) * scale + center
                )
                for i, a in enumerate(actions):
                    _, _, done, _, info = env.step(a)
                    dist = float(info["distance_to_target"])
                    trace.append(
                        [
                            num,
                            int(row),
                            int(f["ep_idx"][row]),
                            start_distance,
                            step + i + 1,
                            float(a[0]),
                            float(a[1]),
                            dist,
                            int(done),
                            image_mae,
                            parity_error,
                            (step // 25 + 1) * SAMPLE_COUNT * iterations,
                            perf_counter() - start_clock,
                        ]
                    )
                    if done:
                        break
                if done:
                    break
            d = pd.DataFrame(
                trace,
                columns=[
                    "trial",
                    "row",
                    "episode",
                    "initial_distance",
                    "step",
                    "ax",
                    "ay",
                    "distance",
                    "success",
                    "start_rgb_mae",
                    "cost_parity_max",
                    "candidate_scores",
                    "seconds",
                ],
            )
            temp = save.with_suffix(".tmp")
            d.to_csv(temp, index=False)
            temp.replace(save)
            print(
                num,
                int(row),
                "success",
                int(done),
                "distance",
                round(dist, 2),
                "seconds",
                round(trace[-1][-1], 2),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    run(args.dataset, args.pilot, args.shard, args.shards)
