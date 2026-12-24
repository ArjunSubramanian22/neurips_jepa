"""Phase 0: reproduce released LeWM in its native TwoRoom setting on fresh goals.

Uses the released checkpoint and evaluation recipe exactly as replayed by
icml27.official_room (CEM 300 samples, 30 iterations, 30 elites, horizon 5,
action block 5, 50-step budget, goal 25 dataset steps ahead). Goals are 200
new dataset rows drawn with seed 300000, disjoint from the 50 rows scored
earlier with seed 42.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
import torch

from icml27.hard_lewm import setup
from icml27.hard_room import TwoRoomEnv, reset
from icml27.official_room import BLOCK, BUDGET, HORIZON, ITERATIONS, SAMPLE_COUNT, cem, latent, normalized

DATASET = Path("/private/tmp/icml-official-room/tworoom.h5")
OUT = Path("reports/icml27/diversity/phase0/lewm_native")
GOALS, SEED, PRIOR_SEED, PRIOR_GOALS = 200, 300000, 42, 50


def rows(data):
    episode = data["ep_idx"][:]
    last = data["ep_len"][:][episode] - 26
    valid = np.flatnonzero(data["step_idx"][:] <= last)
    prior = set(np.random.default_rng(PRIOR_SEED).choice(len(valid) - 1, size=PRIOR_GOALS, replace=False).tolist())
    order = np.random.default_rng(SEED).permutation(len(valid) - 1)
    chosen = [i for i in order if i not in prior][:GOALS]
    idx = valid[np.array(chosen)]
    np.testing.assert_array_equal(episode[idx], episode[idx + 25])
    return idx


@torch.no_grad()
def run(shard, shards):
    _, _, advance = setup("room")
    torch.set_num_threads(3)
    model = advance.world_model
    env = TwoRoomEnv()
    OUT.mkdir(parents=True, exist_ok=True)
    with h5py.File(DATASET) as f:
        selected = rows(f)
        actions = f["action"][:]
        finite = actions[np.isfinite(actions).all(1)]
        center, scale = finite.mean(0), finite.std(0)
        generator = torch.Generator()
        for num, row in enumerate(selected):
            if num % shards != shard or (OUT / f"{num:03}.json").exists():
                continue
            generator.manual_seed(SEED + num)
            start, goal = f["proprio"][row], f["proprio"][row + 25]
            x, g = normalized([f["pixels"][row], f["pixels"][row + 25]]).split(1)
            native = reset(env, SEED + num, start, goal)
            image_mae = float(np.abs(native.astype(float) - f["pixels"][row]).mean())
            goal_z = latent(model, g)
            begin, executed, done, dist = perf_counter(), [], False, float(np.linalg.norm(start - goal))
            initial = dist
            for step in range(0, BUDGET, HORIZON * BLOCK):
                state = latent(model, x if step == 0 else normalized([env.render()]))
                plan = cem(model, state, goal_z, generator, ITERATIONS) * scale + center
                for a in plan:
                    _, _, done, _, info = env.step(a)
                    dist = float(info["distance_to_target"])
                    executed.append([float(a[0]), float(a[1])])
                    if done:
                        break
                if done:
                    break
            record = {
                "goal": num, "row": int(row), "episode": int(f["ep_idx"][row]),
                "start": np.asarray(start).tolist(), "target": np.asarray(goal).tolist(),
                "initial_distance": initial, "final_distance": dist, "success": bool(done),
                "steps": len(executed), "actions": executed, "start_rgb_mae": image_mae,
                "seconds": perf_counter() - begin,
            }
            tmp = OUT / f"{num:03}.json.tmp"
            tmp.write_text(json.dumps(record))
            tmp.replace(OUT / f"{num:03}.json")
            print(num, int(done), round(dist, 2), round(record["seconds"], 1), flush=True)


def summarize():
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("[0-9]*.json"))]
    frame = pd.DataFrame([{k: v for k, v in r.items() if k != "actions"} for r in recs])
    frame.to_csv(OUT.parent / "lewm_native_goals.csv", index=False)
    print(len(frame), int(frame.success.sum()), frame.seconds.mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=("run", "summarize"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    run(a.shard, a.shards) if a.operation == "run" else summarize()
