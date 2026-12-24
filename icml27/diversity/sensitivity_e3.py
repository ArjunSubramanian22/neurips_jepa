"""Local latent sensitivity to block rotation and translation (E3 diagnosis).

For 200 random dataset states, the median latent L2 change when the block is
rotated by d degrees, or block and pusher are shifted by d px, relative to the
median distance between latents of two unrelated dataset frames.
Usage: python3.13 -m icml27.diversity.sensitivity_e3 RUN ENV SIZE DATASET
"""
import sys

import numpy as np
import torch

from icml27.diversity import data, envs
from icml27.diversity.cost import load_world_model

run, env_name, size, dataset = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
m, _ = load_world_model(run, "mps")
E = envs.get(env_name)
E.SIZE = size
u = E.NOMINAL
ds = data.Episodes(dataset)
rng = np.random.default_rng(3)
idx = rng.integers(0, ds.meta["episodes"], 200), rng.integers(0, 101, 200)
base = np.asarray(ds.states[idx[0], idx[1]], np.float64)


@torch.no_grad()
def enc(st):
    return m.encode(torch.from_numpy(E.render_many([u] * len(st), st))[:, None].to("mps"))[:, 0].cpu().numpy()


z0 = enc(base)
scale = float(np.median(np.linalg.norm(z0 - z0[rng.permutation(200)], axis=1)))
out = {"run": run, "unrelated": round(scale, 3)}
for d in (5, 10, 20, 45):
    t = base.copy()
    t[:, 4] += np.radians(d)
    out[f"rot{d}"] = round(float(np.median(np.linalg.norm(enc(t) - z0, axis=1))) / scale, 3)
for d in (5, 10, 20):
    t = base.copy()
    t[:, [0, 2]] += d
    out[f"shift{d}"] = round(float(np.median(np.linalg.norm(enc(t) - z0, axis=1))) / scale, 3)
print(out)
