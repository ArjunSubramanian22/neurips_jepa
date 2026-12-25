"""Prices for the reduced SIGReg kill test (docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md, "Kill test"). CPU only.

(1) Collapse price S_c: the SIGReg value of an exact layout-identity code. Pool atoms (one per layout) pass
    through the model's projector MLP(192, 512, 192, BatchNorm1d) in train mode, 4 frames per episode
    constant in time; atoms and projector are optimized jointly to minimize E[SIGReg] under the batch rule:
      random  : N layouts drawn uniformly with replacement from a pool of K (the default sampler, since
                episodes are drawn uniformly and layouts have equal counts);
      block G : G of the K layouts drawn without replacement, N/G episodes each.
    Same optimizer and steps as sigreg_atoms.py (Adam 3e-3, 3000 steps); two optimization seeds.
(2) Healthy price shift: SIGReg of cached latents of healthy encoders (eval mode), random vs block batches
    and N = 128 vs smaller N, sampled exactly like training (4 frames 5 apart, random start). Used only as a
    shift added to the logged training value of the healthy reference.
Output: reports/icml27/diversity/sigreg/prices.json
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from icml27.diversity import data
from icml27.diversity.lewm_module import MLP, SIGReg

OUT = Path("reports/icml27/diversity/sigreg/prices.json")
D, T = 192, 4
RUNS = Path("/Users/Arjun/icml27_durable/runs")


def draw(rng, K, N, G):
    if G is None:
        return torch.from_numpy(rng.integers(0, K, N))
    ch = rng.choice(K, G, replace=False)
    return torch.from_numpy(np.repeat(ch, N // G))


def collapse_price(K, N, G, seed, steps=3000, reps=300):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sr = SIGReg()
    A = nn.Parameter(torch.randn(K, D))
    proj = MLP(D, 512, D, norm_fn=nn.BatchNorm1d)
    opt = torch.optim.Adam([A, *proj.parameters()], lr=3e-3)

    def stat():
        idx = draw(rng, K, N, G)
        x = A[idx][:, None].expand(N, T, D).reshape(N * T, D)
        return sr(proj(x).reshape(N, T, D).transpose(0, 1))

    for _ in range(steps):
        loss = stat()
        opt.zero_grad(), loss.backward(), opt.step()
    with torch.no_grad():
        v = [float(stat()) for _ in range(reps)]
    return float(np.mean(v)), float(np.std(v) / np.sqrt(reps))


def cached_price(run, ds_name, N, G, reps=200, seed=0):
    lat = np.load(RUNS / run / f"latents_{ds_name}.npy", mmap_mode="r")
    ds = data.Episodes(ds_name)
    eps = np.arange(len(lat))
    rng = np.random.default_rng(seed)
    sr = SIGReg()
    span = data.FRAMESKIP * (data.STEPS - 1)
    out = []
    with torch.no_grad():
        for _ in range(reps):
            ep = rng.choice(eps, size=N) if G is None else ds.block_episodes(rng, N, eps, G)
            t = rng.integers(0, data.LENGTH - span - data.FRAMESKIP + 1, size=N)
            fr = t[:, None] + data.FRAMESKIP * np.arange(data.STEPS)
            z = torch.from_numpy(np.asarray(lat[ep[:, None], fr], np.float32))
            out.append(float(sr(z.transpose(0, 1))))
    return float(np.mean(out)), float(np.std(out) / np.sqrt(reps))


COLLAPSE = [(64, 128, None), (64, 128, 32), (64, 128, 16), (64, 128, 8),
            (16, 128, None), (16, 16, None), (16, 8, None), (8, 128, None)]
CACHED = [("e2_enc_K64_s0_tv3idm", "e2_K64_s0", ((128, None), (128, 32), (128, 16), (128, 8))),
          ("e3b_enc_K64_s0", "e3b_K64_s0", ((128, None), (128, 32), (128, 16), (128, 8))),
          ("e2_enc_K8_s0", "e2_K8_s0", ((128, None), (16, None), (8, None), (128, 8))),
          ("e2_enc_K64_s0", "e2_K64_s0", ((128, None), (128, 8))),
          ("e1_home_conv_s0", "e1_nominal_1m", ((128, None), (16, None)))]


def tasks():
    out = [("collapse", K, N, G, seed) for K, N, G in COLLAPSE for seed in (0, 1)]
    out += [("cached", run, ds, N, G) for run, ds, cells in CACHED for N, G in cells]
    return out


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args(argv)
    if a.merge:
        rows = [json.loads(l) for i in range(a.parts) for l in (OUT.parent / f"prices_part{i}.jsonl").read_text().splitlines()]
        key = {t: i for i, t in enumerate(map(str, tasks()))}
        rows.sort(key=lambda r: key[r["task"]])
        res = {"collapse": [r for r in rows if r["task"].startswith("('collapse'")],
               "healthy_cached": [r for r in rows if r["task"].startswith("('cached'")]}
        OUT.write_text(json.dumps(res, indent=1))
        return
    torch.set_num_threads(3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    part = OUT.parent / f"prices_part{a.part}.jsonl"
    for i, t in enumerate(tasks()):
        if i % a.parts != a.part:
            continue
        if t[0] == "collapse":
            _, K, N, G, seed = t
            m, se = collapse_price(K, N, G, seed)
            row = {"K": K, "N": N, "G": G, "seed": seed, "S_c": m, "se": se}
        else:
            _, run, ds_name, N, G = t
            m, se = cached_price(run, ds_name, N, G)
            row = {"run": run, "dataset": ds_name, "N": N, "G": G, "S": m, "se": se}
        row["task"] = str(t)
        print(json.dumps(row), flush=True)
        with open(part, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
