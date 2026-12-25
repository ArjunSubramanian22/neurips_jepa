"""Cell-2 mismatch check (docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md, section 3): is the early collapsed SIGReg of the
block-batch runs (logged 9.2-11.4 over steps 300-500, window mean about 11 including step 100) above the
optimized price 8.77 because the step-500 code is not yet the price-optimal layout code? CPU only.

At ckpt_500 of kill_e2_c2_s{0,1}, on 8 x 16 block batches of training episodes (train-mode BatchNorm, as in training):
  actual       : SIGReg of the model's projector output
  layout_mean  : encoder output replaced by its per-layout mean over the batch (an exact layout code with the
                 model's own atoms), then the model's projector
  reopt_from_model: the 64 per-layout mean encoder outputs (from held-out episodes) and the model's projector, then
                 optimized jointly by the price procedure (Adam 3e-3, 3000 steps); value before and after
  random_init_long: the price procedure from random atoms run 10,000 steps (convergence check of 8.77)
Output: reports/icml27/diversity/sigreg/mismatch_c2.json
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import data
from icml27.diversity import sigreg_prices as P
from icml27.diversity import train as T
from icml27.diversity.lewm_module import SIGReg
from icml27.diversity.model import WorldModel

OUT = Path("reports/icml27/diversity/sigreg/mismatch_c2.json")


def load(run, which):
    ck = torch.load(T.RUNS / run / f"ckpt_{which}.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    ds = data.Episodes(cfg["dataset"])
    m = WorldModel(cfg["encoder"], size=ds.meta["size"], action_dim=5 * ds.meta["action_dim"])
    m.load_state_dict(ck["model"])
    return m, cfg, ds


@torch.no_grad()
def measure(run, which="500", batches=40):
    m, cfg, ds = load(run, which)
    train_ep, val_ep = T.split_episodes(ds.meta["episodes"], cfg["seed"])
    sr = SIGReg()
    rng = np.random.default_rng(7)
    actual, layout_mean = [], []
    for _ in range(batches):
        state = rng.bit_generator.state
        ep = ds.block_episodes(rng, 128, train_ep, 8)
        rng.bit_generator.state = state
        pix, _ = ds.sample(rng, 128, train_ep, layouts=8)
        m.train()
        h = m.encoder(m.pixels(pix))  # (128*4, 192) pre-projector
        z = m.projector(h).view(128, 4, -1)
        actual.append(float(sr(z.transpose(0, 1))))
        u = torch.from_numpy(np.repeat(ds.units[ep], 4))
        hm = h.clone()
        for v in u.unique():
            hm[u == v] = h[u == v].mean(0)
        zm = m.projector(hm).view(128, 4, -1)
        layout_mean.append(float(sr(zm.transpose(0, 1))))
    m.eval()
    atoms = []
    for v in range(64):
        eps = val_ep[ds.units[val_ep] == v][:4]
        pix = torch.from_numpy(np.ascontiguousarray(ds.pixels[eps][:, ::10]))
        atoms.append(m.encoder(m.pixels(pix)).mean(0))
    return m, torch.stack(atoms), {"actual": (float(np.mean(actual)), float(np.std(actual) / np.sqrt(batches))),
                                   "layout_mean": (float(np.mean(layout_mean)), float(np.std(layout_mean) / np.sqrt(batches)))}


def reopt(atoms, projector, steps=3000, reps=300, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sr = SIGReg()
    A = torch.nn.Parameter(atoms.clone())
    proj = copy.deepcopy(projector).train()
    opt = torch.optim.Adam([A, *proj.parameters()], lr=3e-3)

    def stat():
        idx = P.draw(rng, 64, 128, 8)
        x = A[idx][:, None].expand(128, 4, 192).reshape(128 * 4, 192)
        return sr(proj(x).reshape(128, 4, 192).transpose(0, 1))

    with torch.no_grad():
        before = float(np.mean([float(stat()) for _ in range(100)]))
    trace = []
    for i in range(steps):
        loss = stat()
        opt.zero_grad(), loss.backward(), opt.step()
        if (i + 1) % 500 == 0:
            trace.append((i + 1, float(loss)))
    with torch.no_grad():
        after = float(np.mean([float(stat()) for _ in range(reps)]))
    return before, after, trace


def main():
    torch.set_num_threads(4)
    res = {}
    for s in (0, 1):
        run = f"kill_e2_c2_s{s}"
        m, atoms, r = measure(run)
        b, a, tr = reopt(atoms, m.projector)
        r.update(reopt_from_model_before=b, reopt_from_model_after=a, reopt_trace=tr)
        res[run] = r
        print(run, json.dumps(r), flush=True)
    long = [P.collapse_price(64, 128, 8, seed, steps=10000) for seed in (0, 1)]
    res["random_init_10000_steps"] = long
    print("long", long, flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
