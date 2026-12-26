"""SADL check 1 (approved 26 December 2026; docs/ICML_DIVERSITY_SADL_ASSESSMENT.md): SADL's statistics on the encoder
output H, beside Z, on existing checkpoints only. No training.

Pairs (collapsed vs healthy under M1 + SIGReg, both seeds):
  E2 kill cell 1 (random, K64; pilot run final, 20k) vs kill cell 2 (block G8; ckpt 20k)
  sweep S1 (random, K64) vs S4 (block G16) at 5k
  E3b B1024 (random) vs B1024G32 (block) at 5k
Per run, for H and Z: SADL's f, erank, cos; our within-context share; the position probe (kill_test's ridge, its split).
Frames: E2 the run's held-out episodes (every 5th frame for f / erank / cos; all frames for the probe, as kill_test);
E3b bg_test's balanced probe (every 5th frame) and held-out episodes for the probe.
Reading (fixed in the assessment before this ran):
  collapsed runs with high f_H and a context-code H -> collapse upstream of the projector, not SADL's shared component;
  collapsed runs with f_H < 0.05 -> SADL's effect co-occurs.
"""

import json
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import data, smoke, swap
from icml27.diversity import kill_test as KT
from icml27.diversity import sadl_metrics as SM
from icml27.diversity import train as T
from icml27.diversity.model import WorldModel

OUT = smoke.path(Path("reports/icml27/diversity/sadl"), "sadl")
EXISTING = Path("/Users/Arjun/icml27_durable/runs")  # check 1 reads existing checkpoints only (read-only, also in smoke)
RUNS = [("E2_kill", "random", "e2_enc_K64_s{s}", "final", 20000), ("E2_kill", "block", "kill_e2_c2_s{s}", 20000, 20000),
        ("E2_sweep", "random", "sweep_e2_S1_s{s}", 5000, 5000), ("E2_sweep", "block", "sweep_e2_S4_s{s}", 5000, 5000),
        ("E3b", "random", "bg_e3b_B1024_s{s}", 5000, 5000), ("E3b", "block", "bg_e3b_B1024G32_s{s}", 5000, 5000)]


@torch.no_grad()
def encode_hz(model, ds, eps, device, frames=slice(None)):
    hs, zs = [], []
    for i in range(0, len(eps), 16):
        pix = torch.from_numpy(np.ascontiguousarray(ds.pixels[eps[i : i + 16]][:, frames])).to(device)
        b, t = pix.shape[:2]
        h = model.encoder(model.pixels(pix))
        z = model.projector(h)
        hs.append(h.view(b, t, -1).float().cpu().numpy())
        zs.append(z.view(b, t, -1).float().cpu().numpy())
    return np.concatenate(hs).astype(np.float64), np.concatenate(zs).astype(np.float64)


def probe(u, y, fit):
    d, k = u.shape[-1], y.shape[-1]
    r2 = KT.ridge_r2(u[fit].reshape(-1, d), y[fit].reshape(-1, k), u[~fit].reshape(-1, d), y[~fit].reshape(-1, k))
    return {"r2": r2, "r2_min": float(min(r2))}


def measure(run, which, device, runs_dir=None):
    path = (runs_dir or T.RUNS) / run / ("final.pt" if which == "final" else f"ckpt_{which}.pt")
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    ds = data.Episodes(cfg["dataset"])
    model = WorldModel(cfg["encoder"], size=ds.meta["size"], action_dim=5 * ds.meta["action_dim"],
                       norm=cfg.get("norm", "batch")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    _, val = T.split_episodes(ds.meta["episodes"], cfg["seed"])
    out = {}
    if ds.meta["env"] == "e3b":
        K = ds.meta["backgrounds"]
        rng = np.random.default_rng(515100 + K)  # bg_test's balanced probe
        per = max(2, 2048 // K)
        bal = np.concatenate([rng.choice(np.flatnonzero(ds.units == b), per, replace=False) for b in range(K)])
        bal = smoke.pick(bal, bal[:40])
        h, z = encode_hz(model, ds, bal, device, slice(None, None, 5))
        groups = ds.units[bal]
        val = smoke.pick(val, val[:40])
        hv, zv = encode_hz(model, ds, val, device)
        y = swap.state_features("e3b", np.asarray(ds.states[val]))[..., :2]
        fit = np.arange(len(val)) % 2 == 0
    else:
        if cfg.get("layout_subset") is not None:
            val = val[np.isin(ds.units[val], cfg["layout_subset"])]
        val = smoke.pick(val, val[:40])
        hv, zv = encode_hz(model, ds, val, device)
        h, z = hv[:, ::5], zv[:, ::5]
        groups = ds.units[val]
        y = swap.state_features(ds.meta["env"], np.asarray(ds.states[val]))[..., :2]
        fit = np.zeros(len(val), bool)
        for v in np.unique(groups):
            fit[np.flatnonzero(groups == v)[::2]] = True
    for name, u, uv in (("H", h, hv), ("Z", z, zv)):
        out[name] = {**SM.stats(u.reshape(-1, u.shape[-1])), **SM.split(u, groups), **probe(uv, y, fit)}
    out["sadl_class_H"] = SM.sadl_class(out["H"]["f"])
    return out


def main():
    device = "mps"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "check1.jsonl"
    done = {(r["run"], r["checkpoint"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    for group, batch, pattern, which, step in RUNS:
        for s in (0, 1):
            run = pattern.format(s=s)
            if (run, which) in done:
                continue
            row = {"group": group, "batch": batch, "run": run, "checkpoint": which, "step": step, "seed": s,
                   **measure(run, which, device, EXISTING)}
            print(json.dumps({k: row[k] for k in ("run", "checkpoint", "sadl_class_H")}), flush=True)
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    summary = [{k: r[k] for k in ("group", "batch", "seed", "run")} |
               {f"{u}_{k}": r[u][k] for u in ("H", "Z") for k in ("f", "erank", "cos", "within_group_share", "r2_min")}
               for r in rows]
    (OUT / "check1_summary.json").write_text(json.dumps(summary, indent=1))
    print("CHECK1_DONE", len(rows))


if __name__ == "__main__":
    main()
