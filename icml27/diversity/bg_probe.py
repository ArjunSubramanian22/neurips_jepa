"""Item 3 POST-HOC ANALYSIS (user request 26 December 2026; analysis only, no training, no class is changed).

Question: in B32 and B48, why did the pooled linear position R^2 fall between 2,000 and 5,000 steps while the
variance within backgrounds rose?

For each run and checkpoint, on the run's held-out episodes (the same 5% split as bg_test.measure), probes are
FIT on even-indexed held-out episodes and TESTED on odd-indexed ones (no episode in both):
  pooled     ridge 1e-2 on raw latents (bg_test's probe; reproduced as a check)
  (a) bgmean ridge 1e-2 after removing each background's mean latent (means from the fit episodes only)
  (b) perbg  a separate ridge 1e-2 per background, where the background has >= 2 fit and >= 1 test episodes;
             R^2 over the covered test frames, coverage reported
  (c) mlp    192-256-256-2 GELU, inputs standardised on fit frames, AdamW lr 1e-3 wd 1e-4, 3,000 steps, batch
             1,024, seed 0; fixed in advance, never tuned on test frames
Diagnostics: pooled-probe test error split into between-background (per-background mean error) and within-
background parts; latent variance between backgrounds on the held-out episodes.

  python3.13 -m icml27.diversity.bg_probe            (all runs)
  python3.13 -m icml27.diversity.bg_probe --limit 40 --runs bg_e3b_B32_s0 --ckpts 5000   (quick check)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from icml27.diversity import data, swap
from icml27.diversity import bg_test as BG
from icml27.diversity import kill_test as KT
from icml27.diversity import train as T
from icml27.diversity.model import WorldModel

OUT = Path("reports/icml27/diversity/sigreg/bg_probe.jsonl")
RUNS = [f"bg_e3b_{c}_s{s}" for c in ("B32", "B48") for s in (0, 1, 2)] + \
       [f"bg_e3b_{c}_s{s}" for c in ("B16", "B1024G32") for s in (0, 1)]  # healthy references for context
CKPTS = (500, 1000, 2000, 5000)


def r2(p, y):
    return (1 - ((p - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).tolist()


def ridge(xa, ya, lam=1e-2):
    A = np.c_[xa, np.ones(len(xa))]
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ya)


def apply(w, x):
    return np.c_[x, np.ones(len(x))] @ w


def mlp_probe(xa, ya, xb, seed=0, steps=3000):
    torch.manual_seed(seed)
    mu, sd = xa.mean(0), xa.std(0) + 1e-6
    ym, ys = ya.mean(0), ya.std(0) + 1e-6
    Xa = torch.tensor((xa - mu) / sd, dtype=torch.float32)
    Ya = torch.tensor((ya - ym) / ys, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(xa.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(Xa), (1024,), generator=g)
        loss = ((net(Xa[idx]) - Ya[idx]) ** 2).mean()
        opt.zero_grad(), loss.backward(), opt.step()
    with torch.no_grad():
        return net(torch.tensor((xb - mu) / sd, dtype=torch.float32)).numpy() * ys + ym


@torch.no_grad()
def analyse(run, which, device, limit=None):
    ck = torch.load(T.RUNS / run / f"ckpt_{which}.pt", map_location=device, weights_only=False)
    cfg = ck["config"]
    ds = data.Episodes(cfg["dataset"])
    model = WorldModel(cfg["encoder"], size=ds.meta["size"], action_dim=5 * ds.meta["action_dim"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    _, val = T.split_episodes(ds.meta["episodes"], cfg["seed"])
    if limit:
        val = val[:limit]
    z = BG.encode(model, ds, val, device)  # (E, F, 192)
    y = swap.state_features("e3b", np.asarray(ds.states[val]))[..., :2]
    bg = np.asarray(ds.units[val])
    F = z.shape[1]
    fit = np.arange(len(val)) % 2 == 0
    flat = lambda a, m: a[m].reshape(-1, a.shape[-1])
    za, ya, zb, yb = flat(z, fit), flat(y, fit), flat(z, ~fit), flat(y, ~fit)
    ga, gb = np.repeat(bg[fit], F), np.repeat(bg[~fit], F)
    res = {"run": run, "checkpoint": which, "held_out_episodes": int(len(val)), "fit_episodes": int(fit.sum()),
           "test_episodes": int((~fit).sum()), "backgrounds": int(ds.meta["backgrounds"])}
    # pooled (reproduces bg_test)
    w = ridge(za, ya)
    pb = apply(w, zb)
    res["pooled"] = r2(pb, yb)
    res["pooled_check_vs_bg_test"] = KT.ridge_r2(za, ya, zb, yb)
    # diagnostics: pooled error between / within backgrounds
    err = pb - yb
    em = {b: err[gb == b].mean(0) for b in np.unique(gb)}
    between = np.stack([em[b] for b in gb])
    tot = (err ** 2).sum(0)
    res["pooled_error_share_between_backgrounds"] = ((between ** 2).sum(0) / tot).tolist()
    gm = z.reshape(-1, 192).mean(0)
    zm = {b: z[bg == b].reshape(-1, 192).mean(0) for b in np.unique(bg)}
    res["latent_variance_between_backgrounds"] = float(
        sum(((zm[b] - gm) ** 2).sum() * (bg == b).sum() * F for b in zm) / ((z.reshape(-1, 192) - gm) ** 2).sum())
    # (a) remove each background's mean latent (fit-episode means)
    ma = {b: za[ga == b].mean(0) for b in np.unique(ga)}
    keep = np.array([b in ma for b in gb])
    za_c = za - np.stack([ma[b] for b in ga])
    zb_c = zb[keep] - np.stack([ma[b] for b in gb[keep]])
    res["bgmean"] = r2(apply(ridge(za_c, ya), zb_c), yb[keep])
    res["bgmean_test_frames_covered"] = float(keep.mean())
    # (b) separate probe per background
    pred, idx, nb = [], [], 0
    for b in np.unique(gb):
        if (bg[fit] == b).sum() >= 2 and (bg[~fit] == b).sum() >= 1:
            sel = np.flatnonzero(gb == b)
            pred.append(apply(ridge(za[ga == b], ya[ga == b]), zb[sel]))
            idx.append(sel)
            nb += 1
    if idx:
        idx = np.concatenate(idx)
        res["perbg"] = r2(np.concatenate(pred), yb[idx])
        res["perbg_pooled_on_same_frames"] = r2(pb[idx], yb[idx])
        res["perbg_backgrounds_used"] = nb
        res["perbg_test_frames_covered"] = float(len(idx) / len(yb))
    # (c) small nonlinear probe
    torch.set_grad_enabled(True)
    res["mlp"] = r2(mlp_probe(za, ya, zb), yb)
    torch.set_grad_enabled(False)
    for k in ("pooled", "bgmean", "perbg", "mlp"):
        if k in res:
            res[k + "_min"] = float(min(res[k]))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--ckpts", nargs="*", type=int, default=list(CKPTS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r["run"], r["checkpoint"]) for r in map(json.loads, out.read_text().splitlines())}
    out.parent.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        for c in a.ckpts:
            if (run, c) in done:
                continue
            row = dict(analyse(run, c, a.device, a.limit), post_hoc=True, analysis_only=True)
            print(json.dumps(row), flush=True)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
