"""Uncovered-energy share U(E, D): the measured quantity of docs/ICML_DIVERSITY_THEORY.md.

Frozen in docs/ICML_DIVERSITY_THEORY_PREREG.md before it was computed on any checkpoint.

For an encoder E and the data D its dynamics model was trained on:
  Z_D  latents of E on D's training episodes (the cached latents the predictor saw),
       every 5th frame of 2000 training episodes drawn with numpy seed 0 (all if fewer);
  mu, Sigma_D  their mean and covariance (float64);
  Z_T  latents of E on every frame of the validation probe set (held-out layouts, the
       same 16 validation units the pilot planned on);
  lambda = RHO * trace(Sigma_D) / d, RHO = 0.01 (primary), d = 192;
  R = lambda (Sigma_D + lambda I)^-1   (the ridge residual operator);
  U = trace(R S_T) / trace(S_T),  S_T = mean over Z_T of (z - mu)(z - mu)^T.
U is in [0, 1]: the share of held-out latent energy (about the training mean) that lies in
directions the dynamics data barely vary in. Sensitivity values at RHO = 0.001 and 0.1 are
reported but are not used by any pass/fail rule.

CPU only. Run: python3.13 -m icml27.diversity.coverage pilot --env e3b
"""

import json
from pathlib import Path

import numpy as np
import torch

RHO, RHO_SENS = 0.01, (0.001, 0.1)
N_EPISODES, STRIDE, SEED = 2000, 5, 0
OUT = Path("reports/icml27/diversity/theory")
PILOT_PAIRS = ((1, 1), (1, 64), (64, 1), (64, 64), (8, 8))


def runs():
    from icml27.diversity.train import RUNS

    return RUNS


def train_latents(enc_run, dyn_run):
    from icml27.diversity import data
    from icml27.diversity.train import split_episodes

    cfg = json.loads((runs() / dyn_run / "config.json").read_text())
    assert cfg["frozen_encoder"] == enc_run, (cfg["frozen_encoder"], enc_run)
    lat = np.load(runs() / enc_run / f"latents_{cfg['dataset']}.npy", mmap_mode="r")
    n_ep = data.Episodes(cfg["dataset"]).meta["episodes"]
    train_ep, _ = split_episodes(n_ep, cfg["seed"])
    train_ep = np.sort(np.asarray(train_ep))
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(train_ep, size=min(N_EPISODES, len(train_ep)), replace=False))
    z = np.asarray(lat[pick][:, ::STRIDE], np.float64)
    return z.reshape(-1, z.shape[-1]), cfg["dataset"]


@torch.no_grad()
def test_latents(env, enc_run):
    from icml27.diversity import cost as costs
    from icml27.diversity import data
    from icml27.diversity.explore import probe_dataset

    model, _ = costs.load_world_model(enc_run, "cpu")
    pr = data.Episodes(probe_dataset(env, "val"))
    z = costs.encode_episodes(model, pr, range(pr.meta["episodes"]), "cpu").double().numpy()
    return z.reshape(-1, z.shape[-1])


def uncovered_share(Zd, Zt, rho=RHO):
    mu = Zd.mean(0)
    Sd = np.cov(Zd, rowvar=False)
    d = Sd.shape[0]
    lam = rho * np.trace(Sd) / d
    R = lam * np.linalg.inv(Sd + lam * np.eye(d))
    X = Zt - mu
    St = X.T @ X / len(X)
    return float(np.trace(R @ St) / np.trace(St))


def measure(env, enc_run, dyn_run, test_cache=None):
    Zd, dataset = train_latents(enc_run, dyn_run)
    Zt = test_cache[enc_run] if test_cache is not None and enc_run in test_cache else test_latents(env, enc_run)
    if test_cache is not None:
        test_cache[enc_run] = Zt
    row = {"env": env, "encoder": enc_run, "dyn": dyn_run, "dyn_dataset": dataset,
           "n_train_frames": len(Zd), "n_test_frames": len(Zt), "U": uncovered_share(Zd, Zt, RHO),
           "U_sens": {str(r): uncovered_share(Zd, Zt, r) for r in RHO_SENS},
           "test_energy": float(((Zt - Zd.mean(0)) ** 2).sum(1).mean()),
           "train_trace": float(np.trace(np.cov(Zd, rowvar=False)))}
    print(json.dumps(row), flush=True)
    return row


def pilot(env, seeds=(0, 1)):
    from icml27.diversity import pilot as P

    torch.set_num_threads(4)
    rows, cache = [], {}
    for s in seeds:
        for ke, kd in PILOT_PAIRS:
            rows.append(dict(measure(env, P.enc(env, ke, s), P.dyn(env, ke, kd, s), cache), seed=s, ke=ke, kd=kd))
        cache.clear()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"coverage_pilot_{env}.json").write_text(json.dumps(rows, indent=1))
    return rows


# ------------------------------------------------------------------ pre-registered tests


def U_of(rows, s, ke, kd):
    return next(r["U"] for r in rows if r["seed"] == s and r["ke"] == ke and r["kd"] == kd)


def test_T1(rows, seeds=(0, 1)):
    """Known E3b pilot pattern (success rates were known when this rule was written)."""
    out = {}
    for s in seeds:
        a = U_of(rows, s, 64, 1) > U_of(rows, s, 1, 1)
        b = U_of(rows, s, 64, 64) < U_of(rows, s, 64, 1)
        c = abs(U_of(rows, s, 1, 64) - U_of(rows, s, 1, 1)) < (U_of(rows, s, 64, 1) - U_of(rows, s, 64, 64))
        out[s] = {"T1a_harm_order": a, "T1b_rescue_order": b, "T1c_asymmetry": c}
    out["pass"] = all(all(v.values()) for k, v in out.items() if k != "pass")
    return out


def test_T2(rows, dynerr_rows):
    """Rank agreement with held-out open-loop rollout error rel at 5 blocks (val probe)."""
    from scipy.stats import spearmanr

    rel = {r["dyn_run"]: r["rel"][-1] for r in dynerr_rows if r["probe"] == "val"}
    pts = [(r["U"], rel[r["dyn"]], r["seed"]) for r in rows if r["dyn"] in rel]
    rho_all = spearmanr([p[0] for p in pts], [p[1] for p in pts]).correlation
    s1 = [p for p in pts if p[2] == 1]
    rho_s1 = spearmanr([p[0] for p in s1], [p[1] for p in s1]).correlation
    return {"n": len(pts), "spearman_all": float(rho_all), "spearman_seed1": float(rho_s1),
            "pass": bool(rho_all >= 0.6 and rho_s1 >= 0.6)}


def tau(rows, seeds=(0, 1)):
    """Step-4 harm threshold: half the smaller pilot E3b gap U(64,1) - U(1,1) over seeds."""
    gaps = [U_of(rows, s, 64, 1) - U_of(rows, s, 1, 1) for s in seeds]
    return 0.5 * min(gaps) if min(gaps) > 0 else None


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("op", choices=("pilot", "pair"))
    p.add_argument("--env", default="e3b")
    p.add_argument("--enc")
    p.add_argument("--dyn")
    a = p.parse_args()
    if a.op == "pilot":
        pilot(a.env)
    else:
        measure(a.env, a.enc, a.dyn)
