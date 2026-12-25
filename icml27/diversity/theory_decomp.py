"""Step 3 of the theory track (EXPLORATORY): how much of the extra one-step dynamics error of
(E64, D1) over (E1, D1) on held-out layouts is caused by the uncovered input component?

Rules frozen in docs/ICML_DIVERSITY_THEORY_PREREG2.md before this was run on any checkpoint.

For a pilot pair (encoder E, dynamics data D, seed s), with mu, Sigma_D, lambda and
R = lambda (Sigma_D + lambda I)^-1 exactly as in coverage.py (rho = 0.01):
  transitions: every val-probe episode, history frames t, t+5, t+10 and target t+15, for
               t = 0, 5, ..., 85 (18 per episode); actions as in training.
  e(x)       = ||f(hist, a) - target||^2 / v,  v = mean ||z - mean z||^2 over the encoder's
               val latents (scale-free, as dynerr 'rel').
  full       inputs and target unchanged.
  proj       every history latent and the target replaced by mu + (I - R)(z - mu):
               the uncovered component R(z - mu) removed.
  rand       control: R_q = c_q Q R Q^T for 20 Haar-random orthogonal Q (numpy seed 7+q),
               c_q set so that the mean removed energy ||R_q (z - mu)||^2 over val frames
               equals that of R; e_rand is the mean over the 20.
  A          = e_rand - e_proj  (error attributable to the uncovered component, net of the
               effect of removing an equal-energy component in random directions).
Fraction explained per seed:
  F = [A(64,1) - A(1,1)] / [e_full(64,1) - e_full(1,1)], each term a mean over val units of
  the per-unit mean; 95% interval from 10,000 bootstrap draws of the 16 val units (layouts),
  the same draw for both pairs.
Alternative measure (part c), per transition on the last history frame z:
  uncovered energy  u = (z - mu)^T R (z - mu)
  novelty           n = mean distance to the 10 nearest training latents of D after mapping
                    both by W = (Sigma_D + lambda I)^-1/2 (I - R) (z - mu)  (covered part, whitened)
  within each checkpoint, Spearman of u and of n with e_full over all held-out transitions.
CPU only. Run: python3.13 -m icml27.diversity.theory_decomp
"""

import json
from pathlib import Path

import numpy as np
import torch

from icml27.diversity import coverage

OUT = Path("reports/icml27/diversity/theory")
N_RAND, DRAWS, KNN = 20, 10000, 10
STARTS = range(0, 86, 5)


def operators(Zd):
    mu = Zd.mean(0)
    Sd = np.cov(Zd, rowvar=False)
    d = Sd.shape[0]
    lam = coverage.RHO * np.trace(Sd) / d
    R = lam * np.linalg.inv(Sd + lam * np.eye(d))
    ev, evec = np.linalg.eigh(Sd + lam * np.eye(d))
    Wh = (evec / np.sqrt(ev)) @ evec.T @ (np.eye(d) - R)
    return mu, R, Wh


@torch.no_grad()
def transitions(env, dyn_run):
    from icml27.diversity import cost as costs
    from icml27.diversity import data
    from icml27.diversity.explore import probe_dataset

    model, cfg = costs.load_world_model(dyn_run, "cpu")
    model.eval()
    norm = data.Episodes(cfg["dataset"])
    pr = data.Episodes(probe_dataset(env, "val"))
    n = pr.meta["episodes"]
    z = costs.encode_episodes(model, pr, range(n), "cpu").double().numpy()        # (n, 101, D)
    acts = norm.normalize(np.asarray(pr.actions)).astype(np.float32)             # (n, 100, A)
    hist, act, tgt, unit = [], [], [], []
    for ep in range(n):
        for t in STARTS:
            hist.append(z[ep, [t, t + 5, t + 10]])
            act.append(acts[ep, t : t + 15].reshape(3, -1))
            tgt.append(z[ep, t + 15])
            unit.append(int(pr.units[ep]))
    v = float(((z.reshape(-1, z.shape[-1]) - z.reshape(-1, z.shape[-1]).mean(0)) ** 2).sum(1).mean())
    return model, np.array(hist), np.array(act), np.array(tgt), np.array(unit), z.reshape(-1, z.shape[-1]), v


@torch.no_grad()
def predict(model, hist, act):
    out = []
    for lo in range(0, len(hist), 512):
        h = torch.from_numpy(hist[lo : lo + 512]).float()
        a = model.action_encoder(torch.from_numpy(act[lo : lo + 512]))
        out.append(model.predict(h, a)[:, -1].double().numpy())
    return np.concatenate(out)


def errors(model, hist, act, tgt, mu, P, v):
    """P maps a deviation d = z - mu to the kept deviation (I - removal) d; None = unchanged."""
    if P is not None:
        hist = mu + (hist - mu) @ P.T
        tgt = mu + (tgt - mu) @ P.T
    return ((predict(model, hist, act) - tgt) ** 2).sum(1) / v


def pair(env, s, ke, kd):
    from icml27.diversity import pilot as P

    enc_run, dyn_run = P.enc(env, ke, s), P.dyn(env, ke, kd, s)
    Zd, _ = coverage.train_latents(enc_run, dyn_run)
    mu, R, Wh = operators(Zd)
    model, hist, act, tgt, unit, Zval, v = transitions(env, dyn_run)
    d = R.shape[0]
    I = np.eye(d)
    e_full = errors(model, hist, act, tgt, mu, None, v)
    e_proj = errors(model, hist, act, tgt, mu, I - R, v)
    removed = (((Zval - mu) @ R.T) ** 2).sum(1).mean()
    e_rand = []
    for q in range(N_RAND):
        Q, _ = np.linalg.qr(np.random.default_rng(7 + q).normal(size=(d, d)))
        Rq = Q @ R @ Q.T
        c = np.sqrt(removed / (((Zval - mu) @ Rq.T) ** 2).sum(1).mean())
        e_rand.append(errors(model, hist, act, tgt, mu, I - c * Rq, v))
    e_rand = np.mean(e_rand, 0)
    zl = hist[:, -1]
    u = np.einsum("ij,jk,ik->i", zl - mu, R, zl - mu)
    wt, wq = (Zd - mu) @ Wh.T, (zl - mu) @ Wh.T
    nov = np.empty(len(wq))
    tt = (wt**2).sum(1)
    for lo in range(0, len(wq), 256):
        q2 = (wq[lo : lo + 256] ** 2).sum(1)[:, None] + tt[None] - 2 * wq[lo : lo + 256] @ wt.T
        nov[lo : lo + 256] = np.sqrt(np.maximum(np.partition(q2, KNN, 1)[:, :KNN], 0)).mean(1)
    from scipy.stats import spearmanr

    row = {"env": env, "seed": s, "ke": ke, "kd": kd, "n": len(e_full),
           "e_full": float(e_full.mean()), "e_proj": float(e_proj.mean()), "e_rand": float(e_rand.mean()),
           "A": float((e_rand - e_proj).mean()),
           "spearman_u": float(spearmanr(u, e_full).correlation),
           "spearman_nov": float(spearmanr(nov, e_full).correlation)}
    print(json.dumps(row), flush=True)
    per = {"unit": unit.tolist(), "e_full": e_full.tolist(), "e_proj": e_proj.tolist(), "e_rand": e_rand.tolist(),
           "u": u.tolist(), "nov": nov.tolist()}
    return row, per


def unit_means(per, key, units):
    x, un = np.asarray(per[key]), np.asarray(per["unit"])
    return np.array([x[un == u].mean() for u in units])


def fraction(per_rich, per_narrow, rng_seed=0):
    units = np.unique(per_narrow["unit"])
    assert np.array_equal(units, np.unique(per_rich["unit"]))
    A_r = unit_means(per_rich, "e_rand", units) - unit_means(per_rich, "e_proj", units)
    A_n = unit_means(per_narrow, "e_rand", units) - unit_means(per_narrow, "e_proj", units)
    E_r, E_n = unit_means(per_rich, "e_full", units), unit_means(per_narrow, "e_full", units)
    est_num, est_den = (A_r - A_n).mean(), (E_r - E_n).mean()
    rng = np.random.default_rng(rng_seed)
    fs, dens = np.empty(DRAWS), np.empty(DRAWS)
    for k in range(DRAWS):
        i = rng.integers(len(units), size=len(units))
        dens[k] = (E_r[i] - E_n[i]).mean()
        fs[k] = (A_r[i] - A_n[i]).mean() / dens[k] if dens[k] != 0 else np.nan
    return {"extra_error": float(est_den), "extra_error_ci": [float(np.quantile(dens, 0.025)), float(np.quantile(dens, 0.975))],
            "explained_part": float(est_num),
            "F": float(est_num / est_den) if est_den > 0 else None,
            "F_ci": [float(np.nanquantile(fs, 0.025)), float(np.nanquantile(fs, 0.975))]}


def verdict_b(F):
    """>= 0.5 in both seeds: explains; < 0.2 in both: does not; else partial.
    F undefined (no extra one-step error) counts as < 0.2."""
    vals = [f if f is not None else -np.inf for f in F]
    if all(f >= 0.5 for f in vals):
        return "EXPLAINS"
    if all(f < 0.2 for f in vals):
        return "DOES NOT EXPLAIN"
    return "PARTIAL"


def verdict_c(rows):
    """Within-checkpoint Spearman with e_full: a measure 'wins' a checkpoint if its rho is
    higher. Novelty better if it wins >= 8 of 10; uncovered energy better if >= 8 of 10."""
    nov = sum(r["spearman_nov"] > r["spearman_u"] for r in rows)
    unc = sum(r["spearman_u"] > r["spearman_nov"] for r in rows)
    v = "NOVELTY BETTER" if nov >= 8 else "UNCOVERED BETTER" if unc >= 8 else "NEITHER DOMINATES"
    return {"novelty_wins": nov, "uncovered_wins": unc, "verdict": v}


if __name__ == "__main__":
    torch.set_num_threads(4)
    env = "e3b"
    rows, pers = [], {}
    for s in (0, 1):
        for ke, kd in coverage.PILOT_PAIRS:
            r, p = pair(env, s, ke, kd)
            rows.append(r)
            pers[(s, ke, kd)] = p
    fr = {s: fraction(pers[(s, 64, 1)], pers[(s, 1, 1)]) for s in (0, 1)}
    res = {"rows": rows, "fraction": {str(s): v for s, v in fr.items()},
           "verdict_b": verdict_b([fr[s]["F"] for s in (0, 1)]), "verdict_c": verdict_c(rows)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decomp_e3b.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "decomp_e3b_per_transition.npz",
                        **{f"s{k[0]}_E{k[1]}_D{k[2]}_{m}": np.asarray(v[m]) for k, v in pers.items() for m in v})
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
