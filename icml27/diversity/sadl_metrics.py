"""SADL's representation statistics (Sun et al., arXiv 2611.21596v2), as defined in its PDF:

  f_U    = tr(Sigma_U) / (d_U e_U), Sigma_U the centred covariance (1/N), e_U = ||U||_F^2 / (N d_U) the uncentred mean
           energy (App. A.1, Table 6). SADL's classes: collapsed f_H < 0.05, degraded 0.05 <= f_H < 0.5 (Sec. 4.1).
  erank  = exp(-sum p_i log p_i), p_i = lambda_i(Sigma_U) / tr(Sigma_U) (Roy & Vetterli 2007; App. G).
  cos    = mean off-diagonal cosine between sample rows (Table 1: "mean off-diagonal sample cosine"; uncentred, since
           SADL reports .999 at initialisation, where the shared component dominates).
H is the encoder output that feeds the projector (SADL: h_cls for a ViT); Z is the projector output.
Our probe differs from SADL's fixed probe (256 trajectories x 8 frames per task): we use the frames named by the caller.
"""

import numpy as np


def stats(u, max_cos=4096, seed=0):
    """u (N, d) float -> {f, erank, cos} as above (float64)."""
    u = np.asarray(u, np.float64).reshape(-1, np.shape(u)[-1])
    n, d = u.shape
    mu = u.mean(0)
    c = u - mu
    e = max((u ** 2).sum() / (n * d), 1e-12)
    cov = c.T @ c / n
    f = float(np.trace(cov) / (d * e))
    lam = np.clip(np.linalg.eigvalsh(cov), 0, None)
    p = lam / max(lam.sum(), 1e-300)
    p = p[p > 0]
    erank = float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0.0
    idx = np.random.default_rng(seed).choice(n, min(n, max_cos), replace=False)
    v = u[idx] / np.maximum(np.linalg.norm(u[idx], axis=1, keepdims=True), 1e-12)
    g = v @ v.T
    m = len(idx)
    cos = float((g.sum() - np.trace(g)) / (m * (m - 1))) if m > 1 else float("nan")
    return {"f": f, "erank": erank, "cos": cos}


def sadl_class(f_h):
    return "collapsed" if f_h < 0.05 else ("degraded" if f_h < 0.5 else "not degraded (normal or over-regularised)")


def split(z, groups):
    """Variance split of z (episodes, T, d) by episode and by group (as kill_test / bg_test)."""
    g = z.reshape(-1, z.shape[-1]).mean(0)
    tot = ((z - g) ** 2).sum(-1).mean()
    epm = z.mean(1)
    gm = np.stack([epm[groups == v].mean(0) for v in groups])
    we = float(((z - epm[:, None]) ** 2).sum(-1).mean() / tot)
    be = float(((epm - gm) ** 2).sum(-1).mean() / tot)
    bg = float(((gm - g) ** 2).sum(-1).mean() / tot)
    return {"within_episode": we, "between_episodes_within_group": be, "between_groups": bg, "within_group_share": we + be}


def row(prefix, u):
    return {f"{prefix}_{k}": v for k, v in stats(u).items()}


if __name__ == "__main__":  # self-check on synthetic cases
    rng = np.random.default_rng(0)
    g = stats(rng.normal(size=(2000, 64)))
    assert g["f"] > 0.99 and g["erank"] > 60 and abs(g["cos"]) < 0.02, g
    s = stats(rng.normal(size=(2000, 64)) * 0.01 + 5.0)  # shared component dominates
    assert s["f"] < 1e-3 and s["cos"] > 0.99, s
    k = stats(np.repeat(rng.normal(size=(4, 64)), 500, 0))  # 4 atoms: rank 3
    assert k["erank"] <= 3.0 + 1e-6, k
    print("sadl_metrics self-check OK", g, s, k)
