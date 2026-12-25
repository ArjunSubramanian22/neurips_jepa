"""Check of the layout-identity collapse cost under SIGReg (docs/ICML_DIVERSITY_SIGREG_COLLAPSE.md). CPU only.

Uses the vendored LeWM SIGReg (17 knots on [0, 3], weights trapezoid x exp(-t^2/2), 1024 projections,
statistic x batch size, averaged over projections and time).

  (1) c = sum_k w_k (1 - exp(-t_k^2)): the expected statistic of N iid N(0, I) points (any N).
  (2) K iid N(0, I) atoms, layouts drawn uniformly with replacement: E = c (1 - 1/K + N/K) (exact), checked
      by simulation.
  (3) K atoms optimized directly to minimize E[SIGReg] (no projector).
  (4) K atoms passed through the model's projector MLP(192, 512, 192, BatchNorm1d) in train mode, atoms and
      projector optimized jointly, 4 frames per episode constant in time (as a collapsed encoder).
  (5) Variance decomposition of cached pilot latents: within episode / between episodes of a layout /
      between layouts.
Output: reports/icml27/diversity/sigreg/atoms.json
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from icml27.diversity.lewm_module import MLP, SIGReg

OUT = Path("reports/icml27/diversity/sigreg/atoms.json")
D, T = 192, 4


def expected(fn, reps=300):
    with torch.no_grad():
        v = [float(fn()) for _ in range(reps)]
    return float(np.mean(v)), float(np.std(v) / np.sqrt(reps))


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    sr = SIGReg()
    c = float((sr.weights.double() * (1 - torch.exp(-sr.t.double() ** 2))).sum())
    res = {"c": c, "healthy_sim_N128": expected(lambda: sr(torch.randn(T, 128, D)), 200), "rows": []}
    for N in (128, 32):
        for K in (8, 16, 32, 64, 128, 256):
            row = {"N": N, "K": K, "iid_theory": c * (1 - 1 / K + N / K)}
            A = torch.randn(K, D)
            row["iid_sim"] = expected(lambda: sr(A[torch.randint(K, (N,))][None].expand(T, N, D)), 200)
            A = torch.randn(K, D, requires_grad=True)
            opt = torch.optim.Adam([A], lr=0.02)
            for _ in range(1500):
                loss = sr(A[torch.randint(K, (N,))][None])
                opt.zero_grad(), loss.backward(), opt.step()
            Ad = A.detach()
            row["opt_atoms"] = expected(lambda: sr(Ad[torch.randint(K, (N,))][None]))
            A = nn.Parameter(torch.randn(K, D))
            proj = MLP(D, 512, D, norm_fn=nn.BatchNorm1d)
            opt = torch.optim.Adam([A, *proj.parameters()], lr=3e-3)

            def bn_stat():
                x = A[torch.randint(K, (N,))][:, None].expand(N, T, D).reshape(N * T, D)
                return sr(proj(x).reshape(N, T, D).transpose(0, 1))

            for _ in range(3000):
                loss = bn_stat()
                opt.zero_grad(), loss.backward(), opt.step()
            row["bn_projector_atoms"] = expected(bn_stat)
            print(json.dumps(row), flush=True)
            res["rows"].append(row)
    res["decomposition"] = decompose()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))


def decompose():
    from icml27.diversity import data

    out = []
    for run, ds in (("e2_enc_K64_s0", "e2_K64_s0"), ("e2_enc_K64_s1", "e2_K64_s1"),
                    ("e2_enc_K8_s0", "e2_K8_s0"), ("e3b_enc_K64_s0", "e3b_K64_s0")):
        lat = np.load(f"/Users/Arjun/icml27_durable/runs/{run}/latents_{ds}.npy", mmap_mode="r")
        u = np.asarray(data.Episodes(ds).units)
        pick = np.sort(np.random.default_rng(0).choice(len(lat), 2000, replace=False))
        z = np.asarray(lat[pick][:, ::5], np.float64)
        uu = u[pick]
        g = z.reshape(-1, D).mean(0)
        tot = ((z - g) ** 2).sum(-1).mean()
        epm = z.mean(1)
        laym = np.stack([epm[uu == v].mean(0) for v in uu])
        r = {"run": run, "within_episode": float(((z - epm[:, None]) ** 2).sum(-1).mean() / tot),
             "between_episodes_within_layout": float(((epm - laym) ** 2).sum(-1).mean() / tot),
             "between_layouts": float(((laym - g) ** 2).sum(-1).mean() / tot), "layouts": int(len(np.unique(uu)))}
        print(json.dumps(r), flush=True)
        out.append(r)
    return out


if __name__ == "__main__":
    main()
