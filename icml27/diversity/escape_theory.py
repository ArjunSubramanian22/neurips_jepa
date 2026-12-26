"""Post-hoc check of the local-stability (escape) model in docs/ICML_DIVERSITY_SIGREG_THEORY.md, Part 2. No training, CPU only.

Quantities (vendored LeWM SIGReg weights: 17 knots on [0, 3], w = [dt, 2dt, ..., 2dt, dt] * exp(-t^2/2), statistic x N):
  c     = sum_k w_k (1 - exp(-t_k^2))       (= 1.05246, as in Part 1)
  kappa = sum_k w_k t_k^2                   slope constant of Proposition 4
  r     = size-biased episodes per context in a batch, sum_g n_g^2 / N   (block: N/G; random over K: 1 + (N - 1)/K in expectation)
  E S(s) = sum_k w_k [1 + (r - 1) exp(-s t_k^2) - r exp(-t_k^2)],  s = state share of a projection's variance (Proposition 4)
  growth rate of s at the collapsed point (gradient flow):  proportional to  lambda * kappa * (r - 1) - q

Checks (reports/icml27/diversity/sigreg/escape_theory.json):
  (a) Proposition 4 by simulation (Gaussian atoms + Gaussian state, i.i.d. within the stated design), several (r, s);
  (b) E2 runs at 5,000 steps: the interval of q (one number for all E2 cells) for which sign(lambda kappa (r-1) - q) matches every
      non-partial run;
  (c) escape order: Kendall tau_b of lambda (r - 1) against the first healthy checkpoint, the same runs and convention as the frozen
      sweep score; the price pressure recomputed under the same bootstrap; the paired difference;
  (d) E3b item 3 runs ordered by r.
python3.13 -m icml27.diversity.escape_theory
"""

import json
from pathlib import Path

import numpy as np

from icml27.diversity.sweep import kendall_tau_b

R = Path("reports/icml27/diversity/sigreg")
STEP = 5000
T = np.linspace(0, 3, 17)
W = np.full(17, 2 * 3 / 16)
W[[0, -1]] = 3 / 16
W = W * np.exp(-T ** 2 / 2)
C = float((W * (1 - np.exp(-T ** 2))).sum())
KAPPA = float((W * T ** 2).sum())


def expected_S(r, s):
    return float((W * (1 + (r - 1) * np.exp(-s * T ** 2) - r * np.exp(-T ** 2))).sum())


def simulate(G, n, s, reps=20000, seed=0):
    """Block design: G contexts, n episodes each (r = n), one projection. Atom a_g ~ N(0,1) fresh per batch, state e ~ N(0,1)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(reps, G, 1)).repeat(n, axis=2)
    z = np.sqrt(1 - s) * a + np.sqrt(s) * rng.normal(size=(reps, G, n))
    z = z.reshape(reps, G * n, 1) * T  # (reps, N, knots)
    err = (np.cos(z).mean(1) - np.exp(-T ** 2 / 2)) ** 2 + np.sin(z).mean(1) ** 2
    stat = (err * W).sum(-1) * (G * n)
    return float(stat.mean()), float(stat.std() / np.sqrt(reps))


def s_star(x, q):
    """Minimiser over s in [0, 1] of q*s + lambda*E S(s) with x = lambda*(r - 1): convex, so s* = 0 if q >= x*kappa,
    1 if q <= x*sum w t^2 e^{-t^2}, else the root of x * sum w t^2 e^{-s t^2} = q (bisection)."""
    f = lambda s: x * float((W * T ** 2 * np.exp(-s * T ** 2)).sum())  # noqa: E731
    if q >= f(0.0):
        return 0.0
    if q <= f(1.0):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > q else (lo, mid)
    return (lo + hi) / 2


def fit_q(pts):
    grid = np.exp(np.linspace(np.log(1e-3), np.log(5), 2000))
    sse = [sum((s_star(x, q) - y) ** 2 for x, y in pts) for q in grid]
    return float(grid[int(np.argmin(sse))]), float(min(sse))


def rbar(K, N, G):
    return N / G if G else 1 + (N - 1) / K


def main():
    out = {"c": C, "kappa": KAPPA, "slope_at_collapse_per_r_minus_1": -KAPPA}
    sims = []
    for G, n in ((32, 4), (16, 8), (8, 16), (128, 1)):
        for s in (0.0, 0.05, 0.3, 1.0):
            m, se = simulate(G, n, s, seed=G * 100 + int(s * 100))
            sims.append({"G": G, "r": n, "s": s, "theory": expected_S(n, s), "sim": m, "se": se,
                         "within_3se": abs(m - expected_S(n, s)) < 3 * se + 1e-9})
    out["prop4_simulation"] = sims

    sp = json.loads((R / "sweep_predictions.json").read_text())["cells"]
    cells = {k: (v["K"], v["N"], v["G"], v["lam"]) for k, v in sp.items()}
    cells.update({"kill1": (64, 128, None, 0.09), "kill2": (64, 128, 8, 0.09), "kill3": (16, 128, None, 0.09),
                  "kill4": (16, 8, None, 0.09)})  # kill cells 1-4 are E2 (cells 5-6 are E1, excluded)
    obs = [(r["cell"], r["seed"], r["class"]) for r in map(json.loads, (R / "sweep_metrics.jsonl").read_text().splitlines())
           if r["step"] == STEP]
    obs += [(f"kill{r['cell']}", r["seed"], r["class"]) for r in map(json.loads, (R / "kill_metrics.jsonl").read_text().splitlines())
            if r["step"] == STEP and f"kill{r['cell']}" in cells]
    rows = []
    for cell, seed, cls in obs:
        K, N, G, lam = cells[cell]
        rows.append({"cell": cell, "seed": seed, "class": cls, "K": K, "N": N, "G": G, "lam": lam, "r": rbar(K, N, G),
                     "x": lam * KAPPA * (rbar(K, N, G) - 1)})
    lo = max(x["x"] for x in rows if x["class"] == "collapsed")
    hi = min(x["x"] for x in rows if x["class"] == "healthy")
    worst_c = max((x for x in rows if x["class"] == "collapsed"), key=lambda x: x["x"])
    worst_h = min((x for x in rows if x["class"] == "healthy"), key=lambda x: x["x"])
    out["E2_runs_5000"] = sorted(rows, key=lambda x: x["x"])
    out["E2_single_q"] = {"q_above (largest collapsed x)": lo, "q_below (smallest healthy x)": hi, "consistent": lo < hi,
                          "largest_collapsed": worst_c, "smallest_healthy": worst_h,
                          "n_misordered_pairs": sum(1 for a in rows for b in rows
                                                    if a["class"] == "collapsed" and b["class"] == "healthy" and a["x"] >= b["x"])}

    score = json.loads((R / "sweep_score.json").read_text())["runs"]
    for x in score:
        K, N, G, lam = cells[x["cell"]]
        x["theory"] = lam * (rbar(K, N, G) - 1)
        x["esc"] = -(x["first_healthy_checkpoint"] or 10 ** 6)
    ids = sorted({x["cell"] for x in score})
    rng = np.random.default_rng(0)
    bt, bp = [], []
    for _ in range(10000):
        pick = rng.choice(ids, len(ids))
        sel = [x for c_ in pick for x in score if x["cell"] == c_]
        bt.append(kendall_tau_b([x["theory"] for x in sel], [x["esc"] for x in sel]))
        bp.append(kendall_tau_b([x["pressure"] for x in sel], [x["esc"] for x in sel]))
    ci = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]  # noqa: E731
    out["escape_order"] = {
        "theory_lambda_times_r_minus_1": {"tau_b": kendall_tau_b([x["theory"] for x in score], [x["esc"] for x in score]), "ci": ci(bt)},
        "price_pressure_same_bootstrap": {"tau_b": kendall_tau_b([x["pressure"] for x in score], [x["esc"] for x in score]), "ci": ci(bp)},
        "theory_minus_price_ci": ci(np.array(bt) - np.array(bp)),
        "n_runs": len(score),
        "convention": "first healthy checkpoint; runs never healthy by 5,000 ranked last; bootstrap over cells (as frozen)",
        "runs": [{k: x[k] for k in ("cell", "seed", "theory", "pressure", "first_healthy_checkpoint", "observed")} for x in score]}
    # timing only: runs that became healthy by 5,000 steps (drops the healthy-vs-never part, which the classification already scores)
    esc = [x for x in score if x["first_healthy_checkpoint"]]
    eids = sorted({x["cell"] for x in esc})
    rng = np.random.default_rng(1)
    et, ep = [], []
    for _ in range(10000):
        pick = rng.choice(eids, len(eids))
        sel = [x for c_ in pick for x in esc if x["cell"] == c_]
        et.append(kendall_tau_b([x["theory"] for x in sel], [x["esc"] for x in sel]))
        ep.append(kendall_tau_b([x["pressure"] for x in sel], [x["esc"] for x in sel]))
    out["escape_timing_escapers_only"] = {
        "n_runs": len(esc), "n_cells": len(eids),
        "theory_lambda_times_r_minus_1": {"tau_b": kendall_tau_b([x["theory"] for x in esc], [x["esc"] for x in esc]), "ci": ci(et)},
        "price_pressure": {"tau_b": kendall_tau_b([x["pressure"] for x in esc], [x["esc"] for x in esc]), "ci": ci(ep)}}

    # (e) the convex optimum s*(lambda (r - 1); q) against the observed within-context share, one q per environment fitted on the
    # lambda = 0.09 runs (post hoc); the lambda cells (E2 S16-S19) are then predicted with the E2 q, not fitted.
    share = {}
    for r in map(json.loads, (R / "sweep_metrics.jsonl").read_text().splitlines()):
        if r["step"] == STEP:
            share[(r["cell"], r["seed"])] = r["within_layout_share"]
    for r in map(json.loads, (R / "kill_metrics.jsonl").read_text().splitlines()):
        if r["step"] == STEP:
            share[(f"kill{r['cell']}", r["seed"])] = r["within_layout_share"]
    e2 = [dict(x, share=share[(x["cell"], x["seed"])]) for x in rows]
    fit_e2 = [x for x in e2 if x["lam"] == 0.09]
    q2, sse2 = fit_q([(x["lam"] * (x["r"] - 1), x["share"]) for x in fit_e2])
    e3 = [{"cell": r["cell"], "seed": r["seed"], "lam": 0.09, "r": rbar(r["K"], 128, 32 if r["cell"] == "B1024G32" else None),
           "share": r["within_background_share"]}
          for r in map(json.loads, (R / "bg_metrics.jsonl").read_text().splitlines()) if r["checkpoint"] == STEP]
    q3, sse3 = fit_q([(0.09 * (x["r"] - 1), x["share"]) for x in e3])
    for x in e2:
        x["s_star"] = s_star(x["lam"] * (x["r"] - 1), q2)
    for x in e3:
        x["s_star"] = s_star(0.09 * (x["r"] - 1), q3)
    out["share_fit"] = {
        "E2": {"q": q2, "sse_fit_runs": sse2, "n_fit": len(fit_e2),
               "runs": sorted([{k: x[k] for k in ("cell", "seed", "lam", "r", "share", "s_star", "class")} for x in e2],
                              key=lambda x: (x["lam"], x["r"]))},
        "E3b": {"q": q3, "sse": sse3, "n": len(e3), "runs": sorted(e3, key=lambda x: x["r"])},
        "note": "s* is the state share of a projection's variance in the model; the observed share is the within-context variance "
                "share of held-out latents. One fitted q per environment; post hoc."}

    item3 = [{"cell": r["cell"], "seed": r["seed"], "r": rbar(r["K"], 128, 32 if r["cell"] == "B1024G32" else None),
              "class": r["class"], "share": r["within_background_share"], "r2_min": r["r2_min"]}
             for r in map(json.loads, (R / "bg_metrics.jsonl").read_text().splitlines()) if r["checkpoint"] == STEP]
    out["E3b_item3_by_r"] = sorted(item3, key=lambda x: -x["r"])
    (R / "escape_theory.json").write_text(json.dumps(out, indent=1))
    show = {k: v for k, v in out.items() if k not in ("E2_runs_5000",)}
    show["escape_order"] = {k: v for k, v in out["escape_order"].items() if k != "runs"}
    show.pop("E3b_item3_by_r")
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()
