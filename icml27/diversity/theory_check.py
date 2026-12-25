"""Numerical checks for docs/ICML_DIVERSITY_THEORY.md (numpy only, CPU, one process).

Each check prints its name, the quantity the text states, the measured value and PASS/FAIL.
Run: python3.13 -m icml27.diversity.theory_check  (writes reports/icml27/diversity/theory/checks.json)
"""

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "reports/icml27/diversity/theory"
RES = []


def report(name, claim, value, ok):
    RES.append({"check": name, "claim": claim, "value": value, "pass": bool(ok)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {claim} -> {value}", flush=True)


def orth_basis(rng, n, k):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q[:, :k], q[:, k:]


def ridge(U, Y, lam):
    """Ridge with an unpenalized intercept: returns W, b with Y ~ U W^T + b."""
    mu, my = U.mean(0), Y.mean(0)
    Uc, Yc = U - mu, Y - my
    W = np.linalg.solve(Uc.T @ Uc + lam * np.eye(U.shape[1]), Uc.T @ Yc).T
    return W, my - W @ mu


def gd(U, Y, W0, steps, lr, wd=0.0, opt="sgd", batch=None, rng=None):
    """Full-batch (or minibatch) gradient descent / Adam(W) on mean squared error with an
    intercept, starting from W0, b=0. Decoupled weight decay as in AdamW."""
    W, b = W0.copy(), np.zeros(Y.shape[1])
    m = v = mb = vb = 0.0
    n = len(U)
    for t in range(1, steps + 1):
        idx = rng.choice(n, batch) if batch else slice(None)
        u, y = U[idx], Y[idx]
        r = u @ W.T + b - y
        gW, gb = 2 * r.T @ u / len(u), 2 * r.mean(0)
        if opt == "adam":
            m = 0.9 * m + 0.1 * gW
            v = 0.999 * v + 0.001 * gW**2
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb**2
            dW = (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
            db = (mb / (1 - 0.9**t)) / (np.sqrt(vb / (1 - 0.999**t)) + 1e-8)
        else:
            dW, db = gW, gb
        W = W * (1 - lr * wd) - lr * dW
        b = b - lr * db
    return W, b


# ------------------------------------------------------------------ Proposition 1
def check_prop1(rng):
    n_in, k, d_out, n = 12, 5, 8, 4000
    S, Sp = orth_basis(rng, n_in, k)
    mu = rng.normal(size=n_in)
    U = mu + rng.normal(size=(n, k)) @ S.T                   # training inputs in mu + span(S)
    M, c = rng.normal(size=(d_out, n_in)), rng.normal(size=d_out)
    Y = U @ M.T + c + 0.01 * rng.normal(size=(n, d_out))
    P_perp = Sp @ Sp.T
    # lambda=1e-6 gives ~3e-5: float64 round-off in the null block (~1e-12) divided by lambda
    for lam in (1e-4, 1e-2, 10.0):
        W, b = ridge(U, Y, lam)
        # exact in real arithmetic; in float64 the residual is round-off/lambda (~3e-11/lambda here)
        report(f"P1a ridge annihilates uncovered directions (lambda={lam})", "||W P_perp||_F <= 1e-9/lambda",
               float(np.linalg.norm(W @ P_perp)), np.linalg.norm(W @ P_perp) < 1e-9 / lam)
    W, b = ridge(U, Y, 1e-6)
    T = mu + rng.normal(size=(2000, n_in)) * 1.5               # test inputs: energy in every direction
    err = (T @ M.T + c) - (T @ W.T + b)
    pred = (T - mu) @ (M @ P_perp).T
    report("P1b test error = M P_perp (u - mu)", "max |err - formula|",
           float(np.abs(err - pred).max()), np.abs(err - pred).max() < 5e-3)
    Ue = ((T - mu) @ P_perp).__pow__(2).sum(1).mean()
    mse = (err**2).sum(1).mean()
    sv = np.linalg.svd(M @ Sp, compute_uv=False)
    report("P1c sigma_min^2 * E||P_perp d||^2 <= E||e||^2 <= sigma_max^2 * E||P_perp d||^2",
           "lower, mse, upper", [float(sv.min()**2 * Ue), float(mse), float(sv.max()**2 * Ue)],
           sv.min()**2 * Ue <= mse * 1.0001 and mse <= sv.max()**2 * Ue * 1.0001)


# ------------------------------------------------------------------ Proposition 2
def raw_perp(U, tol=1e-9):
    """Projector onto the orthogonal complement of span{u_i} (raw, uncentered inputs)."""
    _, sv, vt = np.linalg.svd(U, full_matrices=True)
    r = int((sv > tol * sv.max()).sum())
    V = vt[r:].T
    return V @ V.T


def check_prop2(rng):
    n_in, k, d_out, n = 10, 4, 6, 3000
    S, Sp = orth_basis(rng, n_in, k)
    U = (0.7 + rng.normal(size=(n, k))) @ S.T                 # nonzero mean inside span(S)
    M = rng.normal(size=(d_out, n_in))
    Y = U @ M.T
    W0 = rng.normal(size=(d_out, n_in)) / np.sqrt(n_in)
    P_perp = raw_perp(U)
    W, _ = gd(U, Y, W0, 3000, 0.05)
    report("P2a GD (full batch): block on the complement of the raw input span stays at init",
           "||(W_T - W0) P_perp||_F", float(np.linalg.norm((W - W0) @ P_perp)), np.linalg.norm((W - W0) @ P_perp) < 1e-9)
    W, _ = gd(U, Y, W0, 3000, 0.02, batch=64, rng=rng)
    report("P2a' minibatch SGD: same", "||(W_T - W0) P_perp||_F",
           float(np.linalg.norm((W - W0) @ P_perp)), np.linalg.norm((W - W0) @ P_perp) < 1e-9)
    lr, wd, T = 0.05, 0.01, 3000
    W, _ = gd(U, Y, W0, T, lr, wd=wd)
    want = W0 @ P_perp * (1 - lr * wd) ** T
    report("P2b decoupled weight decay: uncovered block = W0 P_perp (1 - lr wd)^T",
           "||W P_perp - formula||_F", float(np.linalg.norm(W @ P_perp - want)), np.linalg.norm(W @ P_perp - want) < 1e-9)
    W, _ = gd(U, Y, W0, 3000, 0.01, opt="adam")
    moved = float(np.linalg.norm((W - W0) @ P_perp))
    report("P2c COUNTEREXAMPLE: Adam with a rotated uncovered subspace moves the uncovered block",
           "||(W_T - W0) P_perp||_F > 0.05", moved, moved > 0.05)
    Ua = np.c_[0.7 + rng.normal(size=(n, k)), np.zeros((n, n_in - k))]
    W, _ = gd(Ua, Ua @ M.T, W0, 3000, 0.01, opt="adam")
    Pa = np.diag([0.0] * k + [1.0] * (n_in - k))
    report("P2d Adam with coordinate-aligned uncovered inputs (exactly zero there): block stays at init",
           "||(W_T - W0) P_a||_F", float(np.linalg.norm((W - W0) @ Pa)), np.linalg.norm((W - W0) @ Pa) < 1e-12)
    # what AdamW does with the init: the uncovered block only decays
    lr, wd = 3e-4, 1e-3  # train.py: AdamW(lr=3e-4, weight_decay=1e-3); corrected 24 Dec (was 0.01)
    report("P2e AdamW at the pilot's settings (lr 3e-4, wd 1e-3, 20k steps) keeps this share of the init",
           "(1 - lr*wd)^20000", float((1 - lr * wd) ** 20000), True)


# ------------------------------------------------------------------ Proposition 3 (two-part toy)
def toy_data(rng, n, q, layouts, coupling, g, enc, alias=None):
    """Pose s in R^2, layout l in R^q. True: s' = s + a + C l, l' = l.
    Rich latent (s, g l); blind latent s; aliasing latent s + H l."""
    s = rng.normal(size=(n, 2))
    a = rng.normal(size=(n, 2))
    if layouts == "narrow":
        lay = np.zeros((n, q))
    else:
        lay = rng.normal(size=(n, q))
    s2 = s + a + lay @ coupling.T
    if enc == "rich":
        z, z2 = np.c_[s, g * lay], np.c_[s2, g * lay]
    elif enc == "blind":
        z, z2 = s, s2
    else:
        z, z2 = s + lay @ alias.T, s2 + lay @ alias.T
    return np.c_[z, a], z2


def pose_mse(W, b, U, Y):
    return float((((U @ W.T + b) - Y)[:, :2] ** 2).sum(1).mean())


def check_prop3(rng):
    q, g, n = 4, 1.0, 4000
    C = 0.15 * rng.normal(size=(2, q))
    cnorm = float((C**2).sum())
    rows = {}
    for enc in ("rich", "blind"):
        for lay in ("narrow", "diverse"):
            U, Y = toy_data(rng, n, q, lay, C, g, enc)
            Ut, Yt = toy_data(rng, n, q, "diverse", C, g, enc)
            W, b = ridge(U, Y, 1e-6)
            rows[(enc, lay, "ridge")] = pose_mse(W, b, Ut, Yt)
            gd_mse = []
            for rep in range(20):
                W0 = rng.uniform(-1, 1, size=(Y.shape[1], U.shape[1])) / np.sqrt(U.shape[1])  # torch-like
                W, b = gd(U, Y, W0, 1500, 0.05)
                gd_mse.append(pose_mse(W, b, Ut, Yt))
            rows[(enc, lay, "gd")] = (float(np.mean(gd_mse)), float(np.min(gd_mse)), float(np.max(gd_mse)))
    # predictions
    report("P3a ridge: rich/narrow = blind/narrow = ||C||^2 (no harm under ridge)",
           f"||C||^2={cnorm:.4f}", [rows[("rich", "narrow", "ridge")], rows[("blind", "narrow", "ridge")]],
           abs(rows[("rich", "narrow", "ridge")] - cnorm) < 0.1 * cnorm + 2e-3
           and abs(rows[("blind", "narrow", "ridge")] - cnorm) < 0.1 * cnorm + 2e-3)
    fan_in = 2 + q + 2
    want = cnorm + g**2 * 2 * q / (3 * fan_in)                   # E||W0_{s,l} g dl||^2, uniform(-1,1)/sqrt(fan_in)
    report("P3b GD from random init: E_init rich/narrow = ||C||^2 + g^2 * E||W0_sl||_F^2 (harm in expectation)",
           f"predicted {want:.4f}", rows[("rich", "narrow", "gd")],
           abs(rows[("rich", "narrow", "gd")][0] - want) < 0.25 * want)
    report("P3c diverse dynamics rescue the rich encoder (realizable) but not the blind one",
           "rich/diverse ~ 0, blind/diverse ~ ||C||^2",
           [rows[("rich", "diverse", "ridge")], rows[("blind", "diverse", "ridge")], cnorm],
           rows[("rich", "diverse", "ridge")] < 0.05 * cnorm and abs(rows[("blind", "diverse", "ridge")] - cnorm) < 0.15 * cnorm)
    # counterexample to 'harm for every init': init that happens to encode the coupling
    U, Y = toy_data(rng, n, q, "narrow", C, g, "rich")
    Ut, Yt = toy_data(rng, n, q, "diverse", C, g, "rich")
    W0 = np.zeros((Y.shape[1], U.shape[1]))
    W0[:2, 2:2 + q] = C / g
    W, b = gd(U, Y, W0, 1500, 0.05)
    lucky = pose_mse(W, b, Ut, Yt)
    report("P3d counterexample: init W0_sl = C/g makes the rich encoder BETTER than blind",
           f"rich {lucky:.4f} < blind {cnorm:.4f}", lucky, lucky < 0.5 * cnorm)
    # aliasing narrow encoder: layout leaks into covered pose directions
    H = 0.8 * rng.normal(size=(2, q))
    for A_note in ("identity",):
        U, Y = toy_data(rng, n, q, "narrow", C, g, "alias", H)
        Ut, Yt = toy_data(rng, n, q, "diverse", C, g, "alias", H)
        W, b = ridge(U, Y, 1e-6)
        report("P3e aliasing narrow encoder with persistent pose (A=I): error stays ||C||^2",
               f"||C||^2={cnorm:.4f}", pose_mse(W, b, Ut, Yt), abs(pose_mse(W, b, Ut, Yt) - cnorm) < 0.15 * cnorm)
    return {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in rows.items()}


# ------------------------------------------------------------------ Proposition 4 (planning)
def check_prop4(rng):
    # finite candidate set, argmin of model cost
    worst = 0.0
    for _ in range(2000):
        J = rng.normal(size=50)
        eps = rng.uniform(0, 1)
        Jh = J + rng.uniform(-eps, eps, size=50) + rng.normal() * 10   # plus an arbitrary constant
        k = np.argmin(Jh)
        kappa = np.median(Jh - J)
        bound = 2 * np.abs(Jh - J - kappa).max()
        worst = max(worst, (J[k] - J.min()) - bound)
    report("P4a regret <= 2 inf_kappa sup|J^ - J - kappa| (argmin over a finite set)",
           "max over trials of (regret - bound) <= 0", float(worst), worst <= 1e-12)
    J = rng.normal(size=50)
    k = np.argmin(J + 1e6)
    report("P4b counterexample: constant model error 1e6 gives zero regret", "regret", float(J[k] - J.min()),
           J[k] - J.min() == 0)
    # quadratic cost, constant latent offset = shifted goal
    Q = rng.normal(size=(3, 3))
    zg, off = rng.normal(size=3), rng.normal(size=3)
    cands = rng.normal(size=(500, 3))
    a = np.argmin(((cands + off - zg) @ Q.T) ** 2 @ np.ones(3))
    b = np.argmin(((cands - (zg - off)) @ Q.T) ** 2 @ np.ones(3))
    report("P4c quadratic cost: constant offset g in predictions == planning to goal z_g - g",
           "same argmin", [int(a), int(b)], a == b)


# ------------------------------------------------------------------ Corollary 5 (closed-loop toy)
def check_cor5(rng, trials=400, radius=0.25, steps=8):
    """One-step greedy MPC, unconstrained actions, exact minimisation: with a constant pose
    bias beta per step the agent converges to s_g + beta, so success iff ||beta|| < radius.
    Cells: encoder (blind/rich) x dynamics data (narrow/diverse) x cost data (narrow/diverse)."""
    q, g = 4, 1.0
    C = 0.07 * rng.normal(size=(2, q))
    out = {}
    for seed in range(4):                                        # 'training seeds': inits
        r2 = np.random.default_rng(1000 + seed)
        Wsl = r2.uniform(-1, 1, size=(2, q)) / np.sqrt(2 + q + 2)    # dynamics init on uncovered block
        Kc = r2.uniform(-1, 1, size=(2, 2 * q)) / np.sqrt(4 + 2 * q)  # cost-embedding init on (z_l, g_l)
        for enc in ("blind", "rich"):
            for D in ("narrow", "diverse"):
                for Cd in ("narrow", "diverse"):
                    hits = 0
                    for _ in range(trials):
                        lay = rng.normal(size=q)
                        s, sg = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 2)
                        # model bias in predicted pose for this layout (see Prop 3)
                        if enc == "blind":
                            dyn_bias = np.zeros(2)                # predicts s + a; misses C l (true bias C l)
                        else:
                            dyn_bias = (Wsl @ (g * lay)) if D == "narrow" else (C @ lay)  # narrow: init garbage; diverse: exact
                        cost_shift = np.zeros(2)
                        if enc == "rich" and Cd == "narrow":
                            cost_shift = Kc @ np.r_[g * lay, g * lay]   # cost embedding reads layout through init
                        for _ in range(steps):
                            # model: s' = s + a + dyn_bias; cost: ||s' - sg + cost_shift||^2 -> a exact
                            a = (sg - cost_shift) - s - dyn_bias
                            s = s + a + C @ lay
                        hits += np.linalg.norm(s - sg) < radius
                    out[f"s{seed}/{enc}/D{D}/C{Cd}"] = hits / trials
    for seed in range(4):
        f = lambda e, D, Cd: out[f"s{seed}/{e}/D{D}/C{Cd}"]
        print(f"   seed {seed}: blind D1C1 {f('blind','narrow','narrow'):.2f} rich D1C1 {f('rich','narrow','narrow'):.2f} "
              f"rich D1C64 {f('rich','narrow','diverse'):.2f} rich D64C1 {f('rich','diverse','narrow'):.2f} "
              f"rich D64C64 {f('rich','diverse','diverse'):.2f} blind D64C1 {f('blind','diverse','narrow'):.2f}")
    harm = [out[f"s{s}/rich/Dnarrow/Cnarrow"] - out[f"s{s}/blind/Dnarrow/Cnarrow"] for s in range(4)]
    resc = [out[f"s{s}/rich/Ddiverse/Cdiverse"] - out[f"s{s}/rich/Dnarrow/Cdiverse"] for s in range(4)]
    resc1 = [out[f"s{s}/rich/Ddiverse/Cnarrow"] - out[f"s{s}/rich/Dnarrow/Cnarrow"] for s in range(4)]
    report("C5 closed-loop toy reproduces the sign pattern (illustration, built to do so)",
           "harm<0 all seeds; rescue at C64 >0 all seeds; rescue at C1 varies by seed",
           {"harm": harm, "rescue_C64": resc, "rescue_C1": resc1},
           all(h < 0 for h in harm) and all(r > 0 for r in resc))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(20261224)
    check_prop1(rng)
    check_prop2(rng)
    toy = check_prop3(rng)
    check_prop4(rng)
    cl = check_cor5(rng)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checks.json").write_text(json.dumps({"checks": RES, "toy_prop3": toy, "toy_cor5": cl}, indent=1))
    print("passed", sum(r["pass"] for r in RES), "of", len(RES))
