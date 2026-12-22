"""Matched scaling intervention and open-loop physical retrieval."""

import sys

import numpy as np
import pandas as pd
import torch

from icml27.variance_transfer import ARCH, ARMS, DEST, ENVS, SEEDS, Dynamics, train
from icml27.visual import basis, read

DIR = DEST / "goals"


def train_scaled(env):
    DIR.mkdir(exist_ok=True)
    x, u, _, _ = read(env, "train")
    mu, v, s = basis(env, x)
    z = ((x[:, 0] - mu) @ v[:, :48]) / s[:48].mean()
    scale = z[:, 1:].flatten(0, 1).std(0).clamp_min(1e-5)
    for arch in ARCH + ["direct"]:
        for seed in SEEDS:
            for arm in ["none", "unit"]:
                path = DIR / f"{env}_{arch}_{seed}_{arm}.pt"
                if path.exists():
                    continue
                m, history = train(z / scale, u[:, 0], arch, seed, arm, scale)
                assert np.isfinite(history).all()
                torch.save(
                    {"model": m.state_dict(), "history": history, "scale": scale},
                    path.with_suffix(".tmp"),
                )
                path.with_suffix(".tmp").replace(path)
                print(path, history[-1], flush=True)


def position(env, y):
    if env == "push":
        return y[..., 2:4] / 512
    if env == "pend_clean":
        return y[..., :2]
    c, s, d, t = np.moveaxis(y[..., :4], -1, 0)
    return np.stack([s + s * d + c * t, -c - c * d + s * t], axis=-1)


@torch.no_grad()
def evaluate(env, dose=False):
    x, u, ids, y = read(env, "variance_goals")
    assert set(ids) == set(range(93000, 93256))
    from icml27.visual import ROOT

    mu, v, s = torch.load(ROOT / f"{env}_basis.pt", weights_only=True)
    z = ((x - mu) @ v[:, :48]) / s[:48].mean()
    assert torch.equal(x[:, :, 0], x[:, :1, 0].expand_as(x[:, :, 0]))
    pos = position(env, y[:, :, -1])
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    results = []
    target = z[:, :, -1].double()
    delta = target[:, 1::2] - target[:, ::2]
    for arch in ARCH if dose else ARCH + ["direct"]:
        for seed in SEEDS:
            for scaled, arm in (
                [(False, "low"), (False, "mid")]
                if dose
                else [(False, a) for a in ARMS] + [(True, a) for a in ["none", "unit"]]
            ):
                path = (DIR if scaled else DEST) / f"{env}_{arch}_{seed}_{arm}.pt"
                ck = torch.load(path, weights_only=True)
                m = Dynamics(arch, u.shape[-1])
                m.load_state_dict(ck["model"])
                m.eval()
                scale = ck.get("scale", 1.0)
                cur = z[:, :, 0].flatten(0, 1)[:, None] / scale
                h = None
                for _ in range(6):
                    cur, h = m(cur, u.flatten(0, 1), h)
                p = (cur * scale).reshape_as(target).double()
                scores = (target[:, :, None] - p[:, None]).square().sum(-1)
                idx = scores.argmin(-1).numpy()
                regret = np.take_along_axis(dist, idx[..., None], axis=2).mean((1, 2))
                err = p[:, 1::2] - p[:, ::2] - delta
                results.append(
                    pd.DataFrame(
                        {
                            "state": ids,
                            "env": env,
                            "arch": arch,
                            "seed": seed,
                            "arm": arm,
                            "scaled": scaled,
                            "regret": regret,
                            "error": err.square().sum((1, 2)),
                            "power": delta.square().sum((1, 2)),
                            "vary": dist.max((1, 2)) > 1e-8,
                        }
                    )
                )
    return pd.concat(results)


def report():
    d = pd.concat([evaluate(env) for env in ENVS])
    assert (
        len(d) == 256 * 135 and np.isfinite(d[["error", "regret", "power"]]).all().all()
    )
    d.to_csv(DIR / "rows.csv.gz", index=False)
    rng = np.random.default_rng(202712)
    w = np.vstack([np.ones(256), rng.multinomial(256, np.ones(256) / 256, 5000)])
    s = np.vstack([np.ones(3), rng.multinomial(3, np.ones(3) / 3, 5000)]) / 3
    rows = []
    for (env, arch), g in d.groupby(["env", "arch"]):
        estimates = {}
        for (scaled, arm), q in g.groupby(["scaled", "arm"]):

            def mat(field, q=q):
                return q.pivot(index="state", columns="seed", values=field).values

            estimates[scaled, arm] = {
                "response": (w @ mat("error")) / (w @ mat("power")),
                "regret": w @ mat("regret") / 256,
            }
        for metric in ["response", "regret"]:
            for name, l, r in [
                ("unit", (False, "unit"), (False, "none")),
                ("target", (False, "target"), (False, "none")),
                ("scaled_unit", (True, "unit"), (True, "none")),
            ]:
                a, b = estimates[l][metric], estimates[r][metric]
                delta = a - b
                for cmp, values in [(name, delta)] + (
                    [
                        (
                            "interaction",
                            delta
                            - (
                                estimates[False, "unit"][metric]
                                - estimates[False, "none"][metric]
                            ),
                        )
                    ]
                    if name == "scaled_unit"
                    else []
                ):
                    diff = (values * s).sum(1)
                    alpha = 0.05 / 6 if cmp == "unit" and arch in ARCH else 0.05
                    rows.append(
                        [
                            env,
                            arch,
                            metric,
                            cmp,
                            b[0].mean() if cmp != "interaction" else np.nan,
                            a[0].mean() if cmp != "interaction" else np.nan,
                            diff[0],
                            *np.quantile(diff[1:], [alpha / 2, 1 - alpha / 2]),
                            1 - alpha,
                            *values[0],
                        ]
                    )
    table = pd.DataFrame(
        rows,
        columns=[
            "env",
            "arch",
            "metric",
            "contrast",
            "baseline",
            "treated",
            "delta",
            "lo",
            "hi",
            "level",
            "seed7",
            "seed19",
            "seed31",
        ],
    )
    table.to_csv(DIR / "effects.csv", index=False)
    print(
        table.query("contrast in ['unit','scaled_unit']")
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "report":
        report()
    else:
        train_scaled(sys.argv[1])
