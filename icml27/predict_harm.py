"""Compare a local derivative prediction with realized continuation harm."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from icml27.account import ci
from icml27.cross import FAMS, OUT, ROOT, source
from icml27.temporal import new_data
from icml27.visual import SEEDS, read


def chord(z):
    return (z[:, 1] - z[:, 0]).double()


def local_scores(step, z, observed, action):
    shift = (observed - z).mean(1, keepdim=True).expand_as(z)
    f = lambda w: step(w, action)
    base, tangent = torch.func.jvp(f, (z,), (shift,))
    exact = f(z + shift)
    reference = chord(observed)
    residual = chord(base) - reference
    power = reference.square().sum(1)

    def score(move):
        return (2 * residual * move + move.square()).sum(1) / power.clamp_min(1e-16)

    return (
        base,
        exact,
        {
            "derivative": score(chord(tangent)),
            "secant": score(chord(exact) - chord(base)),
            "growth": (chord(exact).square() - chord(base).square()).sum(1)
            / power.clamp_min(1e-16),
        },
    )


@torch.no_grad()
def trial(predictor, prev, now, goal, actions, ids):
    def step(x, a):
        return predictor(x.flatten(0, 1), a.flatten(0, 1)).reshape_as(x)

    z = step(prev, actions[:, :, 0])
    base, repair, features = local_scores(step, z, now, actions[:, :, 1])
    for t in range(2, actions.shape[2]):
        base, repair = step(base, actions[:, :, t]), step(repair, actions[:, :, t])
    target = chord(goal)
    power = target.square().sum(1)
    valid = (power > 1e-16) & (chord(now).square().sum(1) > 1e-16)

    def error(v):
        return (chord(v) - target).square().sum(1) / power.clamp_min(1e-16)

    return pd.DataFrame(
        dict(
            state=ids,
            valid=valid,
            base=error(base),
            harm=error(repair) - error(base),
            power=power,
            **features,
        )
    )


def particles():
    for split, data in [("cal", (3141, 192)), ("test", (9713, 128))]:
        x, a = new_data(*data)
        for enc in FAMS:
            for seed in [42, 43, 44]:
                file = OUT / f"particle_{enc}_{seed}_{split}.csv"
                if file.exists():
                    continue
                m, _ = source(enc, seed)
                with torch.no_grad():
                    z = torch.cat(
                        [
                            m.encode(q)
                            for q in x[:, :, [4, 5, 10]].flatten(0, 2).split(48)
                        ]
                    ).reshape(len(x), 2, 3, -1)
                frames = []
                for head in ("original", *FAMS):
                    if head != "original":
                        ck = torch.load(
                            OUT / f"head_{enc}_{head}_{seed}.pt", weights_only=True
                        )
                        assert len(ck["history"]) == 30
                        m.predictor.load_state_dict(ck["model"])
                    frames.append(
                        trial(
                            m.predictor, *z.unbind(2), a[:, :, 4:10], np.arange(len(x))
                        ).assign(
                            env="particle",
                            encoder=enc,
                            head=head,
                            seed=seed,
                            split=split,
                        )
                    )
                pd.concat(frames).to_csv(file, index=False)
                print(file, flush=True)


def visual():
    for env in ("push", "pend_clean"):
        mu, v, s = torch.load(ROOT / f"{env}_basis.pt", weights_only=True)
        for split, key in [("evaluation", "cal"), ("directional", "test")]:
            file = OUT / f"external_{env}_{key}.csv"
            if file.exists():
                continue
            x, u, ids, _ = read(env, split)
            z = (((x - mu) @ v[:, :48]) / s[:48].mean()).reshape(-1, 2, 7, 48)
            a = u.reshape(len(z), 2, 1, -1).expand(-1, -1, 4, -1)
            frames = []
            for seed in SEEDS:
                ck = torch.load(ROOT / f"{env}_mlp_{seed}.pt", weights_only=True)
                nn = torch.nn
                model = nn.Sequential(
                    nn.Linear(48 + u.size(-1), 96),
                    nn.SiLU(),
                    nn.Linear(96, 96),
                    nn.SiLU(),
                    nn.Linear(96, 48),
                )
                model.load_state_dict(ck["model"])
                model.eval()

                def pred(t, b, model=model):
                    return t + model(torch.cat([t, b], -1))

                frames.append(
                    trial(
                        pred, z[:, :, 2], z[:, :, 3], z[:, :, 6], a, ids.repeat(2)
                    ).assign(env=env, encoder="pca", head="mlp", seed=seed, split=key)
                )
            pd.concat(frames).to_csv(file, index=False)
            print(file, flush=True)


def analyze():
    d = pd.concat(
        [
            pd.read_csv(f)
            for pat in ["particle_*.csv", "external_*.csv"]
            for f in OUT.glob(pat)
        ]
    )
    keys = ["env", "encoder", "head", "seed"]
    data = []
    stats = []
    for k, q in d.groupby(keys):
        cal = q[(q.split == "cal") & q.valid]
        t = q[(q.split == "test") & q.valid].copy()
        ref = cal.harm.mean() < 0
        t["fixed"] = t.harm * ref
        for method in ["derivative", "secant", "growth"]:
            t[method + "_cost"] = t.harm * (t[method] < 0)
            auc = (
                roc_auc_score(t.harm > 0, t[method])
                if (t.harm > 0).nunique() > 1
                else np.nan
            )
            stats.append(
                [
                    *k,
                    method,
                    len(q[q.split == "test"]),
                    len(t),
                    ref,
                    t.harm.mean(),
                    (t.harm > 0).mean(),
                    auc,
                    (t[method] < 0).mean(),
                ]
            )
        data.append(t)
    pd.DataFrame(
        stats,
        columns=keys
        + [
            "method",
            "total",
            "eligible",
            "fixed_apply",
            "harm",
            "positive",
            "auc",
            "apply",
        ],
    ).to_csv(OUT / "seeds.csv", index=False)
    table = pd.concat(data)
    out = []
    for k, q in table.groupby(keys[:-1]):
        for name in [
            "harm",
            "fixed",
            "derivative_cost",
            "secant_cost",
            "growth_cost",
            "derivative_vs_fixed",
            "derivative_vs_secant",
        ]:
            v = (
                q[name]
                if name in q
                else q.derivative_cost
                - (q.fixed if name.endswith("fixed") else q.secant_cost)
            )
            panel = (
                q.assign(value=v)
                .groupby(["state", "seed"])
                .value.mean()
                .unstack()
                .dropna()
            )
            out.append(
                [*k, name, len(panel), *ci(panel), np.average(v, weights=q.power)]
            )
    tab = pd.DataFrame(
        out,
        columns=keys[:-1]
        + [
            "metric",
            "starts",
            "mean",
            "lo",
            "hi",
            "min_seed",
            "max_seed",
            "median",
            "weighted",
        ],
    )
    tab.to_csv(OUT / "diagnostic.csv", index=False)
    print(
        tab.query("metric in ['harm','derivative_vs_fixed']")
        .round(5)
        .to_string(index=False)
    )
    p = table.query("env=='particle' and head!='original'").pivot(
        index=["state", "seed"], columns=["encoder", "head"], values="harm"
    )
    assert p.shape == (384, 4) and not p.isna().any().any()
    a, b, c, j = (
        p[k]
        for k in [
            ("mse", "mse"),
            ("mse", "vicreg"),
            ("vicreg", "mse"),
            ("vicreg", "vicreg"),
        ]
    )
    effects = []
    for key, v in {
        "encoder": (c - a + j - b) / 2,
        "predictor": (b - a + j - c) / 2,
        "interaction": j - b - c + a,
        "head_on_mse": b - a,
        "head_on_vicreg": j - c,
    }.items():
        mat = v.unstack()
        effects.append([key, *ci(mat), *mat.mean()])
    effects = pd.DataFrame(
        effects,
        columns=[
            "term",
            "mean",
            "lo",
            "hi",
            "min",
            "max",
            "median",
            "s42",
            "s43",
            "s44",
        ],
    )
    effects.to_csv(OUT / "factorial.csv", index=False)
    print(effects.round(5).to_string(index=False))


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    if "visual" in sys.argv:
        visual()
    else:
        particles()
        analyze()
