"""Paired comparisons across visual architectures and frozen particle heads."""

import numpy as np
import pandas as pd
import torch

from icml27.account import ci
from icml27.cross import FAMS, OUT, source
from icml27.predict_harm import new_data, trial
from icml27.variance_transfer import ARCH, ARMS, DEST, ENVS, SEEDS


@torch.no_grad()
def particle():
    x, a = new_data(9713, 128)
    records = []
    for enc in FAMS:
        for seed in (42, 43, 44):
            m, _ = source(enc, seed)
            z = torch.cat(
                [m.encode(q) for q in x[:, :, [4, 5, 10]].flatten(0, 2).split(48)]
            ).reshape(len(x), 2, 3, -1)
            ck = torch.load(OUT / f"head_{enc}_target_{seed}.pt", weights_only=True)
            m.predictor.load_state_dict(ck["model"])
            records.append(
                trial(m.predictor, *z.unbind(2), a[:, :, 4:10], range(len(x))).assign(
                    encoder=enc, seed=seed, head="target"
                )
            )
    new = pd.concat(records)
    new.to_csv(DEST / "particle_target.csv", index=False)
    old = pd.read_csv(OUT / "terms_rows.csv")
    data = pd.concat([new, old[old["head"].isin(["vicreg_inv", "vicreg_no_cov"])]])
    return data.assign(
        env="particle",
        arch=data.encoder,
        arm=data["head"].replace({"vicreg_inv": "none", "vicreg_no_cov": "unit"}),
        pair=0,
    )


def main():
    torch.set_num_threads(1)
    rows = []
    for env in ENVS:
        for arch in ARCH + ["direct"]:
            for seed in SEEDS:
                for arm in ARMS:
                    stem = f"{env}_{arch}_{seed}_{arm}"
                    ck = torch.load(DEST / f"{stem}.pt", weights_only=True)
                    assert len(ck["history"]) == 30 and np.isfinite(ck["history"]).all()
                    assert all(torch.isfinite(v).all() for v in ck["model"].values())
                    q = pd.read_csv(DEST / f"{stem}.csv")
                    assert set(q.state) == set(range(92000, 92256))
                    rows.append(q)
    data = pd.concat([*rows, particle()], ignore_index=True)
    keys = ["env", "arch", "state", "pair", "seed"]
    assert not data.duplicated(keys + ["arm"]).any()
    assert data.groupby(keys).valid.nunique().eq(1).all()
    assert data.groupby(keys).size().eq(3).all()
    data["corrected"] = data.base + data.harm
    results = []
    for (env, arch), d in data.groupby(["env", "arch"]):
        valid = d[d.valid]
        for metric in ["base", "harm", "corrected"] + (
            [] if env == "particle" else ["ratio", "one_step"]
        ):
            t = valid.pivot(
                index=["state", "seed", "pair"], columns="arm", values=metric
            )
            w = (
                valid[valid.arm == "none"]
                .set_index(["state", "seed", "pair"])
                .power.reindex(t.index)
            )
            for name, v in {
                "none": t.none,
                "unit": t.unit,
                "target": t.target,
                "unit-none": t.unit - t.none,
                "target-unit": t.target - t.unit,
                "target-none": t.target - t.none,
            }.items():
                mat = v.groupby(level=[0, 1]).mean().unstack().dropna()
                primary = arch in ARCH and metric == "harm" and name == "unit-none"
                alpha = 0.05 / 6 if primary else 0.05
                weighted = (
                    (v * w).groupby(level=1).sum() / w.groupby(level=1).sum()
                ).mean()
                results.append(
                    [
                        env,
                        arch,
                        metric,
                        name,
                        len(mat),
                        len(t),
                        1 - alpha,
                        *ci(mat, alpha),
                        weighted,
                        *mat.mean(),
                    ]
                )
    table = pd.DataFrame(
        results,
        columns=[
            "environment",
            "model",
            "metric",
            "arm",
            "resets",
            "pairs_by_seed",
            "level",
            "mean",
            "lo",
            "hi",
            "min",
            "max",
            "median",
            "weighted",
            "seed1",
            "seed2",
            "seed3",
        ],
    )
    table.to_csv(DEST / "effects.csv", index=False)
    print(
        table.query("arm=='unit-none' and metric=='harm'")
        .round(4)
        .to_string(index=False)
    )
    print(
        table.query(
            "arm in ['unit','none','target'] and metric in ['base','harm','ratio']"
        )
        .pivot(index=["environment", "model"], columns=["metric", "arm"], values="mean")
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
