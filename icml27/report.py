import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from icml27.statistics import OUT, crossed


def load(folder):
    return pd.concat(
        [pd.read_csv(p) for p in sorted((OUT / folder).glob("*.csv"))],
        ignore_index=True,
    )


def repair(folder, primary):
    df = load(folder)
    if "run" in df:
        df["family"] = df.run.str.split("_").str[0]
        df["seed"] = df.run.str.extract(r"_s([0-9]+)")[0]
        df["state"] = df.episode
    else:
        df["family"] = "DINO-WM"
        df["seed"] = 0
    for fam, g in df.groupby("family"):
        assert g.state.nunique() == (64 if fam == "DINO-WM" else 128)
        assert g.seed.nunique() == (1 if fam == "DINO-WM" else 5)
        print(folder, fam, g.groupby("reset").cos.mean().round(4).to_dict())
        for metric in ("cos", "nve", "mse"):
            z = g.pivot(index=["state", "seed"], columns="reset", values=metric)
            for plus, minus in primary:
                effect = crossed((z[plus] - z[minus]).unstack())
                print(metric, plus, minus, np.round(effect, 6))
                yield dict(
                    source=folder,
                    family=fam,
                    metric=metric,
                    plus=plus,
                    minus=minus,
                    effect=effect[0],
                    lo=effect[1],
                    hi=effect[2],
                    base=z[minus].mean(),
                    changed=z[plus].mean(),
                )


def dino():
    d = load("dino").query("state>=51000").copy()
    assert d.state.nunique() == 128 and len(d) == 2560
    d["joint"] = ((d.mag <= 0.25) & (d.cos < 0.5)).where(d.cos.notna()).astype(float)
    d["win"] = (d.mse < d.persistence).astype(float)
    d["moving"] = (d.block_shift > 1e-6).astype(float)
    d["null"] = d.cos.isna().astype(float)
    by = d.groupby(["scale", "protocol", "pooling", "h"])
    tab = (
        by[["cos", "ratio", "mag", "nve", "mse", "mae", "persistence"]]
        .median()
        .join(by[["retrieval", "joint", "win", "moving", "null"]].mean())
    )
    tab.to_csv(OUT / "dino_summary.csv")
    print(tab.xs(("open", "patch"), level=("protocol", "pooling")).round(4).to_string())
    diffs = {}
    for scale in (0.2, 0.6):
        w = d.query("protocol=='open' and pooling=='patch' and scale==@scale").pivot(
            index="state", columns="h", values="cos"
        )
        diffs[str(scale)] = crossed((w[3] - w[1]).dropna().values[:, None])
    print(diffs)
    (OUT / "dino_delta.json").write_text(json.dumps(diffs))


def ranking():
    records = []
    for name in ("push", "pend_clean"):
        d = pd.concat(
            [pd.read_csv(p) for p in OUT.glob(name + "_evaluation_*.csv.gz")]
        ).query("protocol=='open'")
        for h, g in d.groupby("h"):
            fit = (
                g.query("state<30256")
                .groupby(["model", "seed"])
                .mean(numeric_only=True)
            )
            score = (
                g.query("state>=30256")
                .groupby(["model", "seed"])
                .mean(numeric_only=True)
            )
            for key in (
                "rgb_mse",
                "recon",
                "mae",
                "mag",
                "cos",
                "nve",
                "jac",
                "retrieval",
            ):
                order = fit[key] * (-1 if key in ("cos", "retrieval") else 1)
                for target in ("physical", "regret"):
                    r = score[target]
                    records.append(
                        dict(
                            env=name,
                            h=h,
                            metric=key,
                            target=target,
                            rank_correlation=spearmanr(order, r).statistic,
                            selected=str(order.idxmin()),
                            excess=r.loc[order.idxmin()] - r.min(),
                            mean=r.mean(),
                        )
                    )
    pd.DataFrame(records).to_csv(OUT / "ranking.csv", index=False)


if __name__ == "__main__":
    import sys

    if "transfer" not in sys.argv:
        dino()
        ranking()
    tables = []
    for folder, contrasts in [
        ("fresh", [("contrast", "center"), ("contrast_equal", "center_equal")]),
        ("geometry", [("direction", "length"), ("angle_partial", "length_partial")]),
        ("transfer", [("contrast", "center")]),
        (
            "transfer_geometry",
            [("direction", "length"), ("angle_partial", "length_partial")],
        ),
    ]:
        if folder.startswith("transfer") and "transfer" not in sys.argv:
            continue
        tables.extend(repair(folder, contrasts))
    pd.DataFrame(tables).to_csv(
        OUT / ("effects_all.csv" if "transfer" in sys.argv else "effects.csv"),
        index=False,
    )
