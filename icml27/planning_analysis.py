"""Analyze the crossed planning experiments from saved tables."""

from pathlib import Path

import numpy as np
import pandas as pd

from icml27.hard_results import estimate

OUT = Path("reports/icml27")
ENVIRONMENTS = ("room", "push")
TUNING = {"room": range(97600, 97624), "push": range(98800, 98824)}
DIAGNOSIS = {"room": range(97700, 97732), "push": range(98900, 98932)}
PROPOSERS = ("model", "empirical", "random", "mixed")


def save_csv(path, frame):
    frame.to_csv(path, index=False)


def comparison_table(master):
    result = []
    for (name, seed, stage, h), g in master.groupby(
        ["environment", "seed", "stage", "horizon"]
    ):
        k = min(8, max(2, len(g) // 2))
        a = np.argsort(g.model.to_numpy(), kind="stable")
        b = np.argsort(g.empirical.to_numpy(), kind="stable")
        mix = list(dict.fromkeys(x for pair in zip(a, b) for x in pair))[:k]
        pools = [a[:k], b[:k], list(range(k)), mix]
        for proposal, indices in zip(PROPOSERS, pools):
            bank = g.iloc[indices]
            assert len(bank) == k
            for scorer in (
                "model",
                "empirical",
                "perfect_latent",
                "physical",
                "oracle",
            ):
                r = bank.loc[bank[scorer].idxmin()]
                result.append(
                    [
                        name,
                        seed,
                        stage,
                        h,
                        proposal,
                        scorer,
                        k,
                        int(bank.success.max()),
                        int(r.success),
                        r.oracle - bank.oracle.min(),
                        r.oracle,
                        r.density,
                    ]
                )
    return pd.DataFrame(
        result,
        columns=[
            "environment",
            "seed",
            "stage",
            "horizon",
            "proposal",
            "scorer",
            "count",
            "has_success",
            "selected_success",
            "regret",
            "error",
            "density",
        ],
    )


def analyze():
    graphs = []
    for name in ENVIRONMENTS:
        folder = OUT / "stage3" / name
        master = pd.concat(
            [pd.read_csv(folder / f"{s}_candidates.csv") for s in DIAGNOSIS[name]],
            ignore_index=True,
        )
        assert set(master.seed) == set(DIAGNOSIS[name])
        assert not master.duplicated(["seed", "stage", "horizon", "sequence"]).any()
        assert (
            np.isfinite(
                master[["model", "empirical", "physical", "oracle", "perfect_latent"]]
            )
            .all()
            .all()
        )
        assert (master.oracle <= master.physical + 1e-9).all()
        assert master.success.eq(master.oracle.lt(master.threshold)).all()
        cross = comparison_table(master)
        save_csv(folder / "crossover.csv", cross)
        summary = (
            cross.groupby(["stage", "horizon", "proposal", "scorer"])[
                ["has_success", "selected_success", "regret", "error"]
            ]
            .mean()
            .reset_index()
        )
        save_csv(folder / "crossover_summary.csv", summary)
        oracles = pd.concat(
            [pd.read_csv(folder / f"{s}_oracle.csv") for s in DIAGNOSIS[name]],
            ignore_index=True,
        )
        y = oracles.drop(columns=["seed", "threshold"]).lt(oracles.threshold, axis=0)
        idx = y[["model", "empirical", "retrieval"]].mean().idxmax()
        print(name, "oracles", y.sum().to_dict(), "best", idx)
        for kind in ["per_goal", "single_switch"]:
            graphs.append(
                [
                    name,
                    kind,
                    idx,
                    int(y[kind].sum()),
                    int(y[idx].sum()),
                    *estimate(y[kind].astype(float) - y[idx]),
                ]
            )
        assert not oracles.seed.duplicated().any()
        assert np.allclose(
            oracles.per_goal, oracles[["model", "empirical", "retrieval"]].min(axis=1)
        )
        assert (oracles.single_switch <= oracles.per_goal + 1e-9).all()
        contrasts = []
        for (proposal, h), g in cross.groupby(["proposal", "horizon"]):
            for metric in ["selected_success", "error"]:
                v = g.groupby(["seed", "scorer"])[metric].mean().unstack()
                for a, b in [
                    ("perfect_latent", "model"),
                    ("oracle", "perfect_latent"),
                    ("empirical", "model"),
                ]:
                    contrasts.append(
                        [proposal, h, metric, a, b, *estimate(v[a] - v[b])]
                    )
        save_csv(
            folder / "paired_crossover.csv",
            pd.DataFrame(
                contrasts,
                columns=[
                    "proposal",
                    "horizon",
                    "metric",
                    "scorer",
                    "reference",
                    "delta",
                    "lo",
                    "hi",
                ],
            ),
        )
        order = []
        for (seed, stage, h), g in master.groupby(["seed", "stage", "horizon"]):
            for n in sorted({min(3, len(g)), min(8, len(g)), len(g)}):
                pool = g.head(n)
                a = pool.loc[pool.model.idxmin()]
                p = pool.loc[pool.perfect_latent.idxmin()]
                b = pool.loc[pool.oracle.idxmin()]
                order.append(
                    [
                        seed,
                        stage,
                        h,
                        n,
                        a.model,
                        a.oracle,
                        p.oracle,
                        b.oracle,
                        a.oracle - b.oracle,
                        p.oracle - b.oracle,
                        a.density,
                    ]
                )
        z = pd.DataFrame(
            order,
            columns=[
                "seed",
                "stage",
                "horizon",
                "search",
                "model_score",
                "physical_model",
                "physical_latent",
                "physical_oracle",
                "model_regret",
                "cost_regret",
                "density",
            ],
        )
        save_csv(folder / "search_strength.csv", z)
        z["dynamics_excess"] = z.model_regret - z.cost_regret
        density_cut = z.drop_duplicates(["seed", "stage"]).density.median()
        z["density_group"] = np.where(z.density > density_cut, "far", "near")
        diagnostic = (
            z.groupby(["horizon", "search", "density_group"])[
                ["model_regret", "cost_regret", "dynamics_excess", "model_score"]
            ]
            .mean()
            .reset_index()
        )
        save_csv(folder / "regret_by_density.csv", diagnostic)
        progress = []
        for (seed, stage, h), g in master.groupby(["seed", "stage", "horizon"]):
            for scorer in ["model", "empirical", "perfect_latent"]:
                pairs = np.triu_indices(len(g), k=1)
                x, y = g[scorer].to_numpy(), g.physical.to_numpy()
                criterion = np.sign(y[pairs[0]] - y[pairs[1]])
                predicted = np.sign(x[pairs[0]] - x[pairs[1]])
                valid = criterion != 0
                accuracy = (
                    (criterion == predicted)[valid].mean() if valid.any() else np.nan
                )
                progress.append(
                    [
                        seed,
                        stage,
                        h,
                        scorer,
                        int(valid.sum()),
                        accuracy,
                        float(g.density.iloc[0]),
                    ]
                )
        save_csv(
            folder / "progress_ranking.csv",
            pd.DataFrame(
                progress,
                columns=[
                    "seed",
                    "stage",
                    "horizon",
                    "scorer",
                    "pairs",
                    "concordance",
                    "density",
                ],
            ),
        )
        budgets = []
        for h, group in z.groupby("horizon"):
            if group.search.nunique() < 2:
                continue
            for metric in [
                "model_score",
                "physical_model",
                "physical_oracle",
                "model_regret",
                "cost_regret",
            ]:
                v = group.groupby(["seed", "search"])[metric].mean().unstack()
                low, high = v.columns.min(), v.columns.max()
                budgets.append([h, low, high, metric, *estimate(v[high] - v[low])])
        save_csv(
            folder / "paired_search_strength.csv",
            pd.DataFrame(
                budgets,
                columns=["horizon", "low", "high", "metric", "delta", "lo", "hi"],
            ),
        )
        print(z.groupby(["horizon", "search"])[["model_regret", "cost_regret"]].mean())
    save_csv(
        OUT / "stage3" / "switch_oracles.csv",
        pd.DataFrame(
            graphs,
            columns=[
                "environment",
                "oracle",
                "reference",
                "successes",
                "reference_successes",
                "delta",
                "lo",
                "hi",
            ],
        ),
    )

    pair = []
    for name in ENVIRONMENTS:
        folder = OUT / "stage3" / name
        files = [folder / "pair" / f"{seed}.csv" for seed in DIAGNOSIS[name]]
        if not all(path.is_file() for path in files):
            return
        v = pd.concat(
            [pd.read_csv(path) for path in files], ignore_index=True
        ).set_index("seed")
        main = pd.concat(
            [pd.read_csv(folder / f"{seed}_oracle.csv") for seed in DIAGNOSIS[name]],
            ignore_index=True,
        ).set_index("seed")
        np.testing.assert_allclose(
            v[["model", "retrieval", "threshold"]],
            main[["model", "retrieval", "threshold"]],
            atol=1e-8,
        )
        assert (v.single_switch <= v.per_goal + 1e-9).all()
        assert (v.single_switch >= main.single_switch - 1e-9).all()
        z = v.drop(columns="threshold").lt(v.threshold, axis=0)
        ref = z[["model", "retrieval"]].mean().idxmax()
        print(name, "pair verification", z.sum().to_dict(), "reference", ref)
        for arm in ["per_goal", "single_switch"]:
            pair.append(
                [
                    name,
                    arm,
                    ref,
                    int(z[arm].sum()),
                    int(z[ref].sum()),
                    *estimate(z[arm].astype(float) - z[ref]),
                ]
            )
    save_csv(
        OUT / "stage3" / "pair_oracles.csv",
        pd.DataFrame(
            pair,
            columns=[
                "environment",
                "oracle",
                "reference",
                "successes",
                "reference_successes",
                "delta",
                "lo",
                "hi",
            ],
        ),
    )
