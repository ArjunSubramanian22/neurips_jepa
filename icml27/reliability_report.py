"""Post hoc analysis of the composition of selective risk, paired by reset."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from icml27.reliability import DEST


def contrasts(g):
    # Counterfactual for each retained choice is the average of all seeds
    # facing exactly that reset, task, goal and condition.
    d = g.copy()
    d["same"] = d.groupby(["state", "task", "condition"]).regret.transform("mean")
    d["mix"] = d.same * d.keep_disagreement
    d["kept"] = d.regret * d.keep_disagreement
    d["margin"] = d.regret * d.keep_gap
    d["n"] = 1.0
    d["matched"] = 0.0
    for _, q in d.groupby(["condition", "seed"]):
        # Retrospective comparison at identical seed-wise count. Break margin ties fractionally.
        k = int(q.keep_disagreement.sum())
        if k:
            cutoff = np.partition(q.gap, k - 1)[k - 1]
            ties = q.gap == cutoff
            d.loc[q.index, "matched"] = q.regret * (
                (q.gap < cutoff).astype(float)
                + ties * ((k - (q.gap < cutoff).sum()) / ties.sum())
            )
    cols = [
        "n",
        "regret",
        "keep_disagreement",
        "kept",
        "mix",
        "keep_gap",
        "margin",
        "matched",
        "disagreement",
    ]
    a = d.groupby(["state", "condition"])[cols].sum().unstack()
    rng = np.random.default_rng(202712)
    w = np.vstack(
        [np.ones(len(a)), rng.multinomial(len(a), [1 / len(a)] * len(a), size=5000)]
    )
    stats = {}
    for cond in ["clean", "masked"]:
        n, r, k, t, m, b, u, l, s = (w @ a.xs(cond, axis=1, level=1)[cols].to_numpy()).T
        stats[cond] = {
            "base": r / n,
            "coverage": k / n,
            "score": s / n,
            "benefit": (r / n - t / k),
            "mix": r / n - m / k,
            "within": (m - t) / k,
            "matched_margin_advantage": (l - t) / k,
            "gap_coverage": b / n,
            "gap_benefit": r / n - u / b,
            "relative": 1 - t * n / (k * r),
        }
        np.testing.assert_allclose(
            stats[cond]["mix"] + stats[cond]["within"],
            stats[cond]["benefit"],
            atol=1e-12,
        )
    stats["mask_change"] = {
        k: stats["masked"][k] - v for k, v in stats["clean"].items()
    }
    return stats


def plot(curves, names):
    fig, axes = plt.subplots(1, 5, figsize=(8.4, 2.35))
    for ax, (group, title) in zip(axes, names.items()):
        for (condition, method), d in curves[curves.family == group].groupby(
            ["condition", "method"]
        ):
            vals = (
                d.assign(total=d.error_kept * d.n_keep)
                .groupby("target")[["total", "n_keep", "n"]]
                .sum()
            )
            col = "#145974" if condition == "clean" else "#ae4823"
            ax.plot(
                100 * vals.n_keep / vals.n,
                vals.total / vals.n_keep,
                color=col,
                marker="o" if method == "disagreement" else "x",
                ms=3,
                lw=1.2,
                ls="-" if method == "disagreement" else "--",
                label=condition + " " + method,
            )
        ax.set_title(title, fontsize=8, fontweight="bold")
        ax.set_xlim(-3, 104)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=7)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xlabel("Coverage (%)", fontsize=7)
    axes[0].set_ylabel("Retained regret", fontsize=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        fontsize=7,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=0.7)
    fig.savefig(DEST / "coverage.pdf", bbox_inches="tight")
    fig.savefig(DEST / "coverage.png", dpi=180, bbox_inches="tight")


def main():
    def both(name):
        return pd.concat(
            [
                pd.read_csv(DEST / (prefix + name + ".csv"))
                for prefix in ("", "transfer_")
            ],
            ignore_index=True,
        )

    names = {
        "jepa": "VICReg",
        "mse": "MSE",
        "pendulum": "Pendulum",
        "pusher": "Push-T agent",
        "block": "Push-T block",
    }
    curves = both("curves")
    plot(curves, names)
    data = both("outcomes")
    assert not data.duplicated(["family", "seed", "state", "condition", "task"]).any()
    rows = []
    allstats = {}
    for family, g in data.groupby("family"):
        allstats[family] = contrasts(g)
    allstats["agent_minus_block"] = {
        "clean": {
            "relative": allstats["pusher"]["clean"]["relative"]
            - allstats["block"]["clean"]["relative"]
        }
    }
    for f, conditions in allstats.items():
        for cond, metrics in conditions.items():
            for k, v in metrics.items():
                rows.append([f, cond, k, v[0], *np.quantile(v[1:], [0.025, 0.975])])
    results = pd.DataFrame(
        rows, columns=["family", "condition", "metric", "mean", "lo", "hi"]
    )
    results.to_csv(DEST / "composition.csv", index=False)
    print(
        results.query(
            "condition=='clean' and metric in ['mix','within','matched_margin_advantage','gap_benefit','relative'] or condition=='mask_change' and metric in ['base','coverage']"
        )
        .round(5)
        .to_string(index=False)
    )
    a = curves.query("target==.5 and method=='disagreement'").copy()
    a["benefit"] = a.error_all - a.error_kept
    print(
        a.groupby(["family", "condition"])
        .agg({"auroc": "mean", "rho": "mean", "benefit": ["min", "max"]})
        .round(4)
    )


if __name__ == "__main__":
    main()
