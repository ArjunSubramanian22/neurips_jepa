"""Vector figures, raw rows only."""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from icml27.report import OUT, load

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
    }
)
teal = "#00766D"
rust = "#BB4A28"
ink = "#293953"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=260, bbox_inches="tight")
    plt.close(fig)


def panels():
    f, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), layout="constrained")

    for ax, (metric, title) in zip(
        axes[:2], [("cos", "A   Directional cosine"), ("mse", "B   Endpoint MSE")]
    ):
        g = load("fresh").query("run.str.startswith('jepa')", engine="python")
        for i, key in enumerate(["open", "center", "contrast", "both"]):
            vals = g[g.reset == key].groupby("run")[metric].mean()
            ax.scatter(
                np.arange(5) * 0.045 + i - 0.09, vals, color=ink, alpha=0.6, s=10
            )
            ax.hlines(
                vals.mean(), i - 0.26, i + 0.26, color=rust if i == 1 else teal, lw=2.6
            )
        ax.set_xticks(range(4), ["None", "Center", "Contrast", "Both"])
        ax.set_title(title)
        ax.set_xlabel("Step 5 repair")
        ax.set_ylim(bottom=0)
    ax = axes[2]
    oracle = pd.DataFrame(
        [json.loads(p.read_text()) for p in (OUT / "oracle").glob("*.json")]
    )
    a = oracle.pivot(
        index=["seed", "task"], columns="mode", values="normalized_progress"
    )
    ax.plot([0, 1], a[["fixed", "remaining"]].values.T, color="#8ba5ad", alpha=0.65)
    ax.scatter(np.zeros(len(a)), a.fixed, color=rust, s=14)
    ax.scatter(np.ones(len(a)), a.remaining, color=teal, s=14)
    ax.set(
        xlim=(-0.25, 1.25),
        ylim=(0.33, 1.05),
        title="C   Oracle progress",
        xlabel="Planning horizon",
    )
    ax.set_xticks([0, 1], ["Fixed at 6", "Remaining"])
    ax.axhline(0.75, color=ink, ls=":", lw=1)
    ax.text(0.03, 0.76, "Success threshold", fontsize=8)
    save(f, "repairs")
    f, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")
    d = load("dino").query("state>=51000 and protocol=='open' and pooling=='patch'")
    for ax, s in zip(axes, [0.2, 0.6]):
        sub = d[d.scale == s]
        for h in (1, 2, 3):
            g = sub[sub.h == h]
            x = h + np.random.default_rng(27).uniform(-0.11, 0.11, len(g))
            ax.scatter(
                x,
                g.cos,
                c=np.where(g.block_shift > 1e-6, rust, teal),
                s=5,
                alpha=0.5,
                linewidth=0,
            )
            ax.hlines(g.cos.median(), h - 0.24, h + 0.24, color=ink, lw=2)
            ax.text(h, -0.21, f"{g.cos.count()}/128", ha="center", fontsize=8)
        ax.set(
            title=f"Action radius {s}",
            xticks=[1, 2, 3],
            ylim=(-0.28, 1.06),
            xlabel="Five-frame prediction block",
        )
    axes[0].set_ylabel("Patch cosine")
    assert d.cos.min() > -0.18
    save(f, "external")


if __name__ == "__main__":
    panels()
