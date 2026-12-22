"""Display paired effects on the same physical target within each panel."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path("reports/icml27/variance_transfer/goals")
d = pd.read_csv(root / "effects.csv")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
for ax, (env, title) in zip(
    axes,
    [("push", "Push-T block"), ("pend_clean", "Pendulum tip"), ("acro", "Acrobot tip")],
):
    for j, arch in enumerate(["mlp", "gru"]):
        for i, (name, color, label) in enumerate(
            [
                ("unit", "#99342a", "Fixed floor"),
                ("scaled_unit", "#006c79", "After standardization"),
            ]
        ):
            q = d[
                (d.env == env)
                & (d.arch == arch)
                & (d.metric == "regret")
                & (d.contrast == name)
            ].iloc[0]
            y = 1 - j + 0.12 - 0.24 * i
            ax.errorbar(
                q.delta,
                y,
                xerr=[[q.delta - q.lo], [q.hi - q.delta]],
                color=color,
                fmt="o",
                capsize=3,
                label=label if j == 0 else None,
            )
    ax.set_title(title, loc="left", fontweight="bold")
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_yticks([0, 1], ["GRU", "MLP"])
    ax.set_ylim(-0.45, 1.5)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.set_xlabel("Change in physical regret")
    ax.tick_params(labelsize=9)
fig.legend(
    *axes[0].get_legend_handles_labels(), ncol=2, loc="lower center", frameon=False
)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(root / "physical.png", dpi=145)
