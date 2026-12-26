"""Post-hoc figure: within-context variance share and position R^2 (min over axes) against the number of training contexts.

Reads only committed metric files (no training, no new evaluation):
  E2  (layouts):     sweep_metrics.jsonl (S11 K8, S12 K32, S1 K64; block S2-S5) + kill_metrics.jsonl (cell 3 K16; cell 2 block G8)
  E3b (backgrounds): bg_metrics.jsonl (B16, B32, B48, B256, B1024; block B1024G32)
All at the 5,000-step checkpoint (the frozen class checkpoint), batch N = 128, lambda = 0.09. Every seed is drawn.

python3.13 -m icml27.diversity.fig_k_curve   ->  paper/icml27_diversity/figures/k_curve.{png,pdf}, reports/.../sigreg/k_curve_points.csv
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("reports/icml27/diversity/sigreg")
OUT = Path("paper/icml27_diversity/figures")
STEP = 5000
R2_FLOOR = -0.5  # R^2 axis floor; points below are drawn at the floor with their value printed
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1-2 of the validated default palette (light surface)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def rows(name):
    return [json.loads(line) for line in open(R / name)]


def points():
    pts = []
    e2_random = {"S11": 8, "S12": 32, "S1": 64}
    e2_block = {"S2": 64, "S3": 32, "S4": 16, "S5": 4}  # G (layouts per batch); K = 64
    for r in rows("sweep_metrics.jsonl"):
        if r["step"] != STEP:
            continue
        if r["cell"] in e2_random:
            pts.append(("E2", r["cell"], r["seed"], e2_random[r["cell"]], "random", None, r["within_layout_share"], r["r2_min"], r["class"]))
        elif r["cell"] in e2_block:
            pts.append(("E2", r["cell"], r["seed"], 64, "block", e2_block[r["cell"]], r["within_layout_share"], r["r2_min"], r["class"]))
    for r in rows("kill_metrics.jsonl"):
        if r["step"] != STEP:
            continue
        if r["cell"] == 3:
            pts.append(("E2", "kill3", r["seed"], 16, "random", None, r["within_layout_share"], r["r2_min"], r["class"]))
        elif r["cell"] == 2:
            pts.append(("E2", "kill2", r["seed"], 64, "block", 8, r["within_layout_share"], r["r2_min"], r["class"]))
    for r in rows("bg_metrics.jsonl"):
        if r["checkpoint"] != STEP:
            continue
        block = r["cell"] == "B1024G32"
        pts.append(("E3b", r["cell"], r["seed"], r["K"], "block" if block else "random", 32 if block else None,
                    r["within_background_share"], r["r2_min"], r["class"]))
    return pts


def main():
    pts = points()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(R / "k_curve_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "cell", "seed", "K", "batch", "G", "within_context_share", "r2_min", "class"])
        w.writerows(pts)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex="row")
    for i, env in enumerate(["E2", "E3b"]):
        P = [p for p in pts if p[0] == env]
        for j, (col, label) in enumerate([(6, "within-context variance share"), (7, "position $R^2$ (min over x, y)")]):
            ax = axes[i, j]
            ax.set_xscale("log", base=2)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            rnd = sorted([p for p in P if p[4] == "random"], key=lambda p: p[3])
            ks = sorted({p[3] for p in rnd})
            med = []
            for k in ks:
                v = sorted(max(p[col], R2_FLOOR) if col == 7 else p[col] for p in rnd if p[3] == k)
                med.append(v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)
            ax.plot(ks, med, color=BLUE, lw=2, zorder=2)
            for p in rnd:
                y = max(p[col], R2_FLOOR) if col == 7 else p[col]
                ax.scatter(p[3], y, s=34, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
            low = [p for p in rnd if col == 7 and p[col] < R2_FLOOR]
            if low:  # one combined label per K for points under the floor
                for k in sorted({p[3] for p in low}):
                    vals = ", ".join(f"{p[col]:.1f}".replace("-", "\u2212") for p in sorted(low, key=lambda p: p[2]) if p[3] == k)
                    ax.annotate(f"seeds: {vals}", (k, R2_FLOOR), xytext=(-6, 8), textcoords="offset points", fontsize=7, color=INK2, ha="right")
            blk = [p for p in P if p[4] == "block"]
            gs = sorted({p[5] for p in blk}, reverse=True)
            for p in blk:
                off = 2 ** (0.14 * (gs.index(p[5]) - (len(gs) - 1) / 2)) if env == "E2" else 2 ** 0.12
                y = max(p[col], R2_FLOOR) if col == 7 else p[col]
                ax.scatter(p[3] * off, y, s=40, marker="D", color=ORANGE, edgecolor="white", lw=1.5, zorder=4)
            if env == "E2":  # label each block G once, at its seed-mean height, in the share panel only
                if col == 6:
                    low_g = [g for g in gs if max(p[col] for p in blk if p[5] == g) < 0.05]
                    for g in gs:
                        if g in low_g:
                            continue
                        q = [p for p in blk if p[5] == g]
                        off = 2 ** (0.14 * (gs.index(g) - (len(gs) - 1) / 2))
                        ax.annotate(f"G{g}", (64 * off, max(p[col] for p in q)), xytext=(-5, 3), textcoords="offset points",
                                    fontsize=7, color=INK2, ha="right")
                    if low_g:
                        ax.annotate("block " + ", ".join(f"G{g}" for g in low_g), (64, 0.0), xytext=(0, 10), textcoords="offset points",
                                    fontsize=7, color=INK2, ha="center")
            elif col == 6:
                ax.annotate("block G32", (1024 * 2 ** 0.12, blk[0][col]), xytext=(-4, 8), textcoords="offset points", fontsize=7,
                            color=INK2, ha="right")
            if col == 6:
                ax.axhline(0.30, color=INK2, lw=0.8, ls=(0, (3, 3)))
                ax.axhline(0.05, color=INK2, lw=0.8, ls=(0, (1, 2)))
                ax.set_ylim(-0.03, 0.9)
            else:
                ax.axhline(0.80, color=INK2, lw=0.8, ls=(0, (3, 3)))
                ax.set_ylim(R2_FLOOR - 0.08, 1.05)
            ax.set_xticks(ks + ([1024] if env == "E3b" and 1024 not in ks else []))
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_ylabel(label)
            ax.set_xlabel(("number of training layouts K (E2)" if env == "E2" else "number of training backgrounds K (E3b)"))
            ax.set_title(f"{env}", loc="left", fontsize=9, color=INK)
    axes[0, 0].scatter([], [], s=34, color=BLUE, label="random batches (each seed; line = median)")
    axes[0, 0].scatter([], [], s=40, marker="D", color=ORANGE, label="block batches (each seed; G = contexts per batch)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.text(0.5, 0.05, "Post hoc. 5,000 steps, N = 128, λ = 0.09. Dashed: healthy thresholds (share 0.30, R² 0.80); dotted: collapsed (share 0.05).\n"
             f"R² below {R2_FLOOR} is drawn at the floor with its value printed. E2 block runs all have K = 64 and are spread horizontally by G.",
             ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"k_curve.{ext}", dpi=200)
    for p in pts:
        print(*p)


if __name__ == "__main__":
    main()
