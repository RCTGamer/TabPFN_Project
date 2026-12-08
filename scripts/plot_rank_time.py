"""Average rank against time per run, one panel per ranks table (CRUMB benchmark, `analyze` output).

    python scripts/plot_rank_time.py \
        results/tables/crumb_bench_tabarena.analysis.ranks_f0.1.csv \
        results/tables/crumb_bench_tabarena_e1.analysis.ranks_f0.1.csv \
        --titles "8 estimators" "1 estimator" --out results/figures/rank_vs_time.png

Reads the columns method, avg_rank, ci95 and mean_total_s (wall time per run: context selection, fits, prediction).
Our two variants with the same average rank in a panel (with 1 estimator both temperatures give the nearest expert)
are drawn as one point at their mean time. Needs matplotlib.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
OURS, CRUMB, OTHER = "#257de0", "#f47230", "#8c8c8c"  # categorical slots 1 and 2; the rest are context in neutral gray

NAMES = {
    "full": "Full context",
    "knn": "kNN (1 fit per query)",
    "crumb_paper": "CRUMB",
    "micp": "MICP",
    "random": "Random 10%",
    "experts_full_default": "Ours, default τ",
    "experts_full": "Ours, fitted τ",
}
GROUP = {"experts_full_default": OURS, "experts_full": OURS, "crumb_paper": CRUMB}
# label offset in points and alignment; the y axis is inverted, so +dy moves a label towards rank 1
PLACE = {
    "full": (9, 0, "left"),
    "knn": (-9, 0, "right"),
    "crumb_paper": (9, 0, "left"),
    "micp": (9, 0, "left"),
    "random": (9, 0, "left"),
    "experts_full_default": (-9, 7, "right"),
    "experts_full": (-9, -7, "right"),
    "merged": (-9, 0, "right"),
}


def _points(t: pd.DataFrame) -> list[dict]:
    pts = []
    for rank, g in t.groupby("avg_rank", sort=False):
        ms = list(g["method"])
        ours = [m for m in ms if m.startswith("experts_full")]
        if len(ms) > 1 and len(ours) == len(ms):
            pts.append({"method": "merged", "label": "Ours, either τ", "color": OURS,
                        "rank": rank, "ci": g["ci95"].max(), "time": g["mean_total_s"].mean()})  # fmt: skip
            continue
        for _, r in g.iterrows():
            pts.append({"method": r["method"], "label": NAMES.get(r["method"], r["method"]), "color": GROUP.get(r["method"], OTHER),
                        "rank": r["avg_rank"], "ci": r.get("ci95", np.nan), "time": r["mean_total_s"]})  # fmt: skip
    return pts


def plot(tables: list[pd.DataFrame], titles: list[str], out: Path, subtitle: str) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})  # fmt: skip
    fig, axes = plt.subplots(1, len(tables), figsize=(5.4 * len(tables), 5.0), sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    all_pts = [_points(t) for t in tables]
    times = [p["time"] for pts in all_pts for p in pts]
    ranks = [p["rank"] for pts in all_pts for p in pts]
    for ax, pts, title in zip(axes, all_pts, titles):
        ax.set_facecolor(SURFACE)
        ax.grid(True, which="major", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for p in sorted(pts, key=lambda p: [OTHER, CRUMB, OURS].index(p["color"])):  # ours drawn last
            if np.isfinite(p["ci"]):
                ax.plot([p["time"]] * 2, [p["rank"] - p["ci"], p["rank"] + p["ci"]], color=p["color"], lw=3, alpha=0.5,
                        solid_capstyle="round", zorder=2)  # fmt: skip
            ax.scatter(p["time"], p["rank"], s=70, color=p["color"], edgecolor=SURFACE, linewidth=2, zorder=3)
            dx, dy, ha = PLACE.get(p["method"], (9, 0, "left"))
            ax.annotate(f"{p['label']}  {p['rank']:.2f}", (p["time"], p["rank"]), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", color=INK, fontsize=9)  # fmt: skip
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlabel("Mean wall time per run, seconds (log scale)")
    axes[0].set_ylabel("Average rank (1 = best)")
    lo, hi = min(times), max(times)
    axes[0].set_xlim(lo / 2.2, hi * 2.2)
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if lo / 2.2 <= t <= hi * 2.2]
    axes[0].set_xticks(ticks, [f"{t:g}" for t in ticks])
    axes[0].set_ylim(max(ranks) + 0.4, min(ranks) - 0.4)  # inverted: better ranks at the top
    axes[0].annotate("better", xy=(0.04, 0.96), xytext=(0.15, 0.84), xycoords="axes fraction", color=INK2, fontsize=9,
                     ha="center", va="center", arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1})  # fmt: skip
    keys = [Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor=c, markeredgecolor=SURFACE, label=n)
            for c, n in ((OURS, "Ours (mixture of contexts)"), (CRUMB, "CRUMB"), (OTHER, "Other methods"))]  # fmt: skip
    fig.legend(handles=keys, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.985))
    fig.suptitle("Average rank vs. time per run", x=0.01, y=0.985, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.925, subtitle, ha="left", va="top", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ranks", nargs="+", type=Path, help="`.analysis.ranks_<budget>.csv` files, one panel each")
    ap.add_argument("--titles", nargs="+", help="panel titles (default: file names)")
    ap.add_argument("--out", type=Path, default=Path("results/figures/rank_vs_time.png"))
    ap.add_argument("--subtitle", default="51 TabArena datasets × 10 seeds on TabPFN 3.5 (one RTX A6000). Contexts hold 10% of "
                    "the training rows; full context uses all of them.\nRanks by accuracy or RMSE per (dataset, seed); "
                    "bars are 95% intervals. Time covers context selection, fits and prediction.")  # fmt: skip
    a = ap.parse_args()
    titles = a.titles or [p.name for p in a.ranks]
    plot([pd.read_csv(p) for p in a.ranks], titles, a.out, a.subtitle)


if __name__ == "__main__":
    main()
