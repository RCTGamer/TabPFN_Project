"""Average rank against time per run, one panel per ranks table (CRUMB benchmark, `analyze` output).

    python scripts/plot_rank_time.py \
        results/tables/crumb_bench_tabarena.analysis.ranks_f0.1.csv \
        results/tables/crumb_bench_tabarena_e1.analysis.ranks_f0.1.csv \
        --titles "8 estimators" "1 estimator" --out results/figures/rank_vs_time.png

A table from `cli combine` (methods named `<method>@<label>`, e.g. 8 and 1 estimators ranked together) is drawn in
one panel, filled dots for its first run and hollow ones for the others:

    python scripts/plot_rank_time.py results/tables/crumb_bench_tabarena_combined.analysis.ranks_f0.1.csv \
        --run-names E8="8 estimators" E1="1 estimator" --out results/figures/rank_vs_time_combined.png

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

# a combined table puts two dots per method on one panel: its first run's labels make room for the second run's dots,
# whose rank-only labels sit left of them (the line to the first run's dot usually runs to the right)
PLACE_COMBINED = {"knn": (-9, 9, "right"), "experts_full": (9, -10, "left"), "experts_full_default": (-9, 9, "right")}
PLACE_OTHER_RUN = {"crumb_paper": (-9, -9, "right")}


def _split(method: str) -> tuple[str, str]:
    base, _, label = method.partition("@")
    return base, label


def _points(t: pd.DataFrame) -> list[dict]:
    """One point per method, or per method and run label in a combined table (`<method>@<label>`). Our two variants
    with the same rank in one run (identical with 1 estimator) become one point at their mean time."""
    t = t.assign(base=[_split(m)[0] for m in t["method"]], run=[_split(m)[1] for m in t["method"]])
    pts = []
    for (run, rank), g in t.groupby(["run", "avg_rank"], sort=False):
        if len(g) > 1 and g["base"].str.startswith("experts_full").all():
            pts.append({"base": "merged", "run": run, "label": "Ours, either τ", "color": OURS, "rank": rank,
                        "ci": g["ci95"].max(), "time": g["mean_total_s"].mean()})  # fmt: skip
            continue
        for _, r in g.iterrows():
            pts.append({"base": r["base"], "run": run, "label": NAMES.get(r["base"], r["base"]), "color": GROUP.get(r["base"], OTHER),
                        "rank": r["avg_rank"], "ci": r.get("ci95", np.nan), "time": r["mean_total_s"]})  # fmt: skip
    return pts


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="major", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlabel("Mean wall time per run, seconds (log scale)")


def _draw(ax, pts: list[dict], runs: list[str]) -> None:
    """Filled dots for the first run, hollow rings for the others; a thin line joins each method's runs. The name
    and rank label the first run's dot; the other runs' dots carry their rank only."""
    order = [OTHER, CRUMB, OURS]
    for base in {p["base"] for p in pts}:  # ours: "merged" in one run joins both variants of the other
        mine = [p for p in pts if p["base"] == base or (p["base"] == "merged" and base.startswith("experts_full"))]
        if len({p["run"] for p in mine}) > 1:
            mine.sort(key=lambda p: runs.index(p["run"]))
            ax.plot([p["time"] for p in mine], [p["rank"] for p in mine], color=mine[0]["color"], lw=1, alpha=0.5, zorder=1)
    for p in sorted(pts, key=lambda p: order.index(p["color"])):  # ours drawn last
        first = p["run"] == runs[0]
        if np.isfinite(p["ci"]):
            ax.plot([p["time"]] * 2, [p["rank"] - p["ci"], p["rank"] + p["ci"]], color=p["color"], lw=3, alpha=0.5,
                    solid_capstyle="round", zorder=2)  # fmt: skip
        ax.scatter(p["time"], p["rank"], s=70, zorder=3, linewidth=2 if first else 2.2,
                   color=p["color"] if first else SURFACE, edgecolor=SURFACE if first else p["color"])  # fmt: skip
        dx, dy, ha = PLACE.get(p["base"], (9, 0, "left"))
        if len(runs) > 1:
            dx, dy, ha = PLACE_COMBINED.get(p["base"], (dx, dy, ha)) if first else PLACE_OTHER_RUN.get(p["base"], (-9, 0, "right"))
            if p["base"] == "merged":
                dx, dy, ha = PLACE["merged"]
        text = f"{p['label']}  {p['rank']:.2f}" if first or p["base"] == "merged" else f"{p['rank']:.2f}"
        ax.annotate(text, (p["time"], p["rank"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    color=INK if first or p["base"] == "merged" else INK2, fontsize=9)  # fmt: skip


def plot(tables: list[pd.DataFrame], titles: list[str], out: Path, subtitle: str, run_names: dict[str, str] | None = None) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})  # fmt: skip
    all_pts = [_points(t) for t in tables]
    runs = list(dict.fromkeys(p["run"] for pts in all_pts for p in pts))
    combined = len(runs) > 1
    width = 9.0 if combined else 5.4 * len(tables)
    fig, axes = plt.subplots(1, len(tables), figsize=(width, 6.0 if combined else 5.0), sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    times = [p["time"] for pts in all_pts for p in pts]
    tops = [p["rank"] - np.nan_to_num(p["ci"]) for pts in all_pts for p in pts]
    bottoms = [p["rank"] + np.nan_to_num(p["ci"]) for pts in all_pts for p in pts]
    for ax, pts, title in zip(axes, all_pts, titles):
        _style(ax)
        _draw(ax, pts, runs)
        if title:
            ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Average rank (1 = best)")
    lo, hi = min(times), max(times)
    axes[0].set_xlim(lo / 2.2, hi * 2.2)
    ticks = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if lo / 2.2 <= t <= hi * 2.2]
    axes[0].set_xticks(ticks, [f"{t:g}" for t in ticks])
    axes[0].set_ylim(max(bottoms) + 0.25, min(tops) - 0.25)  # inverted: better ranks at the top
    axes[0].annotate("better", xy=(0.02, 0.98), xytext=(0.08, 0.9), xycoords="axes fraction", color=INK2, fontsize=9,
                     ha="center", va="center", arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1})  # fmt: skip
    keys = [Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor=c, markeredgecolor=SURFACE, label=n)
            for c, n in ((OURS, "Ours (mixture of contexts)"), (CRUMB, "CRUMB"), (OTHER, "Other"))]  # fmt: skip
    if combined:
        names = run_names or {}
        keys += [Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor=INK2 if i == 0 else SURFACE,
                        markeredgecolor=SURFACE if i == 0 else INK2, markeredgewidth=2, label=names.get(r, r))
                 for i, r in enumerate(runs)]  # fmt: skip
    fig.legend(handles=keys, loc="upper left", ncol=len(keys), frameon=False, fontsize=9, bbox_to_anchor=(0.005, 0.9),
               handletextpad=0.2, columnspacing=1.2)  # fmt: skip
    fig.suptitle("Average rank vs. time per run", x=0.01, y=0.985, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.01, 0.945, subtitle, ha="left", va="top", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ranks", nargs="+", type=Path, help="`.analysis.ranks_<budget>.csv` files, one panel each")
    ap.add_argument("--titles", nargs="+", help="panel titles (default: file names; none for one combined table)")
    ap.add_argument("--run-names", nargs="+", default=[], metavar="LABEL=NAME",
                    help="legend names of a combined table's runs, e.g. E8='8 estimators' E1='1 estimator'")
    ap.add_argument("--out", type=Path, default=Path("results/figures/rank_vs_time.png"))
    ap.add_argument("--subtitle", default="51 TabArena datasets × 10 seeds on TabPFN 3.5 (one RTX A6000). Contexts hold 10% of "
                    "the training rows; full context uses all of them.\nRanks by accuracy or RMSE per (dataset, seed); "
                    "bars are 95% intervals. Time covers context selection, fits and prediction.")  # fmt: skip
    a = ap.parse_args()
    tables = [pd.read_csv(p) for p in a.ranks]
    combined = any("@" in m for t in tables for m in t["method"])
    titles = a.titles or ([""] if combined and len(tables) == 1 else [p.name for p in a.ranks])
    plot(tables, titles, a.out, a.subtitle, dict(kv.split("=", 1) for kv in a.run_names))


if __name__ == "__main__":
    main()
