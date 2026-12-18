"""Average rank against time per run, one panel per ranks table (CRUMB benchmark, `analyze` output).

    python scripts/plot_rank_time.py \
        results/tables/crumb_bench_tabarena.analysis.ranks_f0.1.csv \
        results/tables/crumb_bench_tabarena_e1.analysis.ranks_f0.1.csv \
        --titles "8 estimators" "1 estimator" --out results/figures/rank_vs_time.png

A table from `cli combine` (methods named `<method>@<label>`, e.g. 8 and 1 estimators ranked together) is drawn in
one panel, filled dots for its first run and hollow ones for the others:

    python scripts/plot_rank_time.py results/tables/crumb_bench_tabarena_combined.analysis.ranks_f0.1.csv \
        --run-names E8="8 estimators" E1="1 estimator" --out results/figures/rank_vs_time_combined.png

A third run with 8 estimators (the cluster-count sweep, label K) is drawn as filled diamonds with --filled K.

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
    "experts_full_default": "Ours, ~20 clusters",  # gate temperature: median heuristic unless "fitted τ"
    "experts_full": "Ours, ~20 clusters, fitted τ",
    "experts_c4_default": "Ours, ~40 clusters",
    "experts_c8_default": "Ours, ~80 clusters",
    "experts_k8_default": "Ours, 8 clusters",
    "experts_k8": "Ours, 8 clusters, fitted τ",
}
GROUP = {"crumb_paper": CRUMB, **{m: OURS for m in NAMES if m.startswith("experts_")}}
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


OVERRIDE: dict[str, tuple[float, float, str]] = {}  # --place: label position of a method's named point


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


def _draw(ax, pts: list[dict], runs: list[str], filled: set[str]) -> None:
    """Filled dots for the first run, filled diamonds for the other runs in `filled`, hollow rings for the rest; a
    thin line joins each method's runs. A method's first point (in run order) carries its name and rank, its other
    points their rank only."""
    order = [OTHER, CRUMB, OURS]
    named = set()
    for p in sorted(pts, key=lambda p: runs.index(p["run"])):
        p["named"] = p["base"] == "merged" or p["base"] not in named
        named.add(p["base"])
    for base in {p["base"] for p in pts}:  # ours: "merged" in one run joins both variants of the other
        mine = [p for p in pts if p["base"] == base or (p["base"] == "merged" and base.startswith("experts_full"))]
        if len({p["run"] for p in mine}) > 1:
            mine.sort(key=lambda p: runs.index(p["run"]))
            ax.plot([p["time"] for p in mine], [p["rank"] for p in mine], color=mine[0]["color"], lw=1, alpha=0.5, zorder=1)
    for p in sorted(pts, key=lambda p: order.index(p["color"])):  # ours drawn last
        first = p["run"] == runs[0]
        solid = first or p["run"] in filled
        if np.isfinite(p["ci"]):
            ax.plot([p["time"]] * 2, [p["rank"] - p["ci"], p["rank"] + p["ci"]], color=p["color"], lw=3, alpha=0.5,
                    solid_capstyle="round", zorder=2)  # fmt: skip
        ax.scatter(p["time"], p["rank"], s=70 if first or not solid else 60, zorder=3, linewidth=2 if solid else 2.2,
                   marker="o" if first or not solid else "D", color=p["color"] if solid else SURFACE,
                   edgecolor=SURFACE if solid else p["color"])  # fmt: skip
        dx, dy, ha = PLACE.get(p["base"], (9, 0, "left"))
        if p["named"] and p["base"] in OVERRIDE:
            dx, dy, ha = OVERRIDE[p["base"]]
        elif len(runs) > 1:
            dx, dy, ha = PLACE_COMBINED.get(p["base"], (dx, dy, ha)) if p["named"] else PLACE_OTHER_RUN.get(p["base"], (-9, 0, "right"))
            if p["base"] == "merged":
                dx, dy, ha = PLACE["merged"]
        text = f"{p['label']}  {p['rank']:.2f}" if p["named"] else f"{p['rank']:.2f}"
        ax.annotate(text, (p["time"], p["rank"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    color=INK if p["named"] else INK2, fontsize=9)  # fmt: skip


def plot(tables: list[pd.DataFrame], titles: list[str], out: Path, subtitle: str, run_names: dict[str, str] | None = None,
         filled: set[str] | None = None, paper: bool = False) -> None:  # fmt: skip
    """`paper`: no title or subtitle (the caption says it) and a size that fits a two-column page's full width."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})  # fmt: skip
    all_pts = [_points(t) for t in tables]
    runs = list(dict.fromkeys(p["run"] for pts in all_pts for p in pts))
    combined = len(runs) > 1
    width = 9.0 if combined else 5.4 * len(tables)
    size = (7.0, 4.4) if paper else (width, 6.0 if combined else 5.0)
    fig, axes = plt.subplots(1, len(tables), figsize=size, sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    times = [p["time"] for pts in all_pts for p in pts]
    tops = [p["rank"] - np.nan_to_num(p["ci"]) for pts in all_pts for p in pts]
    bottoms = [p["rank"] + np.nan_to_num(p["ci"]) for pts in all_pts for p in pts]
    for ax, pts, title in zip(axes, all_pts, titles):
        _style(ax)
        _draw(ax, pts, runs, filled or set())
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
        solid = {r for i, r in enumerate(runs) if i == 0 or r in (filled or set())}
        keys += [Line2D([], [], marker="o" if i == 0 or r not in solid else "D", ls="", markersize=8 if i == 0 or r not in solid else 7,
                        markerfacecolor=INK2 if r in solid else SURFACE, markeredgecolor=SURFACE if r in solid else INK2,
                        markeredgewidth=2, label=names.get(r, r))
                 for i, r in enumerate(runs)]  # fmt: skip
    fig.legend(handles=keys, loc="upper left", ncol=len(keys) if not paper else 3, frameon=False, fontsize=9 if not paper else 8,
               bbox_to_anchor=(0.005, 0.9 if not paper else 1.0), handletextpad=0.2, columnspacing=1.2)  # fmt: skip
    if paper:
        fig.tight_layout(rect=(0, 0, 1, 0.91))
    else:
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
    ap.add_argument("--filled", nargs="+", default=[], metavar="LABEL",
                    help="runs of a combined table drawn as filled diamonds (default: only the first run is filled)")
    ap.add_argument("--place", nargs="+", default=[], metavar="METHOD=DX,DY,ALIGN",
                    help="label offset in points and alignment for a method's named point, e.g. micp=9,-8,left")
    ap.add_argument("--run-names", nargs="+", default=[], metavar="LABEL=NAME",
                    help="legend names of a combined table's runs, e.g. E8='8 estimators' E1='1 estimator'")
    ap.add_argument("--out", type=Path, default=Path("results/figures/rank_vs_time.png"))
    ap.add_argument("--subtitle", default="51 TabArena datasets × 10 seeds on TabPFN 3.5 (one RTX A6000). Contexts hold 10% of "
                    "the training rows; full context uses all of them.\nRanks by accuracy or RMSE per (dataset, seed); "
                    "bars are 95% intervals. Time covers context selection, fits and prediction.")  # fmt: skip
    ap.add_argument("--paper", action="store_true", help="no title or subtitle, sized for a paper's full text width")
    a = ap.parse_args()
    for kv in a.place:
        m, v = kv.split("=", 1)
        dx, dy, ha = v.split(",")
        OVERRIDE[m] = (float(dx), float(dy), ha)
    tables = [pd.read_csv(p) for p in a.ranks]
    combined = any("@" in m for t in tables for m in t["method"])
    titles = a.titles or ([""] if combined and len(tables) == 1 else [p.name for p in a.ranks])
    plot(tables, titles, a.out, a.subtitle, dict(kv.split("=", 1) for kv in a.run_names), set(a.filled), a.paper)


if __name__ == "__main__":
    main()
