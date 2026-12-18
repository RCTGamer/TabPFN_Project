"""Ours against CRUMB on the CRUMB benchmark: the direct test, ranks per task, and the regression RMSE ratios.

Run on the server from the repo root, after runs 4 and 5 (defaults are their three results CSVs):

    python scripts/crumb_checks.py

1. All methods of the runs ranked together (`cli combine`) with CRUMB as the reference: Holm over every comparison.
2. Planned head-to-head pairs (ours vs CRUMB, `--pair A=B`), each compared on its own: wins / ties / losses over
   the (dataset, seed) groups, and a Wilcoxon test over the datasets on the pair's mean rank (1 = better, 2 =
   worse), overall and per task; Holm over the pairs. These pairs are the comparisons the paper would make.
3. Mean rank per task (classification / regression) in the joint ranking, with the dataset-level Wilcoxon p vs
   CRUMB per task (Holm within a task over the other methods).
4. Per regression dataset: mean RMSE of each pair's method over CRUMB's (geometric mean over datasets), which says
   whether the mean RMSE gap comes from a few large-target datasets.

Prints everything and writes `<out>.<part>.csv`. Needs only the results CSVs and their meta files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tabpfn_lab.cli import combine
from tabpfn_lab.experiments import read_results
from tabpfn_lab.ranking import _primary_rows, group_ranks
from tabpfn_lab.stats import holm, wilcoxon_p

RUNS = {
    "E8": "results/tables/crumb_bench_tabarena.csv",
    "E1": "results/tables/crumb_bench_tabarena_e1.csv",
    "K": "results/tables/crumb_bench_tabarena_k.csv",
}
PAIRS = [  # ours = CRUMB at the same estimator count; the E1 pair is the strictly budget-matched one
    ("experts_c8_default@K", "crumb_paper@E8"),
    ("experts_c4_default@K", "crumb_paper@E8"),
    ("experts_full_default@K", "crumb_paper@E8"),
    ("experts_full_default@E1", "crumb_paper@E1"),
]
TASKS = ("all", "classification", "regression")


def load(csvs, labels) -> pd.DataFrame:
    frames = [read_results(c).assign(method=lambda d, lab=lab: d["method"] + f"@{lab}") for c, lab in zip(csvs, labels)]
    return pd.concat(frames, ignore_index=True)


def head_to_head(df: pd.DataFrame, pairs, budget_key: str) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        ranks, _ = group_ranks(df, [a, b], budget_key)  # 1 = better of the two, 1.5 each on a tie
        for task in TASKS:
            r = ranks if task == "all" else ranks[ranks.index.get_level_values("task") == task]
            if r.empty:
                continue
            d = r[a] - r[b]
            by_ds = d.groupby(level="dataset").mean()
            rows.append({
                "ours": a, "crumb": b, "task": task, "groups": len(r), "datasets": len(by_ds),
                "wins": int((d < 0).sum()), "ties": int((d == 0).sum()), "losses": int((d > 0).sum()),
                "datasets_ahead": int((by_ds < 0).sum()), "datasets_behind": int((by_ds > 0).sum()),
                "mean_rank_diff": float(d.mean()),  # negative: ours ahead
                "p_dataset": wilcoxon_p(by_ds.to_numpy()), "p_group": wilcoxon_p(d.to_numpy()),
            })
    t = pd.DataFrame(rows)
    for task in TASKS:  # Holm over the pairs, within each task
        m = t["task"] == task
        for col in ("p_dataset", "p_group"):
            t.loc[m, f"{col}_holm"] = holm(t.loc[m, col].to_numpy())
    return t


def per_task(df: pd.DataFrame, reference: str, budget_key: str) -> pd.DataFrame:
    # the methods `combine` ranks: without the diagnostic rows some methods also write (`<method>+hard`, ...)
    methods = sorted(m for m in df["method"].unique() if "+" not in m.partition("@")[0])
    ranks, _ = group_ranks(df, methods, budget_key)
    out = []
    for task in TASKS:
        r = ranks if task == "all" else ranks[ranks.index.get_level_values("task") == task]
        if r.empty:
            continue
        by_ds = r.groupby(level="dataset").mean()
        others = [m for m in r.columns if m != reference]
        p = [wilcoxon_p((by_ds[m] - by_ds[reference]).to_numpy()) for m in others]
        ph = dict(zip(others, holm(p))) if others else {}
        for m in r.columns:
            out.append({"task": task, "method": m, "avg_rank": float(r[m].mean()), "datasets": len(by_ds),
                        "p_dataset_holm_vs_ref": ph.get(m, np.nan)})
    t = pd.DataFrame(out)
    return t.pivot_table(index="method", columns="task", values=["avg_rank", "p_dataset_holm_vs_ref"]).sort_values(("avg_rank", "all"))


def rmse_ratios(df: pd.DataFrame, pairs, budget_key: str) -> pd.DataFrame:
    d = _primary_rows(df, budget_key)
    d = d[d["task"] == "regression"]
    if d.empty:
        return pd.DataFrame()
    wide = d.pivot_table(index=["dataset", "split_seed", "seed"], columns="method", values="value", aggfunc="first")
    cols = {}
    for a, b in pairs:
        if a in wide and b in wide:
            w = wide[[a, b]].dropna()
            m = w.groupby(level="dataset").mean()
            cols[f"{a} / {b}"] = m[a] / m[b]
    t = pd.DataFrame(cols)
    t.loc["geometric mean"] = np.exp(np.log(t).mean())
    return t


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", default=list(RUNS.values()))
    ap.add_argument("--labels", nargs="+", default=list(RUNS))
    ap.add_argument("--reference", default="crumb_paper@E8")
    ap.add_argument("--pair", nargs="*", metavar="OURS=CRUMB", help="head-to-head pairs (default: run 4 and 5's)")
    ap.add_argument("--budget", default="f0.1")
    ap.add_argument("--out", default="results/tables/crumb_checks")
    a = ap.parse_args(argv)
    pairs = [tuple(p.split("=", 1)) for p in a.pair] if a.pair else PAIRS

    df = load(a.csv, a.labels)
    present = set(df["method"])
    missing = [m for p in pairs for m in p if m not in present]
    if missing:
        raise SystemExit(f"methods not in these runs: {sorted(set(missing))}")
    pd.set_option("display.width", 200)
    fmt = lambda v: f"{v:.4g}"

    print("### 1. all methods ranked together, CRUMB as the reference\n")
    combine([Path(c) for c in a.csv], a.labels, Path(f"{a.out}_combined"), a.reference)

    print(f"\n### 2. head-to-head, ours vs CRUMB (each pair ranked on its own; Holm over {len(pairs)} pairs per task;"
          " mean_rank_diff < 0 and wins > losses mean ours is better)\n")
    h = head_to_head(df, pairs, a.budget)
    print(h.to_string(index=False, float_format=fmt))

    print(f"\n### 3. mean rank per task in the joint ranking (p: dataset-level Wilcoxon vs {a.reference}, Holm within"
          " the task)\n")
    pt = per_task(df, a.reference, a.budget)
    print(pt.to_string(float_format=fmt))

    print("\n### 4. regression: mean RMSE of ours over CRUMB's per dataset (< 1: ours better)\n")
    rr = rmse_ratios(df, pairs, a.budget)
    print(rr.to_string(float_format=lambda v: f"{v:.3f}") if len(rr) else "(no regression rows)")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    h.to_csv(f"{a.out}.head_to_head.csv", index=False)
    pt.to_csv(f"{a.out}.per_task.csv")
    if len(rr):
        rr.to_csv(f"{a.out}.rmse_ratios.csv")
    print(f"\nwrote {a.out}.head_to_head.csv, .per_task.csv, .rmse_ratios.csv and {a.out}_combined.analysis.*.csv")


if __name__ == "__main__":
    main()
