"""Average-rank comparison in the style of the CRUMB paper (Table 1).

Methods are ranked within each (dataset, seed) group, by accuracy for classification and by RMSE for regression
(rank 1 is best, ties get the average rank). A group counts only if every method has a result in it. Each method
is compared with the reference by a two-sided Wilcoxon signed-rank test on the paired rank differences over the
groups, Holm-adjusted over the comparisons. Because seeds of one dataset are not independent, the same test is also
run at the dataset level (ranks averaged over each dataset's seeds first); that is the stricter of the two.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .stats import holm, wilcoxon_p

PRIMARY = {"classification": ("accuracy", True), "regression": ("rmse", False)}  # metric, higher is better
GROUP = ["dataset", "split_seed", "seed"]


def _is_full(method: pd.Series) -> pd.Series:
    """Full-context rows have no budget; `full@<label>` is full context in a combined table (`cli combine`)."""
    return method.str.partition("@")[0] == "full"


def _primary_rows(df: pd.DataFrame, budget_key: str) -> pd.DataFrame:
    parts = []
    for task, (metric, _) in PRIMARY.items():
        sub = df[(df["task"] == task) & (df["metric"] == metric)]
        parts.append(sub[(sub["budget_key"] == budget_key) | _is_full(sub["method"])])
    out = pd.concat(parts) if parts else df.iloc[:0]
    return out.drop_duplicates(GROUP + ["method"], keep="last")


def group_ranks(df: pd.DataFrame, methods: list[str] | None = None, budget_key: str = "f0.1") -> tuple[pd.DataFrame, int]:
    """(ranks, n_dropped): one row per complete (dataset, split_seed, seed) group, one column per method."""
    d = _primary_rows(df, budget_key)
    if methods is not None:
        d = d[d["method"].isin(methods)]
    methods = list(methods) if methods is not None else sorted(d["method"].unique())
    wide = d.pivot_table(index=GROUP + ["task"], columns="method", values="value", aggfunc="first")
    wide = wide.reindex(columns=methods)
    complete = wide.notna().all(axis=1)
    wide = wide[complete]
    rows = []
    for key, v in wide.iterrows():
        higher = PRIMARY[key[-1]][1]
        vals = v.to_numpy(float)
        rows.append(rankdata(-vals if higher else vals, method="average"))
    ranks = pd.DataFrame(rows, columns=methods, index=wide.index)
    return ranks, int((~complete).sum())


def rank_table(df: pd.DataFrame, reference: str, methods: list[str] | None = None, budget_key: str = "f0.1",
               timing: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:  # fmt: skip
    """Average rank ± 95% CI (1.96 sd / sqrt(groups)), mean accuracy over classification groups, mean RMSE, and the
    Holm-adjusted Wilcoxon p vs `reference` over (dataset, seed) groups and over datasets. Lower rank is better."""
    ranks, dropped = group_ranks(df, methods, budget_key)
    if reference not in ranks.columns:
        raise ValueError(f"reference {reference!r} has no complete groups; methods: {list(ranks.columns)}")
    d = _primary_rows(df, budget_key)
    keys = ranks.index.droplevel("task").to_frame(index=False)
    d = d.merge(keys, on=GROUP)
    by_ds = ranks.groupby(level="dataset").mean()
    out = []
    for m in ranks.columns:
        r = ranks[m].to_numpy()
        row = {
            "method": m,
            "avg_rank": float(r.mean()),
            "ci95": float(1.96 * r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else float("nan"),
            "acc_pct": float(100 * d.loc[(d["method"] == m) & (d["task"] == "classification"), "value"].mean()),
            "rmse": float(d.loc[(d["method"] == m) & (d["task"] == "regression"), "value"].mean()),
            "p_group": float("nan") if m == reference else wilcoxon_p(r - ranks[reference].to_numpy()),
            "p_dataset": float("nan") if m == reference else wilcoxon_p(by_ds[m].to_numpy() - by_ds[reference].to_numpy()),
        }
        out.append(row)
    t = pd.DataFrame(out)
    others = t["method"] != reference
    for col in ("p_group", "p_dataset"):
        t[f"{col}_holm"] = np.nan
        t.loc[others, f"{col}_holm"] = holm(t.loc[others, col].to_numpy())
    # sign of the comparison: "better"/"worse" than the reference by mean rank
    t["vs_reference"] = np.where(~others, "reference", np.where(t["avg_rank"] < t.loc[~others, "avg_rank"].iloc[0], "better", "worse"))
    if timing is not None and len(timing):
        tm = timing.merge(keys, on=GROUP)
        tm = tm[(tm["budget_key"] == budget_key) | _is_full(tm["method"])]
        cost = tm.groupby("method")[["n_fits", "selection_seconds", "total_seconds", "peak_gpu_mb"]].mean().reset_index()
        cost = cost.rename(columns={"n_fits": "mean_fits", "selection_seconds": "mean_selection_s", "total_seconds": "mean_total_s"})
        t = t.merge(cost, on="method", how="left")
    t = t.sort_values("avg_rank").reset_index(drop=True)
    info = {"groups": len(ranks), "datasets": int(ranks.index.get_level_values("dataset").nunique()), "dropped_groups": dropped}
    return t, info


def per_dataset_table(df: pd.DataFrame, methods: list[str] | None = None, budget_key: str = "f0.1") -> pd.DataFrame:
    """Mean primary metric per dataset and method over seeds (paper Tables 7-13), with n_train and the seed count."""
    d = _primary_rows(df, budget_key)
    if methods is not None:
        d = d[d["method"].isin(methods)]
    wide = d.pivot_table(index=["task", "dataset"], columns="method", values="value", aggfunc="mean")
    n = d.groupby(["task", "dataset"]).agg(n_train=("n_train", "median"), n_seeds=("seed", "nunique"))
    cols = list(methods) if methods is not None else list(wide.columns)
    return n.join(wide[[c for c in cols if c in wide.columns]]).reset_index()
