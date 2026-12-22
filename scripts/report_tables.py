"""Numbers for the report's results tables, each ranking only the configurations its table shows.

Run on the server from the repo root, after runs 4 and 5 (defaults are their three results CSVs):

    python scripts/report_tables.py

1. Main table: the 15 configurations the report shows (both ensemble sizes, the MoC cluster sweep) ranked together,
   so ranks run from 1 to 15. Reference CRUMB with 8 members; Wilcoxon over the 51 dataset-mean ranks and over the
   510 (dataset, seed) groups, Holm over the other 14.
2. Reproduction table: CRUMB's five methods ranked on their own (1 to 5), per ensemble size, as in the paper.
3. Variants left out of the main table, each ranked as a pair against the configuration it varies: datasets ahead /
   behind, Wilcoxon over datasets, Holm over the pairs.

Prints everything and writes `<out>.main.csv`, `<out>.five_E8.csv`, `<out>.five_E1.csv`, `<out>.variants.csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crumb_checks import RUNS, head_to_head  # noqa: E402
from tabpfn_lab.experiments import meta_path, read_results, read_timing, timing_path  # noqa: E402
from tabpfn_lab.ranking import rank_table  # noqa: E402
from tabpfn_lab.stats import holm  # noqa: E402

REFERENCE = "crumb_paper@E8"
MAIN = [  # report name: configuration
    ("Full context, E=8", "full@E8"),
    ("Full context, E=1", "full@E1"),
    ("k-NN, E=8", "knn@E8"),
    ("k-NN, E=1", "knn@E1"),
    ("MoC-80, E=8", "experts_c8_default@K"),
    ("MoC-40, E=8", "experts_c4_default@K"),
    ("CRUMB, E=8", "crumb_paper@E8"),
    ("CRUMB, E=1", "crumb_paper@E1"),
    ("MoC-20, E=8", "experts_full_default@K"),
    ("MoC-20, E=1", "experts_full_default@E1"),
    ("MoC-8, E=8", "experts_k8_default@K"),
    ("MICP, E=8", "micp@E8"),
    ("MICP, E=1", "micp@E1"),
    ("Uniform, E=8", "random@E8"),
    ("Uniform, E=1", "random@E1"),
]
FIVE = ["full", "knn", "crumb_paper", "micp", "random"]
VARIANTS = [  # (what it tests, variant, the configuration it varies)
    ("fitted vs default temperature, 20 clusters (first version)", "experts_full@E8", "experts_full_default@E8"),
    ("fitted vs default temperature, 8 clusters", "experts_k8@K", "experts_k8_default@K"),
    ("first version (repeated fits) vs each context fitted once, 20 clusters", "experts_full_default@E8",
     "experts_full_default@K"),
]
COLS = ["avg_rank", "ci95", "acc_pct", "rmse", "mean_total_s", "mean_fits", "p_dataset", "p_dataset_holm",
        "p_group_holm", "vs_reference"]


def load(csvs, labels):
    """All runs with `<method>@<label>` names, their timing, and a check that the runs share their test splits."""
    frames, timings, hashes = [], [], {}
    for csv, label in zip(csvs, labels):
        csv = Path(csv)
        mp = meta_path(csv)
        for k, h in (json.loads(mp.read_text()).get("split_hashes", {}) if mp.exists() else {}).items():
            if hashes.setdefault(k, h) != h:
                raise SystemExit(f"{csv.name}: test split {k} differs from the other runs; ranks cannot be combined")
        frames.append(read_results(csv).assign(method=lambda d, lab=label: d["method"] + f"@{lab}"))
        tp = timing_path(csv)
        if tp.exists():
            timings.append(read_timing(tp).assign(method=lambda d, lab=label: d["method"] + f"@{lab}"))
    timing = pd.concat(timings, ignore_index=True) if len(timings) == len(frames) else None
    return pd.concat(frames, ignore_index=True), timing


def show(title, table, info=None):
    print(f"\n### {title}" + (f" ({info['groups']} groups, {info['datasets']} datasets, {info['dropped_groups']}"
                                 " incomplete groups dropped)" if info else "") + "\n")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", default=list(RUNS.values()))
    ap.add_argument("--labels", nargs="+", default=list(RUNS))
    ap.add_argument("--budget", default="f0.1")
    ap.add_argument("--out", default="results/tables/report_tables")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 220)

    df, timing = load(a.csv, a.labels)
    wanted = [m for _, m in MAIN] + [m for v in VARIANTS for m in v[1:]] + [f"{m}@{lab}" for m in FIVE for lab in ("E8", "E1")]
    missing = sorted(set(wanted) - set(df["method"]))
    if missing:
        raise SystemExit(f"configurations not in these runs: {missing}")

    names = dict((m, n) for n, m in MAIN)
    main_t, info = rank_table(df, REFERENCE, [m for _, m in MAIN], a.budget, timing)
    main_t.insert(0, "name", main_t["method"].map(names))
    show(f"1. main table: {len(MAIN)} configurations ranked together (1 to {len(MAIN)}), reference {REFERENCE}",
         main_t[["name", "method"] + [c for c in COLS if c in main_t]], info)

    five = {}
    for lab in ("E8", "E1"):
        t, info = rank_table(df, f"crumb_paper@{lab}", [f"{m}@{lab}" for m in FIVE], a.budget, timing)
        five[lab] = t
        show(f"2. CRUMB's five methods only, {lab} (1 to 5), reference crumb_paper@{lab}",
             t[["method"] + [c for c in COLS if c in t]], info)

    v = head_to_head(df, [(x, y) for _, x, y in VARIANTS], a.budget)
    v = v[v["task"] == "all"].drop(columns=["task", "p_dataset_holm", "p_group_holm"])
    v["p_dataset_holm"] = holm(v["p_dataset"].to_numpy())
    v.insert(0, "tests", [t for t, _, _ in VARIANTS])
    v = v.rename(columns={"ours": "variant", "crumb": "against"})
    show(f"3. variants as pairs (datasets_ahead: the variant is better; Holm over {len(VARIANTS)} pairs)", v)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    main_t.to_csv(f"{a.out}.main.csv", index=False)
    for lab, t in five.items():
        t.to_csv(f"{a.out}.five_{lab}.csv", index=False)
    v.to_csv(f"{a.out}.variants.csv", index=False)
    print(f"\nwrote {a.out}.main.csv, .five_E8.csv, .five_E1.csv, .variants.csv")


if __name__ == "__main__":
    main()
