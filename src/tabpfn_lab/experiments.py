"""Experiment runners: A (aggregation), B (coresets) and scaling (context size x estimators), with caching, resume,
sharding and failure logging.

A run is a stable, ordered list of cells. Each cell is computed, its rows appended to the CSV, and skipped on
rerun. Exceptions inside a cell are recorded in `<name>.failures.csv` and the sweep continues.
"""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import subprocess
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import aggregation as agg
from . import coresets as cs
from . import routing as rt
from .backends import (
    Backend,
    ClfOutputs,
    RegOutputs,
    gpu_name,
    gpu_peak_mb,
    is_oom_error,
    make_backend,
    reset_gpu_peak,
    translate_probs,
)
from .cache import OutputCache
from .datasets import Split, load_split
from .metrics import CLF_METRICS, REG_METRICS, score_classification, score_regression
from .sizes import budget_keys, learning_curve_budgets, tier_of
from .validate import COLUMNS

log = logging.getLogger("tabpfn_lab")

# tabpfn's own per-estimator row subsampling (SUBSAMPLE_SAMPLES + SAMPLE_SUBSAMPLING_METHOD); "auto" is stratified
# for classification and balanced for regression, so builtin_balanced only adds a distinct method for classification.
BUILTIN_METHODS = {
    "builtin_subsample": "auto",
    "builtin_balanced": "balanced",
    "builtin_majority_downsample": "majority_downsample",
}
CLASSIFICATION_ONLY_B = {"builtin_balanced", "builtin_majority_downsample"}
CANARY = "canary_shuffled"
REFERENCE_METHODS_B = {"full", "random", CANARY, *BUILTIN_METHODS}
REQUIRED_BASELINES_B = ["full", "random", "builtin_subsample", "builtin_majority_downsample"]
DEFAULT_REG_AGGREGATORS = ["mixture", "log_pool", "quantile_mean", "quantile_median"]
# `local_mix` in a config expands to local_mix_r<ratio> per `local_ratios`; contexts are built per test-feature group
LOCAL_PREFIX = "local_mix_r"
TRANSDUCTIVE = "transductive"
GATED = {"cluster_experts"}  # per-estimator methods that also get a `+gate` row (per-test-row estimator weights)
# `cluster_experts` with a slice of the training rows kept out of every context; the gate is fitted on that slice
# (training labels only). Main row: fitted temperature. `+bias`: plus a per-expert offset. `+heuristic`: the same
# experts with the untuned gate of `cluster_experts+gate`, to separate the tuning from the smaller context pool.
TUNED_GATE = "cluster_experts_tuned"
TUNED_GATE_ROWS = ["+bias", "+heuristic"]
# Local experts with a fitted gate: the training rows are clustered into about coverage * n_train / budget clusters
# (at most `max_clusters`), each with its own context. A row is predicted by the n_estimators experts nearest its own
# nearest centre, blended by a gate whose temperature is fitted on held-out training rows. Routing uses the row's own
# features, so these are not transductive. One model fit per centre that has rows routed to it.
# `weighted` clusters in a feature space scaled by supervised importance (training labels). `coverage` 2 halves the
# clusters, so each context reaches into its neighbours and the contexts overlap.
EXPERT_VARIANTS = {
    "experts_scaled": {"weighted": False, "coverage": 1.0},
    "experts_weighted": {"weighted": True, "coverage": 1.0},
    "experts_overlap": {"weighted": False, "coverage": 2.0},
    "experts_full": {"weighted": True, "coverage": 2.0},
    # experts_full with more, smaller clusters (about 4 N / n and 8 N / n), and with 8 clusters, where every row is
    # predicted by all 8 contexts in one fit (the 8-estimator benchmark's cheapest mixture)
    "experts_c4": {"weighted": True, "coverage": 4.0},
    "experts_c8": {"weighted": True, "coverage": 8.0},
    "experts_k8": {"weighted": True, "n_clusters": 8},
}
# extra rows per variant: `+heuristic` is the untuned gate, `+hard` gives all the weight to the nearest expert
EXPERT_ROWS = ["+heuristic", "+hard"]
# The same experts with the gate at its default temperature (median heuristic, nothing fitted), so no training rows
# are held out: the contexts come from all of them. Name -> the EXPERT_VARIANTS entry it shares the clustering with.
DEFAULT_GATE_EXPERTS = {f"{m}_default": m for m in EXPERT_VARIANTS}


def is_transductive(method: str) -> bool:
    """Methods (and their `+aggregator` rows) whose contexts depend on the test batch's features."""
    base = method.split("+")[0]
    return local_ratio(method) is not None or base in cs.ROUTED_METHODS or base in rt.TRANSDUCTIVE


def local_ratio(method: str) -> float | None:
    """The local share of a `local_mix_r<ratio>` method (also of its `+aggregator` rows), else None."""
    if not method.startswith(LOCAL_PREFIX):
        return None
    return float(method[len(LOCAL_PREFIX) :].split("+")[0])


class TuningOnConfirmError(ValueError):
    """Raised when tuning code is handed a confirm dataset."""


# --------------------------------------------------------------------------- config


def validate_config(cfg: dict) -> None:
    ds = cfg.get("datasets")
    if isinstance(ds, dict):
        dev = {d["name"] for d in ds.get("dev", []) or []}
        confirm = {d["name"] for d in ds.get("confirm", []) or []}
        overlap = dev & confirm
        if overlap:
            raise ValueError(f"dev and confirm datasets overlap: {sorted(overlap)}")


def dataset_specs(cfg: dict) -> list[dict]:
    """Flatten the dataset list; each spec gets a `split` of 'dev' or 'confirm'."""
    ds = cfg["datasets"]
    out = []
    if isinstance(ds, dict):
        for split in ("dev", "confirm"):
            for d in ds.get(split, []) or []:
                out.append({**d, "split": split})
    else:
        for d in ds:
            out.append({**d, "split": d.get("split", "dev")})
    names = [d["name"] for d in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate dataset names: {names}")
    return out


def _seed_list(v, default):
    if v is None:
        return list(default)
    if isinstance(v, int):
        return list(range(v))
    return [int(s) for s in v]


def normalize_config(cfg: dict, experiment: str) -> dict:
    validate_config(cfg)
    c = dict(cfg)
    c.setdefault("name", experiment)
    c.setdefault("backend", {"name": "sklearn"})
    c.setdefault("test_size", 0.3)
    c.setdefault("n_estimators", [1, 2, 4, 8] if experiment == "scaling" else 8)
    c.setdefault("aggregators", ["mean"])
    c.setdefault("reg_aggregators", ["mixture"] if experiment == "scaling" else DEFAULT_REG_AGGREGATORS)
    c.setdefault("aggregator_kwargs", {})
    c.setdefault("references", ["native", "native_tuned"])
    c.setdefault("cache_dir", "results/raw")
    c.setdefault("log_dir", "results/logs")
    c.setdefault("quantile_levels", list(agg.DEFAULT_LEVELS))
    c.setdefault("val_fraction", 0.2)
    c.setdefault("train_max", None)  # cap on training rows per split (uniform, seeded by the split seed)
    c.setdefault("test_max", None)  # cap on test rows per split; the CRUMB protocol scores about 200 queries
    c["seeds"] = _seed_list(c.get("seeds"), [0])
    if experiment == "coreset":
        c["split_seeds"] = _seed_list(c.get("split_seeds"), [0])
        # joint_seeds: one seed per split drives both the split and the selection (the CRUMB protocol)
        c.setdefault("joint_seeds", False)
        c["selection_seeds"] = list(c["split_seeds"]) if c["joint_seeds"] else _seed_list(c.get("selection_seeds"), c["seeds"])
        c.setdefault("rank_reference", None)  # set: `analyze` reports average ranks vs this method (paper style)
        c.setdefault("budget_fractions", [0.1])
        c.setdefault("budget_absolute", [])
        c.setdefault("coreset_methods", ["random"])
        c.setdefault("coreset_kwargs", {})
        c.setdefault("aggregator", "mean")
        c.setdefault("learning_curve_points", 6)
        c.setdefault("combined_aggregators", [])
        c.setdefault("baseline", "random")  # what the pre-registered family compares every method against
        # per-estimator subsets: one E-estimator fit with SUBSAMPLE_SAMPLES=[indices per estimator] (same ensemble
        # members as the builtin_* rows), or E separate 1-estimator fits
        c.setdefault("perest_mode", "single_fit")
        if c["perest_mode"] not in ("single_fit", "separate_fits"):
            raise ValueError(f"perest_mode must be single_fit or separate_fits, got {c['perest_mode']!r}")
        c.setdefault("local_ratios", [0.5, 0.75, 0.9, 1.0])
        c.setdefault("local_groups", 8)
        c["coreset_methods"] = [x for m in c["coreset_methods"] for x in ([f"{LOCAL_PREFIX}{float(r):g}" for r in c["local_ratios"]] if m == "local_mix" else [m])]
    if experiment == "scaling":
        c.setdefault("budget_start", 512)
        c.setdefault("budget_factor", 2)
        c.setdefault("max_budget", None)
        c.setdefault("warmup", True)
    c.setdefault("out_csv", f"results/tables/{c['name']}_{experiment}.csv")
    c["experiment"] = experiment
    return c


def _n_estimators_list(cfg) -> list[int]:
    v = cfg["n_estimators"]
    return sorted({int(x) for x in v}) if isinstance(v, (list, tuple)) else [int(v)]


def shard_path(out_csv: str, shard: tuple[int, int] | None) -> Path:
    p = Path(out_csv)
    return p if shard is None else p.with_name(f"{p.stem}.shard{shard[0]}{p.suffix}")


def failures_path(csv_path: Path) -> Path:
    return csv_path.with_name(f"{csv_path.stem}.failures.csv")


def meta_path(csv_path: Path) -> Path:
    return csv_path.with_name(f"{csv_path.stem}.meta.json")


def timing_path(csv_path: Path) -> Path:
    return csv_path.with_name(f"{csv_path.stem}.timing.csv")


def read_results(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"flags": str, "budget_key": str, "cell": str, "dataset": str, "method": str})
    for c in ("flags", "budget_key"):
        if c in df.columns:
            df[c] = df[c].fillna("")
    return df


def setup_logging(name: str, log_dir) -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tabpfn_lab")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        if getattr(h, "_tabpfn_lab", False):
            logger.removeHandler(h)
            h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(Path(log_dir) / f"{name}.log")  # flushed on every record
    sh = logging.StreamHandler()
    for h in (fh, sh):
        h.setFormatter(fmt)
        h._tabpfn_lab = True
        logger.addHandler(h)
    return logger


# --------------------------------------------------------------------------- cells and context


@dataclass(frozen=True)
class Cell:
    experiment: str
    dataset: str
    split_seed: int
    seed: int
    method: str = ""
    budget: int | None = None
    budget_key: str = ""
    n_estimators: int | None = None  # set only when the estimator count varies across cells (scaling)

    @property
    def id(self) -> str:
        base = f"{self.experiment}|{self.dataset}|s{self.split_seed}|r{self.seed}|{self.method}|{self.budget_key}|{self.budget}"
        return base if self.n_estimators is None else f"{base}|E{self.n_estimators}"


def _key_overrides(overrides) -> dict:
    """Overrides as they enter a cache key: explicit index lists are replaced by their hash."""
    out = dict(overrides or {})
    if isinstance(out.get("SUBSAMPLE_SAMPLES"), list):
        h = hashlib.sha256()
        for s in out["SUBSAMPLE_SAMPLES"]:
            h.update(np.asarray(s, dtype=np.int64).tobytes() + b"|")
        out["SUBSAMPLE_SAMPLES"] = f"indices:{h.hexdigest()[:16]}"
    return out


class Context:
    """Per-run state: backend, cache, splits, and run metadata."""

    def __init__(self, cfg: dict, backend: Backend | None):
        self.cfg = cfg
        self.backend = backend if backend is not None else make_backend(cfg["backend"])
        self.cache = OutputCache(cfg["cache_dir"]) if cfg.get("cache_dir") else None
        self.specs = {d["name"]: d for d in dataset_specs(cfg)}
        self._splits: dict = {}
        self.backend_meta: dict = {}
        self.split_hashes: dict = {}
        self.warmed: set[str] = set()
        self.timing_csv: Path | None = None
        self.cost = {"fit_seconds": 0.0, "predict_seconds": 0.0, "n_fits": 0}  # backend fits since the cell started

    def split(self, name: str, split_seed: int) -> Split:
        key = (name, split_seed)
        if key not in self._splits:
            s = load_split(self.specs[name], split_seed, self.cfg["test_size"], self.cfg.get("train_max"), self.cfg.get("test_max"))
            self._splits[key] = s
            self.split_hashes[f"{name}|{split_seed}"] = s.test_hash
        return self._splits[key]

    def _key(self, split: Split, n_estimators, seed, subset_id, **extra):
        return OutputCache.make_key(
            split.name, split.task, split.split_seed, split.n_train, split.n_test, self.backend.params(), n_estimators, subset_id, seed=seed, **extra
        )

    def _cached(self, key, compute, to_arrays, from_arrays):
        if self.cache is not None and self.cache.exists(key):
            arrays, meta = self.cache.get(key)
            return from_arrays(arrays, meta)
        obj, meta = compute()
        if self.cache is not None:
            self.cache.put(key, to_arrays(obj), meta)
        return obj

    def outputs(self, split: Split, X, y, n_estimators, seed, subset_id, overrides=None, X_eval=None):
        """Per-estimator outputs of a backend fit on (X, y), evaluated on the split's test rows (or X_eval)."""
        X_eval = split.X_test if X_eval is None else X_eval
        key = self._key(split, n_estimators, seed, subset_id, overrides=_key_overrides(overrides))

        def compute():
            if split.task == "classification":
                o = self.backend.clf_outputs(X, y, X_eval, split.classes, n_estimators, seed, overrides=overrides)
            else:
                o = self.backend.reg_outputs(X, y, X_eval, n_estimators, seed, overrides=overrides)
            if not self.backend_meta:
                self.backend_meta = dict(o.meta)
            t = o.meta.get("timing", {})
            self.cost["fit_seconds"] += t.get("fit_seconds", 0.0)
            self.cost["predict_seconds"] += t.get("predict_seconds", 0.0)
            self.cost["n_fits"] += 1
            return o, o.meta

        cls = ClfOutputs if split.task == "classification" else RegOutputs
        return self._cached(key, compute, lambda o: o.to_arrays(), lambda a, m: cls.from_arrays(a, m))

    def native(self, split: Split, n_estimators, seed, tuned=False):
        key = self._key(split, n_estimators, seed, f"native{'_tuned' if tuned else ''}")
        levels = self.cfg["quantile_levels"]

        def compute():
            if split.task == "classification":
                return {"proba": self.backend.native_clf(split.X_train, split.y_train, split.X_test, split.classes, n_estimators, seed, tuned=tuned)}, {}
            return self.backend.native_reg(split.X_train, split.y_train, split.X_test, n_estimators, seed, levels), {}

        return self._cached(key, compute, lambda d: d, lambda a, m: a)

    def validation_slice(self, split: Split, seed):
        """Train-only validation slice: (train_sub_idx, val_idx) into the training split."""
        from sklearn.model_selection import train_test_split

        y = split.y_train
        strat = y if split.task == "classification" and np.bincount(y).min() >= 2 else None
        return train_test_split(np.arange(split.n_train), test_size=self.cfg["val_fraction"], random_state=seed, stratify=strat)

    def val_outputs(self, split: Split, n_estimators, seed):
        tr, va = self.validation_slice(split, seed)
        out = self.outputs(
            split, split.X_train[tr], split.y_train[tr], n_estimators, seed, f"val:{self.cfg['val_fraction']}", X_eval=split.X_train[va]
        )
        return out, split.y_train[va]


def _rows(cfg, cell: Cell, split: Split, spec, backend_name, method, metrics: dict, role, budget=None, budget_key="", n_estimators=None, flags=""):
    n_train = split.n_train
    return [
        {
            "experiment": cfg["experiment"],
            "dataset": split.name,
            "split": spec.get("split", "dev"),
            "tier": tier_of(n_train),
            "task": split.task,
            "seed": int(cell.seed),
            "method": method,
            "budget": float("nan") if budget is None else float(budget),
            "ratio": float("nan") if budget is None else float(budget) / n_train,
            "n_train": int(n_train),
            "metric": metric,
            "value": float(value),
            "backend": backend_name,
            "role": role,
            "flags": flags,
            "split_seed": int(cell.split_seed),
            "n_estimators": int(n_estimators if n_estimators is not None else -1),
            "budget_key": budget_key,
            "cell": cell.id,
        }
        for metric, value in metrics.items()
    ]


def _score(split: Split, pred, levels) -> dict:
    if split.task == "classification":
        return score_classification(split.y_test, pred)
    return score_regression(split.y_test, pred.mean, pred.quantiles, levels)


# --------------------------------------------------------------------------- generic runner


def _gpu_peak(backend) -> float:
    return gpu_peak_mb() if backend.uses_gpu else float("nan")


def _device_name(backend) -> str:
    return (gpu_name() if backend.uses_gpu else "") or "cpu"


def _append(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows, columns=COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _done_cells(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return set(pd.read_csv(path, usecols=["cell"], dtype={"cell": str})["cell"])


def _run_cells(cfg, ctx: Context, cells: list[Cell], run_cell, shard, meta: dict) -> Path:
    csv = shard_path(cfg["out_csv"], shard)
    fail = failures_path(csv)
    name = cfg["name"] + (f".shard{shard[0]}" if shard else "")
    setup_logging(name, cfg["log_dir"])
    if shard is not None:
        i, n = shard
        if not 0 <= i < n:
            raise ValueError(f"bad shard {i}/{n}")
        cells = [c for j, c in enumerate(cells) if j % n == i]
    done = _done_cells(csv)
    meta = {**meta, "shard": list(shard) if shard else None, "n_cells": len(cells)}
    _write_meta(csv, meta)
    log.info("run %s: %d cells (%d already done) -> %s", name, len(cells), len(done & {c.id for c in cells}), csv)
    for k, cell in enumerate(cells):
        if cell.id in done:
            continue
        t0 = time.time()
        reset_gpu_peak()
        try:
            rows = run_cell(cell)
        except Exception as e:  # failures are data: record and continue
            err = {
                "cell": cell.id,
                "dataset": cell.dataset,
                "split_seed": cell.split_seed,
                "seed": cell.seed,
                "method": cell.method,
                "budget": cell.budget,
                "error_type": type(e).__name__,
                "oom": is_oom_error(e),
                "message": str(e)[:2000],
            }
            fail.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([err]).to_csv(fail, mode="a", header=not fail.exists(), index=False)
            log.error("cell %d/%d FAILED %s: %s: %s\n%s", k + 1, len(cells), cell.id, type(e).__name__, e, traceback.format_exc(limit=3))
            continue
        _append(csv, rows)
        log.info("cell %d/%d %s rows=%d wall=%.2fs peak_gpu_mb=%.0f", k + 1, len(cells), cell.id, len(rows), time.time() - t0, _gpu_peak(ctx.backend))
    meta["backend_meta"] = ctx.backend_meta
    meta["split_hashes"] = ctx.split_hashes
    _write_meta(csv, meta)
    return csv


def _write_meta(csv: Path, meta: dict) -> None:
    from .backends import _jsonable

    p = meta_path(csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(meta), indent=2, sort_keys=True))
    tmp.replace(p)


def _tabpfn_version_meta(backend: Backend) -> str | None:
    if getattr(backend, "name", "").startswith("tabpfn"):
        import importlib.metadata as md

        try:
            return md.version("tabpfn")
        except md.PackageNotFoundError:
            return None
    return None


# --------------------------------------------------------------------------- experiment A


def aggregation_methods(cfg) -> dict[str, list[str]]:
    refs = cfg["references"]
    return {
        "classification": ["single", *cfg["aggregators"], *refs],
        "regression": ["single", *cfg["reg_aggregators"], *[r for r in refs if r == "native"]],
    }


def aggregation_cells(cfg, ctx) -> list[Cell]:
    return [Cell("aggregation", name, s, s) for name in ctx.specs for s in cfg["seeds"]]


def _aggregation_cell(cfg, ctx: Context, cell: Cell) -> list[dict]:
    split = ctx.split(cell.dataset, cell.split_seed)
    spec = ctx.specs[cell.dataset]
    e_list = _n_estimators_list(cfg)
    e_max = max(e_list)
    levels = cfg["quantile_levels"]
    bname = ctx.backend.name
    rows: list[dict] = []
    out = ctx.outputs(split, split.X_train, split.y_train, e_max, cell.seed, "full")
    if split.task == "classification":
        for a in cfg["aggregators"]:
            agg.get_clf_aggregator(a)
        val = None
        if any(a in agg.NEEDS_VALIDATION for a in cfg["aggregators"]):
            val = ctx.val_outputs(split, e_max, cell.seed)
        for E in e_list:
            L, T = out.logits[:E], out.temperature
            rows += _rows(cfg, cell, split, spec, bname, "single", _score(split, agg.aggregate_clf("mean", L[:1], T), levels), "reference", n_estimators=E)
            for a in cfg["aggregators"]:
                kw = dict(cfg["aggregator_kwargs"].get(a, {}) or {})
                if a in agg.NEEDS_VALIDATION:
                    kw.update(val_logits=val[0].logits[:E], val_y=val[1])
                if a in agg.NEEDS_WEIGHTS and "w" in kw:
                    kw["w"] = np.asarray(kw["w"], float)[:E]
                P = agg.aggregate_clf(a, L, T, **kw)
                rows += _rows(cfg, cell, split, spec, bname, a, _score(split, P, levels), "baseline" if a == "mean" else "method", n_estimators=E)
            for ref in cfg["references"]:
                P = ctx.native(split, E, cell.seed, tuned=(ref == "native_tuned"))["proba"]
                rows += _rows(cfg, cell, split, spec, bname, ref, _score(split, P, levels), "reference", n_estimators=E)
    else:
        for a in cfg["reg_aggregators"]:
            agg.get_reg_aggregator(a)
        for E in e_list:
            probs = out.probs[:E]
            rows += _rows(cfg, cell, split, spec, bname, "single", _score(split, agg.aggregate_reg("mixture", probs[:1], out.dist, levels), levels), "reference", n_estimators=E)
            for a in cfg["reg_aggregators"]:
                pred = agg.aggregate_reg(a, probs, out.dist, levels, **(cfg["aggregator_kwargs"].get(a, {}) or {}))
                rows += _rows(cfg, cell, split, spec, bname, a, _score(split, pred, levels), "baseline" if a == "mixture" else "method", n_estimators=E)
            if "native" in cfg["references"]:
                nat = ctx.native(split, E, cell.seed)
                rows += _rows(cfg, cell, split, spec, bname, "native", score_regression(split.y_test, nat["mean"], nat["quantiles"], levels), "reference", n_estimators=E)
    return rows


def run_aggregation(cfg: dict, backend: Backend | None = None, shard=None) -> Path:
    cfg = normalize_config(cfg, "aggregation")
    ctx = Context(cfg, backend)
    cells = aggregation_cells(cfg, ctx)
    tasks = {name: load_split_task(ctx, name) for name in ctx.specs}
    meta = {
        "experiment": "aggregation",
        "config": cfg,
        "backend": ctx.backend.params(),
        "tabpfn_version": _tabpfn_version_meta(ctx.backend),
        "expected": {"datasets": tasks, "methods": aggregation_methods(cfg), "seeds": cfg["seeds"]},
        "split_seed_rule": "split_seed == seed",
    }
    return _run_cells(cfg, ctx, cells, lambda c: _aggregation_cell(cfg, ctx, c), shard, meta)


def load_split_task(ctx: Context, name: str) -> str:
    return ctx.specs[name].get("task", "classification")


# --------------------------------------------------------------------------- experiment B


def coreset_grid(cfg, ctx: Context, name: str) -> tuple[int, dict[str, int], list[int]]:
    """(n_train, {budget_key: budget}, extra learning-curve budgets for `random`)."""
    split = ctx.split(name, cfg["split_seeds"][0])
    n = split.n_train
    absolute = [a for a in cfg["budget_absolute"] if 2 * a < n]
    dropped = sorted(set(cfg["budget_absolute"]) - set(absolute))
    if dropped:
        log.info("dataset %s (n_train=%d): absolute budgets %s dropped (need n_train > 2 * budget)", name, n, dropped)
    keys = budget_keys(n, cfg["budget_fractions"], absolute, split.n_classes)
    lc = [b for b in learning_curve_budgets(n, cfg["learning_curve_points"], split.n_classes) if b not in keys.values()]
    return n, keys, lc


def coreset_methods_by_task(cfg) -> dict[str, list[str]]:
    out = {}
    for task in ("classification", "regression"):
        ms = []
        for m in cfg["coreset_methods"]:
            if m in CLASSIFICATION_ONLY_B and task == "regression":
                continue
            ms.append(m)
            if m in cs.PRIOR_SHIFTING and task == "classification":
                ms.append(f"{m}_corrected")
            if m in GATED:
                ms.append(f"{m}+gate")
            if m == TUNED_GATE:
                ms += [f"{m}{x}" for x in TUNED_GATE_ROWS]
            if m in EXPERT_VARIANTS:
                ms += [f"{m}{x}" for x in EXPERT_ROWS]
            if m in cs.PER_ESTIMATOR_METHODS or is_transductive(m):
                ms += [f"{m}+{a}" for a in cfg["combined_aggregators"]]
        out[task] = ["full", *ms] if "full" not in ms else ms
    return out


def coreset_family(cfg, ctx) -> list[tuple[str, str, str]]:
    """Pre-registered comparisons vs cfg["baseline"]: (method, budget_key, metric) over all confirm datasets.

    With the default `random` baseline the reference rows (full, builtin_*) are not tested; with another baseline
    (e.g. builtin_subsample) every other method, `random` and the remaining builtin_* rows included, is tested against it.
    """
    baseline = cfg["baseline"]
    if baseline not in cfg["coreset_methods"]:
        raise ValueError(f"baseline {baseline!r} is not in coreset_methods")
    skip = REFERENCE_METHODS_B if baseline == "random" else {"full", CANARY, baseline}
    tasks = {d.get("task", "classification") for d in ctx.specs.values() if d.get("split") == "confirm"}
    keys = sorted({k for name, d in ctx.specs.items() if d.get("split") == "confirm" for k in coreset_grid(cfg, ctx, name)[1]})
    fam = []
    by_task = coreset_methods_by_task(cfg)
    for task in sorted(tasks):
        metrics = CLF_METRICS if task == "classification" else REG_METRICS
        for m in by_task[task]:
            if m in skip:
                continue
            for k in keys:
                for metric in metrics:
                    if (m, k, metric) not in fam:
                        fam.append((m, k, metric))
    return fam


def coreset_cells(cfg, ctx: Context) -> tuple[list[Cell], dict]:
    cells: list[Cell] = []
    grids = {}
    methods = [m for m in cfg["coreset_methods"] if m not in ("full",)]
    for name in ctx.specs:
        n, keys, lc = coreset_grid(cfg, ctx, name)
        task = ctx.specs[name].get("task", "classification")
        grids[name] = {"n_train": n, "budgets": keys, "learning_curve": lc}
        for s in cfg["split_seeds"]:
            for seed in [s] if cfg["joint_seeds"] else cfg["selection_seeds"]:
                cells.append(Cell("coreset", name, s, seed, "full", n, "full"))
                for key, b in keys.items():
                    for m in methods:
                        if m in CLASSIFICATION_ONLY_B and task == "regression":
                            continue
                        cells.append(Cell("coreset", name, s, seed, m, b, key))
                if "random" in methods:
                    for b in lc:
                        cells.append(Cell("coreset", name, s, seed, "random", b, "lc"))
    return cells, grids


def _stack_outputs(outs: list, task):
    if task == "classification":
        return ClfOutputs(np.concatenate([o.logits for o in outs]), outs[0].temperature, outs[0].classes, outs[0].meta)
    ref = outs[0].dist
    probs = [outs[0].probs] + [translate_probs(o.probs, o.dist.borders, ref.borders) for o in outs[1:]]
    return RegOutputs(np.concatenate(probs), ref, outs[0].y_mean, outs[0].y_std, outs[0].meta)


def _local_outputs(cfg, ctx: Context, split: Split, groups, tag: str, E: int, seed: int, X_eval=None, train=None):
    """One E-estimator fit per group of evaluation rows (from a routing function: [(rows, subsets)]), each on its own
    per-estimator contexts and evaluated on that group's rows only; outputs are put back into row order.

    The rows are the split's test rows unless `X_eval` is given; the fit is on the training split unless `train`
    (X, y) is given, and the subsets index into it."""
    X, y = (split.X_train, split.y_train) if train is None else train
    X_eval = split.X_test if X_eval is None else X_eval
    n_eval = len(X_eval)
    first = merged = None  # filled group by group, so only one group's outputs are held next to the merged array
    for g, (rows, subsets) in enumerate(groups):
        tag_g = f"{tag}:G{cfg['local_groups']}:g{g}"
        o = ctx.outputs(split, X, y, E, seed, tag_g, overrides={"SUBSAMPLE_SAMPLES": [np.sort(s) for s in subsets]}, X_eval=X_eval[rows])
        if first is None:
            first = o
            merged = np.empty((E, n_eval, o.logits.shape[2] if split.task == "classification" else o.dist.n_bins))
        if split.task == "classification":
            merged[:, rows] = o.logits
        else:
            same = np.array_equal(o.dist.borders, first.dist.borders)
            merged[:, rows] = o.probs if same else translate_probs(o.probs, o.dist.borders, first.dist.borders)
    if split.task == "classification":
        return ClfOutputs(merged, first.temperature, first.classes, first.meta)
    return RegOutputs(merged, first.dist, first.y_mean, first.y_std, first.meta)


def _routed_prediction(ctx: Context, split: Split, routes, tag: str, E: int, seed: int, aggregator: str, levels):
    """One E-estimator fit per routed context `(test_rows, train_idx)`, on the context rows only, predicting only
    that route's test rows; each route is aggregated on its own and the predictions are put back in row order."""
    n = split.n_test
    task = split.task
    X, y = split.X_train, split.y_train
    seen = np.zeros(n, dtype=int)
    P = mean = quant = lv = None
    if task == "classification":
        P = np.empty((n, split.n_classes))
    else:
        lv = np.asarray(levels, float)
        mean, quant = np.empty(n), np.empty((n, len(lv)))
    n_const = 0
    for g, (rows, idx) in enumerate(routes):
        seen[rows] += 1
        if len(np.unique(y[idx])) == 1:
            # a context with one class (one target value) cannot be fitted; the prediction any model fitted to it
            # would converge to is that class (value), which is what is used
            n_const += 1
            if task == "classification":
                P[rows] = np.eye(split.n_classes)[int(y[idx][0])]
            else:
                mean[rows], quant[rows] = float(y[idx][0]), float(y[idx][0])
            continue
        out = ctx.outputs(split, X[idx], y[idx], E, seed, f"{tag}:g{g}", X_eval=split.X_test[rows])
        if task == "classification":
            P[rows] = agg.aggregate_clf(aggregator, out.logits, out.temperature)
        else:
            pg = agg.aggregate_reg(aggregator, out.probs, out.dist, levels)
            mean[rows], quant[rows] = pg.mean, pg.quantiles
    if not (seen == 1).all():
        raise RuntimeError(f"{tag}: every test row must be routed exactly once")
    if n_const:
        log.info("%s %s seed=%d: %d of %d contexts hold a single %s; predicted it directly", tag, split.name, seed,
                 n_const, len(routes), "class" if task == "classification" else "target value")  # fmt: skip
    return P if task == "classification" else agg.RegPrediction(mean, quant, lv)


def _perest_outputs(cfg, ctx: Context, split: Split, X, y, subsets, tag: str, E: int, seed: int, X_eval=None):
    if cfg["perest_mode"] == "single_fit":
        return ctx.outputs(split, X, y, E, seed, tag, overrides={"SUBSAMPLE_SAMPLES": [np.sort(s) for s in subsets]}, X_eval=X_eval)
    outs = [ctx.outputs(split, X[s], y[s], 1, seed * 1000 + e, f"{tag}:{e}", X_eval=X_eval) for e, s in enumerate(subsets)]
    return _stack_outputs(outs, split.task)


def _gate_scores(out, y, task):
    """What `fit_gate` needs from the experts' outputs on held-out training rows: (score (E, n), y or None)."""
    if task == "classification":
        P = agg.per_estimator_proba(out.logits, out.temperature)
        return np.log(np.clip(P[:, np.arange(len(y)), np.asarray(y, int)], 1e-300, None)), None
    with np.errstate(divide="ignore"):
        return out.dist.mean(np.log(np.asarray(out.probs, np.float64))), np.asarray(y, np.float64)


def _tuned_gate_results(cfg, ctx: Context, split: Split, budget: int, seed: int, kw: dict):
    """`cluster_experts_tuned`: experts on the training rows outside a held-out slice, gate fitted on that slice."""
    task, X, y = split.task, split.X_train, split.y_train
    E = max(_n_estimators_list(cfg))
    levels = cfg["quantile_levels"]
    ridge = float(kw.pop("ridge", 1e-3))
    pool, val = cs.gate_holdout(y, seed, task, **kw)
    Xp, yp = X[pool], y[pool]
    subsets = cs.per_estimator_subsets("cluster_experts", Xp, yp, budget, E, seed, task)
    tag = f"{TUNED_GATE}:{budget}:{json.dumps(kw, sort_keys=True)}"
    out = _perest_outputs(cfg, ctx, split, Xp, yp, subsets, tag, E, seed)
    out_val = _perest_outputs(cfg, ctx, split, Xp, yp, subsets, f"{tag}:val", E, seed, X_eval=X[val])
    (d_test, d_val), tau0 = cs.cluster_gate_distances(Xp, [split.X_test, X[val]], E, seed)
    score, y_val = _gate_scores(out_val, y[val], task)  # training labels of the held-out slice, never test labels
    fits = {"": cs.fit_gate(d_val, score, tau0, y=y_val), "+bias": cs.fit_gate(d_val, score, tau0, y=y_val, bias=True, ridge=ridge)}
    log.info(
        "gate fit %s seed=%d n_val=%d nearest_is_best=%.3f tau_mult=%.3g (+bias %.3g) val_loss heuristic=%.5f tuned=%.5f +bias=%.5f",
        split.name, seed, len(val), fits[""]["nearest_is_best"], fits[""]["tau"] / tau0, fits["+bias"]["tau"] / tau0,
        fits[""]["loss_heuristic"], fits[""]["loss"], fits["+bias"]["loss"],
    )  # fmt: skip
    weights = {k: cs.gate_weights(d_test, f["tau"], f["bias"]) for k, f in fits.items()}
    weights["+heuristic"] = cs.gate_weights(d_test, tau0)
    results = []
    for k, w in weights.items():
        if task == "classification":
            P = agg.agg_sample_weighted(out.logits, out.temperature, w=w)
        else:
            P = agg.agg_sample_weighted_mixture(out.probs, out.dist, levels, w=w)
        results.append((f"{TUNED_GATE}{k}", _score(split, P, levels), "method"))
    return results


def _output_rows(out, rows, task):
    if task == "classification":
        return ClfOutputs(out.logits[:, rows], out.temperature, out.classes, out.meta)
    return RegOutputs(out.probs[:, rows], out.dist, out.y_mean, out.y_std, out.meta)


def _context_seed(seed: int, j: int) -> int:
    """Seed of context j's one-estimator fit: contexts get different preprocessing draws, as the members of one
    E-estimator fit do. Below 10^6, so backends that derive per-estimator seeds (seed * 1000 + k) stay in range."""
    return int(np.random.SeedSequence([int(seed), 707, int(j)]).generate_state(1)[0] % 1_000_000)


def _expert_outputs(ctx: Context, split: Split, plan, home, tag: str, E: int, seed: int, X_eval=None, train=None):
    """(outputs, n_fits): every evaluation row's E experts, slot k = `plan.neighbours[home][:, k]` (the gate's order,
    the home centre first). Each context is fitted once, with one estimator, and predicts every row it is an expert
    for; when every row has all K experts (K = E) the K contexts go into one E-estimator fit. Fits pass all training
    rows with `SUBSAMPLE_SAMPLES`, so each estimator sees its own context only.

    With one estimator this is the same fit, seed and rows as one fit per centre; with more it replaces one
    E-estimator fit per centre, in which a context was fitted once per centre it neighbours (about E times)."""
    X, y = (split.X_train, split.y_train) if train is None else train
    X_eval = split.X_test if X_eval is None else X_eval
    nb = plan.neighbours[home]  # (n_eval, E) context per slot
    n, clf = len(X_eval), split.task == "classification"
    K = len(plan.contexts)
    if K == E:
        o = ctx.outputs(split, X, y, E, seed, f"{tag}:all", overrides={"SUBSAMPLE_SAMPLES": [np.sort(c) for c in plan.contexts]}, X_eval=X_eval)
        pick = (nb.T, np.arange(n)[None, :])  # estimator k was fitted on context k
        if clf:
            return ClfOutputs(o.logits[pick], o.temperature, o.classes, o.meta), 1
        return RegOutputs(o.probs[pick], o.dist, o.y_mean, o.y_std, o.meta), 1
    first = merged = None
    used = np.unique(nb)
    for j in used:
        rows, slot = np.nonzero(nb == j)  # a context is at most one of a row's experts
        o = ctx.outputs(split, X, y, 1, seed if E == 1 else _context_seed(seed, j), f"{tag}:c{j}",
                        overrides={"SUBSAMPLE_SAMPLES": [np.sort(plan.contexts[j])]}, X_eval=X_eval[rows])  # fmt: skip
        if first is None:
            first = o
            merged = np.empty((E, n, o.logits.shape[2] if clf else o.dist.n_bins))
        if clf:
            merged[slot, rows] = o.logits[0]
        else:
            same = np.array_equal(o.dist.borders, first.dist.borders)
            merged[slot, rows] = (o.probs if same else translate_probs(o.probs, o.dist.borders, first.dist.borders))[0]
    if clf:
        return ClfOutputs(merged, first.temperature, first.classes, first.meta), len(used)
    return RegOutputs(merged, first.dist, first.y_mean, first.y_std, first.meta), len(used)


def _expert_results(cfg, ctx: Context, split: Split, method: str, budget: int, seed: int, kw: dict):
    """`EXPERT_VARIANTS`: local experts on the training rows outside a held-out slice, gate fitted on that slice.
    Each model fit predicts the test rows and the held-out rows routed to its centre in one call."""
    task, X, y = split.task, split.X_train, split.y_train
    E = max(_n_estimators_list(cfg))
    levels = cfg["quantile_levels"]
    max_clusters = int(kw.pop("max_clusters", 128))
    if E == 1:  # one expert per row: no gate to fit, so no held-out slice either
        return _all_rows_expert_results(cfg, ctx, split, method, method, budget, seed, max_clusters, [f"{method}{k}" for k in ("", *EXPERT_ROWS)])
    pool, val = cs.gate_holdout(y, seed, task, **kw)
    Xp, yp = X[pool], y[pool]
    plan = cs.expert_plan(Xp, yp, budget, E, seed, task, max_clusters=max_clusters, **EXPERT_VARIANTS[method])
    n_test = split.n_test
    X_all = np.concatenate([split.X_test, X[val]])  # features only; the labels of the test rows are never used
    home, d = cs.expert_route(plan, X_all)
    tag = f"{method}:{budget}:K{len(plan.centres)}:{json.dumps(kw, sort_keys=True)}"
    out_all, n_fits = _expert_outputs(ctx, split, plan, home, tag, E, seed, X_eval=X_all, train=(Xp, yp))
    out = _output_rows(out_all, slice(0, n_test), task)
    d_test, d_val = d[:, :n_test], d[:, n_test:]
    score, y_val = _gate_scores(_output_rows(out_all, slice(n_test, None), task), y[val], task)
    fit = cs.fit_gate(d_val, score, plan.tau0, y=y_val, grid=cs.GATE_TAU_GRID_WIDE)
    hard_val = np.zeros_like(d_val)
    hard_val[d_val.argmin(axis=0), np.arange(d_val.shape[1])] = 1.0
    log.info(
        "expert fit %s %s seed=%d clusters=%d fits=%d n_val=%d nearest_is_best=%.3f tau_mult=%.3g val_loss heuristic=%.5f tuned=%.5f hard=%.5f",
        method, split.name, seed, len(plan.centres), n_fits, len(val), fit["nearest_is_best"], fit["tau"] / plan.tau0,
        fit["loss_heuristic"], fit["loss"], cs._gate_objective(hard_val, np.maximum(score, -50.0) if y_val is None else score, y_val)[0],
    )  # fmt: skip
    hard = np.zeros_like(d_test)
    hard[d_test.argmin(axis=0), np.arange(n_test)] = 1.0
    weights = {"": cs.gate_weights(d_test, fit["tau"]), "+heuristic": cs.gate_weights(d_test, plan.tau0), "+hard": hard}
    results = []
    for k, w in weights.items():
        if task == "classification":
            P = agg.agg_sample_weighted(out.logits, out.temperature, w=w)
        else:
            P = agg.agg_sample_weighted_mixture(out.probs, out.dist, levels, w=w)
        results.append((f"{method}{k}", _score(split, P, levels), "method"))
    return results


def _all_rows_expert_results(cfg, ctx: Context, split: Split, method: str, variant: str, budget: int, seed: int, max_clusters: int, rows):
    """Experts on all training rows (no held-out slice) blended by the gate at its default temperature, the median
    heuristic. With one estimator a row is predicted by its nearest expert alone. Returns one result per name in
    `rows`, all the same prediction."""
    task, X, y = split.task, split.X_train, split.y_train
    E = max(_n_estimators_list(cfg))
    levels = cfg["quantile_levels"]
    plan = cs.expert_plan(X, y, budget, E, seed, task, max_clusters=max_clusters, **EXPERT_VARIANTS[variant])
    home, d = cs.expert_route(plan, split.X_test)
    tag = f"{variant}:all_rows:{budget}:K{len(plan.centres)}"
    out, n_fits = _expert_outputs(ctx, split, plan, home, tag, E, seed)
    log.info("expert fit %s %s seed=%d clusters=%d fits=%d (default temperature, all training rows)", method, split.name, seed, len(plan.centres), n_fits)
    w = cs.gate_weights(d, plan.tau0)
    if task == "classification":
        P = agg.agg_sample_weighted(out.logits, out.temperature, w=w)
    else:
        P = agg.agg_sample_weighted_mixture(out.probs, out.dist, levels, w=w)
    m = _score(split, P, levels)
    return [(r, m, "method") for r in rows]


def evaluate_coreset(cfg, ctx: Context, split: Split, method: str, budget: int, seed: int, kwargs=None):
    """Select from the training split (local methods also group the test features, never test labels), fit the
    backend, aggregate, score on the untouched test labels.

    Returns a list of (method_name, metrics, role).
    """
    task = split.task
    X, y = split.X_train, split.y_train
    E = max(_n_estimators_list(cfg))
    levels = cfg["quantile_levels"]
    kw = dict(kwargs if kwargs is not None else (cfg["coreset_kwargs"].get(method, {}) or {}))
    aggregator = cfg["aggregator"] if task == "classification" else "mixture"
    idx = None
    if method == TUNED_GATE:
        return _tuned_gate_results(cfg, ctx, split, budget, seed, kw)
    if method in EXPERT_VARIANTS:
        return _expert_results(cfg, ctx, split, method, budget, seed, kw)
    if method in DEFAULT_GATE_EXPERTS:
        mc = int(kw.pop("max_clusters", 128))
        return _all_rows_expert_results(cfg, ctx, split, method, DEFAULT_GATE_EXPERTS[method], budget, seed, mc, [method])
    if method == "full":
        out = ctx.outputs(split, X, y, E, seed, "full")
    elif method in BUILTIN_METHODS:
        sampler = BUILTIN_METHODS[method]
        if sampler not in ctx.backend.subsample_methods():
            raise ValueError(f"backend does not offer SAMPLE_SUBSAMPLING_METHOD={sampler!r}: {ctx.backend.subsample_methods()}")
        overrides = {"SUBSAMPLE_SAMPLES": int(budget), "SAMPLE_SUBSAMPLING_METHOD": sampler}
        out = ctx.outputs(split, X, y, E, seed, f"{method}:{budget}", overrides=overrides)
    elif local_ratio(method) is not None:
        r = local_ratio(method)
        groups = cs.local_mix_routing(X, y, split.X_test, budget, E, seed, task, r, n_groups=cfg["local_groups"])
        out = _local_outputs(cfg, ctx, split, groups, f"{LOCAL_PREFIX}{r:g}:{budget}", E, seed)
    elif method in rt.ROUTES:
        routes = rt.route(method, X, y, split.X_test, budget, seed, task, **kw)  # test features only
        tag = f"{method}:{budget}" + (f":{json.dumps(kw, sort_keys=True)}" if kw else "")
        P = _routed_prediction(ctx, split, routes, tag, E, seed, aggregator, levels)
        return [(method, _score(split, P, levels), "method")]
    elif method in cs.ROUTED_METHODS:
        groups = cs.ROUTED_METHODS[method](X, y, split.X_test, budget, E, seed, task, n_groups=cfg["local_groups"])
        out = _local_outputs(cfg, ctx, split, groups, f"{method}:{budget}", E, seed)
    elif method in cs.PER_ESTIMATOR_METHODS:
        subsets = cs.per_estimator_subsets(method, X, y, budget, E, seed, task, **kw)
        tag = f"{method}:{budget}" + (f":{json.dumps(kw, sort_keys=True)}" if kw else "")
        out = _perest_outputs(cfg, ctx, split, X, y, subsets, tag, E, seed)
    elif method == CANARY:
        idx = cs.select_coreset("random", X, y, budget, seed, task)
        y_bad = np.random.default_rng([seed, 999]).permutation(y[idx])
        out = ctx.outputs(split, X[idx], y_bad, E, seed, f"{method}:{budget}")
    else:
        if method == "embedding_kmeans":
            kw.setdefault("backend", ctx.backend)
        # the subset is a set: sorting makes a budget >= n_train selection identical to the full context
        idx = np.sort(cs.select_coreset(method, X, y, budget, seed, task, **kw))
        out = ctx.outputs(split, X[idx], y[idx], E, seed, f"{method}:{budget}:{json.dumps({k: v for k, v in kw.items() if k != 'backend'}, sort_keys=True)}")
    results = []
    if task == "classification":
        P = agg.aggregate_clf(aggregator, out.logits, out.temperature)
    else:
        P = agg.aggregate_reg(aggregator, out.probs, out.dist, levels)
    role = "reference" if method in REFERENCE_METHODS_B else "method"
    if method == "random":
        role = "baseline"
    if method == CANARY:
        role = "canary"
    results.append((method, _score(split, P, levels), role))
    if method in cs.PRIOR_SHIFTING and task == "classification" and idx is not None:
        C = split.n_classes
        Pc = cs.prior_correct(P, cs.class_prior(y[idx], C), cs.class_prior(y, C))
        results.append((f"{method}_corrected", _score(split, Pc, levels), "method"))
    if method in GATED:
        w = cs.cluster_gate(X, split.X_test, E, seed)  # test features only
        if task == "classification":
            Pg = agg.agg_sample_weighted(out.logits, out.temperature, w=w)
        else:
            Pg = agg.agg_sample_weighted_mixture(out.probs, out.dist, levels, w=w)
        results.append((f"{method}+gate", _score(split, Pg, levels), "method"))
    if method in cs.PER_ESTIMATOR_METHODS or is_transductive(method):
        for a in cfg["combined_aggregators"]:
            if task == "classification":
                Pa = agg.aggregate_clf(a, out.logits, out.temperature, **(cfg["aggregator_kwargs"].get(a, {}) or {}))
            else:
                Pa = agg.aggregate_reg(a, out.probs, out.dist, levels)
            results.append((f"{method}+{a}", _score(split, Pa, levels), "method"))
    return results


def _coreset_cell(cfg, ctx: Context, cell: Cell) -> list[dict]:
    split = ctx.split(cell.dataset, cell.split_seed)
    spec = ctx.specs[cell.dataset]
    E = max(_n_estimators_list(cfg))
    ctx.cost = {"fit_seconds": 0.0, "predict_seconds": 0.0, "n_fits": 0}
    t0 = time.perf_counter()
    results = evaluate_coreset(cfg, ctx, split, cell.method, cell.budget, cell.seed)
    total = time.perf_counter() - t0
    rows = []
    for method, metrics, role in results:
        flags = TRANSDUCTIVE if is_transductive(method) else ""
        rows += _rows(cfg, cell, split, spec, ctx.backend.name, method, metrics, role, budget=cell.budget, budget_key=cell.budget_key, n_estimators=E, flags=flags)
    if ctx.timing_csv is not None:
        c = ctx.cost
        timing = {
            "cell": cell.id, "dataset": split.name, "task": split.task, "split": spec.get("split", "dev"),
            "split_seed": int(cell.split_seed), "seed": int(cell.seed), "budget": int(cell.budget), "budget_key": cell.budget_key,
            "n_train": int(split.n_train), "n_test": int(split.n_test), "n_features": int(split.X_train.shape[1]), "n_estimators": int(E),
            "fit_seconds": c["fit_seconds"], "predict_seconds": c["predict_seconds"], "total_seconds": total,
            "peak_gpu_mb": _gpu_peak(ctx.backend), "device_name": _device_name(ctx.backend), "hostname": socket.gethostname(),
            "method": cell.method, "n_fits": c["n_fits"], "selection_seconds": max(0.0, total - c["fit_seconds"] - c["predict_seconds"]),
        }
        ctx.timing_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([timing], columns=CORESET_TIMING_COLUMNS).to_csv(ctx.timing_csv, mode="a", header=not ctx.timing_csv.exists(), index=False)
    return rows


def run_coreset(cfg: dict, backend: Backend | None = None, shard=None) -> Path:
    cfg = normalize_config(cfg, "coreset")
    ctx = Context(cfg, backend)
    ctx.timing_csv = timing_path(shard_path(cfg["out_csv"], shard))
    cells, grids = coreset_cells(cfg, ctx)
    family = coreset_family(cfg, ctx)  # written before any cell runs; `analyze` uses exactly this list
    meta = {
        "experiment": "coreset",
        "config": cfg,
        "backend": ctx.backend.params(),
        "tabpfn_version": _tabpfn_version_meta(ctx.backend),
        "family": family,
        "grids": grids,
        "expected": {
            "datasets": {n: d.get("task", "classification") for n, d in ctx.specs.items()},
            "methods": coreset_methods_by_task(cfg),
            "seeds": cfg["selection_seeds"],
            "budgets": {n: sorted(g["budgets"].values()) for n, g in grids.items()},
            "required_baselines": [b for b in REQUIRED_BASELINES_B if b == "full" or b in cfg["coreset_methods"]],
        },
    }
    return _run_cells(cfg, ctx, cells, lambda c: _coreset_cell(cfg, ctx, c), shard, meta)


# --------------------------------------------------------------------------- scaling: context size x estimators

# one row per cell in <name>.timing.csv; kept out of the results CSV so that stays bit-identical across runs
TIMING_COLUMNS = [
    "cell", "dataset", "task", "split", "split_seed", "seed", "budget", "budget_key", "n_train", "n_test", "n_features",
    "n_estimators", "fit_seconds", "predict_seconds", "total_seconds", "peak_gpu_mb", "device_name", "hostname",
]
# coreset cells: fit/predict summed over the cell's backend fits (0 fits = served from the cache); selection is the rest
CORESET_TIMING_COLUMNS = [*TIMING_COLUMNS, "method", "n_fits", "selection_seconds"]


def scaling_budgets(n_train, start=512, factor=2, max_budget=None) -> list[int]:
    """start, start*factor, ... while below n_train (and max_budget), then n_train itself, the full context."""
    if int(start) < 1 or float(factor) <= 1:
        raise ValueError(f"need budget_start >= 1 and budget_factor > 1, got {start}, {factor}")
    cap = int(n_train) if max_budget is None else min(int(n_train), int(max_budget))
    out, b = [], int(start)
    while b < cap:
        out.append(b)
        b = max(b + 1, round(b * float(factor)))
    return out + [cap]


def nested_random_subset(n_train, budget, seed) -> np.ndarray:
    """Sorted first `budget` rows of one seeded permutation of the training split: within a seed, every smaller
    context is contained in every larger one, so differences between budgets come from size, not from the draw."""
    perm = np.random.default_rng([int(seed), 303]).permutation(int(n_train))
    return np.sort(perm[: min(int(budget), int(n_train))])


def scaling_cells(cfg, ctx: Context) -> tuple[list[Cell], dict]:
    """Seed-major order: every finished seed is a complete replicate of the whole grid."""
    grids = {}
    for name in ctx.specs:
        n = ctx.split(name, cfg["seeds"][0]).n_train
        grids[name] = {"n_train": n, "budgets": scaling_budgets(n, cfg["budget_start"], cfg["budget_factor"], cfg["max_budget"])}
    cells = []
    for seed in cfg["seeds"]:
        for name, g in grids.items():
            for b in g["budgets"]:
                key = "full" if b == g["n_train"] else f"a{b}"
                for E in _n_estimators_list(cfg):
                    cells.append(Cell("scaling", name, seed, seed, "random", b, key, n_estimators=E))
    return cells, grids


def _warm_up(ctx: Context, split: Split) -> None:
    """One small untimed fit per task, so weight loading and CUDA start-up do not land in the first measured cell."""
    if split.task in ctx.warmed:
        return
    ctx.warmed.add(split.task)
    tr = nested_random_subset(split.n_train, 256, 0)
    try:
        if split.task == "classification":
            ctx.backend.clf_outputs(split.X_train[tr], split.y_train[tr], split.X_test[:256], split.classes, 1, 0)
        else:
            ctx.backend.reg_outputs(split.X_train[tr], split.y_train[tr], split.X_test[:256], 1, 0)
    except Exception as e:  # a failed warm-up only means the first cell's timing includes start-up
        log.warning("warm-up for %s failed: %s: %s", split.task, type(e).__name__, e)


def _scaling_cell(cfg, ctx: Context, cell: Cell, timing_csv: Path) -> list[dict]:
    split = ctx.split(cell.dataset, cell.split_seed)
    spec = ctx.specs[cell.dataset]
    E, levels = cell.n_estimators, cfg["quantile_levels"]
    if cfg["warmup"]:
        _warm_up(ctx, split)
    reset_gpu_peak()
    idx = nested_random_subset(split.n_train, cell.budget, cell.seed)
    X, y = split.X_train[idx], split.y_train[idx]
    t0 = time.perf_counter()
    if split.task == "classification":
        out = ctx.backend.clf_outputs(X, y, split.X_test, split.classes, E, cell.seed)
    else:
        out = ctx.backend.reg_outputs(X, y, split.X_test, E, cell.seed)
    total = time.perf_counter() - t0
    if not ctx.backend_meta:
        ctx.backend_meta = dict(out.meta)
    rows = []
    kw = lambda a: dict(cfg["aggregator_kwargs"].get(a, {}) or {})  # noqa: E731
    if split.task == "classification":
        for a in cfg["aggregators"]:
            P = agg.aggregate_clf(a, out.logits, out.temperature, **kw(a))
            role = "baseline" if a == "mean" else "method"
            rows += _rows(cfg, cell, split, spec, ctx.backend.name, a, _score(split, P, levels), role, cell.budget, cell.budget_key, E)
    else:
        for a in cfg["reg_aggregators"]:
            pred = agg.aggregate_reg(a, out.probs, out.dist, levels, **kw(a))
            role = "baseline" if a == "mixture" else "method"
            rows += _rows(cfg, cell, split, spec, ctx.backend.name, a, _score(split, pred, levels), role, cell.budget, cell.budget_key, E)
    t = out.meta.get("timing", {})
    timing = {
        "cell": cell.id,
        "dataset": split.name,
        "task": split.task,
        "split": spec.get("split", "dev"),
        "split_seed": int(cell.split_seed),
        "seed": int(cell.seed),
        "budget": int(cell.budget),
        "budget_key": cell.budget_key,
        "n_train": int(split.n_train),
        "n_test": int(split.n_test),
        "n_features": int(X.shape[1]),
        "n_estimators": int(E),
        "fit_seconds": t.get("fit_seconds", float("nan")),
        "predict_seconds": t.get("predict_seconds", float("nan")),
        "total_seconds": total,
        "peak_gpu_mb": _gpu_peak(ctx.backend),
        "device_name": out.meta.get("device_name", "") or _device_name(ctx.backend),
        "hostname": socket.gethostname(),
    }
    # written before the results rows: a crash in between leaves a timing row whose cell reruns (read_timing keeps the last)
    timing_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([timing], columns=TIMING_COLUMNS).to_csv(timing_csv, mode="a", header=not timing_csv.exists(), index=False)
    return rows


def read_timing(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"cell": str, "dataset": str, "budget_key": str, "device_name": str, "hostname": str})
    return df.drop_duplicates("cell", keep="last").reset_index(drop=True)


def validate_timing(results: pd.DataFrame, timing: pd.DataFrame | None) -> list[str]:
    """Every results cell has one timing row with finite, non-negative times."""
    if timing is None:
        return ["timing file missing"]
    problems = []
    gone = sorted(set(results["cell"]) - set(timing["cell"]))
    if gone:
        problems.append(f"{len(gone)} cells have no timing row (e.g. {gone[:3]})")
    for col in ("fit_seconds", "predict_seconds", "total_seconds"):
        v = pd.to_numeric(timing[col], errors="coerce").to_numpy(dtype=float)
        if (~np.isfinite(v)).any() or (v < 0).any():
            problems.append(f"timing column {col!r} has NaN/inf/negative values")
    return problems


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False, cwd=Path(__file__).parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_scaling(cfg: dict, backend: Backend | None = None, shard=None) -> Path:
    """Random nested contexts of budget_start, x budget_factor, ... up to all training rows, crossed with every
    estimator count; each (seed, dataset, budget, E) is its own fit so its time and memory are measured alone."""
    cfg = normalize_config(cfg, "scaling")
    ctx = Context(cfg, backend)
    cells, grids = scaling_cells(cfg, ctx)
    timing_csv = timing_path(shard_path(cfg["out_csv"], shard))
    methods = {"classification": list(cfg["aggregators"]), "regression": list(cfg["reg_aggregators"])}
    meta = {
        "experiment": "scaling",
        "config": cfg,
        "backend": ctx.backend.params(),
        "tabpfn_version": _tabpfn_version_meta(ctx.backend),
        "grids": grids,
        "hostname": socket.gethostname(),
        "git_commit": _git_commit(),
        "timing_csv": str(timing_csv),
        "expected": {
            "datasets": {n: d.get("task", "classification") for n, d in ctx.specs.items()},
            "methods": methods,
            "seeds": cfg["seeds"],
            "budgets": {n: g["budgets"] for n, g in grids.items()},
        },
    }
    return _run_cells(cfg, ctx, cells, lambda c: _scaling_cell(cfg, ctx, c, timing_csv), shard, meta)


# --------------------------------------------------------------------------- tuning (dev datasets only)


def tune_coreset(cfg: dict, method: str, param_grid: list[dict], metric: str | None = None, datasets=None, backend=None, max_seeds=3):
    """Pick coreset kwargs on `dev` datasets only. Raises TuningOnConfirmError if a confirm dataset is passed."""
    cfg = normalize_config(cfg, "coreset")
    ctx = Context(cfg, backend)
    confirm = {n for n, d in ctx.specs.items() if d.get("split") == "confirm"}
    names = list(datasets) if datasets is not None else [n for n, d in ctx.specs.items() if d.get("split") == "dev"]
    bad = sorted(set(names) & confirm)
    if bad:
        raise TuningOnConfirmError(f"tuning may only use dev datasets; got confirm datasets {bad}")
    records = []
    for params in param_grid:
        for name in names:
            task = ctx.specs[name].get("task", "classification")
            m = metric or ("log_loss" if task == "classification" else "rmse")
            _, keys, _ = coreset_grid(cfg, ctx, name)
            split = ctx.split(name, cfg["split_seeds"][0])
            for seed in cfg["selection_seeds"][:max_seeds]:
                for b in keys.values():
                    res = evaluate_coreset(cfg, ctx, split, method, b, seed, kwargs=params)
                    records.append({"params": json.dumps(params, sort_keys=True), "dataset": name, "value": res[0][1][m], "metric": m})
    table = pd.DataFrame(records)
    from .metrics import higher_is_better

    summary = table.groupby(["params", "dataset"])["value"].mean().groupby("params").mean()
    best = summary.idxmax() if higher_is_better(table["metric"].iloc[0]) else summary.idxmin()
    return json.loads(best), summary
