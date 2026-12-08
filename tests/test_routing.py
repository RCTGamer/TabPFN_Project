"""The CRUMB paper's context-selection methods (routing.py), the benchmark protocol options and the rank analysis."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from tabpfn_lab import cli, experiments
from tabpfn_lab import routing as rt
from tabpfn_lab.datasets import cap_split, make_split
from tabpfn_lab.experiments import is_transductive, read_results, run_coreset
from tabpfn_lab.ranking import group_ranks, rank_table
from tabpfn_lab.sizes import make_synthetic


def _data(task="classification", n=900, seed=0):
    X, y = make_synthetic(n, 5, n_classes=3, task=task, seed=seed)
    return X[:700], y[:700], X[700:]


@pytest.mark.parametrize("method", sorted(rt.ROUTES))
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_route_contract(method, task):
    Xtr, ytr, Xte = _data(task)
    a = rt.route(method, Xtr, ytr, Xte, 70, 3, task)
    b = rt.route(method, Xtr, ytr, Xte, 70, 3, task)
    seen = np.zeros(len(Xte), int)
    for (rows, idx), (rows2, idx2) in zip(a, b, strict=True):
        np.testing.assert_array_equal(rows, rows2)
        np.testing.assert_array_equal(idx, idx2)
        seen[rows] += 1
        assert idx.dtype == np.int64 and len(np.unique(idx)) == len(idx) and idx.min() >= 0 and idx.max() < len(Xtr)
        if method == "crumb_early_exit":
            assert 0 < len(idx) <= 70
        else:
            assert len(idx) == 70
    assert (seen == 1).all()


def test_route_counts():
    Xtr, ytr, Xte = _data()
    assert len(rt.route("knn", Xtr, ytr, Xte, 70, 0)) == len(Xte)  # one fit per test row
    assert len(rt.route("crumb_paper", Xtr, ytr, Xte, 70, 0)) == rt.CRUMB_K
    assert len(rt.route("crumb_global", Xtr, ytr, Xte, 70, 0)) == 1
    assert len(rt.route("micp", Xtr, ytr, Xte, 70, 0)) <= int(np.ceil(700 / 70))
    labels, _ = rt.kmeans(rt.standardise(Xtr), int(np.ceil(700 / 70)), 0)
    assert len(np.unique(labels)) == 10  # K' = ceil(gamma N / n) training clusters


def test_knn_is_nearest_neighbours():
    Xtr, ytr, Xte = _data()
    Ftr, Fte = rt.standardise(Xtr, Xte)
    for rows, idx in rt.route("knn", Xtr, ytr, Xte, 20, 0)[:5]:
        d = ((Ftr - Fte[rows[0]]) ** 2).sum(axis=1)
        assert np.max(d[idx]) <= np.sort(d)[19] + 1e-12


@pytest.mark.parametrize("method", ["knn", "micp"])
def test_non_transductive_routes_depend_on_the_row_only(method):
    """A row's context must not change when the other test rows change."""
    Xtr, ytr, Xte = _data()
    other = make_synthetic(200, 5, n_classes=3, seed=9)[0]
    a = {int(r): tuple(i) for rows, i in rt.route(method, Xtr, ytr, Xte, 70, 0) for r in rows}
    Xmix = np.concatenate([Xte[:10], other[:50]])
    b = {int(r): tuple(i) for rows, i in rt.route(method, Xtr, ytr, Xmix, 70, 0) for r in rows}
    assert all(a[j] == b[j] for j in range(10))
    assert not is_transductive(method)


def test_crumb_variants_are_transductive():
    assert all(is_transductive(m) for m in rt.ROUTES if m.startswith("crumb"))


def _mmd2(F, sel, target, gamma):
    k = lambda A, B: np.exp(-gamma * rt._sq_dists(A, B))  # noqa: E731
    S, Q = F[sel], target
    return k(S, S).mean() - 2 * k(S, Q).mean() + k(Q, Q).mean()


@pytest.mark.parametrize("rff_dim", [0, 64])
def test_herding_beats_uniform_on_mmd(rff_dim):
    Xtr, ytr, Xte = _data()
    Ftr, Fte = rt.standardise(Xtr, Xte)
    sigma = rt.median_heuristic(Ftr, 0)
    gamma = 1.0 / (2 * sigma**2)
    rows, idx = rt.route("crumb_paper", Xtr, ytr, Xte, 50, 0, rff_dim=rff_dim, batch=1 if rff_dim == 0 else 50)[0]
    rng = np.random.default_rng(0)
    rand = np.mean([_mmd2(Ftr, rng.choice(len(Ftr), 50, replace=False), Fte[rows], gamma) for _ in range(20)])
    assert _mmd2(Ftr, idx, Fte[rows], gamma) < 0.5 * rand


@pytest.mark.parametrize("mode", ["relative", "absolute"])
def test_early_exit_is_a_prefix_of_full_herding(mode):
    X, _ = make_synthetic(6000, 5, seed=0)
    F = rt.standardise(X)
    Phi = rt.random_fourier_features(F, rt.median_heuristic(F, 0), 64, 0)
    mu = Phi[:300].mean(axis=0)
    full = rt.herd_rff(Phi, mu, 3000)
    short = rt.herd_rff(Phi, mu, 3000, early_exit=True, exit_mode=mode)
    np.testing.assert_array_equal(short, full[: len(short)])
    if mode == "absolute":
        assert 250 <= len(short) < 3000  # stops once MMD^2 gains < 1e-4 for five checks


def test_micp_small_cluster_filled_from_nearest_rows():
    rng = np.random.default_rng(0)
    Xtr = np.concatenate([rng.normal(0, 1, (290, 2)), rng.normal(50, 1, (10, 2))])
    ytr = np.zeros(300, int)
    routes = rt.route("micp", Xtr, ytr, np.array([[50.0, 50.0], [0.0, 0.0]]), 30, 0)
    far = [idx for rows, idx in routes if 0 in rows][0]
    assert len(far) == 30 and set(range(290, 300)) <= set(far.tolist())


def test_cap_split():
    X, y = make_synthetic(1000, 4, seed=0)
    s = make_split(X, y, "classification", test_size=0.2, seed=3)
    c = cap_split(s, train_max=300, test_max=50)
    assert c.n_train == 300 and c.n_test == 50
    assert set(c.test_idx) <= set(s.test_idx) and set(c.train_idx) <= set(s.train_idx)
    np.testing.assert_array_equal(c.test_idx, cap_split(s, 300, 50).test_idx)
    assert cap_split(s) is s


SMOKE = "configs/crumb_bench_smoke.yaml"


def _smoke_cfg(tmp_path, **over):
    cfg = yaml.safe_load(open(SMOKE))
    cfg.update(out_csv=str(tmp_path / "bench.csv"), log_dir=str(tmp_path / "logs"), **over)
    return cfg


def test_benchmark_smoke_run(tmp_path, capsys):
    csv = run_coreset(_smoke_cfg(tmp_path))
    assert cli.validate_csv(csv) == []
    df = read_results(csv)
    cfg = experiments.normalize_config(_smoke_cfg(tmp_path), "coreset")
    assert set(df["seed"]) == set(cfg["split_seeds"])  # joint seeds: one selection seed per split
    assert (df["seed"] == df["split_seed"]).all()
    tr = df.loc[df["flags"] == "transductive", "method"].unique()
    assert set(tr) == {"crumb_paper"}
    ctx = experiments.Context(cfg, None)
    assert ctx.split("syn_clf_a", 0).n_test == 40  # test_max
    res = cli.analyze(csv)
    t = res["ranks_f0.1"]
    assert set(t["method"]) == {"full", "knn", "crumb_paper", "micp", "random", "experts_full_default", "experts_full"}
    assert t.loc[t["method"] == "experts_full", "vs_reference"].item() == "reference"
    assert abs(t["avg_rank"].sum() - 28) < 1e-9  # ranks 1..7 per group
    t2 = cli.analyze(csv, reference="crumb_paper")["ranks_f0.1"]
    assert t2.loc[t2["method"] == "crumb_paper", "vs_reference"].item() == "reference"
    assert 20 < t.loc[t["method"] == "knn", "mean_fits"].item() <= 40  # one fit per test query (none for one-class contexts)


def test_benchmark_is_deterministic(tmp_path):
    a = read_results(run_coreset(_smoke_cfg(tmp_path / "a")))
    b = read_results(run_coreset(_smoke_cfg(tmp_path / "b")))
    pd.testing.assert_frame_equal(a, b)


def test_routed_methods_never_see_test_labels(tmp_path):
    cfg = experiments.normalize_config(_smoke_cfg(tmp_path), "coreset")
    ctx = experiments.Context(cfg, None)
    split = ctx.split("syn_clf_b", 0)
    y_bad = np.random.default_rng(0).permutation(split.y_test)
    for m in rt.ROUTES:
        kw = {"n_groups": 4} if m.startswith("crumb") and m != "crumb_global" else {}
        a = experiments.evaluate_coreset(cfg, ctx, split, m, 50, 0, kwargs=kw)
        b = experiments.evaluate_coreset(cfg, ctx, dataclasses.replace(split, y_test=y_bad), m, 50, 0, kwargs=kw)
        # predictions are identical, so the scores differ only through the labels they are scored against
        assert a[0][0] == b[0][0]
        if m == "knn":
            assert a[0][1]["accuracy"] != b[0][1]["accuracy"] or a[0][1]["log_loss"] != b[0][1]["log_loss"]


def _toy_results():
    rows = []
    # crumb beats micp on every group; full is best; ties between micp and random on regression
    vals = {"classification": {"full": 0.9, "crumb_paper": 0.8, "micp": 0.7, "random": 0.6},
            "regression": {"full": 1.0, "crumb_paper": 2.0, "micp": 3.0, "random": 3.0}}  # fmt: skip
    for task, ds in (("classification", "a"), ("classification", "b"), ("regression", "c")):
        metric = "accuracy" if task == "classification" else "rmse"
        for seed in range(3):
            for m, v in vals[task].items():
                rows.append({"dataset": ds, "task": task, "split_seed": seed, "seed": seed, "method": m, "metric": metric,
                             "value": v, "budget_key": "full" if m == "full" else "f0.1", "n_train": 100})  # fmt: skip
    return pd.DataFrame(rows)


def test_rank_table_known_answer():
    df = _toy_results()
    ranks, dropped = group_ranks(df, ["full", "crumb_paper", "micp", "random"])
    assert dropped == 0 and len(ranks) == 9
    reg = ranks.xs("regression", level="task")
    assert (reg["micp"] == 3.5).all() and (reg["random"] == 3.5).all()  # average ties
    t, info = rank_table(df, "crumb_paper", ["full", "crumb_paper", "micp", "random"])
    r = t.set_index("method")
    assert r.loc["full", "avg_rank"] == 1 and r.loc["crumb_paper", "avg_rank"] == 2
    assert r.loc["micp", "vs_reference"] == "worse" and r.loc["full", "vs_reference"] == "better"
    assert abs(r.loc["crumb_paper", "acc_pct"] - 80) < 1e-9
    assert info == {"groups": 9, "datasets": 3, "dropped_groups": 0}


def test_rank_table_drops_incomplete_groups():
    df = _toy_results()
    df = df[~((df["dataset"] == "a") & (df["seed"] == 0) & (df["method"] == "micp"))]
    _, info = rank_table(df, "crumb_paper", ["full", "crumb_paper", "micp", "random"])
    assert info["dropped_groups"] == 1 and info["groups"] == 8


def test_single_class_context_is_predicted_directly(tmp_path):
    cfg = experiments.normalize_config(_smoke_cfg(tmp_path), "coreset")
    ctx = experiments.Context(cfg, None)
    split = ctx.split("syn_clf_b", 0)
    one = np.flatnonzero(split.y_train == 1)[:20]
    routes = [(np.arange(5), one), (np.arange(5, split.n_test), np.arange(60))]
    P = experiments._routed_prediction(ctx, split, routes, "t", 2, 0, "mean", cfg["quantile_levels"])
    np.testing.assert_array_equal(P[:5], np.eye(split.n_classes)[[1] * 5])
    np.testing.assert_allclose(P.sum(axis=1), 1.0)


def test_tabpfn_model_cache_option(monkeypatch):
    from tabpfn_lab.backends import TabPFNBackend

    monkeypatch.delenv("TABPFN_MODEL_CACHE_SIZE", raising=False)
    b = TabPFNBackend(version="3.5", device="cpu", model_cache_size=2)
    import os

    assert os.environ["TABPFN_MODEL_CACHE_SIZE"] == "2"
    assert "model_cache_size" not in b.params() and "model_cache_size" not in b.extra  # not a model argument
    assert TabPFNBackend(version="3.5", device="cpu").params() == b.params()  # same cache keys with or without it


def test_experts_in_benchmark_one_estimator_uses_all_training_rows(tmp_path, monkeypatch):
    from tabpfn_lab import coresets as cs

    cfg = experiments.normalize_config(_smoke_cfg(tmp_path, n_estimators=1), "coreset")
    ctx = experiments.Context(cfg, None)
    split = ctx.split("syn_clf_a", 0)
    seen = []
    real = cs.expert_plan
    monkeypatch.setattr(experiments.cs, "expert_plan", lambda X, *a, **k: seen.append(len(X)) or real(X, *a, **k))
    res = experiments.evaluate_coreset(cfg, ctx, split, "experts_full", 60, 0)
    assert seen == [split.n_train]  # no held-out slice: there is no gate to fit
    assert [r[0] for r in res] == ["experts_full", "experts_full+heuristic", "experts_full+hard"]
    assert res[0][1] == res[1][1] == res[2][1]
    assert not is_transductive("experts_full")


@pytest.mark.parametrize("E", [1, 2])
def test_default_temperature_experts_use_all_rows_and_the_heuristic(tmp_path, monkeypatch, E):
    from tabpfn_lab import coresets as cs

    cfg = experiments.normalize_config(_smoke_cfg(tmp_path, n_estimators=E), "coreset")
    ctx = experiments.Context(cfg, None)
    split = ctx.split("syn_clf_a", 0)
    seen, fitted = [], []
    real = cs.expert_plan
    monkeypatch.setattr(experiments.cs, "expert_plan", lambda X, *a, **k: seen.append(len(X)) or real(X, *a, **k))
    monkeypatch.setattr(experiments.cs, "fit_gate", lambda *a, **k: fitted.append(1))
    res = experiments.evaluate_coreset(cfg, ctx, split, "experts_full_default", 60, 0)
    assert seen == [split.n_train] and not fitted  # all training rows, nothing fitted
    assert [r[0] for r in res] == ["experts_full_default"]
    assert not is_transductive("experts_full_default")
    if E == 1:  # one expert per row: the same prediction as experts_full
        tuned = experiments.evaluate_coreset(cfg, ctx, split, "experts_full", 60, 0)
        assert tuned[0][1] == res[0][1]


def test_combine_ranks_two_runs_together(tmp_path):
    """`cli combine` ranks the methods of a 2- and a 1-estimator run of the same splits in one table."""
    csvs = [run_coreset(_smoke_cfg(tmp_path / f"e{E}", n_estimators=E)) for E in (2, 1)]
    res = cli.combine(csvs, ["E2", "E1"], tmp_path / "both")
    t = res["ranks_f0.1"]
    assert len(t) == 14 and {m.partition("@")[2] for m in t["method"]} == {"E2", "E1"}
    assert abs(t["avg_rank"].sum() - 105) < 1e-9  # ranks 1..14 per group
    assert t.loc[t["method"] == "experts_full@E2", "vs_reference"].item() == "reference"  # first run's rank_reference
    assert t["mean_total_s"].notna().all()  # timing joined for every method, full included
    assert (tmp_path / "both.analysis.ranks_f0.1.csv").exists()
    # with one estimator both temperatures give the same prediction, so they tie
    e1 = t.set_index("method")["avg_rank"]
    assert e1["experts_full@E1"] == e1["experts_full_default@E1"]
    # runs on different splits are refused
    meta = cli.meta_path(csvs[1])
    m = json.loads(meta.read_text())
    m["split_hashes"] = {k: "other" for k in m["split_hashes"]}
    meta.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="differs"):
        cli.combine(csvs, ["E2", "E1"], tmp_path / "bad")
