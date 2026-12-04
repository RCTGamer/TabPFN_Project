"""The Parquet fallback for OpenML datasets that sklearn's ARFF download cannot fetch (no network needed)."""

import sys
import types
import urllib.error

import numpy as np
import pandas as pd
import pytest

from tabpfn_lab import datasets


def _fake_openml(calls):
    class DS:
        name = "fake_ds"
        default_target_attribute = "default_y"

        def get_data(self, target=None):
            calls.append(("get_data", target))
            X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "c": pd.Categorical(["u", "v", "u", "v"])})
            return X, pd.Series(["yes", "no", "yes", "no"], name=target), [False, True], ["a", "c"]

    def get_dataset(ref, **kw):
        calls.append(("get_dataset", ref, kw.get("download_data")))
        return DS()

    mod = types.ModuleType("openml")
    mod.datasets = types.SimpleNamespace(get_dataset=get_dataset)
    return mod


def _fail(**kw):
    raise urllib.error.HTTPError("https://openml.org/data/v1/download/1/x.arff", 404, "Not Found", None, None)


def test_parquet_fallback_after_arff_404(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "openml", _fake_openml(calls))
    monkeypatch.setattr("sklearn.datasets.fetch_openml", _fail)
    X, y, task = datasets.load_dataset({"name": "fallback_test_a", "source": "openml", "data_id": 46908, "target": "label", "task": "classification"})
    assert calls[0] == ("get_dataset", 46908, True) and calls[1] == ("get_data", "label")
    assert X.shape == (4, 2) and task == "classification"
    assert sorted(set(y)) == ["no", "yes"]
    assert datasets.OPENML_NAMES["fallback_test_a"] == "fake_ds"


def test_fallback_uses_default_target(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "openml", _fake_openml(calls))
    monkeypatch.setattr("sklearn.datasets.fetch_openml", _fail)
    datasets.load_dataset({"name": "fallback_test_b", "source": "openml", "data_id": 7, "task": "classification"})
    assert ("get_data", "default_y") in calls


def test_missing_openml_package_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "openml", None)  # import fails
    monkeypatch.setattr("sklearn.datasets.fetch_openml", _fail)
    with pytest.raises(RuntimeError, match=r"pip install -e '\.\[openml\]'"):
        datasets.load_dataset({"name": "fallback_test_c", "source": "openml", "data_id": 8, "task": "classification"})
