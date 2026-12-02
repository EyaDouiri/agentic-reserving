import math

import numpy as np

from src.engine.store import ResultStore, engine_fingerprint, normalise


def test_result_is_computed_once_then_read(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"value": np.float64(1234.5678), "ratio": 0.123456, "bad": float("nan")}

    store = ResultStore(directory=tmp_path)
    first, meta1 = store.get_or_compute("A | ppauto", "kpis", {"x": 1}, compute)
    second, meta2 = store.get_or_compute("A | ppauto", "kpis", {"x": 1}, compute)
    assert calls == [1]
    assert meta1["cache"] == "computed" and meta2["cache"] == "memory"
    assert first == second == {"value": 1234.57, "ratio": 0.1235, "bad": None}
    assert meta1["engine"] == engine_fingerprint()

    # A fresh process (new store) reads the persisted run from disk.
    third, meta3 = ResultStore(directory=tmp_path).get_or_compute("A | ppauto", "kpis", {"x": 1}, compute)
    assert calls == [1]
    assert meta3["cache"] == "disk"
    assert meta3["run_id"] == meta1["run_id"]
    assert third == first


def test_parameters_and_portfolio_are_part_of_the_key():
    store = ResultStore(directory=None)
    _, a = store.get_or_compute("A | ppauto", "kpis", {"x": 1}, lambda: 1)
    _, b = store.get_or_compute("A | ppauto", "kpis", {"x": 2}, lambda: 2)
    _, c = store.get_or_compute("B | ppauto", "kpis", {"x": 1}, lambda: 3)
    assert len({a["run_id"], b["run_id"], c["run_id"]}) == 3
    assert store.stats()["misses"] == 3


def test_normalise_rounds_and_cleans():
    assert normalise({"a": np.int64(3), "b": [np.float32(0.5), math.inf], "c": np.bool_(True)}) == {
        "a": 3,
        "b": [0.5, None],
        "c": True,
    }
