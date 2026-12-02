"""Result store: the reserving engine computes, the agent reads.

A real reserving run (stochastic models, large triangles, many segments) can
take minutes or hours.  An investigation must not trigger that computation
again for every question.  Every engine output requested by a tool therefore
goes through :class:`ResultStore`:

* the key is the portfolio, the computation name, its parameters and an
  *engine fingerprint* (a hash of the engine source files);
* the first request computes and persists the JSON-safe result under
  ``.cache/results``; later requests read it from memory or disk;
* every answer carries ``meta`` (``run_id``, ``computed_at``, cache status),
  which the tool layer attaches to the evidence so the user sees which stored
  run a figure comes from.

When the engine code changes, the fingerprint changes and stale results are
ignored automatically.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIRECTORY = ROOT / ".cache" / "results"


def normalise(value: Any) -> Any:
    """Convert numpy/pandas values to JSON-safe values and round numbers.

    Amounts of 1000 or more keep 2 decimals; smaller values (ratios, factors)
    keep 4.  NaN and infinities become ``None``.
    """

    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, 2 if abs(number) >= 1000 else 4)
    if isinstance(value, dict):
        return {str(key): normalise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalise(item) for item in value]
    if isinstance(value, pd.Series):
        return [normalise(item) for item in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return [normalise(row) for row in value.to_dict(orient="records")]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


@lru_cache(maxsize=1)
def engine_fingerprint() -> str:
    """Hash of the engine and data-loading source files."""

    digest = hashlib.sha1()
    files = sorted((ROOT / "src" / "engine").rglob("*.py")) + [ROOT / "src" / "data.py"]
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


class ResultStore:
    """Memory + disk memoisation of engine results."""

    def __init__(self, directory: Path | str | None = DEFAULT_DIRECTORY, memory_size: int = 512) -> None:
        self.directory = Path(directory) if directory else None
        self.memory_size = memory_size
        self._memory: OrderedDict[str, tuple[Any, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(portfolio_key: str, name: str, params: dict[str, Any]) -> str:
        blob = json.dumps(
            {"portfolio": portfolio_key, "name": name, "params": params, "engine": engine_fingerprint()},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path | None:
        return self.directory / f"{key}.json" if self.directory else None

    def get_or_compute(
        self,
        portfolio_key: str,
        name: str,
        params: dict[str, Any],
        compute: Callable[[], Any],
    ) -> tuple[Any, dict[str, Any]]:
        key = self.make_key(portfolio_key, name, params)
        with self._lock:
            if key in self._memory:
                self._memory.move_to_end(key)
                self.hits += 1
                payload, meta = self._memory[key]
                return payload, {**meta, "cache": "memory"}

        path = self._path(key)
        if path is not None and path.exists():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                payload, meta = stored["payload"], stored["meta"]
                self._remember(key, payload, meta)
                with self._lock:
                    self.hits += 1
                return payload, {**meta, "cache": "disk"}
            except (OSError, json.JSONDecodeError, KeyError):
                pass

        started = time.perf_counter()
        payload = normalise(compute())
        meta = {
            "run_id": key[:10],
            "computation": name,
            "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "compute_ms": round((time.perf_counter() - started) * 1000, 1),
            "engine": engine_fingerprint(),
        }
        self._remember(key, payload, meta)
        with self._lock:
            self.misses += 1
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"payload": payload, "meta": meta}, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, path)
            except OSError:
                pass  # the disk cache is an optimisation, never a requirement
        return payload, {**meta, "cache": "computed"}

    def _remember(self, key: str, payload: Any, meta: dict[str, Any]) -> None:
        with self._lock:
            self._memory[key] = (payload, meta)
            self._memory.move_to_end(key)
            while len(self._memory) > self.memory_size:
                self._memory.popitem(last=False)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "in_memory": len(self._memory),
                "directory": str(self.directory) if self.directory else None,
                "engine": engine_fingerprint(),
            }


_DEFAULT: ResultStore | None = None


def default_store() -> ResultStore:
    global _DEFAULT
    if _DEFAULT is None:
        directory = os.getenv("RESERVING_CACHE_DIR")
        disabled = os.getenv("RESERVING_DISABLE_DISK_CACHE") == "1"
        _DEFAULT = ResultStore(None if disabled else (directory or DEFAULT_DIRECTORY))
    return _DEFAULT
