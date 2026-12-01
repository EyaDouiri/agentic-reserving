"""Portfolio catalog used by the web interface.

The CAS sample contains 775 insurer x LOB portfolios.  Computing a technical
result for every portfolio takes a few tens of seconds, so the web app serves a
pre-computed catalog when available and falls back to the raw coverage table
while a background build is running.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from src.data import available_portfolios, resolve_portfolio
from src.engine.kpis import EXPENSE_RATIO_HYPOTHESIS, portfolio_kpis

CATALOG_VERSION = 1
ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / ".cache" / "portfolio_catalog.json"


def _round(value: Any, decimals: int) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, decimals)


def _basic_rows() -> list[dict[str, Any]]:
    frame = available_portfolios()
    return [
        {
            "insurer": str(row.insurer),
            "lob": str(row.lob),
            "n_origins": int(row.n_origins),
            "total_premium": _round(row.total_premium, 2),
            "first_origin": int(row.first_origin),
            "last_origin": int(row.last_origin),
            "n_paid_cells": int(row.n_paid_cells),
            "n_incurred_cells": int(row.n_incurred_cells),
            "technical_result": None,
            "loss_ratio": None,
            "combined_ratio": None,
            "ultimate_losses": None,
            "expenses": None,
            "is_negative": None,
        }
        for row in frame.itertuples(index=False)
    ]


def build_catalog(
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Compute the technical result of every portfolio and cache the result."""

    frame = available_portfolios()
    rows: list[dict[str, Any]] = []
    total = len(frame)
    for index, row in enumerate(frame.itertuples(index=False), start=1):
        base = {
            "insurer": str(row.insurer),
            "lob": str(row.lob),
            "n_origins": int(row.n_origins),
            "total_premium": _round(row.total_premium, 2),
            "first_origin": int(row.first_origin),
            "last_origin": int(row.last_origin),
            "n_paid_cells": int(row.n_paid_cells),
            "n_incurred_cells": int(row.n_incurred_cells),
            "technical_result": None,
            "loss_ratio": None,
            "combined_ratio": None,
            "ultimate_losses": None,
            "expenses": None,
            "is_negative": None,
        }
        try:
            portfolio = resolve_portfolio({"insurer": base["insurer"], "lob": base["lob"]})
            kpis = portfolio_kpis(portfolio, expense_ratio=expense_ratio)
            base.update(
                {
                    "technical_result": _round(kpis["technical_result"], 2),
                    "loss_ratio": _round(kpis["loss_ratio"], 4),
                    "combined_ratio": _round(kpis["combined_ratio"], 4),
                    "ultimate_losses": _round(kpis["ultimate_losses"], 2),
                    "expenses": _round(kpis["expenses"], 2),
                    "is_negative": bool(kpis["technical_result"] < 0),
                }
            )
        except Exception:
            # A handful of very small triangles can fail; keep the coverage
            # information and let the investigation report the error itself.
            pass
        rows.append(base)
        if progress and (index % 25 == 0 or index == total):
            progress(index, total)

    payload = {
        "version": CATALOG_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "expense_ratio": float(expense_ratio),
        "n_portfolios": len(rows),
        "n_negative": sum(1 for row in rows if row["is_negative"]),
        "rows": rows,
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def load_catalog() -> dict[str, Any] | None:
    """Return the cached catalog if it matches the current schema."""

    if not CACHE_PATH.exists():
        return None
    try:
        payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("version") != CATALOG_VERSION or not payload.get("rows"):
        return None
    return payload


def fallback_payload() -> dict[str, Any]:
    rows = _basic_rows()
    return {
        "version": CATALOG_VERSION,
        "generated_at": None,
        "expense_ratio": EXPENSE_RATIO_HYPOTHESIS,
        "n_portfolios": len(rows),
        "n_negative": None,
        "rows": rows,
    }


def filter_rows(
    rows: Iterable[dict[str, Any]],
    search: str = "",
    lob: str = "",
    negative: bool = False,
    min_premium: float = 0.0,
    sort: str = "loss",
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Filter and sort catalog rows; return the page and the total count."""

    query = search.strip().casefold()
    selected: list[dict[str, Any]] = []
    for row in rows:
        if lob and row.get("lob") != lob:
            continue
        if negative and not row.get("is_negative"):
            continue
        if min_premium and (row.get("total_premium") or 0) < min_premium:
            continue
        if query and query not in f"{row.get('insurer', '')} {row.get('lob', '')}".casefold():
            continue
        selected.append(row)

    if sort == "loss":
        selected.sort(key=lambda row: (row.get("technical_result") is None, row.get("technical_result") or 0))
    elif sort == "premium":
        selected.sort(key=lambda row: row.get("total_premium") or 0, reverse=True)
    elif sort == "loss_ratio":
        selected.sort(key=lambda row: row.get("loss_ratio") or 0, reverse=True)
    elif sort == "insurer":
        selected.sort(key=lambda row: (row.get("insurer", ""), row.get("lob", "")))
    else:
        selected.sort(key=lambda row: (row.get("insurer", ""), row.get("lob", "")))

    total = len(selected)
    start = max(0, int(offset))
    end = start + max(1, min(int(limit), 2000))
    return selected[start:end], total


if __name__ == "__main__":
    def _progress(done: int, total: int) -> None:
        print(f"[catalog] {done}/{total}", flush=True)

    payload = build_catalog(progress=_progress)
    print(
        f"[catalog] {payload['n_portfolios']} portefeuilles, "
        f"{payload['n_negative']} négatifs -> {CACHE_PATH}",
        flush=True,
    )
