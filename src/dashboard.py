"""Deterministic portfolio dashboard.

The dashboard runs the same tools as the agent through the same
:class:`~src.engine.store.ResultStore`.  Opening a portfolio therefore computes
its reserving run once; a later investigation reads those stored results
instead of recomputing them (the evidence envelopes show ``cache: memory`` or
``disk``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data import Portfolio
from src.engine.methods import available_methods
from src.engine.reserving import factor_table
from src.engine.store import ResultStore, default_store, normalise
from src.tools import ToolBox

DASHBOARD_TOOLS = (
    ("get_kpis", {}),
    ("data_quality", {}),
    ("drill_down", {"dimension": "accident_year"}),
    ("trend_analysis", {}),
    ("development_analysis", {}),
    ("method_sensitivity", {}),
    ("run_backtest", {}),
)


def _matrix(frame: pd.DataFrame) -> list[list[float | None]]:
    return [[None if pd.isna(value) else float(value) for value in row] for row in frame.to_numpy()]


def triangles(portfolio: Portfolio) -> dict[str, Any]:
    paid = portfolio.triangle("paid")
    incurred = portfolio.triangle("incurred")
    table = factor_table(paid)
    links = pd.DataFrame(np.nan, index=paid.index, columns=paid.columns[:-1])
    for lag_from, lag_to in zip(paid.columns, paid.columns[1:]):
        a, b = paid[lag_from], paid[lag_to]
        ratio = b / a.where(a > 0)
        links[lag_from] = ratio
    return {
        "origins": [int(x) for x in paid.index],
        "lags": [int(x) for x in paid.columns],
        "paid": _matrix(paid),
        "incurred": _matrix(incurred),
        "link_ratios": _matrix(links),
        "factors": [
            {"lag_from": int(row.lag_from), "lag_to": int(row.lag_to), "factor": float(row.factor), "n_pairs": int(row.n_pairs)}
            for row in table.itertuples(index=False)
        ],
    }


def build_dashboard(portfolio: Portfolio, expense_ratio: float, store: ResultStore | None = None) -> dict[str, Any]:
    store = store or default_store()
    toolbox = ToolBox(expense_ratio=expense_ratio, store=store)
    arguments = {"portfolio": portfolio.ref.as_dict()}
    sections: dict[str, Any] = {}
    sources: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for name, extra in DASHBOARD_TOOLS:
        envelope = toolbox.execute(name, {**arguments, **extra})
        key = name if name != "drill_down" else "accident_years"
        if envelope["ok"]:
            sections[key] = envelope["data"]
            sources[key] = envelope.get("source")
        else:
            errors[key] = envelope["error"]

    triangle_data, triangle_meta = store.get_or_compute(portfolio.ref.key, "triangles", {}, lambda: triangles(portfolio))
    sections["triangles"] = triangle_data
    sources["triangles"] = triangle_meta
    return normalise(
        {
            "portfolio": portfolio.summary(),
            "expense_ratio": expense_ratio,
            "methods_registry": [spec.public() for spec in available_methods()],
            "sections": sections,
            "sources": sources,
            "errors": errors,
        }
    )
