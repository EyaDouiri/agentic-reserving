"""Decomposition of the technical result by accident year and development lag."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import Portfolio
from src.engine.kpis import EXPENSE_RATIO_HYPOTHESIS, kpi_table
from src.engine.reserving import FallbackMethod, UltimateMethod, project_emergence


def accident_year_drilldown(
    portfolio: Portfolio,
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
) -> dict[str, object]:
    """Exact attribution of the technical result by accident year."""

    table = kpi_table(portfolio, expense_ratio=expense_ratio, method=method, fallback=fallback)
    total_result = float(table["technical_result"].sum())
    table = table.sort_values("technical_result", ascending=True)
    rows = []
    for rank, (origin, row) in enumerate(table.iterrows(), start=1):
        rows.append(
            {
                "origin_year": int(origin),
                "premium": float(row["premium"]),
                "ultimate_losses": float(row["ultimate"]),
                "expenses": float(row["expenses"]),
                "technical_result": float(row["technical_result"]),
                "loss_ratio": float(row["loss_ratio"]) if np.isfinite(row["loss_ratio"]) else np.nan,
                "combined_ratio": float(row["combined_ratio"])
                if np.isfinite(row["combined_ratio"])
                else np.nan,
                "share_of_technical_result": float(row["technical_result"] / total_result)
                if total_result != 0
                else np.nan,
                "rank": rank,
            }
        )
    negative = [row for row in rows if row["technical_result"] < 0]
    losses = sum(row["technical_result"] for row in negative)
    top_two = sum(row["technical_result"] for row in negative[:2])
    return {
        "dimension": "accident_year",
        "rows": rows,
        "n_negative_years": len(negative),
        "n_years": len(rows),
        "sum_of_negative_results": float(losses),
        "top_two_share_of_losses": float(top_two / losses) if losses else None,
        # Concentrated: the two worst years carry at least half of all the
        # negative contributions (trivially true with one or two loss years).
        "concentrated": bool(losses and top_two / losses >= 0.5),
        "total": {
            "premium": float(table["premium"].sum()),
            "ultimate_losses": float(table["ultimate"].sum()),
            "expenses": float(table["expenses"].sum()),
            "technical_result": total_result,
            "loss_ratio": float(table["ultimate"].sum() / table["premium"].sum())
            if table["premium"].sum()
            else np.nan,
        },
        "definition": "Each year's technical result is additive: premium - ultimate - expenses.",
    }


def development_lag_drilldown(
    portfolio: Portfolio,
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
) -> dict[str, object]:
    """Attribution of ultimate losses to development lags.

    Observed and projected increments reconcile to the chain-ladder ultimate.
    The contribution to the technical result is the negative of the incremental
    ultimate loss; expenses are not allocated by lag.
    """

    from src.engine.reserving import estimate_ultimates

    ultimates = estimate_ultimates(portfolio, method=method, fallback=fallback)
    emergence = project_emergence(portfolio, ultimates=ultimates)
    incremental = emergence.sum(axis=0)
    total_ultimate = float(incremental.sum())
    total_premium = float(portfolio.premium.sum())

    paid = portfolio.triangle("paid")
    observed_increments = []
    for origin in paid.index:
        row = paid.loc[origin]
        first = row.first_valid_index()
        if first is None:
            observed_increments.append(pd.Series(0.0, index=paid.columns))
            continue
        filled = row.copy()
        filled.loc[:first] = 0.0
        filled.loc[first] = row.loc[first]
        filled = filled.ffill().fillna(0.0)
        increments = filled.diff()
        increments.iloc[0] = filled.iloc[0]
        observed_increments.append(increments)
    observed_by_lag = pd.concat(observed_increments, axis=1).sum(axis=1)

    rows = []
    cumulative = 0.0
    for lag in portfolio.lags:
        value = float(incremental.get(lag, 0.0))
        cumulative += value
        rows.append(
            {
                "development_lag": int(lag),
                "incremental_ultimate_loss": value,
                "technical_result_contribution": -value,
                "loss_ratio_contribution": value / total_premium if total_premium else np.nan,
                "cumulative_ultimate_loss": cumulative,
                "share_of_ultimate": value / total_ultimate if total_ultimate else np.nan,
                "observed_incremental_paid": float(observed_by_lag.get(lag, 0.0)),
            }
        )
    rows.sort(key=lambda r: r["technical_result_contribution"])
    return {
        "dimension": "development_lag",
        "rows": rows,
        "total": {
            "ultimate_losses": total_ultimate,
            "premium": total_premium,
            "expenses_not_allocated": float(expense_ratio * total_premium),
            "loss_ratio": total_ultimate / total_premium if total_premium else np.nan,
        },
        "definition": (
            "Incremental ultimate losses by development lag; contributions sum to "
            "minus total ultimate losses. Expenses are not allocated by lag."
        ),
    }


def drill_down(
    portfolio: Portfolio,
    dimension: str,
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
) -> dict[str, object]:
    """Dispatch a drill-down on ``accident_year`` or ``development_lag``."""

    if dimension == "accident_year":
        return accident_year_drilldown(portfolio, expense_ratio, method, fallback)
    if dimension == "development_lag":
        return development_lag_drilldown(portfolio, expense_ratio, method, fallback)
    raise ValueError("dimension must be 'accident_year' or 'development_lag'")
