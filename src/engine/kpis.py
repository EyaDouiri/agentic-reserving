"""Technical result, loss ratio and combined ratio.

Definition used throughout the project::

    technical_result = earned_premium - estimated_ultimate_loss - expenses
    expenses         = expense_ratio * earned_premium
    loss_ratio       = estimated_ultimate_loss / earned_premium
    combined_ratio  = loss_ratio + expense_ratio

The CAS database does not contain expenses.  ``expense_ratio`` is therefore an
explicit, parameterisable hypothesis (0.25 by default), never an observed
value.  An ultimate loss is either a chain-ladder projection or, when the
projection is unavailable, the latest incurred loss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import Portfolio
from src.engine.reserving import FallbackMethod, UltimateMethod, estimate_ultimates

EXPENSE_RATIO_HYPOTHESIS = 0.25


def kpi_table(
    portfolio: Portfolio,
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
) -> pd.DataFrame:
    """Per-accident-year premium, ultimate, expenses and ratios."""

    if expense_ratio < 0:
        raise ValueError("expense_ratio must be non-negative")

    ultimates = estimate_ultimates(portfolio, method=method, fallback=fallback)
    table = ultimates[["premium", "ultimate", "method", "latest_paid", "latest_incurred"]].copy()
    table["expenses"] = expense_ratio * table["premium"]
    table["technical_result"] = table["premium"] - table["ultimate"] - table["expenses"]
    table["loss_ratio"] = np.where(
        table["premium"].fillna(0) != 0, table["ultimate"] / table["premium"], np.nan
    )
    table["combined_ratio"] = np.where(
        table["premium"].fillna(0) != 0,
        (table["ultimate"] + table["expenses"]) / table["premium"],
        np.nan,
    )
    table["technical_margin"] = np.where(
        table["premium"].fillna(0) != 0, table["technical_result"] / table["premium"], np.nan
    )
    return table


def portfolio_kpis(
    portfolio: Portfolio,
    year: int | None = None,
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
) -> dict[str, object]:
    """Aggregate KPIs for a portfolio, or for one accident year."""

    table = kpi_table(portfolio, expense_ratio=expense_ratio, method=method, fallback=fallback)
    if year is not None:
        year = int(year)
        if year not in table.index:
            raise ValueError(
                f"Accident year {year} is not available; expected one of {list(table.index)}"
            )
        table = table.loc[[year]]

    premium = float(table["premium"].sum())
    ultimate = float(table["ultimate"].sum())
    expenses = float(table["expenses"].sum())
    technical_result = premium - ultimate - expenses
    loss_ratio = ultimate / premium if premium != 0 else np.nan
    combined_ratio = (ultimate + expenses) / premium if premium != 0 else np.nan
    technical_margin = technical_result / premium if premium != 0 else np.nan

    worst_year = None
    best_year = None
    if len(table) and table["technical_result"].notna().any():
        worst_year = int(table["technical_result"].idxmin())
        best_year = int(table["technical_result"].idxmax())

    paid = float(table["latest_paid"].fillna(0.0).sum())
    incurred = float(table["latest_incurred"].fillna(0.0).sum())

    def _ratio(numerator: float) -> float:
        return float(numerator / premium) if premium != 0 else np.nan

    return {
        "insurer": portfolio.ref.insurer,
        "lob": portfolio.ref.lob,
        "year": int(year) if year is not None else None,
        "years": [int(x) for x in table.index],
        "n_origins": int(len(table)),
        "expense_ratio_hypothesis": float(expense_ratio),
        "ultimate_method": method,
        "fallback": fallback,
        "premium": premium,
        "ultimate_losses": ultimate,
        "expenses": expenses,
        "technical_result": technical_result,
        "loss_ratio": float(loss_ratio) if np.isfinite(loss_ratio) else np.nan,
        "combined_ratio": float(combined_ratio) if np.isfinite(combined_ratio) else np.nan,
        "technical_margin": float(technical_margin) if np.isfinite(technical_margin) else np.nan,
        # The "S/P" depends on its numerator: paid, incurred (paid + case
        # reserves) or ultimate (incurred + IBNR).  All three are reported.
        "paid_losses": paid,
        "incurred_losses": incurred,
        "case_reserves": incurred - paid,
        "ibnr": ultimate - incurred,
        "total_reserves": ultimate - paid,
        "paid_loss_ratio": _ratio(paid),
        "incurred_loss_ratio": _ratio(incurred),
        "breakeven_loss_ratio": float(1.0 - expense_ratio),
        # Expense ratio at which the result would be exactly zero (1 - S/P ultime).
        "breakeven_expense_ratio": float(1.0 - loss_ratio) if np.isfinite(loss_ratio) else np.nan,
        "is_negative": bool(technical_result < 0),
        "n_negative_years": int((table["technical_result"] < 0).sum()),
        "worst_year": worst_year,
        "best_year": best_year,
        "fallback_count": int((~table["method"].isin(["chainladder"])).sum()),
        "missing_premium_count": int(table["premium"].isna().sum()),
    }


def decompose_change(row_a: pd.Series, row_b: pd.Series, expense_ratio: float) -> dict[str, float]:
    """Exact split of the change in technical result between two years."""

    p0, p1 = float(row_a["premium"]), float(row_b["premium"])
    lr0, lr1 = float(row_a["loss_ratio"]), float(row_b["loss_ratio"])
    volume = (p1 - p0) * (1 - expense_ratio - lr0)
    loss_ratio = -p1 * (lr1 - lr0)
    return {
        "change_in_result": float(row_b["technical_result"] - row_a["technical_result"]),
        "premium_effect": volume,
        "loss_ratio_effect": loss_ratio,
        "dominant_effect": "premium" if abs(volume) > abs(loss_ratio) else "loss_ratio",
    }


def compare_periods(
    portfolio: Portfolio,
    year_a: int,
    year_b: int,
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
) -> dict[str, object]:
    """Compare two accident years on premium, losses, ratios and result."""

    year_a, year_b = int(year_a), int(year_b)
    if year_a == year_b:
        raise ValueError("year_a and year_b must differ")
    table = kpi_table(portfolio, expense_ratio=expense_ratio, method=method, fallback=fallback)
    for year in (year_a, year_b):
        if year not in table.index:
            raise ValueError(
                f"Accident year {year} is not available; expected one of {list(table.index)}"
            )

    def row(year: int) -> dict[str, float]:
        r = table.loc[year]
        return {
            "year": year,
            "premium": float(r["premium"]),
            "ultimate_losses": float(r["ultimate"]),
            "expenses": float(r["expenses"]),
            "technical_result": float(r["technical_result"]),
            "loss_ratio": float(r["loss_ratio"]) if np.isfinite(r["loss_ratio"]) else np.nan,
            "combined_ratio": float(r["combined_ratio"]) if np.isfinite(r["combined_ratio"]) else np.nan,
        }

    a, b = row(year_a), row(year_b)
    deltas = {
        key: b[key] - a[key]
        for key in ("premium", "ultimate_losses", "expenses", "technical_result", "loss_ratio", "combined_ratio")
    }
    return {
        "year_a": a,
        "year_b": b,
        "deltas": deltas,
        "decomposition": decompose_change(table.loc[year_a], table.loc[year_b], expense_ratio),
        "loss_ratio_direction": "worse" if deltas["loss_ratio"] > 0 else "better",
        "technical_result_direction": "worse" if deltas["technical_result"] < 0 else "better",
        "expense_ratio_hypothesis": float(expense_ratio),
    }
