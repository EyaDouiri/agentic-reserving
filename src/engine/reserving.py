"""Chain-ladder reserving, development diagnostics and backtesting.

All functions are deterministic and operate on the cumulative paid triangle
(or, for diagnostics, on the incurred triangle) of a single portfolio.  The
lower triangle is never filled for estimation; it is only used as the observed
outcome in the backtest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.data import Portfolio

UltimateMethod = Literal["chainladder", "incurred", "paid"]
FallbackMethod = Literal["incurred", "paid"]
DEFAULT_LATE_DEVELOPMENT_THRESHOLD = 0.15


@dataclass
class FactorRow:
    lag_from: int
    lag_to: int
    factor: float
    numerator: float
    denominator: float
    n_pairs: int
    fallback: bool


def factor_table(triangle: pd.DataFrame) -> pd.DataFrame:
    """Volume-weighted age-to-age factors for consecutive development lags.

    A factor is the ratio of the sum of the next diagonal to the sum of the
    current diagonal, using only origins observed at both lags.  If a
    denominator is zero or the ratio is not strictly positive, the factor is
    set to 1.0 and flagged as a fallback.
    """

    rows: list[FactorRow] = []
    lags = list(triangle.columns)
    for lag_from, lag_to in zip(lags, lags[1:]):
        pair = triangle[[lag_from, lag_to]].dropna()
        denominator = float(pair[lag_from].sum())
        numerator = float(pair[lag_to].sum())
        fallback = False
        if denominator == 0 or not np.isfinite(denominator):
            factor = 1.0
            fallback = True
        else:
            factor = numerator / denominator
            if not np.isfinite(factor) or factor <= 0:
                factor = 1.0
                fallback = True
        rows.append(
            FactorRow(
                lag_from=int(lag_from),
                lag_to=int(lag_to),
                factor=float(factor),
                numerator=numerator,
                denominator=denominator,
                n_pairs=int(len(pair)),
                fallback=fallback,
            )
        )
    return pd.DataFrame([row.__dict__ for row in rows])


def age_to_age_factors(triangle: pd.DataFrame) -> pd.Series:
    """Convenience wrapper returning factors indexed by the starting lag."""

    table = factor_table(triangle)
    if table.empty:
        return pd.Series(dtype=float, name="factor")
    return pd.Series(table["factor"].to_numpy(), index=table["lag_from"].to_numpy(), name="factor")


def _future_factor(factors: pd.Series, latest_lag: int) -> tuple[float, bool]:
    """Product of factors strictly after ``latest_lag``."""

    relevant = factors[factors.index >= latest_lag]
    if relevant.empty:
        return 1.0, False
    product = float(np.prod(relevant.to_numpy()))
    if not np.isfinite(product) or product <= 0:
        return 1.0, True
    return product, False


def estimate_ultimates(
    portfolio: Portfolio,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
) -> pd.DataFrame:
    """Estimate ultimate losses by accident year.

    ``chainladder`` projects the latest cumulative paid loss with the selected
    age-to-age factors.  If the projection is unavailable, the latest incurred
    loss (or paid loss, according to ``fallback``) is used.  ``incurred`` and
    ``paid`` are available as direct alternatives for sensitivity analysis.
    """

    if method not in ("chainladder", "incurred", "paid"):
        raise ValueError(f"Unknown ultimate method {method!r}")
    if fallback not in ("incurred", "paid"):
        raise ValueError(f"Unknown fallback {fallback!r}")

    paid_triangle = portfolio.triangle("paid")
    factors = age_to_age_factors(paid_triangle)
    latest_paid = portfolio.latest_diagonal("paid").set_index("origin_year")
    latest_incurred = portfolio.latest_diagonal("incurred").set_index("origin_year")
    premium = portfolio.premium

    rows: list[dict[str, object]] = []
    for origin in portfolio.origins:
        p = latest_paid.loc[origin]
        i = latest_incurred.loc[origin]
        paid_value = float(p["latest_value"]) if pd.notna(p["latest_value"]) else np.nan
        paid_lag = int(p["latest_lag"]) if pd.notna(p["latest_lag"]) else None
        incurred_value = float(i["latest_value"]) if pd.notna(i["latest_value"]) else np.nan
        incurred_lag = int(i["latest_lag"]) if pd.notna(i["latest_lag"]) else None

        ultimate = np.nan
        used = "missing"
        future_factor = 1.0
        factor_fallback = False

        if method == "incurred" and np.isfinite(incurred_value):
            ultimate = incurred_value
            used = "incurred"
        elif method == "paid" and np.isfinite(paid_value):
            ultimate = paid_value
            used = "paid"
        elif method == "chainladder" and np.isfinite(paid_value) and paid_lag is not None:
            future_factor, factor_fallback = _future_factor(factors, paid_lag)
            projected = paid_value * future_factor
            if np.isfinite(projected) and projected > 0:
                ultimate = projected
                used = "chainladder"
            else:
                factor_fallback = True

        if not np.isfinite(ultimate):
            if fallback == "incurred" and np.isfinite(incurred_value):
                ultimate = incurred_value
                used = "incurred_fallback"
            elif fallback == "paid" and np.isfinite(paid_value):
                ultimate = paid_value
                used = "paid_fallback"
            elif np.isfinite(incurred_value):
                ultimate = incurred_value
                used = "incurred_fallback"
            elif np.isfinite(paid_value):
                ultimate = paid_value
                used = "paid_fallback"
            else:
                ultimate = 0.0
                used = "missing"

        premium_value = float(premium.get(origin, np.nan))
        rows.append(
            {
                "origin_year": int(origin),
                "premium": premium_value,
                "premium_missing": not np.isfinite(premium_value),
                "latest_paid": paid_value,
                "latest_paid_lag": paid_lag,
                "latest_incurred": incurred_value,
                "latest_incurred_lag": incurred_lag,
                "cl_ultimate": paid_value * future_factor if used == "chainladder" else np.nan,
                "ultimate": float(ultimate),
                "method": used,
                "future_factor": float(future_factor),
                "factor_fallback": bool(factor_fallback),
            }
        )

    result = pd.DataFrame(rows).set_index("origin_year")
    result.index.name = "origin_year"
    return result


def project_emergence(portfolio: Portfolio, ultimates: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attribute each ultimate loss to development lags.

    Observed increments are used up to the latest diagonal.  For chain-ladder
    ultimates, the remaining IBNR is spread with the selected development
    pattern.  For fallback ultimates, the residual is placed at the latest
    incurred lag.  Each row sums to the estimated ultimate, so summing the
    table over accident years gives the total ultimate loss by development lag.
    """

    if ultimates is None:
        ultimates = estimate_ultimates(portfolio)
    factors = age_to_age_factors(portfolio.triangle("paid"))
    paid = portfolio.triangle("paid")
    lags = list(portfolio.lags)
    emergence = pd.DataFrame(0.0, index=portfolio.origins, columns=portfolio.lags)
    emergence.index.name = "origin_year"
    emergence.columns.name = "development_lag"

    for origin in portfolio.origins:
        values = paid.loc[origin].to_numpy(dtype=float)
        # Carry forward observed cumulative values; before the first observation
        # the cumulative paid loss is treated as zero.
        filled = np.zeros_like(values)
        last = 0.0
        started = False
        for pos, value in enumerate(values):
            if np.isfinite(value):
                last = value
                started = True
            filled[pos] = last if started else 0.0

        increments = np.zeros_like(values)
        increments[0] = filled[0]
        increments[1:] = filled[1:] - filled[:-1]

        row = ultimates.loc[origin]
        if row["method"] != "chainladder":
            # Keep observed paid increments, then place the residual at the
            # latest incurred observation (or at the final lag).
            target_lag = row["latest_incurred_lag"]
            if not pd.notna(target_lag):
                target_lag = lags[-1]
            target_pos = lags.index(int(target_lag))
            residual = float(row["ultimate"] - filled[-1])
            increments[target_pos] += residual
        else:
            latest_pos = lags.index(int(row["latest_paid_lag"]))
            projected = filled.copy()
            cumulative = float(row["latest_paid"])
            for pos in range(latest_pos + 1, len(lags)):
                lag_from = int(lags[pos - 1])
                cumulative *= float(factors.get(lag_from, 1.0))
                projected[pos] = cumulative
            increments[latest_pos + 1 :] = projected[latest_pos + 1 :] - projected[latest_pos:-1]
            # Force exact reconciliation in case of rounding.
            increments[-1] += float(row["ultimate"] - projected[-1])

        # The final adjustment above also handles fallback rows with no paid data.
        increments[-1] += float(row["ultimate"] - increments.sum())
        emergence.loc[origin] = increments

    return emergence


def development_analysis(
    portfolio: Portfolio,
    threshold: float = DEFAULT_LATE_DEVELOPMENT_THRESHOLD,
) -> dict[str, object]:
    """Compare the initial incurred level with later reserve development.

    The reference point is the first observed incurred loss at or after 36
    months (falling back to 24 months, then to the first observation).  A
    portfolio is flagged for adverse late development when the premium-weighted
    ratio of latest incurred to reference incurred exceeds ``1 + threshold``.
    """

    incurred = portfolio.triangle("incurred")
    premium = portfolio.premium
    rows: list[dict[str, object]] = []

    for origin in portfolio.origins:
        row = incurred.loc[origin].dropna()
        if row.empty:
            rows.append(
                {
                    "origin_year": int(origin),
                    "premium": float(premium.get(origin, np.nan)),
                    "initial_lag": None,
                    "initial_incurred": np.nan,
                    "reference_lag": None,
                    "reference_incurred": np.nan,
                    "latest_lag": None,
                    "latest_incurred": np.nan,
                    "late_factor": np.nan,
                    "late_change": np.nan,
                    "initial_loss_ratio": np.nan,
                    "latest_loss_ratio": np.nan,
                    "adverse": False,
                }
            )
            continue

        initial_lag = int(row.index[0])
        initial_incurred = float(row.iloc[0])
        reference_lags = [lag for lag in row.index if lag >= 36]
        reference_lag = int(reference_lags[0]) if reference_lags else int(row.index[0])
        if reference_lag == initial_lag:
            lags_24 = [lag for lag in row.index if lag >= 24]
            if lags_24:
                reference_lag = int(lags_24[0])
        reference_incurred = float(row.loc[reference_lag])
        latest_lag = int(row.index[-1])
        latest_incurred = float(row.iloc[-1])
        late_factor = latest_incurred / reference_incurred if reference_incurred != 0 else np.nan
        p = float(premium.get(origin, np.nan))
        rows.append(
            {
                "origin_year": int(origin),
                "premium": p,
                "initial_lag": initial_lag,
                "initial_incurred": initial_incurred,
                "reference_lag": reference_lag,
                "reference_incurred": reference_incurred,
                "latest_lag": latest_lag,
                "latest_incurred": latest_incurred,
                "late_factor": late_factor,
                "late_change": latest_incurred - reference_incurred,
                "initial_loss_ratio": initial_incurred / p if p else np.nan,
                "latest_loss_ratio": latest_incurred / p if p else np.nan,
                "adverse": bool(np.isfinite(late_factor) and late_factor > 1 + threshold),
            }
        )

    table = pd.DataFrame(rows).set_index("origin_year")
    valid = table.dropna(subset=["reference_incurred", "latest_incurred", "premium"])
    total_premium = float(valid["premium"].sum())
    weighted_initial_lr = (
        float(valid["initial_incurred"].sum() / total_premium) if total_premium else np.nan
    )
    weighted_latest_lr = float(valid["latest_incurred"].sum() / total_premium) if total_premium else np.nan
    weighted_late_factor = (
        float(valid["latest_incurred"].sum() / valid["reference_incurred"].sum())
        if valid["reference_incurred"].sum()
        else np.nan
    )
    adverse = valid[valid["adverse"]]
    adverse_premium_share = (
        float(adverse["premium"].sum() / total_premium) if total_premium else 0.0
    )
    late_development = bool(np.isfinite(weighted_late_factor) and weighted_late_factor > 1 + threshold)

    if late_development and weighted_initial_lr > 1:
        diagnosis = "both_initial_and_late"
    elif late_development:
        diagnosis = "late_development"
    elif np.isfinite(weighted_initial_lr) and weighted_initial_lr > 1:
        diagnosis = "initial_level"
    else:
        diagnosis = "no_major_development_issue"

    return {
        "table": table,
        "threshold": float(threshold),
        "total_premium": total_premium,
        "weighted_initial_loss_ratio": weighted_initial_lr,
        "weighted_latest_loss_ratio": weighted_latest_lr,
        "weighted_late_factor": weighted_late_factor,
        "n_adverse_years": int(len(adverse)),
        "adverse_premium_share": adverse_premium_share,
        "late_development": late_development,
        "diagnosis": diagnosis,
    }


def truncate_triangle(triangle: pd.DataFrame, cutoff_year: int) -> pd.DataFrame:
    """Keep only cells whose calendar year is at or before ``cutoff_year``."""

    calendar = pd.DataFrame(
        {
            lag: [int(origin) + int(lag) // 12 - 1 for origin in triangle.index]
            for lag in triangle.columns
        },
        index=triangle.index,
    )
    return triangle.where(calendar <= int(cutoff_year))


def truncate_portfolio(portfolio: Portfolio, cutoff_year: int) -> Portfolio:
    """Return a portfolio containing only data observed up to a calendar year."""

    data = portfolio.data.copy()
    calendar = data["origin_year"] + data["development_lag"] // 12 - 1
    data = data[calendar <= int(cutoff_year)].copy()
    if data.empty:
        raise ValueError(f"No data at or before cutoff year {cutoff_year}")
    origins = pd.Index(sorted(data["origin_year"].unique()), name="origin_year")
    lags = pd.Index(sorted(data["development_lag"].unique()), name="development_lag")
    return Portfolio(ref=portfolio.ref, data=data, origins=origins, lags=lags)


def backtest(portfolio: Portfolio, cutoff_year: int, fallback: FallbackMethod = "incurred") -> dict[str, object]:
    """Project ultimates from a truncated triangle and compare them with actuals.

    The model is fitted on the triangle truncated at ``cutoff_year``.  The
    actual outcome is the latest cumulative paid loss observed in the full
    triangle (with incurred as fallback).  Positive errors mean that the model
    over-estimated the ultimate (over-reserving); negative errors mean that it
    under-estimated it (under-reserving).
    """

    cutoff_year = int(cutoff_year)
    valuation_year = portfolio.valuation_year()
    if cutoff_year >= valuation_year:
        raise ValueError(f"cutoff_year must be before the valuation year {valuation_year}")

    truncated = truncate_portfolio(portfolio, cutoff_year)
    predicted = estimate_ultimates(truncated, method="chainladder", fallback=fallback)
    actual = estimate_ultimates(portfolio, method="paid", fallback="incurred")
    factors = factor_table(truncated.triangle("paid"))

    rows: list[dict[str, object]] = []
    for origin in predicted.index:
        if origin not in actual.index:
            continue
        pred = predicted.loc[origin]
        act = actual.loc[origin]
        actual_value = float(act["ultimate"])
        predicted_value = float(pred["ultimate"])
        error = predicted_value - actual_value
        relative = error / actual_value if actual_value != 0 else np.nan
        rows.append(
            {
                "origin_year": int(origin),
                "predicted_ultimate": predicted_value,
                "actual_ultimate": actual_value,
                "error": float(error),
                "relative_error": float(relative) if np.isfinite(relative) else np.nan,
                "predicted_method": pred["method"],
                "latest_paid_at_cutoff": float(pred["latest_paid"]) if pd.notna(pred["latest_paid"]) else np.nan,
                "latest_paid_lag_at_cutoff": pred["latest_paid_lag"],
            }
        )

    table = pd.DataFrame(rows).set_index("origin_year")
    finite = table.dropna(subset=["relative_error"])
    total_predicted = float(table["predicted_ultimate"].sum())
    total_actual = float(table["actual_ultimate"].sum())
    return {
        "cutoff_year": cutoff_year,
        "valuation_year": valuation_year,
        "table": table,
        "factors": factors,
        "n_origins": int(len(table)),
        "total_predicted": total_predicted,
        "total_actual": total_actual,
        "aggregate_error": total_predicted - total_actual,
        "aggregate_relative_error": (total_predicted - total_actual) / total_actual if total_actual else np.nan,
        "mean_absolute_relative_error": float(finite["relative_error"].abs().mean()) if not finite.empty else np.nan,
        "median_relative_error": float(finite["relative_error"].median()) if not finite.empty else np.nan,
        "under_reserved_years": int((table["error"] < 0).sum()),
        "over_reserved_years": int((table["error"] > 0).sum()),
        "fallback_years": int((~table["predicted_method"].isin(["chainladder"])).sum()),
    }
