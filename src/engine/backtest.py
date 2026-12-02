"""Retrospective testing of reserving methods.

A backtest answers: *with the information available at a past date, what would
the method have said, and how does it compare with what was observed since?*

The triangle is truncated at a calendar ``cutoff_year``; the method is re-run on
the truncated data only.  Two like-for-like comparisons are then made:

1. **Actual vs expected emergence (AvE).**  From the cutoff to the current
   valuation each accident year moves from lag ``l_c`` to lag ``l_v``.  The
   method's paid pattern (fitted at the cutoff) gives the expected paid at
   ``l_v``::

       expected_v = paid_c + (U_c - paid_c) * (g(l_v) - g(l_c)) / (1 - g(l_c))

   where ``U_c`` is the ultimate estimated at the cutoff and ``g`` the share of
   the ultimate paid at each lag.  For chain-ladder this reduces to
   ``paid_c * g(l_v) / g(l_c)``.  The observed paid at ``l_v`` is the actual.
   Paid losses are compared with paid losses at the same maturity.

2. **Ultimate drift.**  The ultimate estimated at the cutoff is compared with
   the ultimate the same method estimates today.  A reliable method has
   ultimates that move little, and not always in the same direction, as data
   emerges.

The former backtest compared a projected *ultimate* with the latest *paid*
amount, which mixes two maturities and over-states the error by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import Portfolio
from src.engine.methods import REFERENCE_METHOD, available_methods, percent_developed, run_method
from src.engine.reserving import truncate_portfolio

STABLE_DRIFT = 0.02


def _pattern_value(pattern: pd.Series, lag: int) -> float:
    if lag in pattern.index:
        return float(pattern.loc[lag])
    return 1.0 if lag > int(pattern.index.max()) else float(pattern.iloc[0])


def backtest_method(portfolio: Portfolio, cutoff_year: int, method: str = REFERENCE_METHOD) -> dict[str, object]:
    """Backtest one method at one cutoff (see module docstring)."""

    cutoff_year = int(cutoff_year)
    valuation_year = portfolio.valuation_year()
    if cutoff_year >= valuation_year:
        raise ValueError(f"cutoff_year must be before the valuation year {valuation_year}")

    truncated = truncate_portfolio(portfolio, cutoff_year)
    if len(truncated.origins) < 2 or len(truncated.lags) < 2:
        raise ValueError(f"Not enough data at cutoff {cutoff_year} for a backtest")

    at_cutoff = run_method(method, truncated)
    today = run_method(method, portfolio)
    pattern = percent_developed(truncated.triangle("paid"))
    paid_full = portfolio.latest_diagonal("paid").set_index("origin_year")

    rows = []
    for origin, row in at_cutoff.iterrows():
        paid_c = row["latest_paid"]
        lag_c = row["latest_paid_lag"]
        if pd.isna(paid_c) or pd.isna(lag_c) or origin not in paid_full.index:
            continue
        full = paid_full.loc[origin]
        if pd.isna(full["latest_value"]) or pd.isna(full["latest_lag"]):
            continue
        lag_c, lag_v = int(lag_c), int(full["latest_lag"])
        if lag_v <= lag_c:
            continue
        g_c = _pattern_value(pattern, lag_c)
        g_v = _pattern_value(pattern, lag_v)
        ultimate_c = float(row["ultimate"])
        if g_c < 1.0:
            expected_v = float(paid_c) + (ultimate_c - float(paid_c)) * (g_v - g_c) / (1.0 - g_c)
        else:
            expected_v = float(paid_c)
        actual_v = float(full["latest_value"])
        expected_emergence = expected_v - float(paid_c)
        actual_emergence = actual_v - float(paid_c)
        ultimate_v = float(today.loc[origin, "ultimate"])
        rows.append(
            {
                "origin_year": int(origin),
                "lag_at_cutoff": lag_c,
                "lag_at_valuation": lag_v,
                "paid_at_cutoff": float(paid_c),
                "expected_paid": expected_v,
                "actual_paid": actual_v,
                "expected_emergence": expected_emergence,
                "actual_emergence": actual_emergence,
                "emergence_error": actual_emergence - expected_emergence,
                "ultimate_at_cutoff": ultimate_c,
                "ultimate_today": ultimate_v,
                "ultimate_drift": ultimate_v - ultimate_c,
                "relative_drift": (ultimate_v - ultimate_c) / ultimate_c if ultimate_c else np.nan,
                "fallback_at_cutoff": bool(row["fallback"]),
            }
        )

    if not rows:
        raise ValueError(f"No accident year developed between {cutoff_year} and {valuation_year}")

    table = pd.DataFrame(rows).set_index("origin_year")
    expected = float(table["expected_emergence"].sum())
    actual = float(table["actual_emergence"].sum())
    ult_c = float(table["ultimate_at_cutoff"].sum())
    ult_v = float(table["ultimate_today"].sum())
    relative = table["relative_drift"].replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "method": method,
        "cutoff_year": cutoff_year,
        "valuation_year": valuation_year,
        "n_diagonals": valuation_year - cutoff_year,
        "n_origins": int(len(table)),
        "table": table,
        "expected_emergence": expected,
        "actual_emergence": actual,
        "emergence_error": actual - expected,
        "ave_ratio": actual / expected if expected else np.nan,
        "ultimate_at_cutoff": ult_c,
        "ultimate_today": ult_v,
        "ultimate_drift": ult_v - ult_c,
        "relative_drift": (ult_v - ult_c) / ult_c if ult_c else np.nan,
        "mean_abs_relative_drift": float(relative.abs().mean()) if not relative.empty else np.nan,
        "adverse_years": int((table["ultimate_drift"] > 0).sum()),
        "favourable_years": int((table["ultimate_drift"] < 0).sum()),
        "fallback_years": int(table["fallback_at_cutoff"].sum()),
    }


def default_cutoffs(portfolio: Portfolio, n_cutoffs: int = 3) -> list[int]:
    valuation = portfolio.valuation_year()
    first_origin = int(portfolio.origins.min())
    cutoffs = [valuation - k for k in range(1, n_cutoffs + 1) if valuation - k >= first_origin + 2]
    return cutoffs


def rolling_backtest(
    portfolio: Portfolio,
    methods: list[str] | None = None,
    cutoffs: list[int] | None = None,
) -> dict[str, object]:
    """Backtest several methods at several cutoffs and rank them.

    Ranking criterion: mean absolute relative drift of the aggregate ultimate
    across cutoffs (lower is better).  The signed mean is reported as the bias:
    a positive bias means the method's ultimates kept increasing as data
    emerged, i.e. it under-estimated.
    """

    names = methods or [spec.name for spec in available_methods()]
    cutoffs = cutoffs or default_cutoffs(portfolio)
    if not cutoffs:
        raise ValueError("Triangle too short for a rolling backtest")

    results = []
    errors: dict[str, str] = {}
    details: dict[str, dict[str, object]] = {}
    for name in names:
        for cutoff in cutoffs:
            try:
                result = backtest_method(portfolio, cutoff, name)
            except Exception as exc:
                errors[f"{name}@{cutoff}"] = f"{type(exc).__name__}: {exc}"
                continue
            details[f"{name}@{cutoff}"] = result
            results.append({key: value for key, value in result.items() if key != "table"})

    if not results:
        raise ValueError(f"No backtest could be computed: {errors}")

    frame = pd.DataFrame(results)
    ranking = []
    for name, group in frame.groupby("method", sort=False):
        drift = group["relative_drift"].astype(float)
        emergence_relative = (group["emergence_error"] / group["expected_emergence"].where(group["expected_emergence"] != 0)).astype(float)
        bias = float(drift.mean())
        if bias > STABLE_DRIFT:
            direction = "under_estimation"
        elif bias < -STABLE_DRIFT:
            direction = "over_estimation"
        else:
            direction = "stable"
        ranking.append(
            {
                "method": name,
                "n_cutoffs": int(len(group)),
                "mean_abs_relative_drift": float(drift.abs().mean()),
                "bias": bias,
                "direction": direction,
                "mean_ave_ratio": float(group["ave_ratio"].astype(float).mean()),
                "mean_abs_emergence_error_relative": float(emergence_relative.abs().mean()),
            }
        )
    ranking.sort(key=lambda row: (np.nan_to_num(row["mean_abs_relative_drift"], nan=np.inf)))
    for index, row in enumerate(ranking, start=1):
        row["rank"] = index

    reference = next((row for row in ranking if row["method"] == REFERENCE_METHOD), None)
    detail_key = f"{REFERENCE_METHOD}@{min(cutoffs)}"  # longest emergence window
    detail = details.get(detail_key) or next(iter(details.values()))
    return {
        "cutoffs": sorted(cutoffs),
        "valuation_year": portfolio.valuation_year(),
        "methods": names,
        "results": results,
        "ranking": ranking,
        "best_method": ranking[0]["method"],
        "reference_method": REFERENCE_METHOD,
        "reference": reference,
        "detail": {
            "method": detail["method"],
            "cutoff_year": detail["cutoff_year"],
            "rows": detail["table"].reset_index().to_dict(orient="records"),
        },
        "errors": errors,
        "criterion": "Moyenne de |dérive relative de l'ultime| entre la coupure et aujourd'hui (plus bas = plus stable).",
    }
