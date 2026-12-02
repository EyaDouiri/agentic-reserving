"""Deterministic diagnostics used before interpreting a ratio.

``data_quality`` lists anomalies that make a loss ratio meaningless or fragile
(negative or missing premiums, negative losses, recoveries, paid above
incurred, outlying link ratios, thin volume).  A negative or absurd S/P is
first a data question, then an actuarial one.

``trend_analysis`` separates the two classic stories behind a deteriorating
result: premiums that fell (volume) versus a loss ratio that rose
(profitability).  The decomposition is exact::

    R = P x (1 - e - LR)
    R1 - R0 = (P1 - P0) x (1 - e - LR0)   # premium / volume effect
            - P1 x (LR1 - LR0)            # loss-ratio effect
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import Portfolio
from src.engine.kpis import EXPENSE_RATIO_HYPOTHESIS, decompose_change, kpi_table
from src.engine.reserving import FallbackMethod, UltimateMethod, factor_table

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}
LINK_RATIO_OUTLIER = 1.5          # individual ratio vs volume factor, multiplicative
INCURRED_RELEASE = 0.10           # incurred decrease between two lags
THIN_PREMIUM = 5_000.0            # k USD over all accident years
LOSS_RATIO_RANGE = (0.0, 3.0)


def _cell(origin: object, lag: object, value: float) -> dict[str, object]:
    return {"origin_year": int(origin), "development_lag": int(lag), "value": float(value)}


def data_quality(portfolio: Portfolio, expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS) -> dict[str, object]:
    """Return anomaly flags ordered by severity, with affected cells."""

    flags: list[dict[str, object]] = []

    def flag(code: str, severity: str, message: str, examples: list[dict[str, object]] | None = None, count: int | None = None) -> None:
        examples = examples or []
        flags.append(
            {
                "code": code,
                "severity": severity,
                "message": message,
                "count": int(count if count is not None else len(examples)),
                "examples": examples[:6],
            }
        )

    premium = portfolio.premium
    bad_premium = premium[~(premium > 0)]
    if len(bad_premium):
        flag(
            "non_positive_premium",
            "critical",
            "Primes acquises nulles, négatives ou absentes : le S/P de ces années n'a pas de sens.",
            [{"origin_year": int(o), "value": None if pd.isna(v) else float(v)} for o, v in bad_premium.items()],
        )

    paid = portfolio.triangle("paid")
    incurred = portfolio.triangle("incurred")
    for measure, triangle in (("paid", paid), ("incurred", incurred)):
        negative = [_cell(o, l, triangle.loc[o, l]) for o in triangle.index for l in triangle.columns if triangle.loc[o, l] < 0]
        if negative:
            label = "payés" if measure == "paid" else "encourus"
            flag(
                f"negative_cumulative_{measure}",
                "critical",
                f"Montants cumulés {label} négatifs : recours/subrogations supérieurs aux paiements ou erreur de saisie.",
                negative,
            )

    decreasing_paid = []
    for origin in paid.index:
        row = paid.loc[origin].dropna()
        for (lag_a, a), (lag_b, b) in zip(row.items(), list(row.items())[1:]):
            if b < a - 1e-9:
                decreasing_paid.append({**_cell(origin, lag_b, b - a)})
    if decreasing_paid:
        flag(
            "negative_paid_increment",
            "warning",
            "Payés cumulés en baisse d'un délai à l'autre (recours, sauvetages ou corrections).",
            decreasing_paid,
        )

    above = []
    for origin in paid.index:
        for lag in paid.columns:
            p, i = paid.loc[origin, lag], incurred.loc[origin, lag]
            if pd.notna(p) and pd.notna(i) and p > i * 1.005 + 1:
                above.append(_cell(origin, lag, p - i))
    if above:
        flag(
            "paid_above_incurred",
            "warning",
            "Payé supérieur à l'encouru : provisions dossier négatives, incohérence de gestion ou de saisie.",
            above,
        )

    releases = []
    for origin in incurred.index:
        row = incurred.loc[origin].dropna()
        for (lag_a, a), (lag_b, b) in zip(row.items(), list(row.items())[1:]):
            if a > 0 and b < a * (1 - INCURRED_RELEASE):
                releases.append(_cell(origin, lag_b, (b - a) / a))
    if releases:
        flag(
            "incurred_release",
            "info",
            "Baisse marquée de l'encouru (> 10 %) : reprises de provisions dossier (bonis).",
            releases,
        )

    table = factor_table(paid)
    outliers = []
    for _, factor_row in table.iterrows():
        lag_from, lag_to, factor = int(factor_row["lag_from"]), int(factor_row["lag_to"]), float(factor_row["factor"])
        if factor <= 0:
            continue
        for origin in paid.index:
            a, b = paid.loc[origin, lag_from], paid.loc[origin, lag_to]
            if pd.isna(a) or pd.isna(b) or a <= 0 or b <= 0:
                continue
            ratio = b / a
            if ratio > factor * LINK_RATIO_OUTLIER or ratio < factor / LINK_RATIO_OUTLIER:
                outliers.append(
                    {"origin_year": int(origin), "development_lag": lag_from, "value": float(ratio), "factor": factor}
                )
    if outliers:
        flag(
            "link_ratio_outlier",
            "warning",
            "Coefficients individuels très éloignés du facteur moyen : facteurs instables, projection fragile.",
            outliers,
        )

    total_premium = float(premium.fillna(0).sum())
    if total_premium < THIN_PREMIUM:
        flag(
            "thin_volume",
            "warning",
            "Volume de primes faible : quelques sinistres suffisent à faire varier fortement les ratios.",
            [{"total_premium": total_premium}],
            count=1,
        )

    kpis = kpi_table(portfolio, expense_ratio=expense_ratio)
    low, high = LOSS_RATIO_RANGE
    odd = kpis[(kpis["loss_ratio"] < low) | (kpis["loss_ratio"] > high)]
    if len(odd):
        flag(
            "loss_ratio_out_of_range",
            "warning",
            f"S/P ultime hors de l'intervalle [{low:g} ; {high:g}] pour certaines années.",
            [{"origin_year": int(o), "value": float(v)} for o, v in odd["loss_ratio"].items()],
        )
    total_ultimate = float(kpis["ultimate"].sum())
    negative_ultimate = kpis[kpis["ultimate"] < 0]
    if total_ultimate < 0 or len(negative_ultimate):
        flag(
            "negative_ultimate",
            "critical",
            "Charge ultime négative : le S/P est négatif parce que les montants de sinistres le sont, pas parce que le portefeuille est rentable.",
            [{"origin_year": int(o), "value": float(v)} for o, v in negative_ultimate["ultimate"].items()],
        )

    observed = int(paid.notna().sum().sum())
    expected_cells = sum(
        1
        for origin in paid.index
        for lag in paid.columns
        if int(origin) + int(lag) // 12 - 1 <= portfolio.valuation_year()
    )
    if observed < expected_cells:
        flag(
            "missing_cells",
            "info",
            "Cellules manquantes dans le triangle supérieur des payés.",
            count=expected_cells - observed,
        )

    flags.sort(key=lambda item: SEVERITY_ORDER[item["severity"]])
    n_critical = sum(1 for item in flags if item["severity"] == "critical")
    n_warning = sum(1 for item in flags if item["severity"] == "warning")
    return {
        "flags": flags,
        "n_flags": len(flags),
        "n_critical": n_critical,
        "n_warning": n_warning,
        "reliable": n_critical == 0,
        "status": "critical" if n_critical else "warning" if n_warning else "ok",
        "total_premium": total_premium,
        "total_ultimate": total_ultimate,
        "observed_paid_cells": observed,
    }


def _slope(years: list[int], values: list[float]) -> float:
    points = [(x, y) for x, y in zip(years, values) if np.isfinite(y)]
    if len(points) < 2:
        return np.nan
    x = np.array([p[0] for p in points], dtype=float)
    y = np.array([p[1] for p in points], dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def trend_analysis(
    portfolio: Portfolio,
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
) -> dict[str, object]:
    """Premium and loss-ratio trends by accident year, with an exact decomposition."""

    table = kpi_table(portfolio, expense_ratio=expense_ratio, method=method, fallback=fallback)
    table = table[table["premium"].fillna(0) > 0]
    if len(table) < 2:
        raise ValueError("At least two accident years with positive premium are required")

    years = [int(x) for x in table.index]
    rows = []
    previous = None
    for year, row in table.iterrows():
        rows.append(
            {
                "origin_year": int(year),
                "premium": float(row["premium"]),
                "ultimate_losses": float(row["ultimate"]),
                "loss_ratio": float(row["loss_ratio"]),
                "technical_result": float(row["technical_result"]),
                "premium_change": None if previous is None else float(row["premium"] / previous["premium"] - 1),
                "loss_ratio_change": None if previous is None else float(row["loss_ratio"] - previous["loss_ratio"]),
            }
        )
        previous = row

    first, last = table.iloc[0], table.iloc[-1]
    best_year = int(table["technical_result"].idxmax())
    worst_year = int(table["technical_result"].idxmin())
    first_last = decompose_change(first, last, expense_ratio)
    best_worst = decompose_change(table.loc[best_year], table.loc[worst_year], expense_ratio)

    premium_slope = _slope(years, table["premium"].tolist())
    lr_slope = _slope(years, table["loss_ratio"].tolist())
    premium_change = float(last["premium"] / first["premium"] - 1)
    lr_change = float(last["loss_ratio"] - first["loss_ratio"])
    breakeven = 1.0 - expense_ratio
    return {
        "rows": rows,
        "first_year": years[0],
        "last_year": years[-1],
        "best_year": best_year,
        "worst_year": worst_year,
        "premium_first": float(first["premium"]),
        "premium_last": float(last["premium"]),
        "premium_change_first_to_last": premium_change,
        "premium_trend": "decreasing" if premium_slope < 0 else "increasing",
        "premium_slope_per_year": premium_slope,
        "loss_ratio_first": float(first["loss_ratio"]),
        "loss_ratio_last": float(last["loss_ratio"]),
        "loss_ratio_change_first_to_last": lr_change,
        "loss_ratio_trend": "increasing" if lr_slope > 0 else "decreasing",
        "loss_ratio_slope_per_year": lr_slope,
        "breakeven_loss_ratio": breakeven,
        "years_above_breakeven": int((table["loss_ratio"] > breakeven).sum()),
        "n_years": len(years),
        "decomposition_first_to_last": first_last,
        "decomposition_best_to_worst": {"from_year": best_year, "to_year": worst_year, **best_worst},
        "expense_ratio_hypothesis": float(expense_ratio),
        "definition": (
            "R = P x (1 - frais - S/P). Effet primes = (P1 - P0) x (1 - frais - S/P0); "
            "effet sinistralité = -P1 x (S/P1 - S/P0). La somme égale la variation du résultat."
        ),
    }
