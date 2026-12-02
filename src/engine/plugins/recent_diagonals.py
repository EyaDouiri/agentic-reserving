"""Example plugin: chain-ladder on the most recent calendar diagonals.

Actuaries often restrict the factor estimation to recent calendar years when
the payment pattern has changed (claims handling, mix, legislation).  This
module shows how a team adds such a variant without touching the engine: the
method is registered here and becomes available everywhere (dashboard, agent
tool ``method_sensitivity``, rolling backtest).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import Portfolio
from src.engine.methods import cumulative_development, register_method

N_DIAGONALS = 5


def recent_factors(triangle: pd.DataFrame, n_diagonals: int = N_DIAGONALS) -> pd.Series:
    """Volume-weighted factors using only the last ``n_diagonals`` calendar years."""

    origins = np.array(triangle.index, dtype=int)
    lags = list(triangle.columns)
    calendar = {
        (origin, lag): int(origin) + int(lag) // 12 - 1 for origin in origins for lag in lags
    }
    observed = [calendar[(o, l)] for o in origins for l in lags if pd.notna(triangle.loc[o, l])]
    if not observed:
        return pd.Series(dtype=float)
    last_calendar = max(observed)
    factors = {}
    for lag_from, lag_to in zip(lags, lags[1:]):
        numerator = denominator = 0.0
        for origin in origins:
            a, b = triangle.loc[origin, lag_from], triangle.loc[origin, lag_to]
            if pd.isna(a) or pd.isna(b):
                continue
            if calendar[(origin, lag_to)] <= last_calendar - n_diagonals:
                continue
            numerator += float(b)
            denominator += float(a)
        factor = numerator / denominator if denominator > 0 else 1.0
        factors[int(lag_from)] = factor if np.isfinite(factor) and factor > 0 else 1.0
    return pd.Series(factors)


@register_method(
    "chainladder_paid_recent",
    label=f"Chain-ladder payé ({N_DIAGONALS} dernières diagonales)",
    description=(
        "Facteurs estimés sur les cinq dernières années calendaires seulement. "
        "Exemple de méthode ajoutée par l'équipe via src/engine/plugins/."
    ),
    family="développement",
)
def chainladder_paid_recent(portfolio: Portfolio) -> pd.Series:
    triangle = portfolio.triangle("paid")
    cdf = cumulative_development(triangle, recent_factors(triangle))
    latest = portfolio.latest_diagonal("paid").set_index("origin_year")
    ultimates = {}
    for origin, row in latest.iterrows():
        if pd.isna(row["latest_value"]) or pd.isna(row["latest_lag"]):
            ultimates[int(origin)] = np.nan
        else:
            ultimates[int(origin)] = float(row["latest_value"]) * float(cdf.get(int(row["latest_lag"]), 1.0))
    return pd.Series(ultimates, name="ultimate")
