"""Comparison of a portfolio with its line-of-business peer group."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src.data import Portfolio, available_portfolios, select_portfolio
from src.engine.kpis import EXPENSE_RATIO_HYPOTHESIS, portfolio_kpis
from src.engine.reserving import FallbackMethod, UltimateMethod

MARKET_METRICS = {
    "loss_ratio": "lower_is_better",
    "combined_ratio": "lower_is_better",
    "technical_margin": "higher_is_better",
    "technical_result": "higher_is_better",
    "premium": "neutral",
    "ultimate_losses": "neutral",
    "expenses": "neutral",
}


@lru_cache(maxsize=64)
def _market_table(
    lob: str,
    year: int | None,
    expense_ratio: float,
    method: UltimateMethod,
    fallback: FallbackMethod,
    min_origins: int,
) -> pd.DataFrame:
    universe = available_portfolios()
    universe = universe[(universe["lob"] == lob) & (universe["n_origins"] >= min_origins)]
    rows = []
    for insurer in universe["insurer"]:
        try:
            portfolio = select_portfolio(insurer, lob)
            kpis = portfolio_kpis(
                portfolio,
                year=year,
                expense_ratio=expense_ratio,
                method=method,
                fallback=fallback,
            )
        except (ValueError, KeyError):
            continue
        rows.append(
            {
                "insurer": insurer,
                "loss_ratio": kpis["loss_ratio"],
                "combined_ratio": kpis["combined_ratio"],
                "technical_margin": kpis["technical_margin"],
                "technical_result": kpis["technical_result"],
                "premium": kpis["premium"],
                "ultimate_losses": kpis["ultimate_losses"],
                "expenses": kpis["expenses"],
            }
        )
    return pd.DataFrame(rows)


def compare_to_market(
    portfolio: Portfolio,
    metric: str,
    year: int | None = None,
    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS,
    method: UltimateMethod = "chainladder",
    fallback: FallbackMethod = "incurred",
    min_origins: int = 5,
) -> dict[str, object]:
    """Compare one metric with the median and quartiles of same-LOB peers.

    Peers are other insurers in the same line of business.  The target insurer
    is excluded.  For readability the comparison is therefore a market
    benchmark, not a statistical test.
    """

    if metric not in MARKET_METRICS:
        raise ValueError(f"Unknown metric {metric!r}; expected one of {sorted(MARKET_METRICS)}")

    target = portfolio_kpis(
        portfolio, year=year, expense_ratio=expense_ratio, method=method, fallback=fallback
    )
    market = _market_table(
        portfolio.ref.lob,
        int(year) if year is not None else None,
        float(expense_ratio),
        method,
        fallback,
        int(min_origins),
    )
    peers = market[market["insurer"] != portfolio.ref.insurer]
    values = pd.to_numeric(peers[metric], errors="coerce").dropna()
    if len(values) < 3:
        raise ValueError(
            f"Not enough peers for LOB {portfolio.ref.lob!r} and metric {metric!r} "
            f"({len(values)} observations)"
        )

    target_value = float(target[metric]) if target[metric] is not None else np.nan
    median = float(values.median())
    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    direction = MARKET_METRICS[metric]
    percentile = float((values < target_value).mean() * 100)

    if direction == "lower_is_better":
        position = "better" if target_value < q1 else "worse" if target_value > q3 else "in_line"
    elif direction == "higher_is_better":
        position = "better" if target_value > q3 else "worse" if target_value < q1 else "in_line"
    else:
        position = "in_line"

    return {
        "insurer": portfolio.ref.insurer,
        "lob": portfolio.ref.lob,
        "year": int(year) if year is not None else None,
        "metric": metric,
        "direction": direction,
        "target_value": target_value,
        "market_median": median,
        "market_q1": q1,
        "market_q3": q3,
        "market_min": float(values.min()),
        "market_max": float(values.max()),
        "n_peers": int(len(values)),
        "percentile_rank": percentile,
        "difference_to_median": target_value - median,
        "relative_difference_to_median": (target_value / median - 1) if median != 0 else np.nan,
        "position": position,
        "expense_ratio_hypothesis": float(expense_ratio),
        "min_origins": int(min_origins),
    }
