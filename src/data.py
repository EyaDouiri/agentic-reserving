"""Loading and shaping of the public CAS Loss Reserving Database.

The CAS database is distributed with the :mod:`chainladder` package under the
sample name ``clrd``.  It is a set of loss triangles by insurer and line of
business (LOB), with accident years 1988-1997 and development lags 12-120
months.  The lower triangle is unobserved; it is kept as ``NaN`` because it is
used by the backtesting module.

Units are the original units of the CAS database (thousands of US dollars).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np
import pandas as pd

# Columns used by the project.  The CAS sample uses these exact names; the
# mapping is kept explicit so that a different extract can be adapted easily.
COLUMN_MAP = {
    "GRNAME": "insurer",
    "LOB": "lob",
    "EarnedPremNet": "premium",
    "CumPaidLoss": "paid",
    "IncurLoss": "incurred",
}
REQUIRED_COLUMNS = ("insurer", "lob", "origin_year", "development_lag", "premium", "paid", "incurred")
MEASURES = ("paid", "incurred", "premium")
LOB_LABELS = {
    "comauto": "Commercial auto",
    "medmal": "Medical malpractice",
    "othliab": "Other liability",
    "ppauto": "Private passenger auto",
    "prodliab": "Products liability",
    "wkcomp": "Workers' compensation",
}


class DataError(RuntimeError):
    """Raised when the CAS extract does not have the expected shape."""


class PortfolioNotFound(KeyError):
    """Raised when an insurer/LOB pair is not present in the database."""


@dataclass(frozen=True)
class PortfolioRef:
    """A portfolio is identified by an insurer and a line of business."""

    insurer: str
    lob: str

    @property
    def key(self) -> str:
        return f"{self.insurer} | {self.lob}"

    def as_dict(self) -> dict[str, str]:
        return {"insurer": self.insurer, "lob": self.lob}


@lru_cache(maxsize=1)
def load_cas() -> pd.DataFrame:
    """Load, rename and type the CAS triangles as a long data frame.

    The function is cached because the source is read-only.  Callers must not
    mutate the returned frame.
    """

    import chainladder as cl

    triangle = cl.load_sample("clrd")
    frame = triangle.to_frame(keepdims=False).reset_index()
    frame = frame.rename(columns=COLUMN_MAP)

    required = {"insurer", "lob", "origin", "development", "premium", "paid", "incurred"}
    missing = required.difference(frame.columns)
    if missing:
        raise DataError(f"Unexpected CAS columns; missing {sorted(missing)}")

    frame["origin_year"] = pd.to_datetime(frame["origin"]).dt.year.astype(int)
    frame["development_lag"] = frame["development"].astype(int)
    frame = frame.drop(columns=["origin", "development"])

    for column in ("premium", "paid", "incurred"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)

    frame = frame.drop_duplicates(
        subset=["insurer", "lob", "origin_year", "development_lag"], keep="first"
    )
    frame = frame.sort_values(["insurer", "lob", "origin_year", "development_lag"]).reset_index(drop=True)

    if frame.empty:
        raise DataError("The CAS extract is empty")
    if not frame["development_lag"].between(12, 120).all():
        raise DataError("Development lags outside the expected 12-120 month range")

    return frame


def available_portfolios() -> pd.DataFrame:
    """Return one row per insurer/LOB pair with basic coverage indicators."""

    frame = load_cas()
    rows: list[dict[str, object]] = []
    for (insurer, lob), group in frame.groupby(["insurer", "lob"], sort=True):
        premium = group.groupby("origin_year")["premium"].first()
        rows.append(
            {
                "insurer": insurer,
                "lob": lob,
                "n_origins": int(premium.notna().sum()),
                "total_premium": float(premium.sum()),
                "n_paid_cells": int(group["paid"].notna().sum()),
                "n_incurred_cells": int(group["incurred"].notna().sum()),
                "first_origin": int(group["origin_year"].min()),
                "last_origin": int(group["origin_year"].max()),
            }
        )
    return pd.DataFrame(rows).sort_values(["insurer", "lob"]).reset_index(drop=True)


def _empty_triangle(origins: Iterable[int], lags: Iterable[int]) -> pd.DataFrame:
    return pd.DataFrame(
        np.nan,
        index=pd.Index(sorted(origins), name="origin_year"),
        columns=pd.Index(sorted(lags), name="development_lag"),
        dtype=float,
    )


@dataclass
class Portfolio:
    """A single insurer x LOB triangle and its premium series."""

    ref: PortfolioRef
    data: pd.DataFrame
    origins: pd.Index
    lags: pd.Index

    @property
    def label(self) -> str:
        return self.ref.key

    @property
    def premium(self) -> pd.Series:
        """Earned net premium by accident year (premium is constant by lag)."""

        series = self.data.groupby("origin_year")["premium"].first().reindex(self.origins)
        series.name = "premium"
        return series.astype(float)

    @property
    def total_premium(self) -> float:
        return float(self.premium.fillna(0.0).sum())

    def triangle(self, measure: str) -> pd.DataFrame:
        """Return a cumulative triangle (origins x development lags), NaN kept."""

        if measure not in MEASURES:
            raise ValueError(f"Unknown measure {measure!r}; expected one of {MEASURES}")
        if measure == "premium":
            wide = pd.DataFrame(
                np.tile(self.premium.to_numpy()[:, None], (1, len(self.lags))),
                index=self.origins,
                columns=self.lags,
                dtype=float,
            )
            wide.index.name = "origin_year"
            wide.columns.name = "development_lag"
            return wide

        wide = (
            self.data.pivot_table(
                index="origin_year",
                columns="development_lag",
                values=measure,
                aggfunc="first",
            )
            .reindex(index=self.origins, columns=self.lags)
        )
        wide.index.name = "origin_year"
        wide.columns.name = "development_lag"
        return wide.astype(float)

    def latest_diagonal(self, measure: str) -> pd.DataFrame:
        """Latest observed value and lag for each accident year."""

        triangle = self.triangle(measure)
        rows = []
        for origin, row in triangle.iterrows():
            observed = row.dropna()
            if observed.empty:
                rows.append({"origin_year": int(origin), "latest_lag": None, "latest_value": np.nan})
            else:
                rows.append(
                    {
                        "origin_year": int(origin),
                        "latest_lag": int(observed.index[-1]),
                        "latest_value": float(observed.iloc[-1]),
                    }
                )
        return pd.DataFrame(rows)

    def observed_cells(self, measure: str = "paid") -> int:
        return int(self.triangle(measure).notna().sum().sum())

    def valuation_year(self) -> int:
        """Latest calendar year observed in the paid triangle."""

        diagonal = self.latest_diagonal("paid").dropna(subset=["latest_lag"])
        if diagonal.empty:
            return int(self.origins.max())
        calendar = diagonal["origin_year"] + (diagonal["latest_lag"] // 12 - 1)
        return int(calendar.max())

    def summary(self) -> dict[str, object]:
        return {
            "insurer": self.ref.insurer,
            "lob": self.ref.lob,
            "n_origins": int(len(self.origins)),
            "origins": [int(x) for x in self.origins],
            "lags": [int(x) for x in self.lags],
            "total_premium": round(self.total_premium, 2),
            "observed_paid_cells": self.observed_cells("paid"),
            "observed_incurred_cells": self.observed_cells("incurred"),
            "valuation_year": self.valuation_year(),
        }


def select_portfolio(insurer: str, lob: str) -> Portfolio:
    """Select one portfolio, accepting case-insensitive names."""

    frame = load_cas()
    insurers = {str(x).casefold(): x for x in frame["insurer"].unique()}
    lobs = {str(x).casefold(): x for x in frame["lob"].unique()}

    insurer_key = str(insurer).strip().casefold()
    lob_key = str(lob).strip().casefold()
    if insurer_key not in insurers or lob_key not in lobs:
        raise PortfolioNotFound(
            f"Unknown portfolio {insurer!r} / {lob!r}. "
            f"Use available_portfolios() to list valid pairs."
        )

    insurer = insurers[insurer_key]
    lob = lobs[lob_key]
    subset = frame[(frame["insurer"] == insurer) & (frame["lob"] == lob)].copy()
    if subset.empty:
        raise PortfolioNotFound(f"No data for {insurer!r} / {lob!r}")

    origins = pd.Index(sorted(subset["origin_year"].unique()), name="origin_year")
    lags = pd.Index(sorted(subset["development_lag"].unique()), name="development_lag")
    return Portfolio(ref=PortfolioRef(insurer=insurer, lob=lob), data=subset, origins=origins, lags=lags)


def resolve_portfolio(portfolio: str | dict[str, str] | Portfolio) -> Portfolio:
    """Resolve the different portfolio representations used by tools and CLI."""

    if isinstance(portfolio, Portfolio):
        return portfolio
    if isinstance(portfolio, dict):
        try:
            return select_portfolio(str(portfolio["insurer"]), str(portfolio["lob"]))
        except KeyError as exc:
            raise ValueError("portfolio must contain 'insurer' and 'lob'") from exc
    if isinstance(portfolio, str) and "|" in portfolio:
        insurer, lob = portfolio.split("|", 1)
        return select_portfolio(insurer.strip(), lob.strip())
    raise ValueError("portfolio must be a Portfolio, a dict, or 'Insurer | LOB'")
