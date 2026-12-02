"""Registry of reserving methods.

Every method takes a :class:`~src.data.Portfolio` and returns one ultimate loss
per accident year.  Methods are registered with :func:`register_method`; once
registered they are automatically available to the dashboard, to the
``method_sensitivity`` tool of the agent and to the rolling backtest.

Adding a method
---------------

Create a module in ``src/engine/plugins/`` (it is imported automatically)::

    from src.engine.methods import register_method

    @register_method(
        "my_method",
        label="Ma méthode",
        description="Ce que fait la méthode, en une phrase.",
    )
    def my_method(portfolio):
        ...
        return ultimates  # pd.Series indexed by origin_year

The function may return a ``pd.Series`` of ultimates or a ``pd.DataFrame`` with
an ``ultimate`` column.  Missing or non-finite values are replaced by the latest
incurred loss (then the latest paid loss) and flagged as ``fallback``.  The
registry never mutates the portfolio.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.data import Portfolio
from src.engine.reserving import estimate_ultimates, factor_table

MethodFunction = Callable[[Portfolio], "pd.Series | pd.DataFrame"]


@dataclass(frozen=True)
class MethodSpec:
    name: str
    label: str
    description: str
    family: str
    function: MethodFunction
    builtin: bool

    def public(self) -> dict[str, object]:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "family": self.family,
            "builtin": self.builtin,
        }


_REGISTRY: dict[str, MethodSpec] = {}
_PLUGINS_LOADED = False
REFERENCE_METHOD = "chainladder_paid"


def register_method(
    name: str,
    *,
    label: str,
    description: str,
    family: str = "custom",
    builtin: bool = False,
) -> Callable[[MethodFunction], MethodFunction]:
    """Decorator registering a reserving method under ``name``."""

    if not name or not name.replace("_", "").isalnum():
        raise ValueError("A method name must be a non-empty identifier (letters, digits, _)")

    def decorator(function: MethodFunction) -> MethodFunction:
        if name in _REGISTRY and _REGISTRY[name].function is not function:
            raise ValueError(f"Method {name!r} is already registered")
        _REGISTRY[name] = MethodSpec(
            name=name,
            label=label,
            description=description,
            family=family,
            function=function,
            builtin=builtin,
        )
        return function

    return decorator


def _load_plugins() -> None:
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    _PLUGINS_LOADED = True
    from src.engine import plugins

    for module in pkgutil.iter_modules(plugins.__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{plugins.__name__}.{module.name}")


def available_methods() -> list[MethodSpec]:
    _load_plugins()
    return list(_REGISTRY.values())


def get_method(name: str) -> MethodSpec:
    _load_plugins()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown method {name!r}; expected one of {sorted(_REGISTRY)}")
    return _REGISTRY[name]


# --------------------------------------------------------------------------- #
# Shared building blocks
# --------------------------------------------------------------------------- #


def latest_values(portfolio: Portfolio) -> pd.DataFrame:
    """Latest paid / incurred value and lag per accident year."""

    paid = portfolio.latest_diagonal("paid").set_index("origin_year")
    incurred = portfolio.latest_diagonal("incurred").set_index("origin_year")
    frame = pd.DataFrame(index=portfolio.origins)
    frame.index.name = "origin_year"
    frame["premium"] = portfolio.premium
    frame["latest_paid"] = paid["latest_value"].astype(float)
    frame["latest_paid_lag"] = paid["latest_lag"]
    frame["latest_incurred"] = incurred["latest_value"].astype(float)
    frame["latest_incurred_lag"] = incurred["latest_lag"]
    return frame


def cumulative_development(triangle: pd.DataFrame, factors: pd.Series | None = None) -> pd.Series:
    """Cumulative development factor to ultimate, indexed by development lag.

    ``cdf[lag]`` is the product of the age-to-age factors from ``lag`` to the
    last lag of the triangle (no tail factor: the tail is 1.0).
    """

    if factors is None:
        table = factor_table(triangle)
        factors = (
            pd.Series(table["factor"].to_numpy(), index=table["lag_from"].to_numpy())
            if not table.empty
            else pd.Series(dtype=float)
        )
    cdf = {}
    running = 1.0
    for lag in reversed(list(triangle.columns)):
        running *= float(factors.get(lag, 1.0))
        cdf[int(lag)] = running
    return pd.Series(cdf).sort_index()


def percent_developed(triangle: pd.DataFrame) -> pd.Series:
    """Share of the ultimate expected to be reached at each lag (1 / cdf)."""

    cdf = cumulative_development(triangle)
    return (1.0 / cdf).clip(upper=1.0)


def _chainladder_on(portfolio: Portfolio, measure: str) -> pd.Series:
    triangle = portfolio.triangle(measure)
    cdf = cumulative_development(triangle)
    latest = portfolio.latest_diagonal(measure).set_index("origin_year")
    ultimates = {}
    for origin, row in latest.iterrows():
        if pd.isna(row["latest_value"]) or pd.isna(row["latest_lag"]):
            ultimates[int(origin)] = np.nan
            continue
        value = float(row["latest_value"]) * float(cdf.get(int(row["latest_lag"]), 1.0))
        ultimates[int(origin)] = value if np.isfinite(value) else np.nan
    return pd.Series(ultimates, name="ultimate")


# --------------------------------------------------------------------------- #
# Built-in methods
# --------------------------------------------------------------------------- #


@register_method(
    "chainladder_paid",
    label="Chain-ladder payé",
    description=(
        "Facteurs âge-à-âge pondérés par le volume sur le triangle des payés cumulés; "
        "repli sur l'encouru si la projection est impossible. Méthode de référence des KPI."
    ),
    family="développement",
    builtin=True,
)
def chainladder_paid(portfolio: Portfolio) -> pd.DataFrame:
    return estimate_ultimates(portfolio, method="chainladder", fallback="incurred")


@register_method(
    "chainladder_incurred",
    label="Chain-ladder encouru",
    description=(
        "Même méthode appliquée au triangle des encourus (payés + provisions dossier). "
        "Plus réactive aux évaluations des gestionnaires, sensible à leurs révisions."
    ),
    family="développement",
    builtin=True,
)
def chainladder_incurred(portfolio: Portfolio) -> pd.Series:
    return _chainladder_on(portfolio, "incurred")


def cape_cod_elr(portfolio: Portfolio) -> float:
    """Expected loss ratio estimated from the data (Stanard-Bühlmann / Cape Cod).

    ``ELR = sum(latest paid) / sum(premium x percent developed)``, over accident
    years with positive premium and observed paid losses.
    """

    pattern = percent_developed(portfolio.triangle("paid"))
    latest = latest_values(portfolio)
    used_premium = 0.0
    paid = 0.0
    for _, row in latest.iterrows():
        premium = float(row["premium"]) if pd.notna(row["premium"]) else np.nan
        if not np.isfinite(premium) or premium <= 0 or pd.isna(row["latest_paid"]):
            continue
        developed = float(pattern.get(int(row["latest_paid_lag"]), 1.0))
        used_premium += premium * developed
        paid += float(row["latest_paid"])
    return paid / used_premium if used_premium > 0 else np.nan


@register_method(
    "bornhuetter_ferguson",
    label="Bornhuetter-Ferguson",
    description=(
        "Ultime = payé + prime x S/P a priori x part restant à payer. Le S/P a priori est "
        "estimé par Cape Cod sur le portefeuille. Stabilise les années récentes peu développées."
    ),
    family="sinistralité attendue",
    builtin=True,
)
def bornhuetter_ferguson(portfolio: Portfolio) -> pd.Series:
    elr = cape_cod_elr(portfolio)
    pattern = percent_developed(portfolio.triangle("paid"))
    latest = latest_values(portfolio)
    ultimates = {}
    for origin, row in latest.iterrows():
        premium = float(row["premium"]) if pd.notna(row["premium"]) else np.nan
        if pd.isna(row["latest_paid"]) or not np.isfinite(premium) or not np.isfinite(elr):
            ultimates[int(origin)] = np.nan
            continue
        developed = float(pattern.get(int(row["latest_paid_lag"]), 1.0))
        ultimates[int(origin)] = float(row["latest_paid"]) + premium * elr * (1.0 - developed)
    return pd.Series(ultimates, name="ultimate")


@register_method(
    "incurred_reported",
    label="Encouru déclaré (sans IBNR)",
    description=(
        "Dernier encouru observé, sans provision pour sinistres tardifs. Borne basse "
        "utile pour mesurer le poids de l'IBNR dans le résultat."
    ),
    family="référence",
    builtin=True,
)
def incurred_reported(portfolio: Portfolio) -> pd.Series:
    return latest_values(portfolio)["latest_incurred"].rename("ultimate")


# --------------------------------------------------------------------------- #
# Running a method with a uniform output contract
# --------------------------------------------------------------------------- #


def run_method(name: str, portfolio: Portfolio) -> pd.DataFrame:
    """Run a registered method and return a standardised table by accident year.

    Columns: premium, latest_paid, latest_incurred, ultimate, reserve (ultimate -
    paid), ibnr (ultimate - incurred), loss_ratio, fallback.
    """

    spec = get_method(name)
    raw = spec.function(portfolio)
    if isinstance(raw, pd.DataFrame):
        if "ultimate" not in raw.columns:
            raise ValueError(f"Method {name!r} returned a DataFrame without an 'ultimate' column")
        ultimates = raw["ultimate"]
    elif isinstance(raw, pd.Series):
        ultimates = raw
    else:
        raise ValueError(f"Method {name!r} must return a pandas Series or DataFrame")

    ultimates = pd.to_numeric(ultimates, errors="coerce").reindex(portfolio.origins)
    table = latest_values(portfolio)
    fallback = ~np.isfinite(ultimates.to_numpy(dtype=float))
    filled = ultimates.copy()
    filled[fallback] = table.loc[fallback, "latest_incurred"]
    still = ~np.isfinite(filled.to_numpy(dtype=float))
    filled[still] = table.loc[still, "latest_paid"]
    filled = filled.fillna(0.0)

    if isinstance(raw, pd.DataFrame) and "method" in raw.columns:
        # chain-ladder paid already applies and reports its own fallbacks
        fallback = fallback | ~raw["method"].reindex(portfolio.origins).eq("chainladder").to_numpy()

    table["ultimate"] = filled.astype(float)
    table["reserve"] = table["ultimate"] - table["latest_paid"].fillna(0.0)
    table["ibnr"] = table["ultimate"] - table["latest_incurred"].fillna(0.0)
    premium = table["premium"]
    table["loss_ratio"] = np.where(premium.fillna(0) != 0, table["ultimate"] / premium, np.nan)
    table["fallback"] = fallback
    table["method"] = name
    return table


def compare_methods(
    portfolio: Portfolio,
    methods: list[str] | None = None,
    expense_ratio: float = 0.25,
) -> dict[str, object]:
    """Run several methods and summarise how much the result depends on them."""

    names = methods or [spec.name for spec in available_methods()]
    totals = []
    by_year: dict[str, dict[int, float]] = {}
    errors: dict[str, str] = {}
    premium_total = float(portfolio.premium.fillna(0.0).sum())
    for name in names:
        try:
            table = run_method(name, portfolio)
        except Exception as exc:  # a faulty plugin must not break the comparison
            errors[name] = f"{type(exc).__name__}: {exc}"
            continue
        ultimate = float(table["ultimate"].sum())
        result = premium_total - ultimate - expense_ratio * premium_total
        totals.append(
            {
                "method": name,
                "label": get_method(name).label,
                "ultimate_losses": ultimate,
                "reserve": float(table["reserve"].sum()),
                "ibnr": float(table["ibnr"].sum()),
                "loss_ratio": ultimate / premium_total if premium_total else np.nan,
                "technical_result": result,
                "is_negative": bool(result < 0),
                "fallback_years": int(table["fallback"].sum()),
            }
        )
        by_year[name] = {int(k): float(v) for k, v in table["ultimate"].items()}

    if not totals:
        raise ValueError(f"No method could be run: {errors}")

    results = [row["technical_result"] for row in totals]
    negatives = sum(1 for row in totals if row["is_negative"])
    if negatives == len(totals):
        sign = "negative_for_all_methods"
    elif negatives == 0:
        sign = "positive_for_all_methods"
    else:
        sign = "depends_on_method"

    mack = None
    try:
        mack = mack_chainladder(portfolio)
    except Exception as exc:  # thin or irregular triangles
        errors["mack"] = f"{type(exc).__name__}: {exc}"

    reference = next((row for row in totals if row["method"] == REFERENCE_METHOD), totals[0])
    deficit_to_se = None
    if mack and mack.get("total_se") and np.isfinite(mack["total_se"]) and mack["total_se"] > 0:
        deficit_to_se = abs(reference["technical_result"]) / mack["total_se"]

    return {
        "methods": totals,
        "ultimates_by_year": by_year,
        "reference_method": reference["method"],
        "premium": premium_total,
        "expense_ratio_hypothesis": float(expense_ratio),
        "min_technical_result": float(min(results)),
        "max_technical_result": float(max(results)),
        "technical_result_range": float(max(results) - min(results)),
        "sign": sign,
        "n_methods_negative": negatives,
        "n_methods": len(totals),
        "mack": mack,
        "result_to_mack_se": deficit_to_se,
        "errors": errors,
    }


# --------------------------------------------------------------------------- #
# Mack (1993) standard error of chain-ladder reserves
# --------------------------------------------------------------------------- #


def mack_chainladder(portfolio: Portfolio, measure: str = "paid") -> dict[str, object]:
    """Mack's distribution-free standard error of chain-ladder reserves.

    Uses volume-weighted factors, Mack's estimator of sigma^2 and his
    extrapolation for the last development period.  Returns the reserve, the
    standard error and the coefficient of variation by accident year and in
    total.  No tail factor is applied.
    """

    tri = portfolio.triangle(measure)
    lags = list(tri.columns)
    n_lags = len(lags)
    if n_lags < 3:
        raise ValueError("Mack requires at least three development periods")

    values = tri.to_numpy(dtype=float)
    factors = np.ones(n_lags - 1)
    sigma2 = np.full(n_lags - 1, np.nan)
    sums = np.zeros(n_lags - 1)
    for k in range(n_lags - 1):
        mask = np.isfinite(values[:, k]) & np.isfinite(values[:, k + 1]) & (values[:, k] > 0)
        c_k = values[mask, k]
        c_k1 = values[mask, k + 1]
        denominator = c_k.sum()
        sums[k] = denominator
        if denominator <= 0:
            factors[k] = 1.0
            sigma2[k] = 0.0
            continue
        f = c_k1.sum() / denominator
        factors[k] = f if f > 0 else 1.0
        if mask.sum() >= 2:
            sigma2[k] = float(np.sum(c_k * (c_k1 / c_k - factors[k]) ** 2) / (mask.sum() - 1))

    for k in range(n_lags - 1):
        if np.isnan(sigma2[k]):
            if k >= 2 and sigma2[k - 2] > 0:
                sigma2[k] = min(sigma2[k - 1] ** 2 / sigma2[k - 2], sigma2[k - 2], sigma2[k - 1])
            elif k >= 1:
                sigma2[k] = sigma2[k - 1]
            else:
                sigma2[k] = 0.0

    rows = []
    projected = np.full_like(values, np.nan)
    latest_index = []
    for i in range(values.shape[0]):
        observed = np.where(np.isfinite(values[i]))[0]
        if observed.size == 0:
            latest_index.append(None)
            continue
        last = int(observed[-1])
        latest_index.append(last)
        projected[i, : last + 1] = values[i, : last + 1]
        for k in range(last, n_lags - 1):
            projected[i, k + 1] = projected[i, k] * factors[k]

    ultimate = projected[:, -1]
    mse = np.zeros(values.shape[0])
    for i, last in enumerate(latest_index):
        if last is None or not np.isfinite(ultimate[i]):
            mse[i] = np.nan
            continue
        total = 0.0
        for k in range(last, n_lags - 1):
            if sums[k] <= 0 or projected[i, k] <= 0:
                continue
            total += sigma2[k] / factors[k] ** 2 * (1.0 / projected[i, k] + 1.0 / sums[k])
        mse[i] = ultimate[i] ** 2 * total

    total_mse = float(np.nansum(mse))
    for i, last_i in enumerate(latest_index):
        if last_i is None or not np.isfinite(ultimate[i]):
            continue
        younger = sum(
            ultimate[j]
            for j in range(i + 1, values.shape[0])
            if latest_index[j] is not None and np.isfinite(ultimate[j])
        )
        if younger == 0:
            continue
        term = sum(
            2 * sigma2[k] / factors[k] ** 2 / sums[k]
            for k in range(last_i, n_lags - 1)
            if sums[k] > 0
        )
        total_mse += ultimate[i] * younger * term

    for i, origin in enumerate(tri.index):
        last = latest_index[i]
        latest = values[i, last] if last is not None else np.nan
        reserve = ultimate[i] - latest if last is not None else np.nan
        se = float(np.sqrt(mse[i])) if np.isfinite(mse[i]) else np.nan
        rows.append(
            {
                "origin_year": int(origin),
                "latest": float(latest),
                "ultimate": float(ultimate[i]),
                "reserve": float(reserve),
                "se": se,
                "cv": se / reserve if np.isfinite(se) and reserve and reserve > 0 else np.nan,
            }
        )

    total_reserve = float(np.nansum([row["reserve"] for row in rows]))
    total_se = float(np.sqrt(total_mse)) if total_mse >= 0 else np.nan
    return {
        "measure": measure,
        "factors": [float(x) for x in factors],
        "sigma2": [float(x) for x in sigma2],
        "rows": rows,
        "total_reserve": total_reserve,
        "total_se": total_se,
        "total_cv": total_se / total_reserve if total_reserve > 0 else np.nan,
    }
