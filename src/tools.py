"""Tool layer exposed to the investigation agent.

Every successful call returns a compact JSON envelope with raw numbers and a
unique ``evidence_id``.  The agent never computes actuarial quantities; it only
selects tools, reads their outputs and cites evidence identifiers.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.data import Portfolio, resolve_portfolio
from src.engine.benchmark import MARKET_METRICS, compare_to_market as engine_compare_to_market
from src.engine.drilldown import drill_down as engine_drill_down
from src.engine.kpis import EXPENSE_RATIO_HYPOTHESIS, compare_periods as engine_compare_periods
from src.engine.kpis import portfolio_kpis
from src.engine.reserving import (
    FallbackMethod,
    UltimateMethod,
    backtest as engine_backtest,
    development_analysis as engine_development_analysis,
)

INVESTIGATION_TOOLS = (
    "get_kpis",
    "drill_down",
    "compare_to_market",
    "compare_periods",
    "development_analysis",
    "run_backtest",
)
FINAL_TOOL = "submit_conclusion"
CAUSE_CATEGORIES = (
    "accident_year",
    "development",
    "market",
    "trend",
    "expense",
    "backtest",
    "other",
)

PORTFOLIO_SCHEMA = {
    "type": "object",
    "description": "Portefeuille identifié par l'assureur et la branche.",
    "properties": {
        "insurer": {"type": "string", "description": "Nom de l'assureur (GRNAME)."},
        "lob": {
            "type": "string",
            "description": "Branche: comauto, medmal, othliab, ppauto, prodliab ou wkcomp.",
        },
    },
    "required": ["insurer", "lob"],
    "additionalProperties": False,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_kpis",
            "description": (
                "Calcule les primes acquises, les sinistres ultimes estimés, les frais "
                "hypothétiques, le résultat technique, le loss ratio et le combined ratio. "
                "Utiliser year pour isoler une année de survenance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "portfolio": PORTFOLIO_SCHEMA,
                    "year": {"type": "integer", "description": "Année de survenance (optionnelle)."},
                },
                "required": ["portfolio"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drill_down",
            "description": (
                "Décompose le résultat technique par année de survenance ou par délai de "
                "développement. Les lignes sont triées de la contribution la plus négative "
                "à la plus positive."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "portfolio": PORTFOLIO_SCHEMA,
                    "dimension": {
                        "type": "string",
                        "enum": ["accident_year", "development_lag"],
                    },
                },
                "required": ["portfolio", "dimension"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_to_market",
            "description": (
                "Compare une métrique du portefeuille à la médiane et aux quartiles des "
                "autres assureurs de la même branche."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "portfolio": PORTFOLIO_SCHEMA,
                    "metric": {
                        "type": "string",
                        "enum": sorted(MARKET_METRICS),
                    },
                    "year": {"type": "integer", "description": "Année de survenance (optionnelle)."},
                },
                "required": ["portfolio", "metric"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_periods",
            "description": (
                "Compare deux années de survenance: primes, sinistres ultimes, frais, "
                "résultat technique, loss ratio et combined ratio."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "portfolio": PORTFOLIO_SCHEMA,
                    "year_a": {"type": "integer"},
                    "year_b": {"type": "integer"},
                },
                "required": ["portfolio", "year_a", "year_b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "development_analysis",
            "description": (
                "Compare le niveau initial des sinistres encourus au développement tardif. "
                "Indique si la dégradation vient du niveau initial ou d'un développement "
                "défavorable tardif."
            ),
            "parameters": {
                "type": "object",
                "properties": {"portfolio": PORTFOLIO_SCHEMA},
                "required": ["portfolio"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_backtest",
            "description": (
                "Tronque le triangle à la diagonale de cutoff_year, projette les ultimes "
                "par chain-ladder et compare aux ultimes réellement observés."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "portfolio": PORTFOLIO_SCHEMA,
                    "cutoff_year": {"type": "integer"},
                },
                "required": ["portfolio", "cutoff_year"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": FINAL_TOOL,
            "description": (
                "Soumettre la conclusion finale structurée. À n'utiliser que lorsque "
                "l'explication est suffisante et cite au moins deux evidence_id distincts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conclusion": {"type": "string"},
                    "causes": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "description": {"type": "string"},
                                "evidence_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                },
                                "category": {"type": "string", "enum": list(CAUSE_CATEGORIES)},
                            },
                            "required": ["description", "evidence_ids"],
                            "additionalProperties": False,
                        },
                    },
                    "chiffres_cles": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string"},
                                "value": {"type": "number"},
                                "unit": {"type": "string"},
                                "evidence_id": {"type": "string"},
                            },
                            "required": ["label", "value", "evidence_id"],
                            "additionalProperties": False,
                        },
                    },
                    "limites": {"type": "array", "items": {"type": "string"}},
                    "explication_suffisante": {"type": "boolean"},
                },
                "required": [
                    "conclusion",
                    "causes",
                    "chiffres_cles",
                    "limites",
                    "explication_suffisante",
                ],
                "additionalProperties": False,
            },
        },
    },
]


class ToolError(RuntimeError):
    """Raised for invalid tool arguments or unavailable data."""


def _normalise(value: Any) -> Any:
    """Convert numpy/pandas values to JSON-safe values and round numbers.

    Monetary values and counts are rounded to 2 decimals; ratios and other
    small values keep 4 decimals.  NaN and infinities become ``None``.
    """

    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, 2 if abs(number) >= 1000 else 4)
    if isinstance(value, dict):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    if isinstance(value, pd.Series):
        return [_normalise(item) for item in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return [_normalise(row) for row in value.to_dict(orient="records")]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _fmt(value: Any, decimals: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{decimals}f}"


def _portfolio_from_args(arguments: dict[str, Any]) -> Portfolio:
    if "portfolio" not in arguments:
        raise ToolError("Argument 'portfolio' manquant")
    try:
        return resolve_portfolio(arguments["portfolio"])
    except Exception as exc:
        raise ToolError(f"Portefeuille invalide: {exc}") from exc


def _int_arg(arguments: dict[str, Any], name: str, required: bool = True) -> int | None:
    value = arguments.get(name)
    if value is None:
        if required:
            raise ToolError(f"Argument '{name}' manquant")
        return None
    if isinstance(value, bool):
        raise ToolError(f"Argument '{name}' doit être un entier")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"Argument '{name}' doit être un entier") from exc


@dataclass
class ToolBox:
    """Execute tools, round outputs and maintain the evidence registry."""

    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS
    method: UltimateMethod = "chainladder"
    fallback: FallbackMethod = "incurred"
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    _counter: int = 0

    def _evidence_id(self) -> str:
        self._counter += 1
        return f"EV-{self._counter:04d}"

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one tool and return an envelope; errors are returned, not raised."""

        started = time.perf_counter()
        arguments = dict(arguments or {})
        try:
            handler = getattr(self, f"_tool_{name}", None)
            if name in INVESTIGATION_TOOLS:
                if handler is None:
                    raise ToolError(f"Outil inconnu: {name}")
                payload = handler(arguments)
            else:
                raise ToolError(f"Outil inconnu: {name}")
            evidence_id = self._evidence_id()
            envelope = {
                "ok": True,
                "evidence_id": evidence_id,
                "tool": name,
                "arguments": _normalise(arguments),
                "data": _normalise(payload["data"]),
                "summary": payload["summary"],
            }
            self.evidence[evidence_id] = envelope
        except Exception as exc:  # tool failures become observations, not crashes
            envelope = {
                "ok": False,
                "tool": name,
                "arguments": _normalise(arguments),
                "error": f"{type(exc).__name__}: {exc}",
            }
        envelope["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
        self.calls.append(envelope)
        return envelope

    @staticmethod
    def to_json(envelope: dict[str, Any]) -> str:
        return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    def _tool_get_kpis(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        year = _int_arg(arguments, "year", required=False)
        data = portfolio_kpis(
            portfolio,
            year=year,
            expense_ratio=self.expense_ratio,
            method=self.method,
            fallback=self.fallback,
        )
        data["portfolio_info"] = portfolio.summary()
        data["definition"] = (
            "resultat_technique = primes_acquises - sinistres_ultimes - frais; "
            "frais = expense_ratio * primes_acquises (hypothèse, le jeu CAS ne contient pas de frais)."
        )
        summary = (
            f"Primes {_fmt(data['premium'])}, ultimes {_fmt(data['ultimate_losses'])}, "
            f"frais {_fmt(data['expenses'])}, résultat technique {_fmt(data['technical_result'])}, "
            f"loss ratio {_fmt(data['loss_ratio'], 4)}, combined {_fmt(data['combined_ratio'], 4)}."
        )
        return {"data": data, "summary": summary}

    def _tool_drill_down(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        dimension = arguments.get("dimension")
        if dimension not in ("accident_year", "development_lag"):
            raise ToolError("dimension doit être 'accident_year' ou 'development_lag'")
        data = engine_drill_down(
            portfolio,
            dimension=dimension,
            expense_ratio=self.expense_ratio,
            method=self.method,
            fallback=self.fallback,
        )
        top = data["rows"][:3]
        key = "technical_result" if dimension == "accident_year" else "technical_result_contribution"
        label = "année" if dimension == "accident_year" else "délai"
        items = ", ".join(
            f"{row['origin_year'] if dimension == 'accident_year' else row['development_lag']}: "
            f"{_fmt(row[key])}"
            for row in top
        )
        summary = f"Contributions les plus négatives par {label}: {items}."
        return {"data": data, "summary": summary}

    def _tool_compare_to_market(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        metric = arguments.get("metric")
        if metric not in MARKET_METRICS:
            raise ToolError(f"metric doit être parmi {sorted(MARKET_METRICS)}")
        year = _int_arg(arguments, "year", required=False)
        data = engine_compare_to_market(
            portfolio,
            metric=metric,
            year=year,
            expense_ratio=self.expense_ratio,
            method=self.method,
            fallback=self.fallback,
        )
        summary = (
            f"{metric} {_fmt(data['target_value'], 4)} vs médiane {_fmt(data['market_median'], 4)} "
            f"(Q1 {_fmt(data['market_q1'], 4)}, Q3 {_fmt(data['market_q3'], 4)}), "
            f"{data['n_peers']} pairs, position {data['position']}."
        )
        return {"data": data, "summary": summary}

    def _tool_compare_periods(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        year_a = _int_arg(arguments, "year_a")
        year_b = _int_arg(arguments, "year_b")
        data = engine_compare_periods(
            portfolio,
            year_a=year_a,
            year_b=year_b,
            expense_ratio=self.expense_ratio,
            method=self.method,
            fallback=self.fallback,
        )
        summary = (
            f"{year_a} -> {year_b}: primes {_fmt(data['deltas']['premium'])}, "
            f"ultimes {_fmt(data['deltas']['ultimate_losses'])}, "
            f"loss ratio {_fmt(data['deltas']['loss_ratio'], 4)} "
            f"({data['loss_ratio_direction']})."
        )
        return {"data": data, "summary": summary}

    def _tool_development_analysis(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        result = engine_development_analysis(portfolio)
        data = {key: value for key, value in result.items() if key != "table"}
        data["rows"] = result["table"].reset_index().to_dict(orient="records")
        summary = (
            f"Développement tardif défavorable: {data['late_development']}; "
            f"facteur tardif pondéré {_fmt(data['weighted_late_factor'], 4)}; "
            f"diagnostic {data['diagnosis']}; années adverses {data['n_adverse_years']}."
        )
        return {"data": data, "summary": summary}

    def _tool_run_backtest(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        cutoff_year = _int_arg(arguments, "cutoff_year")
        result = engine_backtest(portfolio, cutoff_year=cutoff_year, fallback=self.fallback)
        data = {key: value for key, value in result.items() if key not in ("table", "factors")}
        data["rows"] = result["table"].reset_index().to_dict(orient="records")
        data["factors"] = result["factors"].to_dict(orient="records")
        summary = (
            f"Cutoff {cutoff_year}: prédit {_fmt(data['total_predicted'])} vs réel "
            f"{_fmt(data['total_actual'])}, écart {_fmt(data['aggregate_error'])} "
            f"({_fmt(data['aggregate_relative_error'], 4)}); "
            f"{data['under_reserved_years']} années sous-provisionnées, "
            f"{data['over_reserved_years']} sur-provisionnées."
        )
        return {"data": data, "summary": summary}


def validate_conclusion(conclusion: dict[str, Any], evidence: dict[str, dict[str, Any]]) -> tuple[bool, list[str], list[str]]:
    """Check the final structure and the minimum evidence requirement."""

    errors: list[str] = []
    if not isinstance(conclusion, dict):
        return False, ["La conclusion doit être un objet JSON"], []
    if not str(conclusion.get("conclusion", "")).strip():
        errors.append("Le champ 'conclusion' est vide")
    if conclusion.get("explication_suffisante") is not True:
        errors.append("'explication_suffisante' doit être true")

    causes = conclusion.get("causes")
    if not isinstance(causes, list) or not causes:
        errors.append("'causes' doit être une liste non vide")
        causes = []

    cited: list[str] = []
    for index, cause in enumerate(causes):
        if not isinstance(cause, dict):
            errors.append(f"cause {index} n'est pas un objet")
            continue
        if not str(cause.get("description", "")).strip():
            errors.append(f"cause {index} n'a pas de description")
        ids = cause.get("evidence_ids")
        if not isinstance(ids, list) or not ids:
            errors.append(f"cause {index} n'a pas d'evidence_ids")
            continue
        for evidence_id in ids:
            if evidence_id not in evidence:
                errors.append(f"cause {index} cite une preuve inconnue: {evidence_id}")
            else:
                cited.append(str(evidence_id))
        category = cause.get("category")
        if category is not None and category not in CAUSE_CATEGORIES:
            errors.append(f"cause {index} a une catégorie inconnue: {category}")

    if len(set(cited)) < 2:
        errors.append("Au moins deux evidence_id distincts et valides sont nécessaires")

    chiffres = conclusion.get("chiffres_cles")
    if not isinstance(chiffres, (list, dict)) or not chiffres:
        errors.append("'chiffres_cles' doit être une liste ou un objet non vide")

    if not isinstance(conclusion.get("limites"), list):
        errors.append("'limites' doit être une liste")

    return not errors, errors, sorted(set(cited))


def tool_schemas() -> list[dict[str, Any]]:
    """Return the OpenAI tool-calling schemas, including the final submission tool."""

    return [json.loads(json.dumps(schema)) for schema in TOOL_SCHEMAS]
