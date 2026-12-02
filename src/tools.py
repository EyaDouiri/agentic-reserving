"""Tool layer exposed to the investigation agent.

Every successful call returns a compact JSON envelope with raw numbers, a
French summary and a unique ``evidence_id``.  The agent never computes
actuarial quantities: it selects tools, reads their outputs and cites evidence
identifiers.  Engine results are read through :class:`~src.engine.store.ResultStore`,
so a question never re-runs a computation that has already been made; the
envelope's ``source`` says which stored run the numbers come from.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from src.data import Portfolio, resolve_portfolio
from src.engine.backtest import rolling_backtest
from src.engine.benchmark import MARKET_METRICS, compare_to_market as engine_compare_to_market
from src.engine.diagnostics import data_quality as engine_data_quality
from src.engine.diagnostics import trend_analysis as engine_trend_analysis
from src.engine.drilldown import drill_down as engine_drill_down
from src.engine.kpis import EXPENSE_RATIO_HYPOTHESIS, compare_periods as engine_compare_periods
from src.engine.kpis import portfolio_kpis
from src.engine.methods import available_methods, compare_methods
from src.engine.reserving import (
    FallbackMethod,
    UltimateMethod,
    development_analysis as engine_development_analysis,
)
from src.engine.store import ResultStore, default_store, normalise

INVESTIGATION_TOOLS = (
    "get_kpis",
    "data_quality",
    "drill_down",
    "trend_analysis",
    "compare_periods",
    "development_analysis",
    "method_sensitivity",
    "compare_to_market",
    "run_backtest",
)
FINAL_TOOL = "submit_conclusion"
CAUSE_CATEGORIES = (
    "data_quality",
    "accident_year",
    "premium",
    "loss_ratio",
    "development",
    "method",
    "market",
    "trend",
    "expense",
    "backtest",
    "other",
)
HYPOTHESIS_STATUSES = ("confirmee", "ecartee", "indeterminee")

# Kept for backward compatibility with older imports.
_normalise = normalise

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


def _function(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"portfolio": PORTFOLIO_SCHEMA, **properties},
                "required": ["portfolio", *required],
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _function(
        "get_kpis",
        "Constat: primes acquises, sinistres payés / encourus / ultimes, S/P sous ces trois "
        "définitions, provisions (dossier, IBNR), frais hypothétiques, résultat technique, "
        "combined ratio et S/P d'équilibre. Utiliser year pour isoler une année de survenance.",
        {"year": {"type": "integer", "description": "Année de survenance (optionnelle)."}},
        [],
    ),
    _function(
        "data_quality",
        "Contrôle de cohérence avant toute interprétation: primes nulles ou négatives, sinistres "
        "négatifs, recours, payé > encouru, reprises de provisions, coefficients aberrants, "
        "volume faible, S/P hors bornes. Un S/P négatif ou absurde est d'abord une question de données.",
        {},
        [],
    ),
    _function(
        "drill_down",
        "Décompose le résultat technique par année de survenance ou par délai de développement, "
        "de la contribution la plus négative à la plus positive, avec la concentration des pertes.",
        {"dimension": {"type": "string", "enum": ["accident_year", "development_lag"]}},
        ["dimension"],
    ),
    _function(
        "trend_analysis",
        "Évolution des primes et du S/P par année de survenance, et décomposition exacte de la "
        "variation du résultat en effet primes (volume) et effet sinistralité (S/P). Répond à "
        "« les primes ont-elles baissé ou les sinistres augmenté ? ».",
        {},
        [],
    ),
    _function(
        "compare_periods",
        "Compare deux années de survenance (primes, ultimes, frais, résultat, S/P) et décompose "
        "l'écart de résultat en effet primes et effet sinistralité.",
        {"year_a": {"type": "integer"}, "year_b": {"type": "integer"}},
        ["year_a", "year_b"],
    ),
    _function(
        "development_analysis",
        "Compare le niveau initial des encourus au développement tardif: la perte vient-elle d'un "
        "niveau de sinistralité élevé dès l'origine ou d'une dérive des provisions (mali) ?",
        {},
        [],
    ),
    _function(
        "method_sensitivity",
        "Recalcule les ultimes avec toutes les méthodes du registre (chain-ladder payé et encouru, "
        "Bornhuetter-Ferguson, encouru déclaré, méthodes ajoutées) et l'erreur de Mack. Indique si "
        "le signe du résultat dépend de la méthode et si l'écart dépasse l'incertitude de réserve.",
        {
            "methods": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Sous-ensemble de méthodes (optionnel, toutes par défaut).",
            }
        },
        [],
    ),
    _function(
        "compare_to_market",
        "Compare une métrique du portefeuille à la médiane et aux quartiles des autres assureurs "
        "de la même branche.",
        {
            "metric": {"type": "string", "enum": sorted(MARKET_METRICS)},
            "year": {"type": "integer", "description": "Année de survenance (optionnelle)."},
        },
        ["metric"],
    ),
    _function(
        "run_backtest",
        "Backtest glissant: tronque le triangle à des dates passées, relance chaque méthode, compare "
        "les paiements observés depuis aux paiements attendus (AvE) et mesure la dérive des ultimes. "
        "Classe les méthodes et indique un biais historique de sous- ou sur-estimation.",
        {
            "cutoff_year": {"type": "integer", "description": "Une seule date de coupure (optionnelle)."},
            "methods": {"type": "array", "items": {"type": "string"}},
        },
        [],
    ),
    {
        "type": "function",
        "function": {
            "name": FINAL_TOOL,
            "description": (
                "Soumettre la conclusion finale structurée: réponse, hypothèses examinées avec leur "
                "statut, causes retenues, chiffres clés, limites et prochaines étapes. Citer au moins "
                "deux evidence_id distincts. explication_suffisante=false si la cause reste indéterminée."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "conclusion": {"type": "string"},
                    "hypotheses": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "hypothese": {"type": "string"},
                                "statut": {"type": "string", "enum": list(HYPOTHESIS_STATUSES)},
                                "justification": {"type": "string"},
                                "evidence_ids": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["hypothese", "statut", "evidence_ids"],
                            "additionalProperties": False,
                        },
                    },
                    "causes": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "description": {"type": "string"},
                                "evidence_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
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
                    "prochaines_etapes": {"type": "array", "items": {"type": "string"}},
                    "explication_suffisante": {"type": "boolean"},
                },
                "required": [
                    "conclusion",
                    "hypotheses",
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


def _methods_arg(arguments: dict[str, Any]) -> list[str] | None:
    value = arguments.get("methods")
    if value in (None, []):
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ToolError("Argument 'methods' doit être une liste de noms de méthodes")
    known = {spec.name for spec in available_methods()}
    unknown = [item for item in value if item not in known]
    if unknown:
        raise ToolError(f"Méthodes inconnues {unknown}; disponibles: {sorted(known)}")
    return sorted(set(value))


@dataclass
class ToolBox:
    """Execute tools, round outputs and maintain the evidence registry."""

    expense_ratio: float = EXPENSE_RATIO_HYPOTHESIS
    method: UltimateMethod = "chainladder"
    fallback: FallbackMethod = "incurred"
    store: ResultStore | None = None
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    _counter: int = 0

    def __post_init__(self) -> None:
        if self.store is None:
            self.store = default_store()

    def _evidence_id(self) -> str:
        self._counter += 1
        return f"EV-{self._counter:04d}"

    def _assumptions(self) -> dict[str, Any]:
        return {"expense_ratio": self.expense_ratio, "method": self.method, "fallback": self.fallback}

    def _cached(self, portfolio: Portfolio, name: str, params: dict[str, Any], compute: Callable[[], Any]) -> Any:
        payload, meta = self.store.get_or_compute(portfolio.ref.key, name, params, compute)
        self._last_source = meta
        return copy.deepcopy(payload)

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one tool and return an envelope; errors are returned, not raised."""

        started = time.perf_counter()
        arguments = dict(arguments or {})
        self._last_source = None
        try:
            handler = getattr(self, f"_tool_{name}", None)
            if name not in INVESTIGATION_TOOLS or handler is None:
                raise ToolError(f"Outil inconnu: {name}")
            payload = handler(arguments)
            evidence_id = self._evidence_id()
            envelope = {
                "ok": True,
                "evidence_id": evidence_id,
                "tool": name,
                "arguments": normalise(arguments),
                "data": normalise(payload["data"]),
                "summary": payload["summary"],
            }
            if self._last_source:
                envelope["source"] = self._last_source
            self.evidence[evidence_id] = envelope
        except Exception as exc:  # tool failures become observations, not crashes
            envelope = {
                "ok": False,
                "tool": name,
                "arguments": normalise(arguments),
                "error": f"{type(exc).__name__}: {exc}",
            }
        envelope["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
        self.calls.append(envelope)
        return envelope

    @staticmethod
    def to_json(envelope: dict[str, Any]) -> str:
        return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    @staticmethod
    def for_model(envelope: dict[str, Any]) -> dict[str, Any]:
        """Compact view of an envelope for the language model.

        The full envelope stays in the evidence registry (and is what the
        verifier checks); the model receives the summary and the data without
        bookkeeping fields or per-cutoff backtest rows, which keeps each turn
        short on slow providers.
        """

        if not envelope.get("ok"):
            return {"ok": False, "tool": envelope.get("tool"), "error": envelope.get("error")}
        data = dict(envelope.get("data") or {})
        if envelope.get("tool") == "run_backtest":
            data.pop("results", None)
            data.pop("errors", None)
        if envelope.get("tool") == "method_sensitivity" and isinstance(data.get("mack"), dict):
            data["mack"] = {k: v for k, v in data["mack"].items() if k != "rows"}
        data.pop("portfolio_info", None)
        return {"ok": True, "evidence_id": envelope.get("evidence_id"), "summary": envelope.get("summary"), "data": data}

    # ------------------------------------------------------------------ tools

    def _tool_get_kpis(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        year = _int_arg(arguments, "year", required=False)

        def compute() -> dict[str, Any]:
            data = portfolio_kpis(
                portfolio, year=year, expense_ratio=self.expense_ratio, method=self.method, fallback=self.fallback
            )
            data["portfolio_info"] = portfolio.summary()
            return data

        data = self._cached(portfolio, "kpis", {"year": year, **self._assumptions()}, compute)
        data["definition"] = (
            "resultat_technique = primes - sinistres_ultimes - frais; frais = taux x primes "
            "(hypothèse, la base ne contient pas de frais). S/P payé = payés/primes, S/P encouru = "
            "encourus/primes, S/P ultime = ultimes/primes. Résultat négatif dès que S/P ultime > S/P d'équilibre."
        )
        summary = (
            f"Primes {_fmt(data['premium'])}, ultimes {_fmt(data['ultimate_losses'])}, "
            f"résultat technique {_fmt(data['technical_result'])}. S/P payé {_fmt(data['paid_loss_ratio'], 4)}, "
            f"encouru {_fmt(data['incurred_loss_ratio'], 4)}, ultime {_fmt(data['loss_ratio'], 4)} "
            f"(équilibre {_fmt(data['breakeven_loss_ratio'], 4)}); combined {_fmt(data['combined_ratio'], 4)}."
        )
        return {"data": data, "summary": summary}

    def _tool_data_quality(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        data = self._cached(
            portfolio,
            "data_quality",
            {"expense_ratio": self.expense_ratio},
            lambda: engine_data_quality(portfolio, expense_ratio=self.expense_ratio),
        )
        if data["flags"]:
            listed = ", ".join(f"{flag['code']} ({flag['severity']}, {flag['count']})" for flag in data["flags"][:5])
            summary = f"Statut {data['status']}: {data['n_critical']} anomalies critiques, {data['n_warning']} avertissements. {listed}."
        else:
            summary = "Statut ok: aucune anomalie détectée dans les primes et les triangles."
        return {"data": data, "summary": summary}

    def _tool_drill_down(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        dimension = arguments.get("dimension")
        if dimension not in ("accident_year", "development_lag"):
            raise ToolError("dimension doit être 'accident_year' ou 'development_lag'")
        data = self._cached(
            portfolio,
            "drill_down",
            {"dimension": dimension, **self._assumptions()},
            lambda: engine_drill_down(
                portfolio, dimension=dimension, expense_ratio=self.expense_ratio, method=self.method, fallback=self.fallback
            ),
        )
        top = data["rows"][:3]
        key = "technical_result" if dimension == "accident_year" else "technical_result_contribution"
        label = "année" if dimension == "accident_year" else "délai"
        items = ", ".join(
            f"{row['origin_year'] if dimension == 'accident_year' else row['development_lag']}: {_fmt(row[key])}"
            for row in top
        )
        summary = f"Contributions les plus négatives par {label}: {items}."
        if dimension == "accident_year":
            summary += (
                f" {data['n_negative_years']} années négatives sur {data['n_years']}; "
                f"part des deux pires {_fmt(data['top_two_share_of_losses'], 4)}."
            )
        return {"data": data, "summary": summary}

    def _tool_trend_analysis(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        data = self._cached(
            portfolio,
            "trend_analysis",
            self._assumptions(),
            lambda: engine_trend_analysis(portfolio, expense_ratio=self.expense_ratio, method=self.method, fallback=self.fallback),
        )
        d = data["decomposition_best_to_worst"]
        summary = (
            f"Primes {data['first_year']}->{data['last_year']}: {_fmt(data['premium_change_first_to_last'], 4)} "
            f"({data['premium_trend']}); S/P {_fmt(data['loss_ratio_first'], 4)} -> {_fmt(data['loss_ratio_last'], 4)} "
            f"({data['loss_ratio_trend']}); {data['years_above_breakeven']} années au-dessus du S/P d'équilibre. "
            f"De {d['from_year']} à {d['to_year']}: effet primes {_fmt(d['premium_effect'])}, "
            f"effet sinistralité {_fmt(d['loss_ratio_effect'])} (dominant: {d['dominant_effect']})."
        )
        return {"data": data, "summary": summary}

    def _tool_compare_periods(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        year_a = _int_arg(arguments, "year_a")
        year_b = _int_arg(arguments, "year_b")
        data = self._cached(
            portfolio,
            "compare_periods",
            {"year_a": year_a, "year_b": year_b, **self._assumptions()},
            lambda: engine_compare_periods(
                portfolio, year_a=year_a, year_b=year_b, expense_ratio=self.expense_ratio, method=self.method, fallback=self.fallback
            ),
        )
        dec = data["decomposition"]
        summary = (
            f"{year_a} -> {year_b}: primes {_fmt(data['deltas']['premium'])}, "
            f"ultimes {_fmt(data['deltas']['ultimate_losses'])}, S/P {_fmt(data['deltas']['loss_ratio'], 4)} "
            f"({data['loss_ratio_direction']}); effet primes {_fmt(dec['premium_effect'])}, "
            f"effet sinistralité {_fmt(dec['loss_ratio_effect'])}."
        )
        return {"data": data, "summary": summary}

    def _tool_development_analysis(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)

        def compute() -> dict[str, Any]:
            result = engine_development_analysis(portfolio)
            data = {key: value for key, value in result.items() if key != "table"}
            data["rows"] = result["table"].reset_index().to_dict(orient="records")
            return data

        data = self._cached(portfolio, "development_analysis", {}, compute)
        summary = (
            f"Développement tardif défavorable: {data['late_development']}; "
            f"facteur tardif pondéré {_fmt(data['weighted_late_factor'], 4)}; S/P encouru initial "
            f"{_fmt(data['weighted_initial_loss_ratio'], 4)}; diagnostic {data['diagnosis']}; "
            f"années adverses {data['n_adverse_years']}."
        )
        return {"data": data, "summary": summary}

    def _tool_method_sensitivity(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        methods = _methods_arg(arguments)

        def compute() -> dict[str, Any]:
            result = compare_methods(portfolio, methods=methods, expense_ratio=self.expense_ratio)
            mack = result.get("mack")
            if mack:
                result["mack"] = {
                    "total_reserve": mack["total_reserve"],
                    "total_se": mack["total_se"],
                    "total_cv": mack["total_cv"],
                    "rows": [
                        {k: row[k] for k in ("origin_year", "reserve", "se", "cv")} for row in mack["rows"]
                    ],
                }
            return result

        data = self._cached(
            portfolio, "method_sensitivity", {"methods": methods, "expense_ratio": self.expense_ratio}, compute
        )
        parts = ", ".join(f"{row['method']} {_fmt(row['technical_result'])}" for row in data["methods"])
        mack = data.get("mack") or {}
        summary = (
            f"Résultat technique par méthode: {parts}. Signe: {data['sign']} "
            f"({data['n_methods_negative']}/{data['n_methods']} négatives)."
        )
        if mack.get("total_se") is not None:
            summary += (
                f" Écart-type de Mack {_fmt(mack['total_se'])} (CV {_fmt(mack['total_cv'], 4)}); "
                f"|résultat| / écart-type {_fmt(data['result_to_mack_se'], 4)}."
            )
        return {"data": data, "summary": summary}

    def _tool_compare_to_market(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        metric = arguments.get("metric")
        if metric not in MARKET_METRICS:
            raise ToolError(f"metric doit être parmi {sorted(MARKET_METRICS)}")
        year = _int_arg(arguments, "year", required=False)
        data = self._cached(
            portfolio,
            "compare_to_market",
            {"metric": metric, "year": year, **self._assumptions()},
            lambda: engine_compare_to_market(
                portfolio, metric=metric, year=year, expense_ratio=self.expense_ratio, method=self.method, fallback=self.fallback
            ),
        )
        summary = (
            f"{metric} {_fmt(data['target_value'], 4)} vs médiane {_fmt(data['market_median'], 4)} "
            f"(Q1 {_fmt(data['market_q1'], 4)}, Q3 {_fmt(data['market_q3'], 4)}), "
            f"{data['n_peers']} pairs, position {data['position']}."
        )
        return {"data": data, "summary": summary}

    def _tool_run_backtest(self, arguments: dict[str, Any]) -> dict[str, Any]:
        portfolio = _portfolio_from_args(arguments)
        cutoff = _int_arg(arguments, "cutoff_year", required=False)
        methods = _methods_arg(arguments)

        def compute() -> dict[str, Any]:
            result = rolling_backtest(portfolio, methods=methods, cutoffs=[cutoff] if cutoff is not None else None)
            keep = ("method", "cutoff_year", "n_origins", "expected_emergence", "actual_emergence",
                    "emergence_error", "ave_ratio", "ultimate_at_cutoff", "ultimate_today",
                    "relative_drift", "adverse_years", "favourable_years")
            result["results"] = [{k: row[k] for k in keep} for row in result["results"]]
            detail_keep = ("origin_year", "lag_at_cutoff", "lag_at_valuation", "expected_paid", "actual_paid",
                           "ultimate_at_cutoff", "ultimate_today", "relative_drift")
            result["detail"]["rows"] = [{k: row[k] for k in detail_keep} for row in result["detail"]["rows"]]
            return result

        data = self._cached(portfolio, "run_backtest", {"cutoff": cutoff, "methods": methods}, compute)
        best = data["ranking"][0]
        reference = data.get("reference") or best
        summary = (
            f"Coupures {data['cutoffs']}: meilleure stabilité {best['method']} (dérive moyenne "
            f"{_fmt(best['mean_abs_relative_drift'], 4)}). Méthode de référence {reference['method']}: "
            f"biais {_fmt(reference['bias'], 4)} ({reference['direction']}), AvE moyen "
            f"{_fmt(reference['mean_ave_ratio'], 4)}."
        )
        return {"data": data, "summary": summary}


def validate_conclusion(conclusion: dict[str, Any], evidence: dict[str, dict[str, Any]]) -> tuple[bool, list[str], list[str]]:
    """Check the final structure and the minimum evidence requirement.

    A conclusion may declare ``explication_suffisante=false`` (the cause stays
    undetermined); it must then state at least one limit or next step.
    """

    errors: list[str] = []
    if not isinstance(conclusion, dict):
        return False, ["La conclusion doit être un objet JSON"], []
    if not str(conclusion.get("conclusion", "")).strip():
        errors.append("Le champ 'conclusion' est vide")
    sufficient = conclusion.get("explication_suffisante")
    if not isinstance(sufficient, bool):
        errors.append("'explication_suffisante' doit être un booléen")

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

    hypotheses = conclusion.get("hypotheses", [])
    if hypotheses is not None and not isinstance(hypotheses, list):
        errors.append("'hypotheses' doit être une liste")
        hypotheses = []
    for index, hypothesis in enumerate(hypotheses or []):
        if not isinstance(hypothesis, dict):
            errors.append(f"hypothèse {index} n'est pas un objet")
            continue
        if not str(hypothesis.get("hypothese", "")).strip():
            errors.append(f"hypothèse {index} n'a pas d'intitulé")
        if hypothesis.get("statut") not in HYPOTHESIS_STATUSES:
            errors.append(f"hypothèse {index}: statut doit être parmi {list(HYPOTHESIS_STATUSES)}")
        for evidence_id in hypothesis.get("evidence_ids") or []:
            if evidence_id not in evidence:
                errors.append(f"hypothèse {index} cite une preuve inconnue: {evidence_id}")
            else:
                cited.append(str(evidence_id))

    if len(set(cited)) < 2:
        errors.append("Au moins deux evidence_id distincts et valides sont nécessaires")

    chiffres = conclusion.get("chiffres_cles")
    if not isinstance(chiffres, (list, dict)) or not chiffres:
        errors.append("'chiffres_cles' doit être une liste ou un objet non vide")

    limites = conclusion.get("limites")
    if not isinstance(limites, list):
        errors.append("'limites' doit être une liste")
    if sufficient is False and not (limites or conclusion.get("prochaines_etapes")):
        errors.append("Une explication partielle doit préciser ses limites ou les prochaines étapes")

    return not errors, errors, sorted(set(cited))


def tool_schemas() -> list[dict[str, Any]]:
    """Return the OpenAI tool-calling schemas, including the final submission tool."""

    return [json.loads(json.dumps(schema)) for schema in TOOL_SCHEMAS]
