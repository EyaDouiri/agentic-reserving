"""LLM interface and two interchangeable implementations.

``OpenAICompatibleClient`` uses native tool calling through an OpenAI-compatible
HTTP endpoint.  ``HeuristicClient`` is a deterministic offline policy used by
the tests and by ``eval/run_eval.py --offline``; it follows the same
hypothesis -> tool -> observation cycle without an external model.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class LLMError(RuntimeError):
    """Base class for LLM configuration and transport errors."""


class LLMConfigError(LLMError):
    """Raised when the provider environment is incomplete."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] | None = None


class LLMClient(Protocol):
    """Minimal provider-agnostic interface used by the agent loop."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        observations: list[dict[str, Any]] | None = None,
        context: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        ...


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)


class OpenAICompatibleClient:
    """Native tool-calling client for OpenAI-compatible chat completions."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.1,
        max_tokens: int = 1200,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "OpenAICompatibleClient":
        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL")
        if not api_key:
            raise LLMConfigError("LLM_API_KEY (ou OPENAI_API_KEY) n'est pas défini")
        if not model:
            raise LLMConfigError("LLM_MODEL (ou OPENAI_MODEL) n'est pas défini")
        return cls(
            api_key=api_key,
            model=model,
            base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1200")),
            timeout=float(os.getenv("LLM_TIMEOUT", "60")),
        )

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        observations: list[dict[str, Any]] | None = None,
        context: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "ReservingInvestigator/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(f"HTTP {exc.code} du fournisseur LLM: {detail[:500]}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"Connexion au fournisseur LLM impossible: {exc.reason}") from exc

        try:
            data = json.loads(body)
            message = data["choices"][0]["message"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Réponse LLM inattendue: {body[:500]}") from exc

        calls: list[ToolCall] = []
        for index, raw_call in enumerate(message.get("tool_calls") or []):
            function = raw_call.get("function") or {}
            name = function.get("name")
            if not name:
                raise LLMError("Appel d'outil sans nom dans la réponse LLM")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError as exc:
                    raise LLMError(f"Arguments JSON invalides pour {name}: {arguments[:200]}") from exc
            if not isinstance(arguments, dict):
                raise LLMError(f"Arguments non objet pour {name}")
            calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                    name=str(name),
                    arguments=arguments,
                )
            )

        return LLMResponse(content=_message_text(message.get("content")), tool_calls=calls, raw=data)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _f(value: Any, decimals: int = 2) -> str:
    number = _number(value)
    if number is None:
        return "n/a"
    return f"{number:.{decimals}f}"


class HeuristicClient:
    """Deterministic offline investigator.

    It is not a language model.  It is kept as a reproducible baseline for the
    evaluation and as a fallback when no provider is configured.  Its numbers
    are copied from tool outputs, never computed.
    """

    def __init__(self) -> None:
        self._counter = 0

    def _call(self, name: str, arguments: dict[str, Any], thought: str) -> LLMResponse:
        self._counter += 1
        return LLMResponse(
            content=thought,
            tool_calls=[
                ToolCall(id=f"call_{self._counter:03d}_{uuid.uuid4().hex[:6]}", name=name, arguments=arguments)
            ],
        )

    @staticmethod
    def _find(observations: list[dict[str, Any]], tool: str, **match: Any) -> dict[str, Any] | None:
        for envelope in reversed(observations):
            if not envelope.get("ok") or envelope.get("tool") != tool:
                continue
            arguments = envelope.get("arguments") or {}
            if all(arguments.get(key) == value for key, value in match.items()):
                return envelope
        return None

    @staticmethod
    def _attempted(observations: list[dict[str, Any]], tool: str, **match: Any) -> bool:
        for envelope in observations:
            if envelope.get("tool") != tool:
                continue
            arguments = envelope.get("arguments") or {}
            if all(arguments.get(key) == value for key, value in match.items()):
                return True
        return False

    def _submit(self, observations: list[dict[str, Any]]) -> LLMResponse:
        kpis = self._find(observations, "get_kpis")
        ay = self._find(observations, "drill_down", dimension="accident_year")
        dev = self._find(observations, "development_analysis")
        market = self._find(observations, "compare_to_market", metric="loss_ratio")
        market_cr = self._find(observations, "compare_to_market", metric="combined_ratio")
        periods = self._find(observations, "compare_periods")
        backtest = self._find(observations, "run_backtest")

        if kpis is None:
            return self._call("get_kpis", {"portfolio": self._portfolio}, "Je dois d'abord constater les KPI.")

        k = kpis["data"]
        tr = _number(k.get("technical_result"))
        lr = _number(k.get("loss_ratio"))
        cr = _number(k.get("combined_ratio"))
        premium = _number(k.get("premium"))
        expense_ratio = _number(k.get("expense_ratio_hypothesis"))

        causes: list[dict[str, Any]] = []
        evidence_ids: list[str] = []
        key_figures: list[dict[str, Any]] = []

        def add_cause(description: str, evidence_id: str | None, category: str) -> None:
            if evidence_id:
                causes.append({"description": description, "evidence_ids": [evidence_id], "category": category})
                evidence_ids.append(evidence_id)

        if ay:
            rows = ay["data"].get("rows", [])
            if rows:
                top = rows[0]
                second = rows[1] if len(rows) > 1 else None
                text = (
                    f"L'année de survenance {top['origin_year']} concentre la contribution la plus "
                    f"négative au résultat technique ({_f(top['technical_result'])} k USD)"
                )
                if second:
                    text += (
                        f", suivie de {second['origin_year']} ({_f(second['technical_result'])} k USD)"
                    )
                add_cause(text + ".", ay.get("evidence_id"), "accident_year")
                key_figures.append(
                    {
                        "label": f"Contribution résultat {top['origin_year']}",
                        "value": top["technical_result"],
                        "unit": "k USD",
                        "evidence_id": ay["evidence_id"],
                    }
                )

        if dev:
            d = dev["data"]
            if d.get("late_development"):
                text = (
                    f"Le développement tardif est défavorable: facteur tardif pondéré "
                    f"{_f(d.get('weighted_late_factor'), 4)} et {d.get('n_adverse_years')} années "
                    f"de survenance adverses."
                )
            else:
                text = (
                    f"Le développement tardif n'est pas défavorable: facteur tardif pondéré "
                    f"{_f(d.get('weighted_late_factor'), 4)}; le diagnostic est {d.get('diagnosis')} "
                    f"avec un loss ratio initial de {_f(d.get('weighted_initial_loss_ratio'), 4)}."
                )
            add_cause(text, dev.get("evidence_id"), "development")
            key_figures.append(
                {
                    "label": "Facteur de développement tardif",
                    "value": d.get("weighted_late_factor"),
                    "unit": "ratio",
                    "evidence_id": dev["evidence_id"],
                }
            )

        if lr is not None and cr is not None and lr < 1 < cr:
            add_cause(
                f"Le loss ratio ({_f(lr, 4)}) est inférieur à 1, mais le combined ratio "
                f"({_f(cr, 4)}) dépasse 1 sous l'hypothèse de frais {_f(expense_ratio, 4)}.",
                kpis.get("evidence_id"),
                "expense",
            )

        if market:
            m = market["data"]
            position = {
                "better": "meilleur que",
                "worse": "moins bon que",
                "in_line": "en ligne avec",
            }.get(m.get("position"), str(m.get("position")))
            add_cause(
                f"Le loss ratio ({_f(m.get('target_value'), 4)}) est {position} "
                f"la médiane de la branche ({_f(m.get('market_median'), 4)}), "
                f"avec des quartiles {_f(m.get('market_q1'), 4)} et {_f(m.get('market_q3'), 4)} "
                f"sur {m.get('n_peers')} pairs.",
                market.get("evidence_id"),
                "market",
            )
            key_figures.append(
                {
                    "label": "Médiane loss ratio de la branche",
                    "value": m.get("market_median"),
                    "unit": "ratio",
                    "evidence_id": market["evidence_id"],
                }
            )
        elif market_cr:
            m = market_cr["data"]
            position = {
                "better": "meilleur que",
                "worse": "moins bon que",
                "in_line": "en ligne avec",
            }.get(m.get("position"), str(m.get("position")))
            add_cause(
                f"Le combined ratio ({_f(m.get('target_value'), 4)}) est {position} "
                f"la médiane de la branche ({_f(m.get('market_median'), 4)}).",
                market_cr.get("evidence_id"),
                "market",
            )

        if periods:
            p = periods["data"]
            delta = _number(p.get("deltas", {}).get("loss_ratio"))
            add_cause(
                f"Entre {p['year_a']['year']} et {p['year_b']['year']}, le loss ratio varie de "
                f"{_f(delta, 4)} ({p.get('loss_ratio_direction')}).",
                periods.get("evidence_id"),
                "trend",
            )

        if backtest:
            b = backtest["data"]
            if b.get("under_reserved_years", 0) > 0:
                add_cause(
                    f"Le backtest au cutoff {b.get('cutoff_year')} indique "
                    f"{b.get('under_reserved_years')} années sous-provisionnées et "
                    f"{b.get('over_reserved_years')} sur-provisionnées "
                    f"(écart agrégé {_f(b.get('aggregate_relative_error'), 4)}).",
                    backtest.get("evidence_id"),
                    "backtest",
                )

        if tr is not None:
            key_figures.insert(
                0,
                {
                    "label": "Résultat technique",
                    "value": tr,
                    "unit": "k USD",
                    "evidence_id": kpis["evidence_id"],
                },
            )
        if lr is not None:
            key_figures.insert(
                1,
                {
                    "label": "Loss ratio",
                    "value": lr,
                    "unit": "ratio",
                    "evidence_id": kpis["evidence_id"],
                },
            )
        if cr is not None:
            key_figures.insert(
                2,
                {
                    "label": "Combined ratio",
                    "value": cr,
                    "unit": "ratio",
                    "evidence_id": kpis["evidence_id"],
                },
            )

        if not causes:
            add_cause(
                f"Le résultat technique est {_f(tr)} k USD et le loss ratio est {_f(lr, 4)}.",
                kpis.get("evidence_id"),
                "other",
            )

        top_text = ""
        if ay and ay["data"].get("rows"):
            top = ay["data"]["rows"][0]
            top_text = f" La contribution la plus négative vient de l'année {top['origin_year']} ({_f(top['technical_result'])} k USD)."
        verdict = "négatif" if tr is not None and tr < 0 else "positif ou non concluant"
        conclusion = (
            f"Le résultat technique est {verdict} ({_f(tr)} k USD) pour des primes acquises de "
            f"{_f(premium)} k USD.{top_text} "
            f"Le diagnostic de développement est {dev['data'].get('diagnosis') if dev else 'non disponible'}, "
            f"et l'hypothèse de frais de {_f(expense_ratio, 4)} reste explicite."
        )

        limites = [
            f"Le taux de frais de {_f(expense_ratio, 4)} est une hypothèse: le jeu CAS ne contient pas de frais.",
            "Les ultimes sont des projections chain-ladder; les petits portefeuilles peuvent produire des facteurs instables.",
            "La base ne contient ni sinistres individuels ni données de marché externes.",
        ]
        if backtest:
            b = backtest["data"]
            limites.append(
                f"Backtest au cutoff {b.get('cutoff_year')}: {b.get('under_reserved_years')} années "
                f"sous-provisionnées et {b.get('over_reserved_years')} sur-provisionnées "
                f"(écart agrégé {_f(b.get('aggregate_relative_error'), 4)})."
            )

        key_figures = [figure for figure in key_figures if _number(figure.get("value")) is not None]
        valid_ids = {e["evidence_id"] for e in observations if e.get("ok") and e.get("evidence_id")}
        cited = [evidence_id for evidence_id in evidence_ids if evidence_id in valid_ids]
        return LLMResponse(
            content="Les preuves chiffrées sont suffisantes; je soumets la conclusion.",
            tool_calls=[
                ToolCall(
                    id=f"call_{uuid.uuid4().hex[:12]}",
                    name="submit_conclusion",
                    arguments={
                        "conclusion": conclusion,
                        "causes": causes,
                        "chiffres_cles": key_figures,
                        "limites": limites,
                        "explication_suffisante": len(set(cited)) >= 2,
                    },
                )
            ],
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        observations: list[dict[str, Any]] | None = None,
        context: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        observations = observations or []
        context = context or {}
        self._portfolio = context.get("portfolio") or {"insurer": "", "lob": ""}
        max_iterations = int(context.get("max_iterations", 8))
        iteration = int(context.get("iteration", 1))
        remaining = max_iterations - iteration

        kpis = self._find(observations, "get_kpis")
        if kpis is None:
            return self._call(
                "get_kpis",
                {"portfolio": self._portfolio},
                "Je commence par constater le résultat technique, les primes, les ultimes et le loss ratio.",
            )

        ay = self._find(observations, "drill_down", dimension="accident_year")
        if ay is None and not self._attempted(observations, "drill_down", dimension="accident_year"):
            return self._call(
                "drill_down",
                {"portfolio": self._portfolio, "dimension": "accident_year"},
                "Je cherche quelles années de survenance portent la contribution négative.",
            )

        dev = self._find(observations, "development_analysis")
        if dev is None and not self._attempted(observations, "development_analysis"):
            return self._call(
                "development_analysis",
                {"portfolio": self._portfolio},
                "Je distingue un niveau initial élevé d'un développement tardif défavorable.",
            )

        market = self._find(observations, "compare_to_market", metric="loss_ratio")
        if market is None and not self._attempted(observations, "compare_to_market", metric="loss_ratio"):
            return self._call(
                "compare_to_market",
                {"portfolio": self._portfolio, "metric": "loss_ratio"},
                "Je situe le loss ratio du portefeuille par rapport à sa branche.",
            )

        k = kpis["data"]
        lr = _number(k.get("loss_ratio"))
        cr = _number(k.get("combined_ratio"))
        expense_driven = lr is not None and cr is not None and lr < 1 < cr

        if (
            expense_driven
            and remaining >= 1
            and self._find(observations, "compare_to_market", metric="combined_ratio") is None
            and not self._attempted(observations, "compare_to_market", metric="combined_ratio")
        ):
            return self._call(
                "compare_to_market",
                {"portfolio": self._portfolio, "metric": "combined_ratio"},
                "Le loss ratio est sous 1 mais le combined ratio au-dessus: je vérifie aussi le combined ratio face au marché.",
            )

        years = [int(year) for year in k.get("years", []) if year is not None]
        if len(years) >= 2 and remaining >= 1:
            periods = self._find(observations, "compare_periods")
            if periods is None and not self._attempted(observations, "compare_periods"):
                return self._call(
                    "compare_periods",
                    {"portfolio": self._portfolio, "year_a": min(years), "year_b": max(years)},
                    "Je vérifie la dérive du loss ratio entre le début et la fin de la période.",
                )

        if len(years) >= 3 and remaining >= 1:
            backtest = self._find(observations, "run_backtest")
            cutoff = max(years) - 2
            if backtest is None and not self._attempted(observations, "run_backtest"):
                return self._call(
                    "run_backtest",
                    {"portfolio": self._portfolio, "cutoff_year": cutoff},
                    "Je contrôle la stabilité du chain-ladder par backtesting sur triangle tronqué.",
                )

        return self._submit(observations)
