"""Deterministic offline investigator.

``HeuristicClient`` is not a language model.  It is a coded actuarial
investigation policy that uses exactly the same tools, loop and conclusion
format as an LLM client, so the whole system can be run, tested and evaluated
without a provider.  It still *investigates* rather than replaying a script:

1. **Routing.**  The question is mapped to an intent (deficit, data quality,
   backtest, reserves, market, trend, development, accident years).
2. **Waves.**  Each intent is a sequence of waves.  A wave groups independent
   checks that run together; the content of the next wave depends on what the
   previous ones returned (e.g. a backtest is only requested when the result
   depends on the method, the development is adverse or the loss sits on the
   most recent, least developed years; with critical data anomalies the
   economic analysis stops, because ratios computed on broken data mean
   nothing).
3. **Hypotheses.**  The conclusion lists competing explanations, each marked
   ``confirmee``, ``ecartee`` or ``indeterminee`` with its evidence.

Every number written in the conclusion is copied from a tool output.  The
client never computes an actuarial quantity.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from src.messages import LLMResponse, ToolCall

INTENT_LABELS = {
    "deficit": "explication d'un résultat technique",
    "data_quality": "cohérence d'un S/P et qualité des données",
    "backtest": "fiabilité des méthodes par backtest",
    "reserves": "niveau et incertitude des provisions",
    "market": "positionnement face au marché",
    "trend": "évolution des primes et de la sinistralité",
    "development": "développement des sinistres",
    "years": "années de survenance contributrices",
}

_INTENT_RULES: list[tuple[str, list[str]]] = [
    ("data_quality", [r"s\s*/\s*p\b[^?.]*n[ée]gati", r"ratio[^?.]*n[ée]gati", r"anomal", r"qualit[ée]",
                      r"incoh[ée]ren", r"aberran", r"donn[ée]es?\s+(fiable|erron|fausse|sale)", r"sinistres?\s+n[ée]gati"]),
    ("backtest", [r"back.?test", r"fiab", r"robust", r"stabilit", r"quelle\s+m[ée]thode", r"choisir",
                  r"historiquement", r"sous.?estim", r"sur.?estim"]),
    ("reserves", [r"provision", r"r[ée]serves?\b", r"\bibnr\b", r"incertitude", r"\bmack\b", r"suffisan",
                  r"bornhuetter|ferguson|chain.?ladder", r"m[ée]thodes?"]),
    ("market", [r"march[ée]", r"\bpairs?\b", r"concurren", r"benchmark", r"autres\s+assureurs", r"positionn"]),
    ("trend", [r"\bprimes?\b", r"tendance", r"[ée]volution", r"baiss", r"hausse", r"augment", r"d[ée]rive", r"tarif"]),
    ("development", [r"d[ée]veloppement", r"tardif", r"\bmali\b", r"\bboni\b", r"liquidation"]),
    ("years", [r"quelles?\s+ann[ée]es", r"contribu", r"ann[ée]es?\s+(qui|les\s+plus)"]),
]
_DEFICIT_CUES = [r"pourquoi", r"n[ée]gati", r"perte", r"d[ée]ficit", r"r[ée]sultat", r"\bpourquoi\b", r"expliqu"]
# Generic sub-aspects a "why is it negative?" question absorbs as sub-steps; a
# question naming a mechanism (development, method, market) keeps its own intent.
_ABSORBED_BY_DEFICIT = {"trend"}


def classify_question(question: str) -> str:
    """Map a free-text question to an investigation intent."""

    text = (question or "").casefold()
    matched = [intent for intent, patterns in _INTENT_RULES if any(re.search(p, text) for p in patterns)]
    is_deficit = any(re.search(p, text) for p in _DEFICIT_CUES)
    if not matched:
        return "deficit"
    first = matched[0]
    if is_deficit and first in _ABSORBED_BY_DEFICIT:
        return "deficit"
    return first


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _f(value: Any, decimals: int = 2) -> str:
    number = _number(value)
    return "n/a" if number is None else f"{number:.{decimals}f}"


def _r(value: Any) -> str:
    return _f(value, 4)


@dataclass
class Step:
    tool: str
    arguments: dict[str, Any]
    rationale: str


class Facts:
    """Read-only view over the successful observations, by tool."""

    def __init__(self, observations: list[dict[str, Any]]) -> None:
        self.observations = observations

    def get(self, tool: str, **match: Any) -> dict[str, Any] | None:
        for envelope in reversed(self.observations):
            if not envelope.get("ok") or envelope.get("tool") != tool:
                continue
            arguments = envelope.get("arguments") or {}
            if all(arguments.get(key) == value for key, value in match.items()):
                return envelope
        return None

    def data(self, tool: str, **match: Any) -> dict[str, Any] | None:
        envelope = self.get(tool, **match)
        return envelope["data"] if envelope else None

    def eid(self, tool: str, **match: Any) -> str | None:
        envelope = self.get(tool, **match)
        return envelope.get("evidence_id") if envelope else None

    def attempted(self, step: Step) -> bool:
        for envelope in self.observations:
            if envelope.get("tool") != step.tool:
                continue
            arguments = envelope.get("arguments") or {}
            if all(arguments.get(key) == value for key, value in step.arguments.items() if key != "portfolio"):
                return True
        return False

    # Frequently used signals ------------------------------------------------
    @property
    def kpis(self) -> dict[str, Any] | None:
        return self.data("get_kpis", year=None) or self.data("get_kpis")

    @property
    def data_critical(self) -> bool:
        quality = self.data("data_quality")
        return bool(quality and quality.get("n_critical", 0) > 0)


class HeuristicClient:
    """Deterministic, question-aware investigation policy."""

    def __init__(self) -> None:
        self._counter = 0
        self._portfolio: dict[str, str] = {"insurer": "", "lob": ""}
        self.intent: str | None = None

    # ------------------------------------------------------------------ steps
    def _p(self, **extra: Any) -> dict[str, Any]:
        return {"portfolio": self._portfolio, **extra}

    def _kpi(self) -> Step:
        return Step("get_kpis", self._p(), "Constater: primes, S/P payé, encouru et ultime, S/P d'équilibre et résultat.")

    def _quality(self) -> Step:
        return Step("data_quality", self._p(), "Avant d'interpréter un ratio, vérifier que primes et triangles sont cohérents.")

    def _years(self) -> Step:
        return Step("drill_down", self._p(dimension="accident_year"), "Localiser: quelles années de survenance portent la perte ?")

    def _lags(self) -> Step:
        return Step("drill_down", self._p(dimension="development_lag"), "À quels délais la charge apparaît-elle ?")

    def _trend(self) -> Step:
        return Step("trend_analysis", self._p(), "Les primes ont-elles baissé, ou le S/P a-t-il augmenté ? Décomposition exacte.")

    def _development(self) -> Step:
        return Step("development_analysis", self._p(), "Niveau élevé dès l'origine ou dérive des provisions (mali) ?")

    def _methods(self) -> Step:
        return Step("method_sensitivity", self._p(), "Le déficit est-il un artefact de la méthode ? Comparer les méthodes et l'erreur de Mack.")

    def _market(self, metric: str = "loss_ratio") -> Step:
        return Step("compare_to_market", self._p(metric=metric), f"Situer {metric} face aux pairs de la branche.")

    def _backtest(self) -> Step:
        return Step("run_backtest", self._p(), "La méthode a-t-elle historiquement sous- ou sur-estimé sur ce portefeuille ?")

    def _periods(self, facts: Facts) -> list[Step]:
        trend = facts.data("trend_analysis")
        if not trend or trend.get("best_year") == trend.get("worst_year"):
            return []
        return [
            Step(
                "compare_periods",
                self._p(year_a=trend["best_year"], year_b=trend["worst_year"]),
                "Comparer la meilleure et la pire année pour isoler l'effet primes et l'effet sinistralité.",
            )
        ]

    # ------------------------------------------------------------------ waves
    def _deep_dive(self, facts: Facts) -> list[Step]:
        """Conditional wave: dig where the previous results show a signal."""

        steps: list[Step] = []
        reasons = []
        methods = facts.data("method_sensitivity") or {}
        development = facts.data("development_analysis") or {}
        years = facts.data("drill_down", dimension="accident_year") or {}
        kpis = facts.kpis or {}
        recent = set((kpis.get("years") or [])[-2:])
        top = (years.get("rows") or [{}])[0].get("origin_year")
        if methods.get("sign") == "depends_on_method":
            reasons.append("le signe du résultat dépend de la méthode")
        if development.get("late_development"):
            reasons.append("le développement tardif est défavorable")
        if top in recent:
            reasons.append(f"la pire année ({top}) est parmi les moins développées")
        if reasons and len(kpis.get("years") or []) >= 4:
            step = self._backtest()
            step.rationale = "Creuser la fiabilité de la projection, car " + " et ".join(reasons) + "."
            steps.append(step)
        trend = facts.data("trend_analysis") or {}
        if trend.get("premium_trend") == "decreasing":
            steps.extend(self._periods(facts))
        return steps

    def _plan(self, intent: str) -> list[Callable[[Facts], list[Step]]]:
        stop_if_broken = lambda facts: facts.data_critical  # noqa: E731

        def guarded(builder: Callable[[Facts], list[Step]]) -> Callable[[Facts], list[Step]]:
            return lambda facts: [] if stop_if_broken(facts) else builder(facts)

        deficit = [
            lambda f: [self._kpi(), self._quality()],
            lambda f: [self._years()] if f.data_critical else [self._years(), self._trend(), self._development()],
            guarded(lambda f: [self._methods(), self._market()]),
            guarded(self._deep_dive),
        ]
        plans: dict[str, list[Callable[[Facts], list[Step]]]] = {
            "deficit": deficit,
            "data_quality": deficit,
            "backtest": [
                lambda f: [self._kpi(), self._quality()],
                lambda f: [self._backtest(), self._methods()],
            ],
            "reserves": [
                lambda f: [self._kpi(), self._quality()],
                lambda f: [self._methods(), self._development()],
                guarded(lambda f: [self._backtest()]),
            ],
            "market": [
                lambda f: [self._kpi()],
                lambda f: [self._market("loss_ratio"), self._market("premium"), self._trend()],
            ],
            "trend": [
                lambda f: [self._kpi(), self._quality()],
                guarded(lambda f: [self._trend()]),
                guarded(self._periods),
            ],
            "development": [
                lambda f: [self._kpi()],
                lambda f: [self._development(), self._lags()],
                guarded(lambda f: [self._backtest()] if (f.data("development_analysis") or {}).get("late_development") else []),
            ],
            "years": [
                lambda f: [self._kpi()],
                lambda f: [self._years(), self._trend()],
                guarded(self._periods),
            ],
        }
        return plans[intent]

    def _call(self, steps: list[Step], content: str) -> LLMResponse:
        calls = []
        for step in steps:
            self._counter += 1
            calls.append(
                ToolCall(
                    id=f"call_{self._counter:03d}_{uuid.uuid4().hex[:6]}",
                    name=step.tool,
                    arguments=step.arguments,
                    rationale=step.rationale,
                )
            )
        return LLMResponse(content=content, tool_calls=calls)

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
        self._portfolio = context.get("portfolio") or self._portfolio
        question = str(context.get("question") or "")
        self.intent = classify_question(question)
        max_iterations = int(context.get("max_iterations", 8))
        iteration = int(context.get("iteration", 1))
        facts = Facts(observations)

        if iteration < max_iterations:
            for index, wave in enumerate(self._plan(self.intent), start=1):
                steps = [step for step in wave(facts) if not facts.attempted(step)]
                if steps:
                    if index == 1:
                        content = (
                            f"Question comprise comme : {INTENT_LABELS[self.intent]}. Je commence par le constat "
                            "et le contrôle des données, puis je teste les hypothèses concurrentes une à une."
                        )
                    else:
                        content = self._wave_comment(facts)
                    return self._call(steps, content)

        conclusion = build_conclusion(self.intent, facts)
        return LLMResponse(
            content="Les hypothèses pertinentes ont été testées; je soumets la conclusion sourcée.",
            tool_calls=[
                ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name="submit_conclusion", arguments=conclusion)
            ],
        )

    @staticmethod
    def _wave_comment(facts: Facts) -> str:
        notes = []
        kpis = facts.kpis
        if kpis:
            notes.append(
                "résultat négatif" if kpis.get("is_negative") else "résultat positif"
            )
        quality = facts.data("data_quality")
        if quality:
            notes.append(
                "données inexploitables en l'état" if quality.get("n_critical") else
                "données avec avertissements" if quality.get("n_warning") else "données cohérentes"
            )
        if facts.data("method_sensitivity"):
            sign = facts.data("method_sensitivity").get("sign")
            notes.append("signe robuste aux méthodes" if sign != "depends_on_method" else "signe dépendant de la méthode")
        prefix = "Observations à ce stade : " + ", ".join(notes) + ". " if notes else ""
        return prefix + "Je poursuis là où les résultats montrent un signal."


# --------------------------------------------------------------------------- #
# Conclusion
# --------------------------------------------------------------------------- #
#
# Each hypothesis carries a short justification (shown next to its status) and
# a sentence written for the narrative answer.  Numbers are copied from tool
# outputs and only reformatted for reading (thousands of dollars, percentages):
# the verifier still finds each of them in the cited evidence.


def _amount(value: Any) -> str:
    """Thousands of USD, rounded to the unit, French thousands separator."""

    number = _number(value)
    if number is None:
        return "n/a"
    # Non-breaking spaces keep "-1 928 k$" on one line.
    digits = f"{abs(number):,.0f}".replace(",", " ")
    return f"{'-' if number < 0 else ''}{digits} k$"


def _pct(value: Any, decimals: int = 1) -> str:
    number = _number(value)
    if number is None:
        return "n/a"
    return f"{number * 100:.{decimals}f}".replace(".", ",") + " %"


def _signed_pct(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "n/a"
    return ("+" if number > 0 else "") + _pct(number)


def _label(method: str) -> str:
    """Readable method name from the registry (falls back to the identifier)."""

    try:
        from src.engine.methods import get_method

        return get_method(method).label
    except Exception:
        return method


def _x(value: Any, decimals: int = 2) -> str:
    number = _number(value)
    return "n/a" if number is None else f"{number:.{decimals}f}".replace(".", ",")


# Order in which confirmed explanations are told, then what is ruled out.
_STORY = (
    ("data_quality", 0), ("loss_ratio", 0), ("expense", 0),
    ("premium", 1), ("trend", 1), ("accident_year", 1),
    ("development", 2), ("method", 2), ("market", 2), ("backtest", 3),
)


# Categories already told by the direct answer of each intent.
_FOCUS_COVERS = {
    "backtest": {"backtest"},
    "market": {"market"},
    "trend": {"premium"},
    "years": {"premium"},
    "development": {"development"},
}


def _hyp(category: str, title: str, status: str, justification: str, phrase: str, *evidence: str | None) -> dict[str, Any]:
    return {
        "hypothese": title,
        "statut": status,
        "justification": justification,
        "evidence_ids": [e for e in evidence if e],
        "_category": category,
        "_phrase": phrase,
    }


def _hypotheses(facts: Facts) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    k = facts.kpis
    k_id = facts.eid("get_kpis")

    quality = facts.data("data_quality")
    if quality is not None:
        q_id = facts.eid("data_quality")
        codes = ", ".join(flag["code"] for flag in quality["flags"][:4])
        title = "Le ratio est faussé par des anomalies de données"
        if quality["n_critical"]:
            out.append(_hyp("data_quality", title, "confirmee",
                            f"{quality['n_critical']} anomalies critiques : {codes}.",
                            f"Les données comportent {quality['n_critical']} anomalies critiques ({codes}) : "
                            "primes nulles ou négatives, montants de sinistres négatifs. Un S/P calculé sur ces "
                            "montants ne mesure pas la rentabilité, il signale un problème de données à corriger "
                            "avant toute analyse actuarielle.", q_id))
        elif quality["n_warning"]:
            out.append(_hyp("data_quality", title, "indeterminee",
                            f"Pas d'anomalie critique, mais des avertissements : {codes}.",
                            f"Les données sont exploitables, avec des points de vigilance ({codes}) qui rendent "
                            "certains facteurs de développement instables.", q_id))
        else:
            out.append(_hyp("data_quality", title, "ecartee",
                            "Aucune anomalie dans les primes et les triangles.",
                            "Les données sont propres : aucune anomalie dans les primes ni dans les triangles.", q_id))

    if k is not None and _number(k.get("loss_ratio")) is not None and not facts.data_critical:
        lr, cr, be = k.get("loss_ratio"), k.get("combined_ratio"), k.get("breakeven_loss_ratio")
        e = k.get("expense_ratio_hypothesis")
        if lr >= 1:
            out.append(_hyp("loss_ratio", "Les sinistres dépassent à eux seuls les primes", "confirmee",
                            f"S/P ultime {_pct(lr)} : la charge excède les primes avant tout frais.",
                            "La charge sinistre dépasse à elle seule les primes : le portefeuille perd de "
                            "l'argent avant même de payer ses frais.", k_id))
            out.append(_hyp("expense", "Le déficit tient à l'hypothèse de frais", "ecartee",
                            f"Même sans frais, un S/P de {_pct(lr)} rend le résultat négatif.", "", k_id))
        elif cr is not None and cr > 1:
            out.append(_hyp("loss_ratio", "Les sinistres dépassent à eux seuls les primes", "ecartee",
                            f"S/P ultime {_pct(lr)}, sous les primes.", "", k_id))
            out.append(_hyp("expense", "Le déficit tient à l'hypothèse de frais", "confirmee",
                            f"S/P {_pct(lr)} entre l'équilibre ({_pct(be)}) et l'unité ; positif si les frais "
                            f"tombent sous {_pct(k.get('breakeven_expense_ratio'))}.",
                            f"Les sinistres seuls ne dépassent pas les primes : c'est "
                            f"l'hypothèse de frais de {_pct(e, 0)} qui fait basculer le résultat. Il redeviendrait "
                            f"positif avec des frais inférieurs à {_pct(k.get('breakeven_expense_ratio'))} des primes ; "
                            "la conclusion dépend donc d'un paramètre que la base n'observe pas.", k_id))

    trend = facts.data("trend_analysis")
    if trend is not None and not facts.data_critical:
        t_id = facts.eid("trend_analysis")
        d = trend["decomposition_best_to_worst"]
        span = f"{trend['first_year']}-{trend['last_year']}"
        effects = (f"de la meilleure année ({d['from_year']}) à la pire ({d['to_year']}), l'effet sinistralité "
                   f"vaut {_amount(d['loss_ratio_effect'])} et l'effet primes {_amount(d['premium_effect'])}")
        title = "Une baisse des primes explique la dégradation"
        if trend["premium_trend"] == "decreasing" and d["dominant_effect"] == "premium":
            out.append(_hyp("premium", title, "confirmee",
                            f"Primes {_signed_pct(trend['premium_change_first_to_last'])} sur {span} ; {effects}.",
                            f"Les primes ont baissé ({_signed_pct(trend['premium_change_first_to_last'])} sur {span}) "
                            f"et c'est l'effet dominant : {effects}. Sans données d'exposition, on ne peut pas dire "
                            "s'il s'agit d'une baisse de tarif ou de volume.", t_id))
        elif trend["premium_trend"] == "decreasing":
            out.append(_hyp("premium", title, "indeterminee",
                            f"Primes {_signed_pct(trend['premium_change_first_to_last'])}, mais {effects}.",
                            f"Les primes ont baissé ({_signed_pct(trend['premium_change_first_to_last'])} sur {span}), "
                            f"mais ce n'est pas l'effet principal : {effects}.", t_id))
        else:
            out.append(_hyp("premium", title, "ecartee",
                            f"Primes {_signed_pct(trend['premium_change_first_to_last'])} sur {span}.",
                            f"Ce n'est pas un problème de primes : elles ont augmenté de "
                            f"{_pct(trend['premium_change_first_to_last'])} sur {span}.", t_id))
        title = "La sinistralité s'est dégradée dans le temps"
        if trend["loss_ratio_trend"] == "increasing" and trend["loss_ratio_last"] > trend["loss_ratio_first"]:
            out.append(_hyp("trend", title, "confirmee",
                            f"S/P de {_pct(trend['loss_ratio_first'])} en {trend['first_year']} à "
                            f"{_pct(trend['loss_ratio_last'])} en {trend['last_year']}.",
                            f"La sinistralité s'est nettement dégradée : le S/P passe de {_pct(trend['loss_ratio_first'])} "
                            f"en {trend['first_year']} à {_pct(trend['loss_ratio_last'])} en {trend['last_year']} ; {effects}. "
                            "Les primes n'ont pas suivi la hausse de la charge.", t_id))
        else:
            out.append(_hyp("trend", title, "ecartee",
                            f"S/P de {_pct(trend['loss_ratio_first'])} à {_pct(trend['loss_ratio_last'])} ; "
                            f"{trend['years_above_breakeven']} années sur {trend['n_years']} au-dessus de l'équilibre.",
                            f"Ce n'est pas une dérive récente : le S/P recule de {_pct(trend['loss_ratio_first'])} à "
                            f"{_pct(trend['loss_ratio_last'])} sur {span}, mais {trend['years_above_breakeven']} années sur "
                            f"{trend['n_years']} restent au-dessus de l'équilibre. Le niveau de sinistralité est "
                            "structurellement trop élevé pour le tarif.", t_id))

    years = facts.data("drill_down", dimension="accident_year")
    if years is not None and years.get("rows") and years.get("n_negative_years", 0) > 0:
        y_id = facts.eid("drill_down", dimension="accident_year")
        rows = years["rows"]
        title = "La perte est concentrée sur quelques années de survenance"
        share = _pct(years.get("top_two_share_of_losses"), 0)
        if years.get("concentrated"):
            worst = [row for row in rows[:2] if row["technical_result"] < 0]
            if len(worst) == 1:
                text = f"Seule l'année {worst[0]['origin_year']} est négative ({_amount(worst[0]['technical_result'])})."
            else:
                text = (f"{worst[0]['origin_year']} ({_amount(worst[0]['technical_result'])}) et "
                        f"{worst[1]['origin_year']} ({_amount(worst[1]['technical_result'])}) portent {share} des pertes.")
            out.append(_hyp("accident_year", title, "confirmee", text, "La perte est concentrée : " + text[0].lower() + text[1:], y_id))
        else:
            text = (f"{years['n_negative_years']} années négatives sur {years['n_years']} ; les deux plus lourdes "
                    f"({rows[0]['origin_year']} et {rows[1]['origin_year']}) n'en portent que {share}.")
            out.append(_hyp("accident_year", title, "ecartee", text,
                            f"La perte est diffuse et non accidentelle : {text}", y_id))

    development = facts.data("development_analysis")
    if development is not None and not facts.data_critical:
        d_id = facts.eid("development_analysis")
        title = "Les provisions initiales étaient insuffisantes (mali de liquidation)"
        factor = _x(development["weighted_late_factor"])
        if development["late_development"]:
            out.append(_hyp("development", title, "confirmee",
                            f"Facteur tardif {factor}, {development['n_adverse_years']} années adverses.",
                            f"Les provisions initiales étaient insuffisantes : l'encouru a continué de monter après les "
                            f"premières évaluations (facteur tardif {factor}, {development['n_adverse_years']} années "
                            "adverses). Une partie de la perte est un mali de liquidation.", d_id))
        else:
            initial = ""
            if development["diagnosis"] == "initial_level":
                initial = f" ; la charge était connue dès l'origine (S/P encouru initial {_pct(development['weighted_initial_loss_ratio'])})"
            out.append(_hyp("development", title, "ecartee",
                            f"Facteur tardif {factor}, sans dérive{initial}.",
                            f"Ce n'est pas une dérive des provisions : le facteur de développement tardif est de {factor}"
                            f"{initial}.", d_id))

    methods = facts.data("method_sensitivity")
    if methods is not None and not facts.data_critical:
        m_id = facts.eid("method_sensitivity")
        ratio = methods.get("result_to_mack_se")
        span = f"entre {_amount(methods['min_technical_result'])} et {_amount(methods['max_technical_result'])}"
        title = "Le déficit est un artefact de la méthode de projection"
        if methods["sign"] == "depends_on_method":
            out.append(_hyp("method", title, "confirmee",
                            f"{methods['n_methods_negative']} méthodes négatives sur {methods['n_methods']} ; résultat {span}.",
                            f"Attention : le signe du résultat dépend de la méthode ({methods['n_methods_negative']} "
                            f"négatives sur {methods['n_methods']}, résultat {span}). Le déficit n'est pas établi "
                            "tant que le choix de méthode n'est pas arbitré.", m_id))
        elif ratio is not None and ratio < 1:
            out.append(_hyp("method", title, "indeterminee",
                            f"Négatif pour les {methods['n_methods']} méthodes, mais {_x(ratio, 1)} écart-type de Mack.",
                            f"Le résultat est négatif quelle que soit la méthode, mais il ne représente que "
                            f"{_x(ratio, 1)} écart-type de Mack : il reste dans l'incertitude de réserve.", m_id))
        else:
            mack = f" et représente {_x(ratio, 1)} écarts-types de Mack" if ratio is not None else ""
            out.append(_hyp("method", title, "ecartee",
                            f"Même signe pour les {methods['n_methods']} méthodes (résultat {span}){mack}.",
                            f"Ce n'est pas un artefact de calcul : le résultat reste négatif avec les "
                            f"{methods['n_methods']} méthodes testées ({span}){mack}.", m_id))

    market = facts.data("compare_to_market", metric="loss_ratio")
    if market is not None:
        mk_id = facts.eid("compare_to_market", metric="loss_ratio")
        title = "Le portefeuille est structurellement plus sinistré que ses pairs"
        stats = (f"médiane {_pct(market['market_median'])}, Q1 {_pct(market['market_q1'])}, "
                 f"Q3 {_pct(market['market_q3'])}, {market['n_peers']} pairs")
        if market["position"] == "worse":
            out.append(_hyp("market", title, "confirmee",
                            f"S/P {_pct(market['target_value'])}, au-dessus du troisième quartile ({stats}).",
                            f"Face au marché, le portefeuille est plus sinistré que ses pairs : S/P de "
                            f"{_pct(market['target_value'])}, au-dessus du troisième quartile de la branche ({stats}).", mk_id))
        elif market["position"] == "better":
            out.append(_hyp("market", title, "ecartee",
                            f"S/P {_pct(market['target_value'])}, en dessous du premier quartile, meilleur que les pairs ({stats}).",
                            f"Face au marché, le portefeuille fait mieux que ses pairs (S/P de {_pct(market['target_value'])}, "
                            f"en dessous du premier quartile ; {stats}) : le problème touche toute la branche.", mk_id))
        else:
            out.append(_hyp("market", title, "ecartee",
                            f"S/P {_pct(market['target_value'])}, entre les quartiles, en ligne avec les pairs ({stats}).",
                            f"Face au marché, le portefeuille est en ligne avec ses pairs (S/P de "
                            f"{_pct(market['target_value'])}, entre les quartiles ; {stats}) : le déficit reflète "
                            "aussi les conditions de la branche.", mk_id))

    backtest = facts.data("run_backtest")
    if backtest is not None and backtest.get("reference"):
        b_id = facts.eid("run_backtest")
        ref = backtest["reference"]
        title = "La projection est biaisée sur ce portefeuille"
        bias = _signed_pct(ref["bias"])
        if ref["direction"] == "under_estimation":
            out.append(_hyp("backtest", title, "confirmee",
                            f"{_label(ref['method'])} a historiquement sous-estimé (biais {bias}).",
                            f"Point d'attention : par le passé, {_label(ref['method'])} a sous-estimé la charge (biais {bias} "
                            "sur les coupures testées). Le déficit pourrait être plus lourd qu'affiché.", b_id))
        elif ref["direction"] == "over_estimation":
            out.append(_hyp("backtest", title, "confirmee",
                            f"{_label(ref['method'])} a historiquement surestimé (biais {bias}) ; méthode la plus stable : "
                            f"{_label(backtest['best_method'])}.",
                            f"Point d'attention : par le passé, {_label(ref['method'])} a surestimé la charge (biais {bias} sur "
                            f"les coupures testées). Le déficit pourrait être surévalué"
                            + ("." if backtest["best_method"] == ref["method"] else
                               f" ; la méthode la plus stable ici est {_label(backtest['best_method'])}."), b_id))
        else:
            out.append(_hyp("backtest", title, "ecartee",
                            f"Biais historique {bias} pour {_label(ref['method'])}.",
                            f"La projection est fiable sur ce portefeuille : biais historique de {bias} pour {_label(ref['method'])}.", b_id))
    return out


_NEXT_STEPS = {
    "data_quality": "Rapprocher les montants négatifs ou nuls des bordereaux (recours, annulations, corrections) avant toute conclusion actuarielle.",
    "loss_ratio": "Décomposer la charge en fréquence et coût moyen et isoler les sinistres graves (données détaillées non disponibles dans la base agrégée).",
    "expense": "Remplacer le taux de frais hypothétique par les frais réels du portefeuille.",
    "premium": "Distinguer baisse de tarif et baisse d'exposition (nombre de contrats, assiette) : la base ne fournit que les primes.",
    "trend": "Rechercher les causes de la hausse du S/P : inflation des coûts, changement de mix, sélection, évolution juridique.",
    "development": "Revoir les provisions dossier des années adverses et la politique de provisionnement initial.",
    "method": "Arbitrer la méthode sur les années récentes (Bornhuetter-Ferguson) et documenter le choix.",
    "backtest": "Corriger ou pondérer la méthode à la lumière de son biais historique.",
    "market": "Comparer tarifs, garanties et sélection des risques avec les pairs.",
}


_DATA_WARNING_STEP = (
    "Examiner les coefficients de développement atypiques signalés et, si besoin, les exclure ou lisser "
    "les facteurs avant de retenir la projection."
)


def _figure(label: str, value: Any, unit: str, evidence_id: str | None) -> dict[str, Any] | None:
    if evidence_id is None or _number(value) is None:
        return None
    return {"label": label, "value": value, "unit": unit, "evidence_id": evidence_id}


def _key_figures(facts: Facts) -> list[dict[str, Any]]:
    figures: list[dict[str, Any] | None] = []
    k, k_id = facts.kpis, facts.eid("get_kpis")
    if k:
        figures += [
            _figure("Résultat technique", k.get("technical_result"), "k USD", k_id),
            _figure("S/P ultime", k.get("loss_ratio"), "ratio", k_id),
            _figure("S/P d'équilibre", k.get("breakeven_loss_ratio"), "ratio", k_id),
            _figure("Combined ratio", k.get("combined_ratio"), "ratio", k_id),
        ]
    years = facts.data("drill_down", dimension="accident_year")
    if years and years.get("rows"):
        top = years["rows"][0]
        figures.append(_figure(f"Contribution {top['origin_year']}", top["technical_result"], "k USD",
                               facts.eid("drill_down", dimension="accident_year")))
    trend = facts.data("trend_analysis")
    if trend:
        d = trend["decomposition_best_to_worst"]
        t_id = facts.eid("trend_analysis")
        figures += [
            _figure(f"Effet primes {d['from_year']}->{d['to_year']}", d["premium_effect"], "k USD", t_id),
            _figure(f"Effet sinistralité {d['from_year']}->{d['to_year']}", d["loss_ratio_effect"], "k USD", t_id),
        ]
    methods = facts.data("method_sensitivity")
    if methods:
        m_id = facts.eid("method_sensitivity")
        figures += [
            _figure("Résultat minimum selon les méthodes", methods["min_technical_result"], "k USD", m_id),
            _figure("Résultat maximum selon les méthodes", methods["max_technical_result"], "k USD", m_id),
        ]
        if methods.get("mack"):
            figures.append(_figure("Écart-type de Mack des provisions", methods["mack"].get("total_se"), "k USD", m_id))
    backtest = facts.data("run_backtest")
    if backtest and backtest.get("reference"):
        figures.append(_figure("Biais historique de la méthode de référence", backtest["reference"]["bias"], "ratio",
                               facts.eid("run_backtest")))
    market = facts.data("compare_to_market", metric="loss_ratio")
    if market:
        figures.append(_figure("Médiane S/P de la branche", market["market_median"], "ratio",
                               facts.eid("compare_to_market", metric="loss_ratio")))
    return [figure for figure in figures if figure]


def _verdict(facts: Facts) -> str:
    k = facts.kpis
    if not k:
        return "Les indicateurs du portefeuille n'ont pas pu être calculés."
    if facts.data_critical:
        return (f"Le S/P ultime calculé vaut {_pct(k['loss_ratio'])} et le résultat technique "
                f"{_amount(k['technical_result'])}, mais ces chiffres reposent sur des données anormales.")
    if k.get("is_negative"):
        return (f"Le résultat technique est négatif ({_amount(k['technical_result'])} pour "
                f"{_amount(k['premium'])} de primes) parce que le S/P ultime ({_pct(k['loss_ratio'])}) dépasse "
                f"le S/P d'équilibre ({_pct(k['breakeven_loss_ratio'])}, avec {_pct(k['expense_ratio_hypothesis'], 0)} de frais).")
    return (f"Le résultat technique est positif ({_amount(k['technical_result'])}) : le S/P ultime "
            f"({_pct(k['loss_ratio'])}) reste sous le S/P d'équilibre ({_pct(k['breakeven_loss_ratio'])}).")


def _focus_sentence(intent: str, facts: Facts) -> str:
    """Direct answer to the specific question asked, placed first."""

    k = facts.kpis or {}
    if intent == "data_quality" and k:
        if k.get("loss_ratio") is not None and k["loss_ratio"] < 0:
            return (f"Oui, le S/P ultime est négatif ({_pct(k['loss_ratio'])}) : la charge ultime totale "
                    f"({_amount(k['ultimate_losses'])}) est elle-même négative. C'est un problème de données, "
                    "pas un portefeuille rentable.")
        if not facts.data_critical:
            text = (f"Le S/P n'est pas négatif, quelle que soit sa définition : payé {_pct(k.get('paid_loss_ratio'))}, "
                    f"encouru {_pct(k.get('incurred_loss_ratio'))}, ultime {_pct(k.get('loss_ratio'))}.")
            if k.get("is_negative"):
                text += " C'est le résultat technique qui est négatif ; voici pourquoi."
            return text
        return ""
    if intent == "backtest":
        backtest = facts.data("run_backtest")
        if backtest:
            best = backtest["ranking"][0]
            ref = backtest.get("reference") or best
            verdict = {
                "stable": "est fiable sur ce portefeuille",
                "under_estimation": "a eu tendance à sous-estimer la charge",
                "over_estimation": "a eu tendance à surestimer la charge",
            }.get(ref["direction"], ref["direction"])
            return (f"Relancé à {len(backtest['cutoffs'])} dates passées ({', '.join(str(c) for c in backtest['cutoffs'])}), "
                    f"{_label(ref['method'])} {verdict} : son ultime a varié en moyenne de {_pct(ref['mean_abs_relative_drift'])} "
                    f"(biais {_signed_pct(ref['bias'])}), et les paiements observés représentent {_pct(ref['mean_ave_ratio'], 0)} "
                    f"des paiements attendus. "
                    + (f"C'est malgré tout la plus stable des {len(backtest['ranking'])} méthodes testées."
                       if best["method"] == ref["method"] else
                       f"La méthode la plus stable est {_label(best['method'])} (dérive moyenne "
                       f"{_pct(best['mean_abs_relative_drift'])})."))
    if intent == "reserves":
        methods = facts.data("method_sensitivity")
        if methods and k:
            mack = methods.get("mack") or {}
            text = (f"Les provisions s'élèvent à {_amount(k.get('total_reserves'))} (chain-ladder payé), dont "
                    f"{_amount(k.get('case_reserves'))} de provisions dossier et {_amount(k.get('ibnr'))} d'IBNR.")
            if mack.get("total_se") is not None:
                text += (f" L'erreur de Mack est de {_amount(mack['total_se'])}, soit un coefficient de variation de "
                         f"{_pct(mack['total_cv'])}.")
            text += (f" Selon la méthode retenue, le résultat technique varie entre {_amount(methods['min_technical_result'])} "
                     f"et {_amount(methods['max_technical_result'])}.")
            return text
    if intent == "market":
        market = facts.data("compare_to_market", metric="loss_ratio")
        if market:
            where = {"worse": "plus sinistré que", "better": "moins sinistré que", "in_line": "en ligne avec"}.get(market["position"], "")
            return (f"Avec un S/P de {_pct(market['target_value'])}, le portefeuille est {where} les {market['n_peers']} "
                    f"autres assureurs de la branche (médiane {_pct(market['market_median'])}).")
    if intent in ("trend", "years") and facts.data("trend_analysis"):
        trend = facts.data("trend_analysis")
        d = trend["decomposition_best_to_worst"]
        answer = "Non, les primes ont augmenté" if trend["premium_trend"] == "increasing" else "Oui, les primes ont baissé"
        driver = "la sinistralité" if d["dominant_effect"] == "loss_ratio" else "les primes"
        return (f"{answer} ({_signed_pct(trend['premium_change_first_to_last'])} entre {trend['first_year']} et "
                f"{trend['last_year']}). Entre la meilleure année ({d['from_year']}) et la pire ({d['to_year']}), le "
                f"résultat varie de {_amount(d['change_in_result'])}, dont {_amount(d['loss_ratio_effect'])} dus à la "
                f"sinistralité et {_amount(d['premium_effect'])} aux primes : c'est {driver} qui explique l'écart.")
    if intent == "development" and facts.data("development_analysis"):
        dev = facts.data("development_analysis")
        if dev["late_development"]:
            return (f"Oui : l'encouru a continué d'augmenter après les premières évaluations (facteur tardif "
                    f"{_x(dev['weighted_late_factor'])}, {dev['n_adverse_years']} années adverses).")
        return (f"Non : le développement tardif n'aggrave pas la charge (facteur tardif {_x(dev['weighted_late_factor'])}).")
    return ""


def build_conclusion(intent: str, facts: Facts) -> dict[str, Any]:
    hypotheses = _hypotheses(facts)
    confirmed = [h for h in hypotheses if h["statut"] == "confirmee" and h["evidence_ids"]]
    undetermined = [h for h in hypotheses if h["statut"] == "indeterminee"]

    # Narrative: direct answer, then the story told in a fixed actuarial order.
    paragraphs: list[list[str]] = [[], [], [], []]
    focus = _focus_sentence(intent, facts)
    paragraphs[0].append(focus if focus and intent != "data_quality" else _verdict(facts))
    if intent == "data_quality" and focus:
        paragraphs[0].append(focus)
    covered = _FOCUS_COVERS.get(intent, set()) if focus else set()
    order = {category: index for index, (category, _) in enumerate(_STORY)}
    block = dict(_STORY)
    for h in sorted(hypotheses, key=lambda h: order.get(h["_category"], 99)):
        if not h["_phrase"] or h["_category"] in covered:
            continue
        paragraph = block.get(h["_category"], 3)
        if h["_category"] == "data_quality" and h["statut"] != "confirmee":
            paragraph = 3
        paragraphs[paragraph].append(h["_phrase"])
    conclusion = "\n\n".join(" ".join(p) for p in paragraphs if p)

    causes = [
        {"description": h["justification"], "evidence_ids": h["evidence_ids"], "category": h["_category"]}
        for h in confirmed
    ]
    if not causes:
        ids = [e for e in (facts.eid("get_kpis"), *(h["evidence_ids"][0] for h in hypotheses if h["evidence_ids"])) if e]
        causes = [{"description": _verdict(facts), "evidence_ids": sorted(set(ids))[:3] or ["EV-0001"], "category": "other"}]

    k = facts.kpis or {}
    limits = [
        f"Le taux de frais de {_pct(k.get('expense_ratio_hypothesis'), 0)} est une hypothèse : la base ne contient pas de frais.",
        "Base agrégée : ni fréquence, ni coût moyen, ni exposition, ni sinistres graves ; une hausse du S/P ne peut pas être attribuée plus finement.",
        "Les ultimes sont des projections sans facteur de queue ; les triangles de faible volume donnent des facteurs instables.",
    ]
    next_steps = [
        _DATA_WARNING_STEP if h["_category"] == "data_quality" and h["statut"] == "indeterminee" else _NEXT_STEPS[h["_category"]]
        for h in confirmed + undetermined
        if h["_category"] in _NEXT_STEPS
    ]
    if not next_steps:
        next_steps = ["Collecter fréquence, coût moyen et exposition pour départager les causes restantes."]

    public = [{key: value for key, value in h.items() if not key.startswith("_")} for h in hypotheses]
    return {
        "conclusion": conclusion,
        "hypotheses": public,
        "causes": causes,
        "chiffres_cles": _key_figures(facts),
        "limites": limits,
        "prochaines_etapes": list(dict.fromkeys(next_steps)),
        "explication_suffisante": bool(confirmed),
    }
