"""Investigation loop: hypothesis -> tool call -> observation -> conclusion."""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.data import Portfolio
from src.llm import LLMClient, LLMResponse
from src.tools import (
    CAUSE_CATEGORIES,
    FINAL_TOOL,
    ToolBox,
    tool_schemas,
    validate_conclusion,
)


class ToolExecutionTimeout(RuntimeError):
    """Raised when a tool exceeds its configured time budget."""


@dataclass
class AgentConfig:
    max_iterations: int = 8
    timeout_seconds: float = 180.0
    llm_timeout_seconds: float = 60.0
    tool_timeout_seconds: float = 45.0
    trace_dir: str = "traces"
    save_trace: bool = True
    verbose: bool = False
    # Optional observers used by the web interface to stream a run live.
    on_entry: Callable[[dict[str, Any]], None] | None = None
    on_tool: Callable[[dict[str, Any]], None] | None = None


@dataclass
class TraceEntry:
    step: int
    kind: str
    content: str = ""
    tool: str | None = None
    arguments: dict[str, Any] | None = None
    evidence_id: str | None = None
    summary: str | None = None
    elapsed_ms: float | None = None
    ok: bool | None = None


class TraceRecorder:
    """Collect the full investigation trace and persist it as JSON."""

    def __init__(self, portfolio: Portfolio, question: str, config: AgentConfig) -> None:
        self.portfolio = portfolio
        self.question = question
        self.config = config
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.entries: list[TraceEntry] = []
        self.final: dict[str, Any] | None = None
        self.verification: dict[str, Any] | None = None
        self.stop_reason: str | None = None
        self.error: str | None = None
        self.trace_path: str | None = None
        self._console = None
        if config.verbose:
            from rich.console import Console

            self._console = Console()

    def add(self, kind: str, step: int | None = None, **kwargs: Any) -> TraceEntry:
        entry = TraceEntry(
            step=step if step is not None else (self.entries[-1].step if self.entries else 1),
            kind=kind,
            **kwargs,
        )
        self.entries.append(entry)
        if self.config.on_entry is not None:
            try:
                self.config.on_entry(dict(entry.__dict__))
            except Exception:
                pass
        if self._console is not None:
            self._print_entry(entry)
        return entry

    def _print_entry(self, entry: TraceEntry) -> None:
        color = {
            "thought": "white",
            "tool": "cyan",
            "final": "green",
            "error": "red",
        }.get(entry.kind, "yellow")
        text = entry.content or entry.summary or ""
        if entry.tool:
            text = f"{entry.content or entry.tool} | {json.dumps(entry.arguments or {}, ensure_ascii=False)} -> {entry.summary or ''}"
        self._console.print(f"[{color}]{entry.step:02d} {entry.kind}[/] {text}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "portfolio": self.portfolio.ref.as_dict(),
            "portfolio_label": self.portfolio.label,
            "question": self.question,
            "started_at": self.started_at,
            "config": {
                "max_iterations": self.config.max_iterations,
                "timeout_seconds": self.config.timeout_seconds,
                "llm_timeout_seconds": self.config.llm_timeout_seconds,
                "tool_timeout_seconds": self.config.tool_timeout_seconds,
            },
            "entries": [entry.__dict__ for entry in self.entries],
            "final": self.final,
            "verification": self.verification,
            "stop_reason": self.stop_reason,
            "error": self.error,
            "trace_path": self.trace_path,
        }

    def save(self) -> str | None:
        if not self.config.save_trace:
            return None
        directory = Path(self.config.trace_dir)
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        safe_label = "".join(
            char if char.isalnum() or char in ("-", "_") else "_" for char in self.portfolio.label
        )[:60]
        path = directory / f"trace_{timestamp}_{safe_label}_{uuid.uuid4().hex[:6]}.json"
        self.trace_path = str(path)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)


@dataclass
class AgentRun:
    portfolio: Portfolio
    question: str
    final: dict[str, Any] | None
    trace: dict[str, Any]
    iterations: int
    stop_reason: str
    error: str | None = None
    verification: dict[str, Any] | None = None
    trace_path: str | None = None
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)


def build_system_prompt(portfolio: Portfolio) -> str:
    """System prompt enforcing evidence-only reasoning."""

    return f"""Tu es un agent d'investigation actuarielle. Tu expliques pourquoi le résultat
technique d'un portefeuille d'assurance non-vie est négatif. Tu ne réalises aucun calcul
actuariel et tu n'inventes aucun chiffre.

Portefeuille à investiguer: {portfolio.ref.insurer} | {portfolio.ref.lob}.

Règles de travail:
1. Chaque nombre que tu cites doit apparaître littéralement dans une sortie d'outil.
   Tu ne calcules ni somme, ni ratio, ni écart, ni pourcentage toi-même.
2. Tu ne cites que des evidence_id réellement présents dans les sorties d'outils.
3. Pour chaque outil, annonce brièvement dans la trace la question vérifiable à laquelle
   il doit répondre. Après son résultat, résume ce que l'observation confirme, écarte ou
   laisse indéterminé avant de choisir l'étape suivante.
4. Commence par get_kpis. Distingue perte issue des sinistres et effet des frais ; les
   frais ne sont pas observés dans cette base et leur taux est une hypothèse.
5. Localise les contributions négatives avec drill_down(accident_year). N'attribue pas
   automatiquement une cause à une année : utilise ensuite development_analysis et,
   selon les éléments observés, compare_to_market, compare_periods ou run_backtest.
6. Formule plusieurs explications possibles puis cherche les éléments qui les départagent.
   Une association ou une comparaison n'établit pas, à elle seule, une causalité.
7. Si un outil échoue, lis l'erreur et adapte-toi. Ne répète jamais exactement le même
   appel avec les mêmes arguments.
8. Si les outils disponibles ne départagent pas les causes ou qu'une donnée nécessaire
   manque, dis-le explicitement. Présente la conclusion comme partielle et nomme les
   informations qui permettraient de poursuivre, au lieu d'inventer une cause.
9. Ne conclus qu'après avoir examiné les preuves pertinentes. Appelle submit_conclusion
   avec au moins deux evidence_id distincts. Utilise explication_suffisante=false si une
   cause demeure indéterminée ou si les données ne permettent qu'un constat.
10. Les montants sont en milliers de dollars. Le taux de frais est une hypothèse.
11. Les catégories de causes autorisées sont: {", ".join(CAUSE_CATEGORIES)}.
12. Réponds en français, simplement et avec prudence. Sépare faits, interprétation et
    limites. N'affiche pas de raisonnement interne privé : donne les observations et
    justifications utiles à l'utilisateur.
13. Si un historique de conversation est fourni, réponds à la dernière question et traite
    les réponses précédentes comme du contexte seulement. Vérifie à nouveau les faits utiles
    avec les outils de cette investigation et ne cite que leurs evidence_id.

Tu disposes de {len(tool_schemas()) - 1} outils d'investigation et de l'outil final
submit_conclusion. Ne produis pas de conclusion en texte libre en dehors de cet outil."""


def display_trace(run: AgentRun | dict[str, Any], console: Any | None = None) -> None:
    """Render a readable trace with rich."""

    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    if console is None:
        console = Console(highlight=False)
    data = run.trace if isinstance(run, AgentRun) else run
    portfolio = data.get("portfolio_label") or data.get("portfolio")
    console.print(
        Panel(
            Text(
                f"Portefeuille: {portfolio}\nQuestion: {data.get('question', '')}\n"
                f"Arrêt: {data.get('stop_reason')} | Erreur: {data.get('error') or 'aucune'}",
                style="bold",
            ),
            title="Investigation",
        )
    )
    for entry in data.get("entries", []):
        kind = entry.get("kind")
        step = entry.get("step")
        if kind == "thought":
            console.print(f"[bold]{step:02d} Pensée[/] {entry.get('content', '')}")
        elif kind == "tool":
            status = "ok" if entry.get("ok") else "échec"
            console.print(
                f"[cyan]{step:02d} Outil[/] {entry.get('tool')} "
                f"{json.dumps(entry.get('arguments') or {}, ensure_ascii=False)} "
                f"[{('green' if entry.get('ok') else 'red')}]{status}[/] "
                f"{entry.get('evidence_id') or ''}"
            )
            if entry.get("summary"):
                console.print(f"    [dim]{entry.get('summary')}[/]")
        elif kind == "error":
            console.print(f"[red]{step:02d} Erreur[/] {entry.get('content', '')}")
        elif kind == "final":
            console.print(f"[green]{step:02d} Conclusion[/] {entry.get('summary', '')}")

    final = data.get("final")
    if final:
        console.print(Panel(final.get("conclusion", ""), title="Conclusion", border_style="green"))
        causes = Table(title="Causes")
        causes.add_column("Catégorie")
        causes.add_column("Description")
        causes.add_column("Preuves")
        for cause in final.get("causes", []):
            causes.add_row(
                str(cause.get("category", "")),
                str(cause.get("description", "")),
                ", ".join(cause.get("evidence_ids", [])),
            )
        console.print(causes)

        figures = Table(title="Chiffres clés")
        figures.add_column("Libellé")
        figures.add_column("Valeur", justify="right")
        figures.add_column("Unité")
        figures.add_column("Preuve")
        for figure in final.get("chiffres_cles", []):
            figures.add_row(
                str(figure.get("label", "")),
                str(figure.get("value", "")),
                str(figure.get("unit", "")),
                str(figure.get("evidence_id", "")),
            )
        console.print(figures)

        if final.get("limites"):
            console.print("[bold]Limites[/]")
            for limitation in final["limites"]:
                console.print(f"  - {limitation}")

    verification = data.get("verification")
    if verification:
        color = "green" if verification.get("sourced") else "red"
        console.print(
            f"[{color}]Vérification anti-hallucination: "
            f"{verification.get('source_ratio', 0):.2%} des nombres sourcés; "
            f"non sourcés: {verification.get('unsourced_numbers', [])}[/]"
        )

    if data.get("trace_path"):
        console.print(f"[dim]Trace JSON: {data['trace_path']}[/]")


class Agent:
    """Run the bounded investigation loop."""

    def __init__(
        self,
        portfolio: Portfolio,
        llm: LLMClient,
        toolbox: ToolBox | None = None,
        config: AgentConfig | None = None,
        question: str = "Pourquoi le résultat technique de ce portefeuille est-il négatif ?",
        conversation_history: list[dict[str, str]] | None = None,
    ) -> None:
        self.portfolio = portfolio
        self.llm = llm
        self.toolbox = toolbox or ToolBox()
        self.config = config or AgentConfig()
        self.question = question
        self.conversation_history = conversation_history or []

    def _run_with_timeout(self, function, *args, timeout: float):
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(function, *args)
        try:
            return future.result(timeout=timeout)
        except FutureTimeout as exc:
            raise ToolExecutionTimeout(
                f"L'outil a dépassé le délai de {timeout:.0f} secondes"
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _execute_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        seen_calls: set[str],
        trace: TraceRecorder,
        iteration: int,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        key = f"{name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"
        if key in seen_calls:
            result = {
                "ok": False,
                "tool": name,
                "arguments": arguments,
                "error": "Appel identique déjà effectué (garde-fou anti-boucle); change d'outil ou d'arguments.",
            }
            self.toolbox.calls.append(result)
        else:
            seen_calls.add(key)
            try:
                result = self._run_with_timeout(
                    self.toolbox.execute,
                    name,
                    arguments,
                    timeout=timeout or self.config.tool_timeout_seconds,
                )
            except ToolExecutionTimeout as exc:
                result = {"ok": False, "tool": name, "arguments": arguments, "error": str(exc)}
                self.toolbox.calls.append(result)
            except Exception as exc:  # defensive: the toolbox already catches normal errors
                result = {"ok": False, "tool": name, "arguments": arguments, "error": str(exc)}
                self.toolbox.calls.append(result)

        trace.add(
            "tool",
            step=iteration,
            tool=name,
            arguments=arguments,
            evidence_id=result.get("evidence_id"),
            summary=result.get("summary") or result.get("error"),
            elapsed_ms=result.get("elapsed_ms"),
            ok=bool(result.get("ok")),
        )
        if self.config.on_tool is not None:
            try:
                self.config.on_tool(result)
            except Exception:
                pass
        return result

    def _verify(self, final: dict[str, Any]) -> dict[str, Any] | None:
        try:
            from src.verifier import verify_final
        except ImportError:
            return None
        return verify_final(final, self.toolbox.evidence)

    def run(self, question: str | None = None) -> AgentRun:
        question = question or self.question
        trace = TraceRecorder(self.portfolio, question, self.config)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(self.portfolio)},
        ]
        for turn in self.conversation_history[-6:]:
            messages.extend(
                [
                    {"role": "user", "content": turn["question"]},
                    {
                        "role": "assistant",
                        "content": (
                            "Synthèse précédente, à utiliser comme contexte et non comme preuve : "
                            f"{turn['answer']}"
                        ),
                    },
                ]
            )
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Portefeuille: {self.portfolio.ref.insurer} | {self.portfolio.ref.lob}\n"
                    f"Question actuelle: {question}\nCommence l'investigation."
                ),
            }
        )
        seen_calls: set[str] = set()
        final: dict[str, Any] | None = None
        stop_reason = "max_iterations"
        error: str | None = None
        started = time.monotonic()
        iteration = 0

        for iteration in range(1, self.config.max_iterations + 1):
            elapsed = time.monotonic() - started
            if elapsed > self.config.timeout_seconds:
                stop_reason = "timeout"
                error = f"Délai global dépassé ({self.config.timeout_seconds:.0f}s)"
                trace.add("error", step=iteration, content=error)
                break

            remaining = max(1.0, self.config.timeout_seconds - elapsed)
            try:
                response: LLMResponse = self.llm.complete(
                    messages,
                    tool_schemas(),
                    observations=self.toolbox.calls,
                    context={
                        "portfolio": self.portfolio.ref.as_dict(),
                        "question": question,
                        "max_iterations": self.config.max_iterations,
                        "iteration": iteration,
                    },
                    timeout=min(self.config.llm_timeout_seconds, remaining),
                )
            except Exception as exc:
                stop_reason = "llm_error"
                error = f"{type(exc).__name__}: {exc}"
                trace.add("error", step=iteration, content=error)
                break

            if not response.tool_calls:
                messages.append({"role": "assistant", "content": response.content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tu n'as appelé aucun outil. Utilise un outil d'investigation, "
                            "puis soumets la conclusion avec submit_conclusion dès que tu as "
                            "au moins deux evidence_id."
                        ),
                    }
                )
                trace.add("error", step=iteration, content="Aucun appel d'outil dans la réponse")
                continue

            assistant_message: dict[str, Any] = {"role": "assistant", "content": response.content or ""}
            assistant_message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in response.tool_calls
            ]
            messages.append(assistant_message)

            final_call = None
            tool_timeout = min(self.config.tool_timeout_seconds, remaining)
            for call in response.tool_calls:
                if call.name == FINAL_TOOL:
                    final_call = call
                    continue
                result = self._execute_tool(
                    call.name,
                    call.arguments,
                    seen_calls,
                    trace,
                    iteration,
                    timeout=tool_timeout,
                )
                # Record a user-facing observation after each tool result. This is
                # an evidence summary, not hidden chain-of-thought.
                observation = result.get("summary") or result.get("error") or "Aucun résumé disponible."
                trace.add(
                    "observation",
                    step=iteration,
                    content=str(observation),
                    tool=call.name,
                    evidence_id=result.get("evidence_id"),
                    ok=bool(result.get("ok")),
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": ToolBox.to_json(result),
                    }
                )

            if final_call is not None:
                valid, errors, cited = validate_conclusion(final_call.arguments, self.toolbox.evidence)
                if valid:
                    final = final_call.arguments
                    trace.add(
                        "final",
                        step=iteration,
                        content="Conclusion soumise",
                        summary=final.get("conclusion"),
                        evidence_id=", ".join(cited),
                        ok=True,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": final_call.id,
                            "name": FINAL_TOOL,
                            "content": json.dumps(
                                {"ok": True, "evidence_ids": cited}, ensure_ascii=False
                            ),
                        }
                    )
                    stop_reason = "sufficient"
                    break
                trace.add(
                    "error",
                    step=iteration,
                    content="Conclusion refusée: " + "; ".join(errors),
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": final_call.id,
                        "name": FINAL_TOOL,
                        "content": json.dumps(
                            {
                                "ok": False,
                                "errors": errors,
                                "hint": "Continue l'investigation et cite au moins deux evidence_id valides.",
                            },
                            ensure_ascii=False,
                        ),
                    }
                )

        if final is None:
            if stop_reason == "max_iterations":
                error = "Nombre maximal d'itérations atteint sans conclusion valide"
                trace.add("error", step=max(iteration, 1), content=error)
        verification = self._verify(final) if final is not None else None
        trace.final = final
        trace.verification = verification
        trace.stop_reason = stop_reason
        trace.error = error
        trace.save()

        return AgentRun(
            portfolio=self.portfolio,
            question=question,
            final=final,
            trace=trace.to_dict(),
            iterations=iteration,
            stop_reason=stop_reason,
            error=error,
            verification=verification,
            trace_path=trace.trace_path,
            evidence=dict(self.toolbox.evidence),
        )
