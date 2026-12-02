"""Reproducible investigation benchmark on ten negative CAS portfolios.

Ground truth is computed deterministically by the engine (never by the agent):

* the two accident years with the most negative technical result contribution;
* whether late development is adverse (premium-weighted incurred factor > 1.15);
* whether the portfolio loss ratio is better, in line or worse than its LOB peers.

The agent is then run and its final explanation is graded on three axes:
top accident year cited, development direction stated correctly and market
position stated correctly.  The post-hoc verifier supplies a fourth,
independent check: every number must be traceable to a tool output.

Usage (offline deterministic baseline)::

    python eval/run_eval.py

Usage with a real provider (native tool calling)::

    set LLM_API_KEY=...  &  set LLM_MODEL=...  &  python eval/run_eval.py --client llm
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import Agent, AgentConfig  # noqa: E402
from src.data import Portfolio, select_portfolio  # noqa: E402
from src.engine.benchmark import compare_to_market  # noqa: E402
from src.engine.drilldown import accident_year_drilldown  # noqa: E402
from src.engine.kpis import portfolio_kpis  # noqa: E402
from src.engine.reserving import development_analysis  # noqa: E402
from src.llm import HeuristicClient, LLMConfigError, OpenAICompatibleClient  # noqa: E402

# Ten portfolios whose technical result is negative at the default 25% expense
# hypothesis.  The last three are deliberately small: they are the only
# negative portfolios with >15% adverse late development, and they expose the
# instability of chain-ladder factors on thin triangles.
EVALUATION_PORTFOLIOS = (
    ("State Farm Mut Grp", "ppauto"),
    ("State Farm Mut Grp", "othliab"),
    ("Physicians Recip Insurers", "medmal"),
    ("Scpie Indemnity Co", "medmal"),
    ("Allstate Ins Co Grp", "wkcomp"),
    ("New Jersey Manufacturers Grp", "ppauto"),
    ("Federal Ins Co Grp", "ppauto"),
    ("Camico Mut Ins Co", "othliab"),
    ("Otsego Mut Fire Ins Co", "othliab"),
    ("Mid-Continent Ins Co", "othliab"),
)

# Question scenarios: the agent must route the question, run the checks that
# can settle it and reach the expected verdict on the key hypotheses.  The
# expected verdicts follow from engine outputs (see tests/test_engine_new.py).
SCENARIOS = (
    {
        "id": "deficit_expense_driven",
        "portfolio": ("State Farm Mut Grp", "ppauto"),
        "question": "Pourquoi le résultat technique est-il négatif ?",
        "intent": "deficit",
        "required_tools": ["get_kpis", "data_quality", "trend_analysis", "method_sensitivity"],
        "hypotheses": {
            "Le déficit tient à l'hypothèse de frais": "confirmee",
            "Une baisse des primes explique la dégradation": "ecartee",
            "Le déficit est un artefact de la méthode de projection": "ecartee",
        },
    },
    {
        "id": "negative_loss_ratio_is_data",
        "portfolio": ("Baltica-Skandinavia Rein Co Of Amer", "othliab"),
        "question": "Le S/P est négatif : pourquoi ?",
        "intent": "data_quality",
        "required_tools": ["get_kpis", "data_quality"],
        "forbidden_tools": ["trend_analysis", "compare_to_market"],
        "hypotheses": {"Le ratio est faussé par des anomalies de données": "confirmee"},
    },
    {
        "id": "loss_ratio_deterioration",
        "portfolio": ("Physicians Recip Insurers", "medmal"),
        "question": "Pourquoi ce portefeuille perd-il de l'argent ?",
        "intent": "deficit",
        "required_tools": ["trend_analysis", "development_analysis", "run_backtest"],
        "hypotheses": {
            "Les sinistres dépassent à eux seuls les primes": "confirmee",
            "La sinistralité s'est dégradée dans le temps": "confirmee",
            "Les provisions initiales étaient insuffisantes (mali de liquidation)": "ecartee",
        },
    },
    {
        "id": "late_development",
        "portfolio": ("Otsego Mut Fire Ins Co", "othliab"),
        "question": "Le développement tardif des sinistres explique-t-il la perte ?",
        "intent": "development",
        "required_tools": ["development_analysis", "run_backtest"],
        "hypotheses": {"Les provisions initiales étaient insuffisantes (mali de liquidation)": "confirmee"},
    },
    {
        "id": "method_reliability",
        "portfolio": ("Physicians Recip Insurers", "medmal"),
        "question": "La méthode chain-ladder est-elle fiable sur ce portefeuille ?",
        "intent": "backtest",
        "required_tools": ["run_backtest", "method_sensitivity"],
        "hypotheses": {"La projection est biaisée sur ce portefeuille": "confirmee"},
    },
    {
        "id": "reserve_uncertainty",
        "portfolio": ("State Farm Mut Grp", "ppauto"),
        "question": "Les provisions sont-elles suffisantes et avec quelle incertitude ?",
        "intent": "reserves",
        "required_tools": ["method_sensitivity", "development_analysis"],
        "hypotheses": {"Le déficit est un artefact de la méthode de projection": "ecartee"},
    },
    {
        "id": "premium_question",
        "portfolio": ("Camico Mut Ins Co", "othliab"),
        "question": "Les primes ont-elles baissé ?",
        "intent": "trend",
        "required_tools": ["trend_analysis"],
        "hypotheses": {"Une baisse des primes explique la dégradation": "ecartee"},
    },
    {
        "id": "market_position",
        "portfolio": ("Scpie Indemnity Co", "medmal"),
        "question": "Comment ce portefeuille se situe-t-il par rapport au marché ?",
        "intent": "market",
        "required_tools": ["compare_to_market"],
        "hypotheses": {"Le portefeuille est structurellement plus sinistré que ses pairs": "confirmee"},
    },
)

POSITION_WORDS = {
    "better": ("meilleur", "en dessous", "inférieur", "plus faible"),
    "worse": ("moins bon", "pire", "au-dessus", "supérieur", "plus élevé"),
    "in_line": ("en ligne", "proche", "conforme", "dans la norme", "entre les quartiles"),
}


def build_truth(portfolio: Portfolio) -> dict[str, Any]:
    """Compute the deterministic reference values for one portfolio."""

    kpis = portfolio_kpis(portfolio)
    years = accident_year_drilldown(portfolio)["rows"]
    development = development_analysis(portfolio)
    market = compare_to_market(portfolio, "loss_ratio")
    return {
        "technical_result": kpis["technical_result"],
        "premium": kpis["premium"],
        "loss_ratio": kpis["loss_ratio"],
        "combined_ratio": kpis["combined_ratio"],
        "top_years": [row["origin_year"] for row in years[:2]],
        "top_year": years[0]["origin_year"],
        "top_year_contribution": years[0]["technical_result"],
        "late_development": development["late_development"],
        "late_factor": development["weighted_late_factor"],
        "diagnosis": development["diagnosis"],
        "market_position": market["position"],
        "market_median": market["market_median"],
        "market_q1": market["market_q1"],
        "market_q3": market["market_q3"],
        "n_peers": market["n_peers"],
    }


def _statements(final: dict[str, Any]) -> list[tuple[str, set[str]]]:
    """Every statement of the answer with the evidence it cites."""

    out: list[tuple[str, set[str]]] = []
    all_ids: set[str] = set()
    for cause in final.get("causes", []) or []:
        if isinstance(cause, dict):
            ids = {str(x) for x in cause.get("evidence_ids", []) or []}
            out.append((str(cause.get("description", "")), ids))
            all_ids |= ids
    for hypothesis in final.get("hypotheses", []) or []:
        if isinstance(hypothesis, dict):
            ids = {str(x) for x in hypothesis.get("evidence_ids", []) or []}
            text = f"{hypothesis.get('hypothese', '')} ({hypothesis.get('statut', '')}) : {hypothesis.get('justification', '')}"
            out.append((text, ids))
            all_ids |= ids
    figures = final.get("chiffres_cles", [])
    if isinstance(figures, dict):
        figures = [figures]
    for figure in figures or []:
        if isinstance(figure, dict):
            ids = {str(figure.get("evidence_id"))} if figure.get("evidence_id") else set()
            out.append((str(figure.get("label", "")), ids))
            all_ids |= ids
    return out


def _final_text(final: dict[str, Any]) -> str:
    parts = [str(final.get("conclusion", ""))] + [text for text, _ in _statements(final)]
    parts += [str(item) for item in final.get("limites", []) or []]
    return "\n".join(parts)


def _cited_ids(final: dict[str, Any]) -> set[str]:
    cited: set[str] = set()
    for _, ids in _statements(final):
        cited |= ids
    return cited


def _text_citing(final: dict[str, Any], evidence_id: str | None) -> str:
    """Concatenate the statements that cite ``evidence_id``."""

    if evidence_id is None:
        return ""
    return "\n".join(text for text, ids in _statements(final) if evidence_id in ids)


def _evidence_for(evidence: dict[str, dict[str, Any]], tool: str, **match: Any) -> str | None:
    for evidence_id, envelope in evidence.items():
        if not envelope.get("ok") or envelope.get("tool") != tool:
            continue
        arguments = envelope.get("arguments") or {}
        if all(arguments.get(key) == value for key, value in match.items()):
            return evidence_id
    return None


def _states_adverse_development(text: str) -> bool:
    """Detect a non-negated claim that development is adverse."""

    for match in re.finditer(r"d[eé]favorable|adverse", text, flags=re.IGNORECASE):
        before = text[max(0, match.start() - 30) : match.start()].lower()
        if not re.search(r"\b(pas|aucun|sans|non|n'est)\b", before):
            return True
    return False


def grade(run: Any, truth: dict[str, Any]) -> dict[str, Any]:
    """Compare the agent's final answer with the deterministic truth."""

    final = run.final or {}
    evidence = run.evidence or {}
    cited = _cited_ids(final)

    drilldown_id = _evidence_for(evidence, "drill_down", dimension="accident_year")
    development_id = _evidence_for(evidence, "development_analysis")
    market_id = _evidence_for(evidence, "compare_to_market", metric="loss_ratio")
    kpis_id = _evidence_for(evidence, "get_kpis")

    # Each dimension is judged on the statements that cite the relevant evidence,
    # so a correct word elsewhere in the answer cannot be counted by accident.
    year_text = _text_citing(final, drilldown_id)
    top_year_correct = bool(drilldown_id in cited and str(truth["top_year"]) in year_text)
    top_years_mentioned = sum(str(year) in year_text for year in truth["top_years"])
    top_two_years_correct = bool(top_years_mentioned == 2 and drilldown_id in cited)

    development_text = _text_citing(final, development_id)
    adverse_claim = _states_adverse_development(development_text)
    development_correct = bool(
        development_id in cited and adverse_claim == bool(truth["late_development"])
    )

    market_text = _text_citing(final, market_id).lower()
    expected_words = POSITION_WORDS.get(truth["market_position"], ())
    market_words_ok = any(word in market_text for word in expected_words)
    market_correct = bool(market_id in cited and market_words_ok)

    dimensions = int(top_year_correct) + int(development_correct) + int(market_correct)
    verification = run.verification or {}
    sourced = bool(verification.get("sourced"))

    return {
        "kpi_cited": kpis_id in cited,
        "top_year_cited": top_year_correct,
        "top_two_years_cited": top_two_years_correct,
        "top_years_mentioned": top_years_mentioned,
        "development_direction_correct": development_correct,
        "adverse_claim": adverse_claim,
        "market_direction_correct": market_correct,
        "dimensions_correct": dimensions,
        "dimensions_total": 3,
        "verifier_sourced": sourced,
        "source_ratio": verification.get("source_ratio"),
        "fully_correct": bool(dimensions == 3 and sourced and run.stop_reason == "sufficient"),
    }


def run_one(
    insurer: str,
    lob: str,
    *,
    client_name: str,
    max_iterations: int,
    trace_dir: Path,
    save_trace: bool,
) -> dict[str, Any]:
    portfolio = select_portfolio(insurer, lob)
    truth = build_truth(portfolio)
    client = HeuristicClient() if client_name == "heuristic" else OpenAICompatibleClient.from_env()
    config = AgentConfig(
        max_iterations=max_iterations,
        trace_dir=str(trace_dir),
        save_trace=save_trace,
    )
    started = time.perf_counter()
    run = Agent(portfolio, client, config=config).run()
    elapsed = round(time.perf_counter() - started, 2)
    checks = grade(run, truth)
    return {
        "insurer": insurer,
        "lob": lob,
        "client": client_name,
        "truth": truth,
        "checks": checks,
        "iterations": run.iterations,
        "stop_reason": run.stop_reason,
        "error": run.error,
        "elapsed_seconds": elapsed,
        "final": run.final,
        "verification": run.verification,
        "trace_path": run.trace_path,
    }


def run_scenario(scenario: dict[str, Any], *, client_name: str, max_iterations: int) -> dict[str, Any]:
    """Run one question scenario and check routing, checks used and verdicts."""

    from src.heuristic import classify_question

    portfolio = select_portfolio(*scenario["portfolio"])
    client = HeuristicClient() if client_name == "heuristic" else OpenAICompatibleClient.from_env()
    started = time.perf_counter()
    run = Agent(
        portfolio,
        client,
        config=AgentConfig(max_iterations=max_iterations, save_trace=False),
        question=scenario["question"],
    ).run()
    tools = [envelope.get("tool") for envelope in run.evidence.values()]
    final = run.final or {}
    statuses = {item.get("hypothese"): item.get("statut") for item in final.get("hypotheses", []) or []}
    expected = scenario.get("hypotheses", {})
    verdicts = {name: statuses.get(name) == status for name, status in expected.items()}
    checks = {
        # Routing is a property of the deterministic client; an LLM routes itself.
        "routed": client_name != "heuristic" or classify_question(scenario["question"]) == scenario["intent"],
        "required_tools": all(tool in tools for tool in scenario.get("required_tools", [])),
        "no_forbidden_tools": not any(tool in tools for tool in scenario.get("forbidden_tools", [])),
        "verdicts": all(verdicts.values()) if verdicts else True,
        "sourced": bool((run.verification or {}).get("sourced")),
        "concluded": run.stop_reason == "sufficient",
    }
    return {
        "id": scenario["id"],
        "insurer": portfolio.ref.insurer,
        "lob": portfolio.ref.lob,
        "question": scenario["question"],
        "tools": tools,
        "verdicts": verdicts,
        "checks": checks,
        "passed": all(checks.values()),
        "iterations": run.iterations,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "conclusion": final.get("conclusion"),
    }


def scenarios_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "",
        "**Scénarios de questions**",
        "",
        "| Scénario | Portefeuille | Question | Routage | Contrôles | Verdicts | Sourcé | Résultat |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def mark(flag: bool) -> str:
        return "oui" if flag else "non"

    for row in results:
        checks = row["checks"]
        lines.append(
            f"| {row['id']} | {row['insurer']} · {row['lob']} | {row['question']} | {mark(checks['routed'])} | "
            f"{mark(checks['required_tools'] and checks['no_forbidden_tools'])} | {mark(checks['verdicts'])} | "
            f"{mark(checks['sourced'])} | {'réussi' if row['passed'] else 'échec'} |"
        )
    passed = sum(row["passed"] for row in results)
    lines += ["", f"- Scénarios réussis: {passed}/{len(results)}"]
    return "\n".join(lines) + "\n"


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    return {
        "n_portfolios": total,
        "fully_correct": sum(row["checks"]["fully_correct"] for row in rows),
        "top_year_correct": sum(row["checks"]["top_year_cited"] for row in rows),
        "top_two_years_correct": sum(row["checks"]["top_two_years_cited"] for row in rows),
        "development_correct": sum(
            row["checks"]["development_direction_correct"] for row in rows
        ),
        "market_correct": sum(row["checks"]["market_direction_correct"] for row in rows),
        "mean_dimensions_correct": round(
            sum(row["checks"]["dimensions_correct"] for row in rows) / total, 3
        ),
        "verifier_sourced": sum(row["checks"]["verifier_sourced"] for row in rows),
        "mean_source_ratio": round(
            sum(row["checks"]["source_ratio"] or 0.0 for row in rows) / total, 4
        ),
        "mean_iterations": round(sum(row["iterations"] for row in rows) / total, 2),
        "mean_elapsed_seconds": round(sum(row["elapsed_seconds"] for row in rows) / total, 2),
        "unsourced_numbers": sum(
            len((row["verification"] or {}).get("unsourced_numbers", [])) for row in rows
        ),
    }


def _money(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:,.0f}"


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def to_markdown(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "| Portefeuille | Branche | Résultat technique | LR | CR | Dév. tardif | Marché | Année principale | Citée | Dév. | Marché | Sourcé | Dimensions | Itér. |",
        "|---|---|---:|---:|---:|---|---|---|---|---|---|---|---:|---:|",
    ]
    for row in rows:
        truth = row["truth"]
        checks = row["checks"]
        mark = lambda flag: "oui" if flag else "non"  # noqa: E731
        lines.append(
            "| {insurer} | {lob} | {tr} | {lr} | {cr} | {late} | {market} | {year} | "
            "{cite} | {dev} | {mkt} | {src} | {dims}/3 | {it} |".format(
                insurer=row["insurer"],
                lob=row["lob"],
                tr=_money(truth["technical_result"]),
                lr=_ratio(truth["loss_ratio"]),
                cr=_ratio(truth["combined_ratio"]),
                late="oui" if truth["late_development"] else "non",
                market=truth["market_position"],
                year=truth["top_year"],
                cite=mark(checks["top_year_cited"]),
                dev=mark(checks["development_direction_correct"]),
                mkt=mark(checks["market_direction_correct"]),
                src=mark(checks["verifier_sourced"]),
                dims=checks["dimensions_correct"],
                it=row["iterations"],
            )
        )
    lines.extend(
        [
            "",
            "**Synthèse**",
            "",
            f"- Portefeuilles évalués: {summary['n_portfolios']}",
            f"- Explications entièrement correctes et sourcées: {summary['fully_correct']}/{summary['n_portfolios']}",
            f"- Année principale correctement citée: {summary['top_year_correct']}/{summary['n_portfolios']}",
            f"- Deux années principales correctement citées: {summary['top_two_years_correct']}/{summary['n_portfolios']}",
            f"- Direction du développement correcte: {summary['development_correct']}/{summary['n_portfolios']}",
            f"- Position marché correcte: {summary['market_correct']}/{summary['n_portfolios']}",
            f"- Dimensions correctes en moyenne: {summary['mean_dimensions_correct']}/3",
            f"- Conclusions sans nombre non sourcé: {summary['verifier_sourced']}/{summary['n_portfolios']}",
            f"- Part moyenne de nombres sourcés: {summary['mean_source_ratio']:.2%}",
            f"- Itérations moyennes: {summary['mean_iterations']}",
            f"- Durée moyenne par portefeuille: {summary['mean_elapsed_seconds']} s",
            f"- Nombres non sourcés au total: {summary['unsourced_numbers']}",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the investigation agent on CAS portfolios.")
    parser.add_argument("--client", choices=("heuristic", "llm"), default="heuristic")
    parser.add_argument("--max-iterations", type=int, default=8)
    parser.add_argument("--output-dir", default=str(ROOT / "eval" / "results"))
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--only", help="Optional insurer substring filter.")
    parser.add_argument("--skip-scenarios", action="store_true", help="Do not run the question scenarios.")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = ROOT / "eval" / "outputs" / "traces"

    selected = [
        (insurer, lob)
        for insurer, lob in EVALUATION_PORTFOLIOS
        if not args.only or args.only.lower() in insurer.lower()
    ]
    rows: list[dict[str, Any]] = []
    for insurer, lob in selected:
        print(f"[eval] {insurer} | {lob} ...", flush=True)
        try:
            row = run_one(
                insurer,
                lob,
                client_name=args.client,
                max_iterations=args.max_iterations,
                trace_dir=trace_dir,
                save_trace=not args.no_trace,
            )
        except LLMConfigError as exc:
            print(f"[eval] configuration LLM incomplète: {exc}", file=sys.stderr)
            return 2
        checks = row["checks"]
        print(
            f"       dims={checks['dimensions_correct']}/3 sourced={checks['verifier_sourced']} "
            f"iter={row['iterations']} stop={row['stop_reason']}",
            flush=True,
        )
        rows.append(row)

    if not rows:
        print("[eval] no portfolio selected", file=sys.stderr)
        return 2

    summary = summarise(rows)
    scenarios: list[dict[str, Any]] = []
    if not args.skip_scenarios:
        for scenario in SCENARIOS:
            print(f"[eval] scénario {scenario['id']} ...", flush=True)
            result = run_scenario(scenario, client_name=args.client, max_iterations=args.max_iterations)
            print(f"       passed={result['passed']} checks={result['checks']}", flush=True)
            scenarios.append(result)
        summary["scenarios_passed"] = sum(item["passed"] for item in scenarios)
        summary["n_scenarios"] = len(scenarios)
    payload = {
        "client": args.client,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {"max_iterations": args.max_iterations, "expense_ratio": 0.25},
        "summary": summary,
        "rows": rows,
        "scenarios": scenarios,
    }
    json_path = output_dir / "eval_results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = to_markdown(rows, summary) + (scenarios_markdown(scenarios) if scenarios else "")
    markdown_path = output_dir / "eval_report.md"
    markdown_path.write_text(markdown, encoding="utf-8")

    print()
    print(markdown)
    print(f"Résultats JSON: {json_path}")
    print(f"Rapport Markdown: {markdown_path}")
    ok = summary["fully_correct"] == summary["n_portfolios"] and all(item["passed"] for item in scenarios)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
