"""Command line entry point for the reserving investigator.

Examples::

    python -m src.cli list --negative --limit 20
    python -m src.cli run "State Farm Mut Grp | ppauto"
    python -m src.cli run "State Farm Mut Grp | ppauto" --client llm --json
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from src.agent import Agent, AgentConfig, display_trace
from src.data import DataError, PortfolioNotFound, available_portfolios, resolve_portfolio
from src.engine.kpis import portfolio_kpis
from src.llm import HeuristicClient, LLMConfigError, OpenAICompatibleClient
from src.tools import ToolBox


def _make_client(name: str):
    if name == "heuristic":
        return HeuristicClient(), "heuristic"
    if name == "llm":
        return OpenAICompatibleClient.from_env(), "llm"
    try:
        return OpenAICompatibleClient.from_env(), "llm"
    except LLMConfigError as exc:
        print(f"[cli] LLM non configuré ({exc}); bascule sur le client heuristique.", file=sys.stderr)
        return HeuristicClient(), "heuristic"


def _cmd_list(args: argparse.Namespace) -> int:
    frame = available_portfolios()
    if args.lob:
        frame = frame[frame["lob"] == args.lob]
    if args.min_premium:
        frame = frame[frame["total_premium"] >= args.min_premium]
    if args.negative:
        rows = []
        for row in frame.itertuples(index=False):
            try:
                portfolio = resolve_portfolio({"insurer": row.insurer, "lob": row.lob})
                kpis = portfolio_kpis(portfolio, expense_ratio=args.expense_ratio)
            except (PortfolioNotFound, DataError, ValueError):
                continue
            if kpis["technical_result"] < 0:
                rows.append(
                    {
                        "insurer": row.insurer,
                        "lob": row.lob,
                        "n_origins": row.n_origins,
                        "total_premium": round(row.total_premium, 2),
                        "technical_result": round(kpis["technical_result"], 2),
                        "loss_ratio": round(kpis["loss_ratio"], 4),
                    }
                )
        frame = pd.DataFrame(rows)
        if not frame.empty:
            frame = frame.sort_values("technical_result")

    if frame.empty:
        print("Aucun portefeuille ne correspond aux filtres.")
        return 0

    limit = args.limit or len(frame)
    frame = frame.head(limit)
    try:
        from rich.console import Console
        from rich.table import Table

        table = Table(title=f"{len(frame)} portefeuille(s)")
        for column in frame.columns:
            table.add_column(str(column))
        for row in frame.itertuples(index=False):
            table.add_row(*[str(value) for value in row])
        Console().print(table)
    except ImportError:
        print(frame.to_string(index=False))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    label = args.portfolio
    if not label:
        if not args.insurer or not args.lob:
            print("Indiquez un portefeuille 'Assureur | Branche' ou --insurer/--lob.", file=sys.stderr)
            return 2
        label = f"{args.insurer} | {args.lob}"

    try:
        portfolio = resolve_portfolio(label)
    except (PortfolioNotFound, ValueError) as exc:
        print(f"Portefeuille introuvable: {exc}", file=sys.stderr)
        return 2

    try:
        client, client_name = _make_client(args.client)
    except LLMConfigError as exc:
        print(f"Configuration LLM incomplète: {exc}", file=sys.stderr)
        return 2
    toolbox = ToolBox(expense_ratio=args.expense_ratio)
    config = AgentConfig(
        max_iterations=args.max_iterations,
        timeout_seconds=args.timeout,
        trace_dir=args.trace_dir,
        save_trace=not args.no_trace,
        verbose=args.verbose,
    )
    run = Agent(
        portfolio,
        client,
        toolbox=toolbox,
        config=config,
        question=args.question,
    ).run()

    if args.json:
        payload = {
            "portfolio": portfolio.ref.as_dict(),
            "client": client_name,
            "iterations": run.iterations,
            "stop_reason": run.stop_reason,
            "error": run.error,
            "final": run.final,
            "verification": run.verification,
            "trace_path": run.trace_path,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        display_trace(run)

    return 0 if run.final is not None else 1


def _cmd_methods(args: argparse.Namespace) -> int:
    from src.engine.methods import available_methods

    for spec in available_methods():
        origin = "intégrée" if spec.builtin else "plugin"
        print(f"{spec.name:<26} {origin:<9} {spec.label}")
        print(f"{'':<36} {spec.description}")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    from src.engine.backtest import rolling_backtest

    try:
        portfolio = resolve_portfolio(args.portfolio)
    except (PortfolioNotFound, ValueError) as exc:
        print(f"Portefeuille introuvable: {exc}", file=sys.stderr)
        return 2
    cutoffs = [args.cutoff] if args.cutoff else None
    result = rolling_backtest(portfolio, cutoffs=cutoffs)
    if args.json:
        payload = {key: value for key, value in result.items() if key != "detail"}
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=float))
        return 0
    print(f"{portfolio.label} — coupures {result['cutoffs']} -> {result['valuation_year']}")
    print(f"{'#':<3}{'méthode':<26}{'dérive moy.':>12}{'biais':>10}{'AvE':>8}  sens")
    for row in result["ranking"]:
        print(
            f"{row['rank']:<3}{row['method']:<26}{row['mean_abs_relative_drift']:>12.2%}"
            f"{row['bias']:>+10.2%}{row['mean_ave_ratio']:>8.3f}  {row['direction']}"
        )
    for key, error in result["errors"].items():
        print(f"  ! {key}: {error}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reserving-investigator",
        description="Provisionnement non-vie sur la base CAS : méthodes, backtest et investigation guidée par les preuves.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list", help="Lister les portefeuilles disponibles.")
    listing.add_argument("--lob", help="Filtrer sur une branche.")
    listing.add_argument("--min-premium", type=float, help="Prime totale minimale (k USD).")
    listing.add_argument("--negative", action="store_true", help="Ne garder que les résultats négatifs.")
    listing.add_argument("--expense-ratio", type=float, default=0.25)
    listing.add_argument("--limit", type=int)
    listing.set_defaults(func=_cmd_list)

    run = sub.add_parser("run", help="Lancer une investigation.")
    run.add_argument("portfolio", nargs="?", help="'Assureur | Branche'.")
    run.add_argument("--insurer")
    run.add_argument("--lob")
    run.add_argument("--client", choices=("auto", "heuristic", "llm"), default="auto")
    run.add_argument("--expense-ratio", type=float, default=0.25)
    run.add_argument("--max-iterations", type=int, default=8)
    run.add_argument("--timeout", type=float, default=180.0)
    run.add_argument("--question", default="Pourquoi le résultat technique de ce portefeuille est-il négatif ?")
    run.add_argument("--trace-dir", default="traces")
    run.add_argument("--no-trace", action="store_true")
    run.add_argument("--json", action="store_true", help="Sortie JSON brute, sans rendu rich.")
    run.add_argument("--verbose", action="store_true", help="Affiche aussi la trace en temps réel.")
    run.set_defaults(func=_cmd_run)

    methods = sub.add_parser("methods", help="Lister les méthodes de provisionnement du registre.")
    methods.set_defaults(func=_cmd_methods)

    backtest = sub.add_parser("backtest", help="Backtest glissant de toutes les méthodes.")
    backtest.add_argument("portfolio", help="'Assureur | Branche'.")
    backtest.add_argument("--cutoff", type=int, help="Une seule année de coupure.")
    backtest.add_argument("--json", action="store_true")
    backtest.set_defaults(func=_cmd_backtest)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except DataError as exc:
        print(f"Erreur de données: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrompu.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
