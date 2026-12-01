import json

from src.cli import build_parser, main


def test_parser_builds_run_command():
    args = build_parser().parse_args(["run", "State Farm Mut Grp | ppauto", "--client", "heuristic"])
    assert args.command == "run"
    assert args.portfolio == "State Farm Mut Grp | ppauto"
    assert args.max_iterations == 8
    assert args.expense_ratio == 0.25


def test_cli_run_outputs_json_and_exit_code(capsys):
    code = main(
        [
            "run",
            "State Farm Mut Grp | ppauto",
            "--client",
            "heuristic",
            "--no-trace",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stop_reason"] == "sufficient"
    assert payload["final"]["causes"]
    assert payload["verification"]["sourced"] is True


def test_cli_unknown_portfolio_returns_error(capsys):
    code = main(["run", "Unknown Insurer | ppauto", "--client", "heuristic", "--no-trace"])
    assert code == 2
    assert "introuvable" in capsys.readouterr().err
