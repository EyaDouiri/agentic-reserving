import pytest

from eval.run_eval import (
    EVALUATION_PORTFOLIOS,
    _states_adverse_development,
    build_truth,
    grade,
    summarise,
    to_markdown,
)
from src.agent import Agent, AgentConfig
from src.data import select_portfolio
from src.llm import HeuristicClient


def test_evaluation_portfolios_are_ten_distinct_negative_portfolios():
    assert len(EVALUATION_PORTFOLIOS) == 10
    assert len(set(EVALUATION_PORTFOLIOS)) == 10


def test_build_truth_is_deterministic():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    truth = build_truth(portfolio)
    assert truth["technical_result"] == pytest.approx(-4_143_809.36)
    assert truth["top_years"] == [1989, 1990]
    assert truth["late_development"] is False
    assert truth["diagnosis"] == "no_major_development_issue"
    assert truth["market_position"] == "in_line"
    assert truth["market_median"] == pytest.approx(0.7716, rel=1e-3)


def test_adverse_detection_handles_negation():
    assert _states_adverse_development("Le développement tardif est défavorable.") is True
    assert _states_adverse_development("Le développement tardif n'est pas défavorable.") is False
    assert _states_adverse_development("Aucun développement défavorable.") is False
    assert _states_adverse_development("Sans signe adverse.") is False


def test_grade_accepts_the_offline_investigation():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    run = Agent(
        portfolio,
        HeuristicClient(),
        config=AgentConfig(max_iterations=8, save_trace=False),
    ).run()
    checks = grade(run, build_truth(portfolio))
    assert checks["top_year_cited"] is True
    assert checks["development_direction_correct"] is True
    assert checks["market_direction_correct"] is True
    assert checks["dimensions_correct"] == 3
    assert checks["verifier_sourced"] is True
    assert checks["source_ratio"] == 1.0
    assert checks["fully_correct"] is True


def test_summary_and_markdown_are_generated_from_rows():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    run = Agent(
        portfolio,
        HeuristicClient(),
        config=AgentConfig(max_iterations=8, save_trace=False),
    ).run()
    row = {
        "insurer": "State Farm Mut Grp",
        "lob": "ppauto",
        "truth": build_truth(portfolio),
        "checks": grade(run, build_truth(portfolio)),
        "iterations": run.iterations,
        "elapsed_seconds": 0.5,
        "verification": run.verification,
    }
    summary = summarise([row])
    assert summary["n_portfolios"] == 1
    assert summary["fully_correct"] == 1
    assert summary["mean_dimensions_correct"] == 3.0
    markdown = to_markdown([row], summary)
    assert "State Farm Mut Grp" in markdown
    assert "| 3/3 |" in markdown
    assert "Portefeuilles évalués: 1" in markdown
