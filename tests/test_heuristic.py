import pytest

from src.agent import Agent, AgentConfig
from src.data import select_portfolio
from src.heuristic import classify_question
from src.llm import HeuristicClient


@pytest.mark.parametrize(
    "question, intent",
    [
        ("Pourquoi le résultat technique est-il négatif ?", "deficit"),
        ("Pourquoi le résultat est négatif alors que les primes augmentent ?", "deficit"),
        ("Le S/P est négatif, pourquoi ?", "data_quality"),
        ("Y a-t-il des anomalies dans les données ?", "data_quality"),
        ("La méthode chain-ladder est-elle fiable ?", "backtest"),
        ("Quelle méthode choisir pour ce portefeuille ?", "backtest"),
        ("Les provisions sont-elles suffisantes ?", "reserves"),
        ("Quel est l'IBNR et son incertitude ?", "reserves"),
        ("Comment se situe-t-il face au marché ?", "market"),
        ("Les primes ont-elles baissé ?", "trend"),
        ("Le développement tardif explique-t-il la perte ?", "development"),
        ("Quelles années contribuent le plus ?", "years"),
        ("Bonjour", "deficit"),
    ],
)
def test_questions_are_routed(question, intent):
    assert classify_question(question) == intent


def _run(insurer, lob, question, iterations=8):
    return Agent(
        select_portfolio(insurer, lob),
        HeuristicClient(),
        config=AgentConfig(max_iterations=iterations, save_trace=False),
        question=question,
    ).run()


def _tools(run):
    return [entry["tool"] for entry in run.trace["entries"] if entry["kind"] == "tool"]


def _status(run, title):
    return next(item["statut"] for item in run.final["hypotheses"] if item["hypothese"] == title)


def test_broken_data_stops_the_economic_analysis():
    run = _run("Baltica-Skandinavia Rein Co Of Amer", "othliab", "Le S/P est négatif : pourquoi ?")
    assert run.final is not None
    assert "trend_analysis" not in _tools(run)
    assert _status(run, "Le ratio est faussé par des anomalies de données") == "confirmee"
    assert "données" in run.final["conclusion"]
    assert run.verification["sourced"] is True


def test_a_positive_loss_ratio_question_is_reframed():
    run = _run("State Farm Mut Grp", "ppauto", "Le S/P est négatif, pourquoi ?")
    assert "Le S/P n'est pas négatif" in run.final["conclusion"]
    assert _status(run, "Le déficit tient à l'hypothèse de frais") == "confirmee"


def test_the_backtest_is_requested_only_when_a_signal_calls_for_it():
    robust = _run("State Farm Mut Grp", "ppauto", "Pourquoi le résultat technique est-il négatif ?")
    assert "run_backtest" not in _tools(robust)

    fragile = _run("Physicians Recip Insurers", "medmal", "Pourquoi le résultat technique est-il négatif ?")
    assert "run_backtest" in _tools(fragile)
    assert _status(fragile, "La projection est biaisée sur ce portefeuille") == "confirmee"


def test_specific_questions_get_specific_checks():
    reserves = _run("State Farm Mut Grp", "ppauto", "Les provisions sont-elles suffisantes ?")
    assert "method_sensitivity" in _tools(reserves)
    assert "erreur de Mack" in reserves.final["conclusion"]

    market = _run("Scpie Indemnity Co", "medmal", "Comment se situe ce portefeuille face au marché ?")
    assert "compare_to_market" in _tools(market)
    assert "development_analysis" not in _tools(market)


def test_short_budget_still_concludes():
    run = _run("State Farm Mut Grp", "ppauto", "Pourquoi le résultat technique est-il négatif ?", iterations=3)
    assert run.final is not None
    assert run.iterations == 3
    assert run.verification["sourced"] is True
