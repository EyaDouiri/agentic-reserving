import pytest

from src.data import select_portfolio
from src.engine.diagnostics import data_quality, trend_analysis
from src.engine.kpis import kpi_table


def test_negative_loss_ratio_is_flagged_as_a_data_problem():
    result = data_quality(select_portfolio("Baltica-Skandinavia Rein Co Of Amer", "othliab"))
    codes = {flag["code"] for flag in result["flags"]}
    assert result["status"] == "critical"
    assert result["reliable"] is False
    assert {"non_positive_premium", "negative_cumulative_paid", "negative_ultimate"} <= codes
    assert result["flags"][0]["severity"] == "critical"
    assert result["total_ultimate"] < 0


def test_clean_portfolio_has_no_flag():
    result = data_quality(select_portfolio("State Farm Mut Grp", "ppauto"))
    assert result["status"] == "ok"
    assert result["flags"] == []


def test_trend_decomposition_is_exact():
    portfolio = select_portfolio("Physicians Recip Insurers", "medmal")
    result = trend_analysis(portfolio)
    table = kpi_table(portfolio)
    for key in ("decomposition_first_to_last", "decomposition_best_to_worst"):
        part = result[key]
        assert part["premium_effect"] + part["loss_ratio_effect"] == pytest.approx(part["change_in_result"])
    first_last = result["decomposition_first_to_last"]
    assert first_last["change_in_result"] == pytest.approx(
        table.loc[1997, "technical_result"] - table.loc[1988, "technical_result"]
    )
    assert result["loss_ratio_trend"] == "increasing"
    assert result["premium_trend"] == "increasing"
    assert result["breakeven_loss_ratio"] == pytest.approx(0.75)
