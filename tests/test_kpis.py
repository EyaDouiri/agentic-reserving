import pytest

from src.data import select_portfolio
from src.engine.kpis import compare_periods, kpi_table, portfolio_kpis


@pytest.fixture(scope="module")
def state_farm_ppauto():
    return select_portfolio("State Farm Mut Grp", "ppauto")


def test_kpi_identities(state_farm_ppauto):
    kpis = portfolio_kpis(state_farm_ppauto)
    assert kpis["premium"] == pytest.approx(117_655_840.0)
    assert kpis["ultimate_losses"] == pytest.approx(92_385_689.36, rel=1e-8)
    assert kpis["expenses"] == pytest.approx(29_413_960.0)
    assert kpis["technical_result"] == pytest.approx(-4_143_809.36, rel=1e-7)
    assert kpis["loss_ratio"] == pytest.approx(0.785220, rel=1e-5)
    assert kpis["combined_ratio"] == pytest.approx(1.035220, rel=1e-5)
    assert kpis["is_negative"] is True
    assert kpis["expense_ratio_hypothesis"] == 0.25

    assert kpis["technical_result"] == pytest.approx(
        kpis["premium"] - kpis["ultimate_losses"] - kpis["expenses"]
    )
    assert kpis["combined_ratio"] == pytest.approx(kpis["loss_ratio"] + 0.25)


def test_expense_ratio_is_a_parameter(state_farm_ppauto):
    kpis = portfolio_kpis(state_farm_ppauto, expense_ratio=0.10)
    assert kpis["expenses"] == pytest.approx(11_765_584.0)
    assert kpis["technical_result"] == pytest.approx(13_504_566.64, rel=1e-7)
    assert kpis["combined_ratio"] == pytest.approx(0.885220, rel=1e-5)


def test_year_filter_returns_one_accident_year(state_farm_ppauto):
    kpis = portfolio_kpis(state_farm_ppauto, year=1997)
    assert kpis["years"] == [1997]
    assert kpis["premium"] == pytest.approx(14_923_375.0)
    assert kpis["ultimate_losses"] == pytest.approx(10_933_658.44, rel=1e-8)
    assert kpis["technical_result"] == pytest.approx(258_872.81, rel=1e-5)
    assert kpis["loss_ratio"] == pytest.approx(0.732653, rel=1e-5)


def test_unknown_year_raises(state_farm_ppauto):
    with pytest.raises(ValueError):
        portfolio_kpis(state_farm_ppauto, year=2001)


def test_kpi_table_is_additive(state_farm_ppauto):
    table = kpi_table(state_farm_ppauto)
    assert table["technical_result"].sum() == pytest.approx(
        portfolio_kpis(state_farm_ppauto)["technical_result"]
    )
    assert table["loss_ratio"].between(0, 2).all()


def test_compare_periods(state_farm_ppauto):
    comparison = compare_periods(state_farm_ppauto, 1990, 1997)
    assert comparison["year_a"]["premium"] == pytest.approx(9_796_463.0)
    assert comparison["year_b"]["premium"] == pytest.approx(14_923_375.0)
    assert comparison["deltas"]["premium"] == pytest.approx(5_126_912.0)
    assert comparison["deltas"]["loss_ratio"] == pytest.approx(-0.124452, rel=1e-5)
    assert comparison["loss_ratio_direction"] == "better"
    assert comparison["technical_result_direction"] == "better"


def test_compare_periods_rejects_invalid_arguments(state_farm_ppauto):
    with pytest.raises(ValueError):
        compare_periods(state_farm_ppauto, 1990, 1990)
    with pytest.raises(ValueError):
        compare_periods(state_farm_ppauto, 1990, 2002)
