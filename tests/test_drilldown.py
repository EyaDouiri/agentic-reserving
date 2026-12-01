import pytest

from src.data import select_portfolio
from src.engine.drilldown import accident_year_drilldown, development_lag_drilldown, drill_down
from src.engine.kpis import portfolio_kpis


@pytest.fixture(scope="module")
def state_farm_ppauto():
    return select_portfolio("State Farm Mut Grp", "ppauto")


def test_accident_year_contributions_are_additive(state_farm_ppauto):
    result = accident_year_drilldown(state_farm_ppauto)
    total = result["total"]
    kpis = portfolio_kpis(state_farm_ppauto)

    assert result["dimension"] == "accident_year"
    assert len(result["rows"]) == 10
    assert sum(row["technical_result"] for row in result["rows"]) == pytest.approx(
        kpis["technical_result"]
    )
    assert total["technical_result"] == pytest.approx(kpis["technical_result"])
    assert result["rows"][0]["origin_year"] == 1989
    assert result["rows"][0]["technical_result"] <= result["rows"][1]["technical_result"]


def test_development_lag_contributions_reconcile_to_ultimate(state_farm_ppauto):
    result = development_lag_drilldown(state_farm_ppauto)
    total = result["total"]
    kpis = portfolio_kpis(state_farm_ppauto)

    assert result["dimension"] == "development_lag"
    assert len(result["rows"]) == 10
    assert sum(row["technical_result_contribution"] for row in result["rows"]) == pytest.approx(
        -kpis["ultimate_losses"]
    )
    assert total["ultimate_losses"] == pytest.approx(kpis["ultimate_losses"])
    assert total["loss_ratio"] == pytest.approx(kpis["loss_ratio"])
    assert result["rows"][0]["technical_result_contribution"] <= result["rows"][1][
        "technical_result_contribution"
    ]


def test_drill_down_dispatch_and_validation(state_farm_ppauto):
    assert drill_down(state_farm_ppauto, "accident_year")["dimension"] == "accident_year"
    assert drill_down(state_farm_ppauto, "development_lag")["dimension"] == "development_lag"
    with pytest.raises(ValueError):
        drill_down(state_farm_ppauto, "unknown")
