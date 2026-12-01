import pytest

from src.data import select_portfolio
from src.engine.benchmark import compare_to_market


@pytest.fixture(scope="module")
def state_farm_ppauto():
    return select_portfolio("State Farm Mut Grp", "ppauto")


def test_market_comparison_returns_quartiles(state_farm_ppauto):
    result = compare_to_market(state_farm_ppauto, "loss_ratio")
    assert result["metric"] == "loss_ratio"
    assert result["n_peers"] >= 50
    assert result["market_q1"] <= result["market_median"] <= result["market_q3"]
    assert result["target_value"] == pytest.approx(0.785220, rel=1e-5)
    assert result["market_median"] == pytest.approx(0.771582, rel=1e-4)
    assert result["position"] in {"better", "worse", "in_line"}


def test_market_comparison_for_one_year(state_farm_ppauto):
    result = compare_to_market(state_farm_ppauto, "loss_ratio", year=1997)
    assert result["year"] == 1997
    assert result["n_peers"] > 20
    assert result["market_q1"] <= result["market_median"] <= result["market_q3"]


def test_combined_ratio_and_direction(state_farm_ppauto):
    result = compare_to_market(state_farm_ppauto, "combined_ratio")
    assert result["direction"] == "lower_is_better"
    assert result["target_value"] == pytest.approx(1.035220, rel=1e-5)


def test_invalid_metric_raises(state_farm_ppauto):
    with pytest.raises(ValueError):
        compare_to_market(state_farm_ppauto, "roi")
