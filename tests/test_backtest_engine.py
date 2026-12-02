import pytest

from src.data import select_portfolio
from src.engine.backtest import backtest_method, default_cutoffs, rolling_backtest
from src.engine.methods import percent_developed
from src.engine.reserving import truncate_portfolio


@pytest.fixture(scope="module")
def state_farm():
    return select_portfolio("State Farm Mut Grp", "ppauto")


def test_expected_paid_is_compared_at_the_same_maturity(state_farm):
    result = backtest_method(state_farm, 1994)
    table = result["table"]
    assert result["n_diagonals"] == 3
    assert list(table.index) == list(range(1988, 1995))
    row = table.loc[1992]
    assert row["lag_at_cutoff"] == 36
    assert row["lag_at_valuation"] == 72
    # For chain-ladder the expected paid is paid_c x g(l_v) / g(l_c).
    pattern = percent_developed(truncate_portfolio(state_farm, 1994).triangle("paid"))
    assert row["expected_paid"] == pytest.approx(row["paid_at_cutoff"] * pattern.loc[72] / pattern.loc[36])
    assert row["actual_paid"] == pytest.approx(state_farm.triangle("paid").loc[1992, 72])
    assert result["emergence_error"] == pytest.approx(result["actual_emergence"] - result["expected_emergence"])


def test_ultimate_drift_uses_the_same_method_today(state_farm):
    result = backtest_method(state_farm, 1995, "bornhuetter_ferguson")
    table = result["table"]
    assert result["method"] == "bornhuetter_ferguson"
    assert table["ultimate_drift"].sum() == pytest.approx(result["ultimate_drift"])
    assert result["adverse_years"] + result["favourable_years"] <= result["n_origins"]


def test_rolling_backtest_ranks_methods(state_farm):
    result = rolling_backtest(state_farm)
    assert result["cutoffs"] == [1994, 1995, 1996]
    assert default_cutoffs(state_farm) == [1996, 1995, 1994]
    ranks = [row["mean_abs_relative_drift"] for row in result["ranking"]]
    assert ranks == sorted(ranks)
    assert result["best_method"] == result["ranking"][0]["method"]
    assert result["reference"]["method"] == "chainladder_paid"
    assert result["reference"]["direction"] in {"stable", "under_estimation", "over_estimation"}
    assert result["detail"]["cutoff_year"] == 1994


def test_backtest_rejects_cutoff_at_or_after_valuation(state_farm):
    with pytest.raises(ValueError):
        backtest_method(state_farm, 1997)
