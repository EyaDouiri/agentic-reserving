import numpy as np
import pytest

from src.data import select_portfolio
from src.engine.reserving import (
    age_to_age_factors,
    backtest,
    development_analysis,
    estimate_ultimates,
    factor_table,
    project_emergence,
    truncate_portfolio,
    truncate_triangle,
)


@pytest.fixture(scope="module")
def state_farm_ppauto():
    return select_portfolio("State Farm Mut Grp", "ppauto")


def test_factor_table_is_volume_weighted_and_ordered(state_farm_ppauto):
    table = factor_table(state_farm_ppauto.triangle("paid"))
    assert len(table) == 9
    assert table["lag_from"].tolist() == list(range(12, 109, 12))
    assert (table["factor"] > 0).all()
    assert table["n_pairs"].tolist() == [9, 8, 7, 6, 5, 4, 3, 2, 1]
    assert table.iloc[0]["factor"] == pytest.approx(1.795999, rel=1e-5)


def test_age_to_age_factors_returns_series(state_farm_ppauto):
    factors = age_to_age_factors(state_farm_ppauto.triangle("paid"))
    assert factors.index.tolist() == list(range(12, 109, 12))
    assert factors.loc[12] == pytest.approx(1.795999, rel=1e-5)


def test_ultimates_use_chainladder_when_available(state_farm_ppauto):
    ultimates = estimate_ultimates(state_farm_ppauto)
    assert len(ultimates) == 10
    assert set(ultimates["method"]) == {"chainladder"}
    assert ultimates.loc[1988, "ultimate"] == pytest.approx(6_815_646.0)
    assert ultimates.loc[1997, "ultimate"] == pytest.approx(10_933_658.441650389)
    assert (ultimates["ultimate"] >= ultimates["latest_paid"] - 1e-6).all()


def test_ultimates_direct_methods_and_fallback():
    incurred = estimate_ultimates(select_portfolio("State Farm Mut Grp", "ppauto"), method="incurred")
    assert incurred.loc[1988, "ultimate"] == pytest.approx(6_826_501.0)

    camico = estimate_ultimates(select_portfolio("Camico Mut Ins Co", "othliab"))
    assert camico.loc[1997, "method"] == "incurred_fallback"
    assert camico.loc[1997, "ultimate"] == pytest.approx(150.0)

    no_paid = estimate_ultimates(select_portfolio("Horace Mann Grp", "wkcomp"))
    assert (no_paid["method"] == "incurred_fallback").all()
    assert no_paid["ultimate"].sum() == pytest.approx(119.0)


def test_emergence_reconciles_to_ultimates(state_farm_ppauto):
    ultimates = estimate_ultimates(state_farm_ppauto)
    emergence = project_emergence(state_farm_ppauto, ultimates)
    np.testing.assert_allclose(emergence.sum(axis=1), ultimates["ultimate"], rtol=1e-10, atol=1e-6)
    assert emergence.sum().sum() == pytest.approx(ultimates["ultimate"].sum())


def test_development_analysis_distinguishes_initial_level_and_late_development():
    initial = development_analysis(select_portfolio("Physicians Recip Insurers", "medmal"))
    assert initial["late_development"] is False
    assert initial["diagnosis"] == "initial_level"
    assert initial["weighted_initial_loss_ratio"] == pytest.approx(1.468635, rel=1e-5)
    assert initial["n_adverse_years"] == 0

    late = development_analysis(select_portfolio("Otsego Mut Fire Ins Co", "othliab"))
    assert late["late_development"] is True
    assert late["diagnosis"] == "late_development"
    assert late["n_adverse_years"] == 6


def test_truncate_triangle_removes_lower_triangle(state_farm_ppauto):
    truncated = truncate_triangle(state_farm_ppauto.triangle("paid"), 1995)
    assert np.isfinite(truncated.loc[1988, 96])
    assert np.isnan(truncated.loc[1988, 108])
    assert np.isfinite(truncated.loc[1995, 12])
    assert np.isnan(truncated.loc[1995, 24])


def test_truncate_portfolio_keeps_only_observed_calendar_years(state_farm_ppauto):
    truncated = truncate_portfolio(state_farm_ppauto, 1995)
    assert truncated.origins.max() == 1995
    assert np.isnan(truncated.triangle("paid").loc[1995, 24])
    assert truncated.triangle("paid").loc[1994, 24] == pytest.approx(7_590_944.0)


def test_backtest_compares_prediction_with_actual(state_farm_ppauto):
    result = backtest(state_farm_ppauto, 1995)
    assert result["n_origins"] == 8
    assert result["cutoff_year"] == 1995
    assert result["total_predicted"] > 0
    assert result["total_actual"] > 0
    assert result["aggregate_error"] == pytest.approx(4_532_701.11, rel=1e-5)
    assert result["mean_absolute_relative_error"] == pytest.approx(0.063193, rel=1e-4)
    assert result["under_reserved_years"] == 2
    assert result["over_reserved_years"] == 6
    table = result["table"]
    assert table.loc[1988, "predicted_method"] == "chainladder"
    assert table.loc[1988, "relative_error"] == pytest.approx(-0.004138, rel=1e-4)


def test_backtest_rejects_cutoff_at_or_after_valuation(state_farm_ppauto):
    with pytest.raises(ValueError):
        backtest(state_farm_ppauto, 1997)
