import numpy as np
import pandas as pd
import pytest

from src.data import (
    PortfolioNotFound,
    available_portfolios,
    load_cas,
    resolve_portfolio,
    select_portfolio,
)


@pytest.fixture(scope="module")
def cas():
    return load_cas()


def test_cas_has_expected_shape_and_columns(cas):
    assert len(cas) > 30_000
    assert set(["insurer", "lob", "origin_year", "development_lag", "premium", "paid", "incurred"]).issubset(
        cas.columns
    )
    assert cas["origin_year"].min() == 1988
    assert cas["origin_year"].max() == 1997
    assert sorted(cas["development_lag"].unique()) == list(range(12, 121, 12))
    assert cas["lob"].nunique() == 6
    assert not cas.duplicated(["insurer", "lob", "origin_year", "development_lag"]).any()


def test_available_portfolios_covers_all_insurer_lob_pairs(cas):
    portfolios = available_portfolios()
    assert len(portfolios) == cas.groupby(["insurer", "lob"]).ngroups
    assert (portfolios["total_premium"] > 0).all()
    assert portfolios.loc[portfolios["n_origins"] == 10, "n_origins"].size > 400


def test_select_portfolio_builds_upper_triangle():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    paid = portfolio.triangle("paid")

    assert paid.shape == (10, 10)
    assert portfolio.total_premium > 0
    assert portfolio.valuation_year() == 1997
    assert portfolio.observed_cells("paid") == 55
    assert np.isnan(paid.loc[1997, 24])
    assert not np.isnan(paid.loc[1997, 12])
    assert not np.isnan(paid.loc[1988, 120])
    assert paid.loc[1988].is_monotonic_increasing


def test_premium_is_constant_by_accident_year():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    premium = portfolio.premium
    assert premium.index.tolist() == list(range(1988, 1998))
    assert premium.notna().all()
    assert premium.is_monotonic_increasing


def test_premium_triangle_broadcasts_across_development_lags():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    triangle = portfolio.triangle("premium")
    assert triangle.shape == (10, 10)
    assert triangle.index.tolist() == list(range(1988, 1998))
    assert triangle.columns.tolist() == list(range(12, 121, 12))
    assert (triangle.nunique(axis=1) == 1).all()
    assert triangle[12].tolist() == portfolio.premium.tolist()


def test_latest_diagonal_tracks_observed_lags():
    portfolio = select_portfolio("State Farm Mut Grp", "ppauto")
    diagonal = portfolio.latest_diagonal("paid").set_index("origin_year")
    assert diagonal.loc[1997, "latest_lag"] == 12
    assert diagonal.loc[1988, "latest_lag"] == 120
    assert diagonal.loc[1997, "latest_value"] == portfolio.triangle("paid").loc[1997, 12]


def test_names_are_case_insensitive_and_resolution_supports_three_forms():
    by_names = select_portfolio("state farm mut grp", "PPAUTO")
    assert by_names.ref.insurer == "State Farm Mut Grp"
    assert resolve_portfolio({"insurer": "State Farm Mut Grp", "lob": "ppauto"}).label == by_names.label
    assert resolve_portfolio("State Farm Mut Grp | ppauto").label == by_names.label
    assert resolve_portfolio(by_names) is by_names


def test_unknown_portfolio_raises():
    with pytest.raises(PortfolioNotFound):
        select_portfolio("Does Not Exist", "ppauto")
    with pytest.raises(PortfolioNotFound):
        select_portfolio("State Farm Mut Grp", "unknown-lob")
