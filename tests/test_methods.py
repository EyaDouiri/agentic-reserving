import numpy as np
import pandas as pd
import pytest

from src.data import select_portfolio
from src.engine.methods import (
    _REGISTRY,
    available_methods,
    cape_cod_elr,
    compare_methods,
    cumulative_development,
    mack_chainladder,
    percent_developed,
    register_method,
    run_method,
)
from src.engine.reserving import age_to_age_factors, estimate_ultimates


@pytest.fixture(scope="module")
def state_farm():
    return select_portfolio("State Farm Mut Grp", "ppauto")


def test_registry_contains_builtins_and_the_example_plugin():
    names = {spec.name for spec in available_methods()}
    assert {"chainladder_paid", "chainladder_incurred", "bornhuetter_ferguson", "incurred_reported"} <= names
    plugin = next(spec for spec in available_methods() if spec.name == "chainladder_paid_recent")
    assert plugin.builtin is False


def test_cumulative_development_is_the_product_of_future_factors(state_farm):
    triangle = state_farm.triangle("paid")
    factors = age_to_age_factors(triangle)
    cdf = cumulative_development(triangle)
    assert cdf.loc[120] == pytest.approx(1.0)
    assert cdf.loc[108] == pytest.approx(factors.loc[108])
    assert cdf.loc[12] == pytest.approx(float(np.prod(factors.to_numpy())))
    assert percent_developed(triangle).loc[12] == pytest.approx(1 / cdf.loc[12])


def test_chainladder_paid_matches_the_reference_projection(state_farm):
    table = run_method("chainladder_paid", state_farm)
    reference = estimate_ultimates(state_farm)
    np.testing.assert_allclose(table["ultimate"], reference["ultimate"])
    assert not table["fallback"].any()
    assert table["reserve"].sum() == pytest.approx((reference["ultimate"] - reference["latest_paid"]).sum())


def test_bornhuetter_ferguson_formula(state_farm):
    elr = cape_cod_elr(state_farm)
    pattern = percent_developed(state_farm.triangle("paid"))
    table = run_method("bornhuetter_ferguson", state_farm)
    row = table.loc[1997]
    expected = row["latest_paid"] + row["premium"] * elr * (1 - pattern.loc[12])
    assert row["ultimate"] == pytest.approx(expected)
    # The oldest year is fully developed (no tail): BF adds nothing to its paid.
    assert table.loc[1988, "ultimate"] == pytest.approx(table.loc[1988, "latest_paid"])
    assert 0.6 < elr < 0.9


def test_mack_matches_the_chainladder_package(state_farm):
    import chainladder as cl

    ours = mack_chainladder(state_farm)
    clrd = cl.load_sample("clrd")
    triangle = clrd[(clrd["GRNAME"] == "State Farm Mut Grp") & (clrd["LOB"] == "ppauto")]["CumPaidLoss"]
    developed = cl.Development(average="volume", sigma_interpolation="mack").fit_transform(triangle)
    mack = cl.MackChainladder().fit(developed)
    assert ours["total_reserve"] == pytest.approx(float(mack.ibnr_.sum()), rel=1e-9)
    assert ours["total_se"] == pytest.approx(float(np.asarray(mack.total_mack_std_err_.values).flatten()[0]), rel=1e-6)
    package_by_year = np.asarray(mack.mack_std_err_.values)[0, 0, :, -1]
    np.testing.assert_allclose([row["se"] for row in ours["rows"]][1:], package_by_year[1:], rtol=1e-6)


def test_compare_methods_reports_sign_robustness_and_mack(state_farm):
    result = compare_methods(state_farm)
    assert result["sign"] == "negative_for_all_methods"
    assert result["n_methods"] == len(available_methods())
    assert result["min_technical_result"] <= result["max_technical_result"]
    assert result["result_to_mack_se"] > 1


def test_a_team_method_is_picked_up_and_a_faulty_one_is_isolated(state_farm):
    @register_method("test_paid_only", label="Payé à date", description="Test.")
    def paid_only(portfolio):
        return portfolio.latest_diagonal("paid").set_index("origin_year")["latest_value"]

    @register_method("test_broken", label="Cassée", description="Test.")
    def broken(portfolio):
        raise RuntimeError("boom")

    try:
        result = compare_methods(state_farm, methods=["chainladder_paid", "test_paid_only", "test_broken"])
        names = [row["method"] for row in result["methods"]]
        assert names == ["chainladder_paid", "test_paid_only"]
        assert "boom" in result["errors"]["test_broken"]
    finally:
        _REGISTRY.pop("test_paid_only", None)
        _REGISTRY.pop("test_broken", None)


def test_run_method_replaces_missing_values_by_incurred(state_farm):
    @register_method("test_missing", label="Manquante", description="Test.")
    def missing(portfolio):
        return pd.Series(np.nan, index=portfolio.origins)

    try:
        table = run_method("test_missing", state_farm)
        assert table["fallback"].all()
        np.testing.assert_allclose(table["ultimate"], table["latest_incurred"])
    finally:
        _REGISTRY.pop("test_missing", None)


def test_duplicate_or_invalid_names_are_rejected():
    with pytest.raises(ValueError):
        register_method("chainladder_paid", label="x", description="x")(lambda p: None)
    with pytest.raises(ValueError):
        register_method("bad name", label="x", description="x")
