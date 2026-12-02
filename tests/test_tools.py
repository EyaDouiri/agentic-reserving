import json

import pytest

from src.tools import (
    FINAL_TOOL,
    INVESTIGATION_TOOLS,
    ToolBox,
    tool_schemas,
    validate_conclusion,
)

PORTFOLIO = {"insurer": "State Farm Mut Grp", "lob": "ppauto"}


@pytest.fixture()
def toolbox():
    return ToolBox()


def test_get_kpis_returns_evidence_and_compact_json(toolbox):
    result = toolbox.execute("get_kpis", {"portfolio": PORTFOLIO})
    assert result["ok"] is True
    assert result["evidence_id"] == "EV-0001"
    assert result["data"]["premium"] == 117655840.0
    assert result["data"]["technical_result"] == -4143809.36
    assert result["data"]["loss_ratio"] == 0.7852
    assert "hypothèse" in result["data"]["definition"]
    assert "resultat" in json.dumps(result, ensure_ascii=False)
    assert json.loads(ToolBox.to_json(result))["evidence_id"] == "EV-0001"
    assert toolbox.evidence["EV-0001"] is result


def test_all_investigation_tools_are_exposed_and_executable(toolbox):
    calls = [
        ("get_kpis", {"portfolio": PORTFOLIO}),
        ("drill_down", {"portfolio": PORTFOLIO, "dimension": "accident_year"}),
        ("drill_down", {"portfolio": PORTFOLIO, "dimension": "development_lag"}),
        ("compare_to_market", {"portfolio": PORTFOLIO, "metric": "loss_ratio"}),
        ("compare_periods", {"portfolio": PORTFOLIO, "year_a": 1990, "year_b": 1997}),
        ("development_analysis", {"portfolio": PORTFOLIO}),
        ("run_backtest", {"portfolio": PORTFOLIO, "cutoff_year": 1995}),
        ("data_quality", {"portfolio": PORTFOLIO}),
        ("trend_analysis", {"portfolio": PORTFOLIO}),
        ("method_sensitivity", {"portfolio": PORTFOLIO}),
    ]
    for name, args in calls:
        result = toolbox.execute(name, args)
        assert result["ok"] is True, result
        assert result["evidence_id"].startswith("EV-")
        assert result["summary"]
        json.loads(ToolBox.to_json(result))

    assert len(toolbox.evidence) == len(calls)
    assert len(set(toolbox.evidence)) == len(calls)
    assert [e["evidence_id"] for e in toolbox.calls] == [f"EV-{i:04d}" for i in range(1, len(calls) + 1)]


def test_drill_down_rows_are_sorted(toolbox):
    result = toolbox.execute(
        "drill_down", {"portfolio": PORTFOLIO, "dimension": "accident_year"}
    )
    rows = result["data"]["rows"]
    assert rows[0]["origin_year"] == 1989
    assert rows[0]["technical_result"] <= rows[1]["technical_result"]
    assert result["data"]["total"]["technical_result"] == -4143809.36


def test_development_and_backtest_outputs(toolbox):
    development = toolbox.execute("development_analysis", {"portfolio": PORTFOLIO})
    assert development["data"]["late_development"] is False
    assert development["data"]["diagnosis"] == "no_major_development_issue"
    assert len(development["data"]["rows"]) == 10

    backtest = toolbox.execute("run_backtest", {"portfolio": PORTFOLIO, "cutoff_year": 1995})
    data = backtest["data"]
    assert data["cutoffs"] == [1995]
    assert {row["method"] for row in data["results"]} >= {"chainladder_paid", "bornhuetter_ferguson"}
    assert data["ranking"][0]["rank"] == 1
    assert data["reference"]["method"] == "chainladder_paid"
    assert data["detail"]["cutoff_year"] == 1995
    assert len(data["detail"]["rows"]) == 8
    assert backtest["source"]["run_id"]


def test_results_are_read_from_the_store_not_recomputed():
    from src.engine.store import ResultStore

    store = ResultStore(directory=None)
    first = ToolBox(store=store).execute("method_sensitivity", {"portfolio": PORTFOLIO})
    second = ToolBox(store=store).execute("method_sensitivity", {"portfolio": PORTFOLIO})
    assert first["source"]["cache"] == "computed"
    assert second["source"]["cache"] == "memory"
    assert first["source"]["run_id"] == second["source"]["run_id"]
    assert first["data"] == second["data"]
    # A different assumption is a different stored run.
    third = ToolBox(expense_ratio=0.30, store=store).execute("method_sensitivity", {"portfolio": PORTFOLIO})
    assert third["source"]["cache"] == "computed"
    assert third["source"]["run_id"] != first["source"]["run_id"]


def test_new_diagnostic_tools_expose_the_key_signals(toolbox):
    kpis = toolbox.execute("get_kpis", {"portfolio": PORTFOLIO})["data"]
    assert kpis["paid_loss_ratio"] < kpis["incurred_loss_ratio"] <= kpis["loss_ratio"] + 1e-3
    assert kpis["breakeven_loss_ratio"] == 0.75
    assert kpis["breakeven_expense_ratio"] == 0.2148

    quality = toolbox.execute("data_quality", {"portfolio": PORTFOLIO})["data"]
    assert quality["status"] == "ok"

    trend = toolbox.execute("trend_analysis", {"portfolio": PORTFOLIO})["data"]
    assert trend["premium_trend"] == "increasing"
    assert trend["loss_ratio_trend"] == "decreasing"

    methods = toolbox.execute("method_sensitivity", {"portfolio": PORTFOLIO})["data"]
    assert methods["sign"] == "negative_for_all_methods"
    assert methods["mack"]["total_se"] > 0

    bad = toolbox.execute("method_sensitivity", {"portfolio": PORTFOLIO, "methods": ["nope"]})
    assert bad["ok"] is False and "inconnues" in bad["error"]


def test_tool_errors_are_returned_without_evidence(toolbox):
    cases = [
        ("get_kpis", {"portfolio": {"insurer": "Unknown", "lob": "ppauto"}}),
        ("drill_down", {"portfolio": PORTFOLIO, "dimension": "calendar_year"}),
        ("compare_to_market", {"portfolio": PORTFOLIO, "metric": "roi"}),
        ("get_kpis", {"portfolio": PORTFOLIO, "year": 2001}),
        ("run_backtest", {"portfolio": PORTFOLIO, "cutoff_year": 1997}),
        ("unknown_tool", {"portfolio": PORTFOLIO}),
    ]
    for name, args in cases:
        result = toolbox.execute(name, args)
        assert result["ok"] is False
        assert "error" in result
    assert toolbox.evidence == {}


def test_tool_schemas_cover_all_tools_and_final_submission():
    schemas = tool_schemas()
    names = [schema["function"]["name"] for schema in schemas]
    assert names == list(INVESTIGATION_TOOLS) + [FINAL_TOOL]
    assert len(schemas) == 10
    final = schemas[-1]["function"]["parameters"]
    assert "hypotheses" in final["required"]


def _conclusion(ids, sufficient=True):
    return {
        "conclusion": "Le résultat est négatif.",
        "causes": [
            {
                "description": "Une cause chiffrée.",
                "evidence_ids": ids,
                "category": "accident_year",
            }
        ],
        "chiffres_cles": [{"label": "Résultat technique", "value": -4143809.36, "evidence_id": ids[0]}],
        "limites": ["Le taux de frais est une hypothèse."],
        "explication_suffisante": sufficient,
    }


def test_conclusion_validation_requires_two_valid_evidence_ids(toolbox):
    toolbox.execute("get_kpis", {"portfolio": PORTFOLIO})
    toolbox.execute("development_analysis", {"portfolio": PORTFOLIO})

    valid, errors, cited = validate_conclusion(_conclusion(["EV-0001", "EV-0002"]), toolbox.evidence)
    assert valid is True
    assert errors == []
    assert cited == ["EV-0001", "EV-0002"]

    valid, errors, _ = validate_conclusion(_conclusion(["EV-0001"]), toolbox.evidence)
    assert valid is False
    assert any("deux evidence_id" in error for error in errors)

    valid, errors, _ = validate_conclusion(_conclusion(["EV-0001", "EV-9999"]), toolbox.evidence)
    assert valid is False
    assert any("inconnue" in error for error in errors)

    # A partial explanation is a legitimate answer when its limits are stated.
    valid, errors, _ = validate_conclusion(
        _conclusion(["EV-0001", "EV-0002"], sufficient=False), toolbox.evidence
    )
    assert valid is True, errors

    partial = _conclusion(["EV-0001", "EV-0002"], sufficient=False)
    partial["limites"] = []
    valid, errors, _ = validate_conclusion(partial, toolbox.evidence)
    assert valid is False
    assert any("partielle" in error for error in errors)

    wrong_status = _conclusion(["EV-0001", "EV-0002"])
    wrong_status["hypotheses"] = [{"hypothese": "Frais", "statut": "probable", "evidence_ids": ["EV-0001"]}]
    valid, errors, _ = validate_conclusion(wrong_status, toolbox.evidence)
    assert valid is False
    assert any("statut" in error for error in errors)
