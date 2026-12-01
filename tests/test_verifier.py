import pytest

from src.verifier import extract_numbers, verify_final


def envelope(evidence_id, data, summary=""):
    return {"ok": True, "evidence_id": evidence_id, "data": data, "summary": summary}


def conclusion(description, cause_ids, figures=None, limites=None, conclusion_text=None):
    return {
        "conclusion": conclusion_text or description,
        "causes": [
            {"description": description, "evidence_ids": cause_ids, "category": "accident_year"}
        ],
        "chiffres_cles": figures or [],
        "limites": limites or [],
        "explication_suffisante": True,
    }


def test_extract_numbers_handles_separators_and_percent():
    tokens = extract_numbers(
        "Résultat -4 143 809,36 k USD; ratio 1,0352; 25%; EV-0001 et 2024."
    )
    assert [raw for raw, _, _ in tokens] == ["-4 143 809,36", "1,0352", "25%", "2024"]
    assert 1.0352 in tokens[1][1]
    assert 0.25 in tokens[2][1]


def test_verifier_accepts_sourced_numbers_and_figures():
    evidence = {
        "EV-0001": envelope(
            "EV-0001",
            {"premium": 117655840.0, "technical_result": -4143809.36, "loss_ratio": 0.7852, "expense_ratio_hypothesis": 0.25},
            "Primes 117655840.00, résultat technique -4143809.36, loss ratio 0.7852.",
        ),
        "EV-0002": envelope(
            "EV-0002", {"rows": [{"origin_year": 1989, "technical_result": -1146173.76}]}
        ),
    }
    result = verify_final(
        conclusion(
            "Le résultat technique est -4143809.36 k USD et le loss ratio 0.7852.",
            ["EV-0001", "EV-0002"],
            [
                {
                    "label": "Résultat technique",
                    "value": -4143809.36,
                    "evidence_id": "EV-0001",
                }
            ],
            ["Le taux de frais de 25% est une hypothèse."],
        ),
        evidence,
    )
    assert result["sourced"] is True
    assert result["source_ratio"] == 1.0
    assert result["unsourced_numbers"] == []
    assert result["invalid_figures"] == []


def test_verifier_flags_unsourced_numbers():
    evidence = {
        "EV-0001": envelope("EV-0001", {"technical_result": -100.0}),
        "EV-0002": envelope("EV-0002", {"rows": [{"origin_year": 1995}]}),
    }
    result = verify_final(
        conclusion(
            "Le résultat est -100 k USD avec une marge de 12.7%.",
            ["EV-0001", "EV-0002"],
        ),
        evidence,
    )
    assert result["sourced"] is False
    assert any(item["number"] == "12.7%" for item in result["unsourced_numbers"])


def test_verifier_flags_unknown_citation_and_figure_outside_evidence():
    evidence = {
        "EV-0001": envelope("EV-0001", {"technical_result": -100.0}),
        "EV-0002": envelope("EV-0002", {"rows": [{"origin_year": 1995}]}),
    }
    result = verify_final(
        conclusion(
            "Le résultat est -100 k USD.",
            ["EV-0001", "EV-9999"],
            [{"label": "Autre", "value": 42.0, "evidence_id": "EV-0002"}],
        ),
        evidence,
    )
    assert "EV-9999" in result["invalid_evidence_ids"]
    assert result["invalid_figures"]
    assert result["sourced"] is False


def test_verifier_handles_missing_final():
    result = verify_final(None, {})
    assert result["sourced"] is False
    assert result["source_ratio"] == 0.0


def test_verifier_does_not_accept_a_wrong_sign_or_scale():
    evidence = {
        "EV-0001": envelope("EV-0001", {"technical_result": -100.0}),
        "EV-0002": envelope("EV-0002", {"origin_year": 1995}),
    }
    result = verify_final(
        conclusion(
            "Le résultat est +100 k USD, soit 100 fois la référence.",
            ["EV-0001", "EV-0002"],
        ),
        evidence,
    )
    assert result["sourced"] is False
    numbers = {item["number"] for item in result["unsourced_numbers"]}
    assert "+100" in numbers or "100" in numbers


def test_verifier_respects_rounding_tolerance():
    evidence = {
        "EV-0001": envelope("EV-0001", {"technical_result": -4143809.36}),
        "EV-0002": envelope("EV-0002", {"origin_year": 1989}),
    }
    result = verify_final(
        conclusion(
            "Le résultat est -4 143 809,4 k USD.",
            ["EV-0001", "EV-0002"],
            [{"label": "Résultat", "value": -4143809.4, "evidence_id": "EV-0001"}],
        ),
        evidence,
    )
    assert result["sourced"] is True
