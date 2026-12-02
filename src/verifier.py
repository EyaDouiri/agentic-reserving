"""Post-hoc anti-hallucination check.

Every number cited in the final answer is compared with the numbers present in
the successful tool outputs of the trace.  The check is deliberately
mechanical: it does not judge whether a causal statement is correct, only
whether its numbers are sourced.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

EVIDENCE_ID_RE = re.compile(r"\bEV-\d+\b")
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?"
    r"(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:[.,]\d+)?(?:[   ]?%)?(?!\d)"
)
RELATIVE_TOLERANCE = 0.01
ABSOLUTE_TOLERANCE = 0.01


def _parse_number(raw: str) -> set[float]:
    """Parse one numeric token, accepting French and English separators."""

    text = raw.strip().replace("\u00a0", " ").replace("\u202f", " ").replace(" ", "")
    percent = text.endswith("%")
    text = text.rstrip("%")
    parsed_values: set[float] = set()

    def add(value: float) -> None:
        if math.isfinite(value):
            parsed_values.add(value / 100 if percent else value)

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            add(float(text.replace(".", "").replace(",", ".")))
        else:
            add(float(text.replace(",", "")))
    elif "," in text:
        parts = text.split(",")
        if len(parts) == 2 and len(parts[1]) != 3:
            add(float(parts[0] + "." + parts[1]))
        else:
            try:
                add(float(text.replace(",", "")))
            except ValueError:
                pass
            if len(parts) == 2:
                try:
                    add(float(parts[0] + "." + parts[1]))
                except ValueError:
                    pass
    elif text.count(".") > 1:
        add(float(text.replace(".", "")))
    else:
        try:
            add(float(text))
        except ValueError:
            pass
        if "." in text:
            parts = text.split(".")
            if len(parts) == 2 and len(parts[1]) == 3:
                try:
                    add(float(parts[0] + parts[1]))
                except ValueError:
                    pass
    return parsed_values


def extract_numbers(text: str) -> list[tuple[str, set[float], str]]:
    """Extract numeric tokens and a short context from a text."""

    if not isinstance(text, str):
        return []
    cleaned = EVIDENCE_ID_RE.sub(" ", text)
    matches = []
    for match in NUMBER_RE.finditer(cleaned):
        raw = match.group(0)
        values = _parse_number(raw)
        if not values:
            continue
        start = max(0, match.start() - 35)
        end = min(len(cleaned), match.end() + 35)
        context = cleaned[start:end].replace("\n", " ").strip()
        matches.append((raw, values, context))
    return matches


def _walk_numbers(value: Any) -> Iterable[float]:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            yield float(value)
        return
    if isinstance(value, str):
        for _, parsed, _ in extract_numbers(value):
            yield from parsed
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk_numbers(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_numbers(item)


def _source_pool(evidence: dict[str, dict[str, Any]]) -> list[float]:
    values: set[float] = set()
    for envelope in evidence.values():
        if not envelope.get("ok"):
            continue
        for number in _walk_numbers(envelope.get("data")):
            values.add(number)
            for decimals in range(0, 5):
                values.add(round(number, decimals))
        for _, parsed, _ in extract_numbers(str(envelope.get("summary", ""))):
            values.update(parsed)
    return sorted(value for value in values if math.isfinite(value))


def _matches(value: float, pool: list[float]) -> bool:
    for source in pool:
        tolerance = max(ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE * abs(source))
        if abs(value - source) <= tolerance:
            return True
    return False


def _final_texts(final: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    if isinstance(final.get("conclusion"), str):
        texts.append(final["conclusion"])
    for cause in final.get("causes", []) or []:
        if isinstance(cause, dict) and isinstance(cause.get("description"), str):
            texts.append(cause["description"])
    figures = final.get("chiffres_cles", [])
    if isinstance(figures, dict):
        figures = [figures]
    for figure in figures or []:
        if isinstance(figure, dict) and isinstance(figure.get("label"), str):
            texts.append(figure["label"])
    for limitation in final.get("limites", []) or []:
        if isinstance(limitation, str):
            texts.append(limitation)
    return texts


def _collect_evidence_ids(final: dict[str, Any]) -> list[str]:
    ids: set[str] = set()
    for cause in final.get("causes", []) or []:
        if isinstance(cause, dict):
            ids.update(str(x) for x in cause.get("evidence_ids", []) or [])
    figures = final.get("chiffres_cles", [])
    if isinstance(figures, dict):
        figures = [figures]
    for figure in figures or []:
        if isinstance(figure, dict) and figure.get("evidence_id"):
            ids.add(str(figure["evidence_id"]))
    return sorted(ids)


def verify_final(final: dict[str, Any] | None, evidence: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare every cited number with the successful tool outputs."""

    if not isinstance(final, dict):
        return {
            "sourced": False,
            "source_ratio": 0.0,
            "total_numbers": 0,
            "sourced_numbers": 0,
            "unsourced_numbers": ["conclusion absente ou invalide"],
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
            "invalid_figures": [],
            "tolerance": f"{RELATIVE_TOLERANCE:.0%} relatif, plancher {ABSOLUTE_TOLERANCE}",
        }

    pool = _source_pool(evidence)
    texts = _final_texts(final)
    all_tokens: list[tuple[str, set[float], str]] = []
    for text in texts:
        all_tokens.extend(extract_numbers(text))

    unsourced: list[dict[str, Any]] = []
    sourced = 0
    for raw, values, context in all_tokens:
        if any(_matches(value, pool) for value in values):
            sourced += 1
        else:
            unsourced.append({"number": raw, "values": sorted(values), "context": context})

    cited_ids = _collect_evidence_ids(final)
    invalid_ids = [evidence_id for evidence_id in cited_ids if evidence_id not in evidence]

    figures = final.get("chiffres_cles", [])
    if isinstance(figures, dict):
        figures = [figures]
    invalid_figures: list[dict[str, Any]] = []
    for figure in figures or []:
        if not isinstance(figure, dict):
            invalid_figures.append({"figure": figure, "reason": "format invalide"})
            continue
        evidence_id = str(figure.get("evidence_id", ""))
        value = figure.get("value")
        if evidence_id not in evidence:
            invalid_figures.append(
                {"label": figure.get("label"), "value": value, "evidence_id": evidence_id, "reason": "preuve inconnue"}
            )
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            invalid_figures.append(
                {"label": figure.get("label"), "value": value, "evidence_id": evidence_id, "reason": "valeur non numérique"}
            )
            continue
        envelope = evidence[evidence_id]
        local_pool = list(_walk_numbers(envelope.get("data")))
        for _, parsed, _ in extract_numbers(str(envelope.get("summary", ""))):
            local_pool.extend(parsed)
        if not _matches(float(value), local_pool):
            invalid_figures.append(
                {
                    "label": figure.get("label"),
                    "value": value,
                    "evidence_id": evidence_id,
                    "reason": "valeur absente de la preuve citée",
                }
            )

    total = len(all_tokens)
    ratio = sourced / total if total else 1.0
    return {
        "sourced": not unsourced and not invalid_ids and not invalid_figures,
        "source_ratio": ratio,
        "total_numbers": total,
        "sourced_numbers": sourced,
        "unsourced_numbers": unsourced,
        "cited_evidence_ids": cited_ids,
        "invalid_evidence_ids": invalid_ids,
        "invalid_figures": invalid_figures,
        "tolerance": f"{RELATIVE_TOLERANCE:.0%} relatif, plancher {ABSOLUTE_TOLERANCE}",
    }
