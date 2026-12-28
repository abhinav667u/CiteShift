# --- Imports ---
import json
from pathlib import Path
import sys

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.rag_graph import _parse_test_cases, verify_citations


# --- Sample Data ---
CASE = {
    "test_id": "TC-001",
    "scenario": "Exceed 2% HTTP 5xx over 5 minutes",
    "expected_result": "Traffic reverts to v1 within 10 minutes",
    "risk_level": "High",
}
ARRAY = json.dumps([CASE])


# --- Test Case Parser Tests ---
@pytest.mark.parametrize(
    "raw",
    [
        ARRAY,
        f"```json\n{ARRAY}\n```",
        f"```\n{ARRAY}\n```",
        f"Based on [migration_sop.md#c3], here are the cases:\n{ARRAY}\nLet me know if you need more.",
        json.dumps({"test_cases": [CASE]}),
        json.dumps({"result": {"cases": [CASE]}}),
        json.dumps(CASE),
        f"[{json.dumps(CASE)},]",
    ],
    ids=["plain", "json-fence", "bare-fence", "prose", "wrapped", "nested", "single-object", "trailing-comma"],
)
def test_parse_test_cases_extracts_case(raw: str) -> None:
    assert _parse_test_cases(raw) == [CASE]


def test_parse_test_cases_maps_alternative_keys_and_values() -> None:
    raw = json.dumps(
        [{"Test ID": 7, "Description": "Replay shadow traffic", "expectedResult": ["99.9% parity", "no 5xx"], "Priority": "low"}]
    )
    assert _parse_test_cases(raw) == [
        {
            "test_id": "7",
            "scenario": "Replay shadow traffic",
            "expected_result": "99.9% parity; no 5xx",
            "risk_level": "Low",
        }
    ]


def test_parse_test_cases_fills_missing_id_and_unknown_risk() -> None:
    raw = json.dumps([{"scenario": "s", "expected_result": "e", "risk_level": "Critical"}])
    assert _parse_test_cases(raw) == [
        {"test_id": "TC-001", "scenario": "s", "expected_result": "e", "risk_level": "Medium"}
    ]


def test_parse_test_cases_salvages_valid_items_around_a_broken_one() -> None:
    good = json.dumps(CASE)
    other = {**CASE, "test_id": "TC-003", "scenario": "Exceed 0.5% signature failures"}
    raw = f'[{good}, {{"test_id": "TC-002", "scenario": "a" "b"}}, {json.dumps(other)}]'
    assert _parse_test_cases(raw) == [CASE, other]


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "I cannot generate test cases from this context.",
        "[not json",
        '{"error": "no context"}',
        "[1, 2, 3]",
        '[{"test_id": "TC-001", "scenario": "no expected result"}]',
    ],
)
def test_parse_test_cases_returns_empty_list_for_unusable_output(raw: str) -> None:
    assert _parse_test_cases(raw) == []


# --- Citation Format Tests ---
@pytest.mark.parametrize(
    "answer",
    [
        "Both apply [a.md#c1, a.md#c2].",
        "Both apply [a.md#c1; a.md#c2].",
        "Both apply [a.md#c1 and a.md#c2].",
        "Both apply [a.md#c1, #c2].",
        "Both apply [a.md#c1#c2].",
        "Both apply [a.md#c1][a.md#c2].",
    ],
)
def test_citation_guardrail_accepts_several_ids_in_one_bracket(answer: str) -> None:
    result = verify_citations(answer, [{"id": "a.md#c1"}, {"id": "a.md#c2"}])
    assert result["citation_guardrail_passed"] is True
    assert result["verified_citations"] == ["a.md#c1", "a.md#c2"]


def test_citation_guardrail_still_flags_unknown_id_inside_a_group() -> None:
    result = verify_citations("TTL [a.md#c1, made_up.md#c9].", [{"id": "a.md#c1"}])
    assert result["citation_guardrail_passed"] is False
    assert result["unverified_citations"] == ["made_up.md#c9"]

@pytest.mark.parametrize(
    "bracket",
    [
        "[made_up.md#c9 (section: Rollback)]",
        "[made_up.md#c9, see table]",
        "[made_up.md#c9.]",
        "[made_up.md#c9 ]",
        "[`made_up.md#c9`]",
        "[made_up.md#C9]",
        "[a.md#c2, c7]",
        "[a.md#c1-c9]",
        "[made_up.md,\na.md#c1]",
        "[made_up.md#C9;\na.md#c1]",
        "[#c9]",
    ],
)
def test_citation_guardrail_never_passes_over_a_malformed_bracket(bracket: str) -> None:
    answer = f"Grounded claim [a.md#c1]. Another claim {bracket}."
    result = verify_citations(answer, [{"id": "a.md#c1"}, {"id": "a.md#c2"}])
    assert result["citation_guardrail_passed"] is False


@pytest.mark.parametrize("bracket", ["[`a.md#c1`]", "[a.md#C1]", "[a.md #c1]", "[**a.md#c1**]"])
def test_citation_guardrail_accepts_harmless_wrapping(bracket: str) -> None:
    result = verify_citations(f"Claim {bracket}.", [{"id": "a.md#c1"}])
    assert result["citation_guardrail_passed"] is True


@pytest.mark.parametrize("key", ["expected_results", "expected_behavior", "expected_output"])
def test_parse_test_cases_accepts_expected_result_variants(key: str) -> None:
    raw = f'[{{"test_id": "TC-001", "scenario": "s", "{key}": "e", "risk_level": "High"}}]'
    assert _parse_test_cases(raw)[0]["expected_result"] == "e"


@pytest.mark.parametrize(
    "citation",
    [
        "[made_up.md]",
        "[made_up.md#1]",
        "[made_up.md#chunk9]",
        "[made_up.md#c-9]",
        "[made_up.md, chunk 9]",
        "(made_up.md#c9)",
        "\u3010made_up.md#c9\u3011",
        "[made_up[v2].md#c9]",
        "[made_up.md#c9 [sic]]",
        "[made_up.md#c9",
    ],
)
def test_citation_guardrail_flags_references_outside_the_expected_form(citation: str) -> None:
    result = verify_citations(f"Grounded [a.md#c1]. Other {citation}.", [{"id": "a.md#c1"}])
    assert result["citation_guardrail_passed"] is False


@pytest.mark.parametrize("name", ["spec[1].md", "a*b.md", "my notes, v2.md", "terms and conditions.md"])
def test_citation_guardrail_accepts_unusual_file_names(name: str) -> None:
    result = verify_citations(f"Claim [{name}#c1].", [{"id": f"{name}#c1"}])
    assert result["citation_guardrail_passed"] is True


def test_citation_guardrail_keeps_a_file_name_starting_with_and() -> None:
    result = verify_citations("Both [x.md#c1, and-then.md#c2].", [{"id": "x.md#c1"}, {"id": "and-then.md#c2"}])
    assert result["citation_guardrail_passed"] is True


def test_citation_guardrail_ignores_brackets_that_are_not_citations() -> None:
    answer = "Send [REDACTED_TOKEN] in the header [a.md#c1]. Colour #c0c0c0 is unrelated."
    assert verify_citations(answer, [{"id": "a.md#c1"}])["citation_guardrail_passed"] is True


def test_parse_test_cases_drops_identical_cases() -> None:
    case = '{"scenario": "s", "expected_result": "e", "risk_level": "Low"}'
    assert len(_parse_test_cases(f"[{case}, {case}, {case}]")) == 1


def test_parse_test_cases_avoids_id_collision() -> None:
    raw = json.dumps(
        [
            {"test_id": "TC-001", "scenario": "s1", "expected_result": "e1", "risk_level": "Low"},
            {"scenario": "s2", "expected_result": "e2", "risk_level": "Medium"},
            {"test_id": "TC-002", "scenario": "s3", "expected_result": "e3", "risk_level": "High"},
        ]
    )
    ids = [case["test_id"] for case in _parse_test_cases(raw)]
    assert ids == ["TC-001", "TC-003", "TC-002"]
