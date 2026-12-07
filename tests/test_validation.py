
import json

import pytest

from careerlens.schemas import Assessment, CareerEvidence, Competency
from careerlens.validation import (
    VALIDATION_ERROR_CODES,
    AssessmentValidationError,
    validate_assessment,
)


@pytest.fixture
def competency():
    return Competency(
        id="COMP-TEST-001",
        track="TECH",
        level="L3",
        pillar="Delivery",
        requirement="Synthetic requirement used only in tests",
        source_page=1,
    )


@pytest.fixture
def evidence():
    return [
        CareerEvidence(
            id="EXP-901",
            title="Synthetic project one",
            organisation="Example organisation",
            situation="Synthetic situation one",
            action="Synthetic action one",
            outcome="Synthetic outcome one",
            source="Synthetic test fixture",
        ),
        CareerEvidence(
            id="EXP-902",
            title="Synthetic project two",
            organisation="Example organisation",
            situation="Synthetic situation two",
            action="Synthetic action two",
            outcome=None,
            source="Synthetic test fixture",
            limitations=["Synthetic limitation"],
        ),
        CareerEvidence(
            id="EXP-903",
            title="Synthetic project three",
            organisation="Example organisation",
            situation="Synthetic situation three",
            action="Synthetic action three",
            outcome="Synthetic outcome three",
            source="Synthetic test fixture",
        ),
    ]


def payload(competency):
    return {
        "competency_id": competency.id,
        "evidence_ids": ["EXP-901", "EXP-902"],
        "status": "partially_supported",
        "reasoning": "Synthetic reasoning grounded in the supplied evidence.",
        "missing_evidence": [
            "A synthetic gap description without evidence IDs."
        ],
    }


def raw_json(data):
    return json.dumps(data, ensure_ascii=False, indent=2)


def validate(raw, competency, evidence):
    return validate_assessment(raw, competency, evidence)


def error_code_of(raw, competency, evidence):
    with pytest.raises(AssessmentValidationError) as excinfo:
        validate_assessment(raw, competency, evidence)
    return excinfo.value.code


# --- Parsing (exactly one JSON object) ---------------------------------


def test_valid_response_accepted(competency, evidence):
    assessment = validate(raw_json(payload(competency)), competency, evidence)

    assert isinstance(assessment, Assessment)
    assert assessment.competency_id == competency.id
    assert assessment.evidence_ids == ["EXP-901", "EXP-902"]
    assert assessment.status == "partially_supported"


def test_malformed_json_rejected(competency, evidence):
    raw = '{"competency_id": "COMP-TEST-001",'

    assert error_code_of(raw, competency, evidence) == "malformed_json"


def test_markdown_wrapped_json_rejected(competency, evidence):
    raw = "```json\n" + raw_json(payload(competency)) + "\n```"

    assert error_code_of(raw, competency, evidence) == "markdown_wrapper"


def test_trailing_commentary_rejected(competency, evidence):
    raw = raw_json(payload(competency)) + "\nSynthetic reviewer note."

    assert error_code_of(raw, competency, evidence) == "trailing_commentary"


def test_duplicate_json_keys_rejected(competency, evidence):
    raw = (
        '{"competency_id": "COMP-TEST-001",'
        ' "evidence_ids": ["EXP-901"],'
        ' "status": "supported",'
        ' "status": "insufficient_evidence",'
        ' "reasoning": "Synthetic reasoning.",'
        ' "missing_evidence": []}'
    )

    assert error_code_of(raw, competency, evidence) == "duplicate_json_keys"


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonstandard_json_constants_rejected(
    competency, evidence, constant
):
    raw = (
        '{"competency_id": "COMP-TEST-001",'
        ' "evidence_ids": [],'
        ' "status": "insufficient_evidence",'
        f' "reasoning": {constant},'
        ' "missing_evidence": []}'
    )

    assert (
        error_code_of(raw, competency, evidence)
        == "nonstandard_json_constant"
    )


def test_non_object_json_rejected(competency, evidence):
    assert error_code_of("[1, 2]", competency, evidence) == "not_json_object"


# --- Schema conformance ------------------------------------------------


def test_missing_required_field_rejected(competency, evidence):
    data = payload(competency)
    del data["reasoning"]

    assert error_code_of(raw_json(data), competency, evidence) == (
        "schema_violation"
    )


def test_unexpected_field_rejected(competency, evidence):
    data = payload(competency)
    data["confidence"] = 0.9

    assert error_code_of(raw_json(data), competency, evidence) == (
        "schema_violation"
    )


def test_incorrect_field_type_rejected(competency, evidence):
    data = payload(competency)
    data["evidence_ids"] = "EXP-901"

    assert error_code_of(raw_json(data), competency, evidence) == (
        "schema_violation"
    )


def test_invalid_status_rejected(competency, evidence):
    data = payload(competency)
    data["status"] = "likely_supported"

    assert error_code_of(raw_json(data), competency, evidence) == (
        "schema_violation"
    )


# --- Referential integrity ---------------------------------------------


def test_incorrect_competency_id_rejected(competency, evidence):
    data = payload(competency)
    data["competency_id"] = "COMP-TEST-999"

    assert (
        error_code_of(raw_json(data), competency, evidence)
        == "competency_id_mismatch"
    )


def test_unknown_evidence_reference_rejected(competency, evidence):
    data = payload(competency)
    data["evidence_ids"] = ["EXP-999"]

    assert (
        error_code_of(raw_json(data), competency, evidence)
        == "unknown_evidence_reference"
    )


def test_unsupplied_evidence_reference_rejected(competency, evidence):
    # EXP-902 exists in the evidence fixture but was not supplied in
    # this request: only the first record was supplied to the prompt.
    data = payload(competency)
    data["evidence_ids"] = ["EXP-901", "EXP-902"]

    assert (
        error_code_of(raw_json(data), competency, [evidence[0]])
        == "unknown_evidence_reference"
    )


def test_duplicate_evidence_reference_rejected(competency, evidence):
    data = payload(competency)
    data["evidence_ids"] = ["EXP-901", "EXP-901"]

    assert (
        error_code_of(raw_json(data), competency, evidence)
        == "duplicate_evidence_reference"
    )


# --- Reasoning and evidence requirements -------------------------------


@pytest.mark.parametrize(
    ("reasoning", "expected_code"),
    [
        ("", "schema_violation"),
        ("   ", "empty_reasoning"),
        ("\n\t ", "empty_reasoning"),
    ],
)
def test_empty_reasoning_rejected(
    competency, evidence, reasoning, expected_code
):
    # The empty string is already rejected by the schema length rule at
    # the schema step; whitespace-only reasoning passes the schema and
    # is rejected by the dedicated rule.
    data = payload(competency)
    data["reasoning"] = reasoning

    assert (
        error_code_of(raw_json(data), competency, evidence) == expected_code
    )


def test_supported_without_evidence_rejected(competency, evidence):
    data = payload(competency)
    data["status"] = "supported"
    data["evidence_ids"] = []

    assert (
        error_code_of(raw_json(data), competency, evidence)
        == "evidence_reference_required"
    )


def test_partially_supported_without_evidence_rejected(
    competency, evidence
):
    data = payload(competency)
    data["status"] = "partially_supported"
    data["evidence_ids"] = []

    assert (
        error_code_of(raw_json(data), competency, evidence)
        == "evidence_reference_required"
    )


def test_insufficient_evidence_without_references_accepted(
    competency, evidence
):
    data = payload(competency)
    data["status"] = "insufficient_evidence"
    data["evidence_ids"] = []
    data["missing_evidence"] = ["A synthetic gap description."]

    assessment = validate(raw_json(data), competency, evidence)

    assert assessment.status == "insufficient_evidence"
    assert assessment.evidence_ids == []


def test_insufficient_evidence_with_inadequate_references_accepted(
    competency, evidence
):
    data = payload(competency)
    data["status"] = "insufficient_evidence"
    data["evidence_ids"] = ["EXP-901"]
    data["missing_evidence"] = ["A synthetic gap description."]

    assessment = validate(raw_json(data), competency, evidence)

    assert assessment.evidence_ids == ["EXP-901"]


# --- missing_evidence gap descriptions ---------------------------------


@pytest.mark.parametrize("entry", ["", "   "])
def test_empty_missing_evidence_entry_rejected(competency, evidence, entry):
    data = payload(competency)
    data["missing_evidence"] = [entry]

    assert (
        error_code_of(raw_json(data), competency, evidence)
        == "empty_missing_evidence_entry"
    )


@pytest.mark.parametrize(
    "entry",
    ["EXP-901", "EXP-901, EXP-902", "EXP-901 and EXP-902"],
)
def test_id_only_missing_evidence_entry_rejected(
    competency, evidence, entry
):
    data = payload(competency)
    data["missing_evidence"] = [entry]

    assert (
        error_code_of(raw_json(data), competency, evidence)
        == "id_only_missing_evidence_entry"
    )


def test_gap_description_mentioning_evidence_id_accepted(
    competency, evidence
):
    data = payload(competency)
    data["missing_evidence"] = [
        "No sustained coaching record beyond the knowledge sharing "
        "described in EXP-901."
    ]

    assessment = validate(raw_json(data), competency, evidence)

    assert len(assessment.missing_evidence) == 1


def test_semantically_questionable_response_accepted(competency, evidence):
    # Structurally valid while semantically wrong: the reasoning
    # contradicts the reported status and overstates scope. Structural
    # validation must not judge meaning.
    data = payload(competency)
    data["status"] = "supported"
    data["evidence_ids"] = ["EXP-901"]
    data["reasoning"] = (
        "Synthetic reasoning that contradicts its own status and "
        "overstates what the synthetic record demonstrates."
    )
    data["missing_evidence"] = [
        "Synthetic gap that contradicts the reported supported status."
    ]

    assessment = validate(raw_json(data), competency, evidence)

    assert assessment.status == "supported"


# --- Failure handling and repeatability --------------------------------


def test_raw_response_preserved_unchanged(competency, evidence):
    raw = (
        raw_json(payload(competency))
        + "\nSYNTHETIC-MARKER-DO-NOT-LEAK trailing note."
    )

    with pytest.raises(AssessmentValidationError) as excinfo:
        validate(raw, competency, evidence)

    error = excinfo.value
    assert error.raw_response == raw
    assert "SYNTHETIC-MARKER-DO-NOT-LEAK" not in str(error)
    assert "SYNTHETIC-MARKER-DO-NOT-LEAK" not in error.message
    assert error.code == "trailing_commentary"


def test_error_codes_stable(competency, evidence):
    data = payload(competency)
    data["evidence_ids"] = ["EXP-999"]
    raw = raw_json(data)

    first = error_code_of(raw, competency, evidence)
    second = error_code_of(raw, competency, evidence)

    assert first == second == "unknown_evidence_reference"
    assert first in VALIDATION_ERROR_CODES


def test_repeatable_validation_behaviour(competency, evidence):
    raw = raw_json(payload(competency))

    first = validate(raw, competency, evidence)
    second = validate(raw, competency, evidence)

    assert first == second
