
import json

import pytest

from careerlens.assessment import build_assessment_prompt
from careerlens.schemas import (
    CareerEvidence,
    Competency,
    FrameworkContext,
)


@pytest.fixture
def competency():
    return Competency(
        id="COMP-TEST-001",
        track="TECH",
        level="L4",
        pillar="Delivery",
        requirement="Demonstrates a synthetic skill",
        source_page=1,
    )


@pytest.fixture
def evidence():
    return CareerEvidence(
        id="EXP-TEST-001",
        title="Synthetic project",
        organisation="Example organisation",
        situation="Example situation",
        action="Implemented an example solution",
        outcome=None,
        source="Synthetic test fixture",
        limitations=["Outcome not measured"],
    )


@pytest.fixture
def context():
    return FrameworkContext(
        id="CTX-TEST-001",
        category="assessment_guidance",
        section="Synthetic section",
        requirement="Synthetic guidance requirement",
        source_page=1,
        level=None,
        pillar=None,
        track=None,
        review_reason="Synthetic test fixture",
        status="manual_review",
    )


def extract_payload(prompt):
    data = prompt.split("INPUT DATA:\n", 1)[1]

    data = data.rsplit(
        "\n\nReturn the assessment JSON object now.",
        1,
    )[0]

    return json.loads(data)


def test_target_competency_preserved(competency):
    prompt = build_assessment_prompt(
        competency, [], []
    )

    payload = extract_payload(prompt)

    assert payload["target_competency"] == (
        competency.model_dump(mode="json")
    )


def test_evidence_preserved(competency, evidence):
    prompt = build_assessment_prompt(
        competency, [evidence], []
    )

    payload = extract_payload(prompt)

    assert payload["career_evidence"] == [
        evidence.model_dump(mode="json")
    ]


def test_framework_context_preserved(competency, context):
    prompt = build_assessment_prompt(
        competency, [], [context]
    )

    payload = extract_payload(prompt)

    assert payload["framework_context"] == [
        context.model_dump(mode="json")
    ]


def test_unknown_outcome_preserved(competency, evidence):
    prompt = build_assessment_prompt(
        competency, [evidence], []
    )

    payload = extract_payload(prompt)

    assert payload["career_evidence"][0]["outcome"] is None


def test_output_schema_included(competency):
    prompt = build_assessment_prompt(
        competency, [], []
    )

    assert "OUTPUT SCHEMA:" in prompt
    assert "competency_id" in prompt
    assert "evidence_ids" in prompt
    assert "insufficient_evidence" in prompt


def test_grounding_instructions_included(competency):
    prompt = build_assessment_prompt(
        competency, [], []
    )

    assert "Do not invent achievements" in prompt
    assert "Cite only evidence IDs" in prompt


def test_prompt_is_repeatable(competency, evidence):
    first = build_assessment_prompt(
        competency, [evidence], []
    )

    second = build_assessment_prompt(
        competency, [evidence], []
    )

    assert first == second


def test_empty_evidence_supported(competency):
    prompt = build_assessment_prompt(
        competency, [], []
    )

    payload = extract_payload(prompt)

    assert payload["career_evidence"] == []
