
import json

import pytest

from careerlens.schemas import CareerEvidence, Competency, FrameworkContext
from careerlens.scope import (
    load_context_scope,
    prepare_technology_scope,
)


def make_competency(record_id, track):
    return Competency(
        id=record_id,
        track=track,
        level="L3",
        pillar="Delivery",
        requirement="Synthetic requirement",
        source_page=1,
    )


def make_context(record_id):
    return FrameworkContext(
        id=record_id,
        category="assessment_guidance",
        section="Synthetic section",
        requirement="Synthetic guidance",
        source_page=1,
        level=None,
        pillar=None,
        track=None,
        review_reason="Synthetic test fixture",
        status="manual_review",
    )


def make_evidence(record_id):
    return CareerEvidence(
        id=record_id,
        title="Synthetic project",
        organisation="Example organisation",
        situation="Example situation",
        action="Implemented an example solution",
        outcome=None,
        source="Synthetic test fixture",
        limitations=["Outcome not measured"],
    )


@pytest.fixture
def scope_map():
    return {
        "CTX-TECH": "TECH",
        "CTX-SHARED": "SHARED",
        "CTX-PPM": "PPM",
        "CTX-PD": "PD",
        "CTX-AMBIG": "AMBIGUOUS",
    }


@pytest.fixture
def competencies():
    return [
        make_competency("COMP-TECH", "TECH"),
        make_competency("COMP-SHARED", "ALL"),
        make_competency("COMP-PPM", "PPM"),
        make_competency("COMP-PD", "PD"),
    ]


@pytest.fixture
def context():
    return [
        make_context("CTX-TECH"),
        make_context("CTX-SHARED"),
        make_context("CTX-PPM"),
        make_context("CTX-PD"),
        make_context("CTX-AMBIG"),
    ]


@pytest.fixture
def evidence():
    return [make_evidence("EXP-001"), make_evidence("EXP-002")]


def test_technology_competencies_retained(
    competencies, context, evidence, scope_map
):
    scope = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert "COMP-TECH" in [c.id for c in scope.competencies]


def test_shared_competencies_retained(
    competencies, context, evidence, scope_map
):
    scope = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert [c.id for c in scope.competencies] == [
        "COMP-TECH",
        "COMP-SHARED",
    ]


def test_other_track_competencies_excluded(
    competencies, context, evidence, scope_map
):
    scope = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert [c.id for c in scope.excluded_competencies] == [
        "COMP-PPM",
        "COMP-PD",
    ]


def test_technology_context_retained(
    competencies, context, evidence, scope_map
):
    scope = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert "CTX-TECH" in [r.id for r in scope.context]


def test_shared_context_retained(
    competencies, context, evidence, scope_map
):
    scope = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert "CTX-SHARED" in [r.id for r in scope.context]


def test_other_track_context_excluded(
    competencies, context, evidence, scope_map
):
    scope = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert [r.id for r in scope.excluded_context] == [
        "CTX-PPM",
        "CTX-PD",
    ]
    assert [r.id for r in scope.context] == [
        "CTX-TECH",
        "CTX-SHARED",
    ]


def test_ambiguous_context_reported_explicitly(
    competencies, context, evidence, scope_map
):
    scope = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert [r.id for r in scope.ambiguous_context] == ["CTX-AMBIG"]
    assert "CTX-AMBIG" not in [r.id for r in scope.context]
    assert "CTX-AMBIG" not in [r.id for r in scope.excluded_context]


def test_unmapped_context_rejected(context, evidence, scope_map):
    scope_map.pop("CTX-PD")

    with pytest.raises(ValueError, match="Unmapped"):
        prepare_technology_scope(
            [make_competency("COMP-TECH", "TECH")],
            context,
            evidence,
            scope_map,
        )


def test_unknown_mapping_ids_rejected(
    competencies, context, evidence, scope_map
):
    scope_map["CTX-GHOST"] = "SHARED"

    with pytest.raises(ValueError, match="unknown record"):
        prepare_technology_scope(
            competencies, context, evidence, scope_map
        )


def test_original_records_not_modified(
    competencies, context, evidence, scope_map
):
    before = (
        [c.model_dump() for c in competencies],
        [r.model_dump() for r in context],
        [e.model_dump() for e in evidence],
        dict(scope_map),
    )

    prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    after = (
        [c.model_dump() for c in competencies],
        [r.model_dump() for r in context],
        [e.model_dump() for e in evidence],
        dict(scope_map),
    )

    assert before == after
    assert len(competencies) == 4
    assert len(context) == 5
    assert len(evidence) == 2


def test_filtering_is_deterministic(
    competencies, context, evidence, scope_map
):
    first = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )
    second = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert first == second


def test_evidence_unfiltered(
    competencies, context, evidence, scope_map
):
    scope = prepare_technology_scope(
        competencies, context, evidence, scope_map
    )

    assert scope.evidence == evidence
    assert [e.id for e in scope.evidence] == [
        "EXP-001",
        "EXP-002",
    ]


def test_load_context_scope(tmp_path):
    path = tmp_path / "scope.json"
    path.write_text(
        json.dumps([
            {"id": "CTX-001", "scope": "SHARED", "reason": "Synthetic"},
            {"id": "CTX-002", "scope": "TECH", "reason": "Synthetic"},
        ]),
        encoding="utf-8",
    )

    assert load_context_scope(path) == {
        "CTX-001": "SHARED",
        "CTX-002": "TECH",
    }


def test_load_context_scope_rejects_invalid(tmp_path):
    path = tmp_path / "scope.json"
    path.write_text(
        json.dumps([
            {"id": "CTX-001", "scope": "MAYBE", "reason": "Synthetic"},
        ]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid context scope"):
        load_context_scope(path)

    path.write_text(
        json.dumps([
            {"id": "CTX-001", "scope": "SHARED", "reason": "Synthetic"},
            {"id": "CTX-001", "scope": "TECH", "reason": "Synthetic"},
        ]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_context_scope(path)
