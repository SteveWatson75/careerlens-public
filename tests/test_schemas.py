
import pytest
from pydantic import ValidationError

from careerlens.schemas import (
    CareerEvidence,
    Competency,
    FrameworkContext,
    Assessment,
)


def test_valid_career_evidence():
    evidence = CareerEvidence(
        id="EXP-001",
        title="Example project",
        organisation="Example company",
        situation="A technical problem",
        action="Implemented a solution",
        source="Test fixture",
    )

    assert evidence.id == "EXP-001"
    assert evidence.outcome is None
    assert evidence.limitations == []


def test_invalid_career_level():
    with pytest.raises(ValidationError):
        Competency(
            id="COMP-001",
            track="TECH",
            level="L9",
            pillar="Delivery",
            requirement="Example requirement",
            source_page=30,
        )


def test_invalid_pillar():
    with pytest.raises(ValidationError):
        Competency(
            id="COMP-001",
            track="TECH",
            level="L4",
            pillar="Unknown",
            requirement="Example requirement",
            source_page=30,
        )


def test_insufficient_evidence_assessment():
    assessment = Assessment(
        competency_id="COMP-001",
        status="insufficient_evidence",
        reasoning="No relevant evidence supplied",
    )

    assert assessment.evidence_ids == []


def test_invalid_assessment_status():
    with pytest.raises(ValidationError):
        Assessment(
            competency_id="COMP-001",
            status="excellent",
            reasoning="Invalid status",
        )


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Assessment(
            competency_id="COMP-001",
            status="supported",
            reasoning="Example reasoning",
            unknown_field=True,
        )


@pytest.mark.parametrize("track", ["PPM", "PD", "TECH", "ALL"])
def test_valid_capability_tracks(track):
    competency = Competency(
        id="COMP-001",
        track=track,
        level="L6" if track == "ALL" else "L1",
        pillar="People",
        requirement="Synthetic shared or capability-specific requirement",
        source_page=1,
    )
    assert competency.track == track


@pytest.mark.parametrize("track", ["Unknown", "tech", "", None, ["PPM", "PD"]])
def test_invalid_capability_tracks(track):
    with pytest.raises(ValidationError):
        Competency(
            id="COMP-001",
            track=track,
            level="L1",
            pillar="Delivery",
            requirement="Synthetic requirement",
            source_page=1,
        )


def test_competency_track_is_required():
    with pytest.raises(ValidationError):
        Competency(
            id="COMP-001",
            level="L1",
            pillar="Delivery",
            requirement="Synthetic requirement",
            source_page=1,
        )


def test_context_without_assignments():
    context = FrameworkContext(
        id="CONTEXT-001",
        category="assessment_guidance",
        section="Synthetic guidance",
        requirement="Synthetic qualitative guidance",
        source_page=1,
        review_reason="No individual assignments in this synthetic source",
        status="manual_review",
    )
    assert context.level is None
    assert context.pillar is None
    assert context.track is None


@pytest.mark.parametrize("pillar", ["Delivery", "Foundation", None])
def test_context_preserves_source_pillars(pillar):
    context = FrameworkContext(
        id="CONTEXT-001",
        category="foundation",
        section="Synthetic section",
        requirement="Synthetic text",
        source_page=1,
        pillar=pillar,
        review_reason="Synthetic review information",
        status="manual_review",
    )
    assert context.pillar == pillar
