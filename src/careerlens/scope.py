
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from careerlens.schemas import CareerEvidence, Competency, FrameworkContext


CONTEXT_SCOPE_TECH = "TECH"
CONTEXT_SCOPE_SHARED = "SHARED"
CONTEXT_SCOPE_PPM = "PPM"
CONTEXT_SCOPE_PD = "PD"
CONTEXT_SCOPE_AMBIGUOUS = "AMBIGUOUS"

VALID_CONTEXT_SCOPES = frozenset(
    {
        CONTEXT_SCOPE_TECH,
        CONTEXT_SCOPE_SHARED,
        CONTEXT_SCOPE_PPM,
        CONTEXT_SCOPE_PD,
        CONTEXT_SCOPE_AMBIGUOUS,
    }
)

RETAINED_CONTEXT_SCOPES = frozenset(
    {CONTEXT_SCOPE_TECH, CONTEXT_SCOPE_SHARED}
)
EXCLUDED_CONTEXT_SCOPES = frozenset(
    {CONTEXT_SCOPE_PPM, CONTEXT_SCOPE_PD}
)
RETAINED_COMPETENCY_TRACKS = frozenset({"TECH", "ALL"})


@dataclass(frozen=True)
class TechnologyScope:
    competencies: list[Competency]
    context: list[FrameworkContext]
    evidence: list[CareerEvidence]
    excluded_competencies: list[Competency]
    excluded_context: list[FrameworkContext]
    ambiguous_context: list[FrameworkContext]


def load_context_scope(path: str | Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))

    if not isinstance(data, list):
        raise ValueError("Context scope file must contain a list")

    scope_map: dict[str, str] = {}
    for entry in data:
        record_id = entry["id"]
        scope = entry["scope"]

        if scope not in VALID_CONTEXT_SCOPES:
            raise ValueError(f"Invalid context scope: {scope}")

        if record_id in scope_map:
            raise ValueError(f"Duplicate context scope ID: {record_id}")

        scope_map[record_id] = scope

    return scope_map


def prepare_technology_scope(
    competencies: Sequence[Competency],
    context: Sequence[FrameworkContext],
    evidence: Sequence[CareerEvidence],
    context_scope: Mapping[str, str],
) -> TechnologyScope:
    """Partition records into the Technology assessment scope.

    Deterministic: classification comes from the explicit context_scope
    mapping and the track metadata on competencies. No keyword or
    model-based relevance judgement is performed here. Every context
    record must be classified; unmapped records and stale mapping IDs
    are rejected rather than silently dropped. Ambiguous records are
    reported separately and excluded from the retained context.
    """

    for record in context:
        scope = context_scope.get(record.id)
        if scope is None:
            raise ValueError(
                f"Unmapped framework context record: {record.id}"
            )
        if scope not in VALID_CONTEXT_SCOPES:
            raise ValueError(
                f"Invalid context scope for {record.id}: {scope}"
            )

    context_ids = {record.id for record in context}
    for record_id in context_scope:
        if record_id not in context_ids:
            raise ValueError(
                f"Context scope mapping has unknown record: {record_id}"
            )

    retained_competencies = [
        record
        for record in competencies
        if record.track in RETAINED_COMPETENCY_TRACKS
    ]
    excluded_competencies = [
        record
        for record in competencies
        if record.track not in RETAINED_COMPETENCY_TRACKS
    ]

    retained_context = [
        record
        for record in context
        if context_scope[record.id] in RETAINED_CONTEXT_SCOPES
    ]
    excluded_context = [
        record
        for record in context
        if context_scope[record.id] in EXCLUDED_CONTEXT_SCOPES
    ]
    ambiguous_context = [
        record
        for record in context
        if context_scope[record.id] == CONTEXT_SCOPE_AMBIGUOUS
    ]

    return TechnologyScope(
        competencies=retained_competencies,
        context=retained_context,
        evidence=list(evidence),
        excluded_competencies=excluded_competencies,
        excluded_context=excluded_context,
        ambiguous_context=ambiguous_context,
    )
