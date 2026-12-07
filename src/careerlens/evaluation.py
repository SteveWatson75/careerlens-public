
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, NoReturn

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from careerlens.schemas import (
    AssessmentStatus,
    CareerEvidence,
    Competency,
)
from careerlens.scope import RETAINED_COMPETENCY_TRACKS

# The ID-only gap rule is shared with the assessment response validator so
# reference annotations follow exactly the same standard as model output.
from careerlens.validation import _is_id_only_gap_entry


EvaluationSplit = Literal["development", "holdout"]
AnnotationConfidence = Literal["high", "medium", "low"]
ReviewStatus = Literal["pending", "approved"]


EVALUATION_ERROR_CODES = frozenset(
    {
        "duplicate_evaluation_id",
        "split_target_overlap",
        "duplicate_competency_target",
        "unknown_competency_reference",
        "excluded_competency_reference",
        "unknown_expected_evidence_reference",
        "unknown_acceptable_evidence_reference",
        "duplicate_evidence_reference",
        "overlapping_evidence_reference",
        "evidence_reference_required",
        "empty_missing_evidence_entry",
        "id_only_missing_evidence_entry",
        "exposed_target_in_holdout",
    }
)


class EvaluationDatasetError(ValueError):
    """Raised when an evaluation dataset fails deterministic validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class EvaluationReadinessError(ValueError):
    """Raised when a dataset is not ready for evaluation execution.

    Loading succeeds with pending annotations so the owner can review
    them; this error keeps pending cases from being treated as approved
    benchmark cases.
    """

    def __init__(self, message: str, unapproved_case_ids: list[str]) -> None:
        super().__init__(message)
        self.unapproved_case_ids = unapproved_case_ids


@dataclass(frozen=True)
class EvaluationDataset:
    cases: list["EvaluationCase"]
    previously_exposed_targets: frozenset[str]


def _fail(code: str, message: str) -> NoReturn:
    raise EvaluationDatasetError(code=code, message=message)


class EvaluationCase(BaseModel):
    """One draft reference annotation for a single target competency."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    competency_id: str = Field(min_length=1)
    split: EvaluationSplit
    expected_status: AssessmentStatus
    expected_evidence_ids: list[Annotated[str, Field(min_length=1)]] = Field(
        default_factory=list
    )
    acceptable_evidence_ids: list[Annotated[str, Field(min_length=1)]] = Field(
        default_factory=list
    )
    expected_reasoning_points: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=1
    )
    expected_missing_evidence: list[str] = Field(default_factory=list)
    annotation_rationale: str = Field(min_length=1)
    annotation_confidence: AnnotationConfidence
    review_status: ReviewStatus

    @field_validator(
        "id", "competency_id", "annotation_rationale", "expected_reasoning_points"
    )
    @classmethod
    def _reject_blank_text(cls, value):
        texts = value if isinstance(value, list) else [value]
        for text in texts:
            if not text.strip():
                raise ValueError("must not be empty or whitespace-only")
        return value


class _EvaluationDatasetFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    previously_exposed_targets: list[str] = Field(default_factory=list)
    cases: list[EvaluationCase] = Field(min_length=1)


def load_evaluation_dataset(
    path: str | Path,
    competencies: Sequence[Competency],
    evidence: Sequence[CareerEvidence],
) -> EvaluationDataset:
    """Load and deterministically validate a local evaluation dataset.

    ``competencies`` must contain the full competency dataset so that
    non-Technology references can be rejected explicitly rather than
    being confused with unknown IDs. ``evidence`` must contain the
    career evidence records the dataset annotates.

    Validation is pure and fail-fast. The first violation found in a
    fixed check order raises :class:`EvaluationDatasetError`. Pending
    annotations are valid dataset content; readiness for evaluation
    execution is checked separately via :func:`check_evaluation_readiness`.
    """

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    payload = _EvaluationDatasetFile.model_validate(data, strict=True)

    cases = payload.cases
    exposed = frozenset(payload.previously_exposed_targets)

    seen_ids: set[str] = set()
    for case in cases:
        if case.id in seen_ids:
            _fail(
                "duplicate_evaluation_id",
                f"Evaluation case ID {case.id!r} appears more than once",
            )
        seen_ids.add(case.id)

    development_targets = {
        case.competency_id for case in cases if case.split == "development"
    }
    holdout_targets = {
        case.competency_id for case in cases if case.split == "holdout"
    }
    split_overlap = sorted(development_targets & holdout_targets)
    if split_overlap:
        _fail(
            "split_target_overlap",
            "Development and holdout splits must use disjoint competency "
            f"targets, but both splits use: {', '.join(split_overlap)}",
        )

    seen_targets: set[str] = set()
    for case in cases:
        if case.competency_id in seen_targets:
            _fail(
                "duplicate_competency_target",
                f"Competency target {case.competency_id!r} is annotated more "
                "than once; this single-profile benchmark requires unique "
                "target competencies",
            )
        seen_targets.add(case.competency_id)

    competency_by_id = {record.id: record for record in competencies}
    known_evidence_ids = {record.id for record in evidence}

    for case in cases:
        competency = competency_by_id.get(case.competency_id)
        if competency is None:
            _fail(
                "unknown_competency_reference",
                f"Case {case.id!r} references unknown competency "
                f"{case.competency_id!r}",
            )
        if competency.track not in RETAINED_COMPETENCY_TRACKS:
            _fail(
                "excluded_competency_reference",
                f"Case {case.id!r} references competency "
                f"{case.competency_id!r} with track {competency.track!r}, "
                "which is outside the Technology scope",
            )

        expected = case.expected_evidence_ids
        acceptable = case.acceptable_evidence_ids

        if len(expected) != len(set(expected)):
            _fail(
                "duplicate_evidence_reference",
                f"Case {case.id!r} lists the same ID more than once in "
                "expected_evidence_ids",
            )
        if len(acceptable) != len(set(acceptable)):
            _fail(
                "duplicate_evidence_reference",
                f"Case {case.id!r} lists the same ID more than once in "
                "acceptable_evidence_ids",
            )
        overlap = sorted(set(expected) & set(acceptable))
        if overlap:
            _fail(
                "overlapping_evidence_reference",
                f"Case {case.id!r} lists evidence as both expected and "
                f"acceptable: {', '.join(overlap)}",
            )

        for evidence_id in expected:
            if evidence_id not in known_evidence_ids:
                _fail(
                    "unknown_expected_evidence_reference",
                    f"Case {case.id!r} expects evidence {evidence_id!r}, "
                    "which is not in the supplied career dataset",
                )
        for evidence_id in acceptable:
            if evidence_id not in known_evidence_ids:
                _fail(
                    "unknown_acceptable_evidence_reference",
                    f"Case {case.id!r} accepts evidence {evidence_id!r}, "
                    "which is not in the supplied career dataset",
                )

        if (
            case.expected_status in ("supported", "partially_supported")
            and not expected
        ):
            _fail(
                "evidence_reference_required",
                f"Case {case.id!r} has status {case.expected_status!r} but "
                "no expected evidence references",
            )

        for entry in case.expected_missing_evidence:
            if not entry.strip():
                _fail(
                    "empty_missing_evidence_entry",
                    f"Case {case.id!r} has an empty missing-evidence "
                    "description",
                )
            if _is_id_only_gap_entry(entry):
                _fail(
                    "id_only_missing_evidence_entry",
                    f"Case {case.id!r} has a missing-evidence description "
                    "that only lists evidence IDs",
                )

        if case.split == "holdout" and case.competency_id in exposed:
            _fail(
                "exposed_target_in_holdout",
                f"Case {case.id!r} puts previously exposed competency "
                f"{case.competency_id!r} in the holdout split",
            )

    return EvaluationDataset(
        cases=cases,
        previously_exposed_targets=exposed,
    )


def check_evaluation_readiness(dataset: EvaluationDataset) -> None:
    """Raise unless every case is owner-approved for evaluation execution.

    Pending annotations are review content, not benchmark ground truth,
    and are rejected here so they cannot be scored by accident.
    """

    unapproved = [
        case.id for case in dataset.cases if case.review_status != "approved"
    ]
    if unapproved:
        raise EvaluationReadinessError(
            f"{len(unapproved)} evaluation case(s) are not owner-approved: "
            f"{', '.join(unapproved)}",
            unapproved_case_ids=unapproved,
        )
