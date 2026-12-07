
import json

import pytest
from pydantic import ValidationError

from careerlens.evaluation import (
    EvaluationCase,
    EvaluationDatasetError,
    EvaluationReadinessError,
    check_evaluation_readiness,
    load_evaluation_dataset,
)
from careerlens.schemas import CareerEvidence, Competency


def _competency(competency_id: str, track: str = "TECH") -> Competency:
    return Competency(
        id=competency_id,
        track=track,
        level="L3",
        pillar="Delivery",
        requirement="Example synthetic requirement",
        source_page=30,
    )


def _evidence(evidence_id: str) -> CareerEvidence:
    return CareerEvidence(
        id=evidence_id,
        title="Example synthetic record",
        organisation="Example organisation",
        situation="Example situation",
        action="Example action",
        outcome="Example outcome",
        source="Synthetic test fixture",
    )


SYNTHETIC_COMPETENCIES = [
    _competency("SYN-TECH-L3-DELIVER-001"),
    _competency("SYN-TECH-L4-PEOPLE-002"),
    _competency("SYN-ALL-L6-VALUE-001", track="ALL"),
    _competency("SYN-PPM-L3-VALUE-001", track="PPM"),
]

SYNTHETIC_EVIDENCE = [
    _evidence("EXP-901"),
    _evidence("EXP-902"),
    _evidence("EXP-903"),
]


def _case_payload(**overrides) -> dict:
    payload = {
        "id": "EVAL-001",
        "competency_id": "SYN-TECH-L3-DELIVER-001",
        "split": "development",
        "expected_status": "supported",
        "expected_evidence_ids": ["EXP-901"],
        "acceptable_evidence_ids": [],
        "expected_reasoning_points": ["Example reasoning point."],
        "expected_missing_evidence": [],
        "annotation_rationale": "Example annotation rationale.",
        "annotation_confidence": "medium",
        "review_status": "pending",
    }
    payload.update(overrides)
    return payload


def _write_dataset(
    tmp_path,
    cases=None,
    exposed=(),
):
    path = tmp_path / "cases.json"
    payload = {
        "previously_exposed_targets": list(exposed),
        "cases": cases if cases is not None else [_case_payload()],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _load(tmp_path, cases=None, exposed=()):
    return load_evaluation_dataset(
        _write_dataset(tmp_path, cases=cases, exposed=exposed),
        competencies=SYNTHETIC_COMPETENCIES,
        evidence=SYNTHETIC_EVIDENCE,
    )


# EvaluationCase model validation


def test_valid_evaluation_case():
    case = EvaluationCase(**_case_payload())

    assert case.id == "EVAL-001"
    assert case.expected_status == "supported"
    assert case.expected_evidence_ids == ["EXP-901"]
    assert case.acceptable_evidence_ids == []
    assert case.expected_missing_evidence == []
    assert case.review_status == "pending"


def test_insufficient_evidence_case_allows_empty_evidence_lists():
    case = EvaluationCase(
        **_case_payload(
            expected_status="insufficient_evidence",
            expected_evidence_ids=[],
            acceptable_evidence_ids=[],
        )
    )

    assert case.expected_evidence_ids == []


def test_invalid_status():
    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(expected_status="excellent"))


def test_invalid_split():
    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(split="test"))


def test_invalid_confidence():
    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(annotation_confidence="certain"))


def test_invalid_review_status():
    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(review_status="approved-ish"))


def test_unexpected_fields_are_rejected():
    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(unexpected_field=True))


def test_missing_required_fields():
    payload = _case_payload()
    del payload["annotation_rationale"]

    with pytest.raises(ValidationError):
        EvaluationCase(**payload)


def test_empty_annotation_rationale():
    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(annotation_rationale=""))

    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(annotation_rationale="   "))


def test_empty_reasoning_points():
    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(expected_reasoning_points=[]))

    with pytest.raises(ValidationError):
        EvaluationCase(**_case_payload(expected_reasoning_points=["   "]))


# Dataset loading and validation


def test_repeatable_dataset_loading(tmp_path):
    first = _load(tmp_path)
    second = _load(tmp_path)

    assert first == second
    assert first.cases[0].id == "EVAL-001"


def test_duplicate_evaluation_ids(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[
                _case_payload(),
                _case_payload(
                    id="EVAL-001",
                    competency_id="SYN-TECH-L4-PEOPLE-002",
                ),
            ],
        )

    assert excinfo.value.code == "duplicate_evaluation_id"


def test_duplicate_competency_targets(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[
                _case_payload(),
                _case_payload(
                    id="EVAL-002",
                    competency_id="SYN-TECH-L3-DELIVER-001",
                ),
            ],
        )

    assert excinfo.value.code == "duplicate_competency_target"


def test_development_and_holdout_targets_are_disjoint(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[
                _case_payload(),
                _case_payload(
                    id="EVAL-002",
                    competency_id="SYN-TECH-L3-DELIVER-001",
                    split="holdout",
                ),
            ],
        )

    assert excinfo.value.code == "split_target_overlap"


def test_unknown_competency_reference(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[_case_payload(competency_id="SYN-TECH-L9-UNKNOWN-001")],
        )

    assert excinfo.value.code == "unknown_competency_reference"


def test_excluded_non_technology_competency(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[_case_payload(competency_id="SYN-PPM-L3-VALUE-001")],
        )

    assert excinfo.value.code == "excluded_competency_reference"


def test_shared_principal_competency_reference_is_valid(tmp_path):
    dataset = _load(
        tmp_path,
        cases=[
            _case_payload(competency_id="SYN-ALL-L6-VALUE-001"),
        ],
    )

    assert dataset.cases[0].competency_id == "SYN-ALL-L6-VALUE-001"


def test_unknown_expected_evidence_id(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[_case_payload(expected_evidence_ids=["EXP-999"])],
        )

    assert excinfo.value.code == "unknown_expected_evidence_reference"


def test_unknown_acceptable_evidence_id(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[_case_payload(acceptable_evidence_ids=["EXP-999"])],
        )

    assert excinfo.value.code == "unknown_acceptable_evidence_reference"


def test_duplicate_expected_evidence_references(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[
                _case_payload(expected_evidence_ids=["EXP-901", "EXP-901"])
            ],
        )

    assert excinfo.value.code == "duplicate_evidence_reference"


def test_duplicate_acceptable_evidence_references(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[
                _case_payload(
                    expected_status="insufficient_evidence",
                    expected_evidence_ids=[],
                    acceptable_evidence_ids=["EXP-902", "EXP-902"],
                )
            ],
        )

    assert excinfo.value.code == "duplicate_evidence_reference"


def test_overlapping_expected_and_acceptable_evidence(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[
                _case_payload(
                    expected_evidence_ids=["EXP-901"],
                    acceptable_evidence_ids=["EXP-901", "EXP-902"],
                )
            ],
        )

    assert excinfo.value.code == "overlapping_evidence_reference"


def test_supported_without_expected_evidence(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[_case_payload(expected_evidence_ids=[])],
        )

    assert excinfo.value.code == "evidence_reference_required"


def test_partially_supported_without_expected_evidence(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[
                _case_payload(
                    expected_status="partially_supported",
                    expected_evidence_ids=[],
                )
            ],
        )

    assert excinfo.value.code == "evidence_reference_required"


def test_insufficient_evidence_with_no_evidence_references(tmp_path):
    dataset = _load(
        tmp_path,
        cases=[
            _case_payload(
                expected_status="insufficient_evidence",
                expected_evidence_ids=[],
                acceptable_evidence_ids=[],
            )
        ],
    )

    assert dataset.cases[0].expected_status == "insufficient_evidence"
    assert dataset.cases[0].expected_evidence_ids == []


def test_empty_missing_evidence_description(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[_case_payload(expected_missing_evidence=["   "])],
        )

    assert excinfo.value.code == "empty_missing_evidence_entry"


def test_id_only_missing_evidence_description(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            cases=[_case_payload(expected_missing_evidence=["EXP-901"])],
        )

    assert excinfo.value.code == "id_only_missing_evidence_entry"


def test_previously_exposed_target_in_holdout(tmp_path):
    with pytest.raises(EvaluationDatasetError) as excinfo:
        _load(
            tmp_path,
            exposed=["SYN-TECH-L4-PEOPLE-002"],
            cases=[
                _case_payload(
                    id="EVAL-002",
                    competency_id="SYN-TECH-L4-PEOPLE-002",
                    split="holdout",
                )
            ],
        )

    assert excinfo.value.code == "exposed_target_in_holdout"


def test_previously_exposed_target_allowed_in_development(tmp_path):
    dataset = _load(
        tmp_path,
        exposed=["SYN-TECH-L4-PEOPLE-002"],
        cases=[
            _case_payload(
                id="EVAL-002",
                competency_id="SYN-TECH-L4-PEOPLE-002",
                split="development",
            )
        ],
    )

    assert dataset.previously_exposed_targets == frozenset(
        {"SYN-TECH-L4-PEOPLE-002"}
    )


# Readiness for evaluation execution


def test_pending_annotations_allowed_for_review(tmp_path):
    dataset = _load(tmp_path, cases=[_case_payload(review_status="pending")])

    assert dataset.cases[0].review_status == "pending"


def test_pending_annotations_rejected_by_readiness_check(tmp_path):
    dataset = _load(
        tmp_path,
        cases=[
            _case_payload(review_status="pending"),
            _case_payload(
                id="EVAL-002",
                competency_id="SYN-TECH-L4-PEOPLE-002",
                review_status="approved",
            ),
        ],
    )

    with pytest.raises(EvaluationReadinessError) as excinfo:
        check_evaluation_readiness(dataset)

    assert excinfo.value.unapproved_case_ids == ["EVAL-001"]


def test_approved_dataset_accepted_by_readiness_check(tmp_path):
    dataset = _load(tmp_path, cases=[_case_payload(review_status="approved")])

    assert check_evaluation_readiness(dataset) is None
