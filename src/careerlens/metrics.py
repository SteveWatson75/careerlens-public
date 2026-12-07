"""Pure deterministic metrics for CareerLens evaluation experiments.

Every function in this module is independent of model loading, prompt
construction, file-system access, CLI execution, retrieval and
fine-tuning. Inputs are plain typed records; outputs are plain typed
records. Given the same inputs, every function returns the same
output.

Metric conventions (also documented in docs/evaluation-runner.md):

* Zero-division convention: precision is ``None`` when its denominator
  (predictions of the class) is zero, recall is ``None`` when its
  denominator (reference support) is zero. Classification F1 is
  computed directly from counts as ``2 * TP / (2 * TP + FP + FN)`` and
  is ``None`` only when that denominator is zero: a reference-supported
  class that is never predicted scores ``0.0`` and is never excluded,
  and a class with false-positive predictions but no reference support
  also scores ``0.0``. Only a class with neither reference support nor
  predictions scores ``None``. Accuracy and rate metrics are ``None``
  when their denominator is zero. Undefined values are never coerced
  to zero; each aggregate that can be undefined reports an
  explanation string.

* Macro F1 is the unweighted mean of per-class F1 over the classes
  with positive reference support in the relevant scoring population
  (valid classified responses for valid-only metrics; completed cases
  for end-to-end metrics). A reference-supported class is never
  excluded because the model failed to predict it. Included and
  excluded classes are both reported explicitly; classes with zero
  reference support are excluded from macro averaging.

* Strict evidence set F1 is ``2 * |P intersection E| / (|P| + |E|)``
  with the documented convention that two empty sets score ``1.0``.

* Invalid responses and inference failures are completed experimental
  outcomes. For end-to-end classification they contribute false
  negatives to their true reference class and are never treated as
  predictions of ``insufficient_evidence``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, median
from typing import Literal, get_args

from careerlens.schemas import AssessmentStatus


OutcomeKind = Literal["valid", "invalid_response", "inference_failure"]

STATUS_ORDER: tuple[str, ...] = (
    "supported",
    "partially_supported",
    "insufficient_evidence",
)
OUTCOME_KINDS: tuple[str, ...] = get_args(OutcomeKind)
PREDICTION_COLUMNS: tuple[str, ...] = STATUS_ORDER + (
    "invalid_response",
    "inference_failure",
)
ORDINAL_RANK: dict[str, int] = {
    "insufficient_evidence": 0,
    "partially_supported": 1,
    "supported": 2,
}

PERCENTILE_METHOD = (
    "nearest-rank on ascending sorted samples: "
    "value at 1-based index ceil(p / 100 * n), clamped to [1, n]; "
    "median is the standard mean of the two central values for even n"
)

ZERO_DIVISION_CONVENTION = (
    "Precision is null when a class is never predicted and recall is "
    "null when a class has zero reference support. Classification F1 "
    "is computed from counts as 2TP / (2TP + FP + FN) and is null "
    "only when that denominator is zero; a class with reference "
    "support but no predictions scores F1 = 0, and a class with "
    "false-positive predictions but no reference support also scores "
    "F1 = 0. Macro F1 averages the classes with positive reference "
    "support in the relevant scoring population and lists the "
    "included and excluded classes explicitly. Accuracy and rate "
    "metrics are null when their denominator is zero. Undefined "
    "values are never reported as 0."
)


@dataclass(frozen=True)
class CaseInput:
    """One completed case outcome with its reference annotations.

    ``predicted_status`` and ``predicted_evidence_ids`` describe a
    validated assessment and must be present exactly when ``outcome``
    is ``valid``.
    """

    case_id: str
    level: str
    pillar: str
    reference_status: AssessmentStatus
    outcome: OutcomeKind
    predicted_status: AssessmentStatus | None = None
    expected_evidence_ids: frozenset[str] = frozenset()
    acceptable_evidence_ids: frozenset[str] = frozenset()
    predicted_evidence_ids: frozenset[str] = frozenset()
    validation_error_code: str | None = None
    inference_seconds: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self) -> None:
        _check_case(self)


def _check_case(case: CaseInput) -> None:
    if case.outcome not in OUTCOME_KINDS:
        raise ValueError(
            f"Case {case.case_id!r} has unknown outcome "
            f"{case.outcome!r}"
        )
    if case.outcome == "valid":
        if case.predicted_status is None:
            raise ValueError(
                f"Case {case.case_id!r} is valid but has no "
                "predicted_status"
            )
        if case.validation_error_code is not None:
            raise ValueError(
                f"Case {case.case_id!r} is valid but carries a "
                "validation_error_code"
            )
    else:
        if case.predicted_status is not None:
            raise ValueError(
                f"Case {case.case_id!r} has outcome {case.outcome!r} "
                "but also a predicted_status"
            )
        if case.predicted_evidence_ids:
            raise ValueError(
                f"Case {case.case_id!r} has outcome {case.outcome!r} "
                "but carries predicted_evidence_ids"
            )
    if case.outcome == "invalid_response" and not (
        case.validation_error_code
    ):
        raise ValueError(
            f"Case {case.case_id!r} is invalid_response but has no "
            "validation_error_code"
        )
    if case.outcome != "invalid_response" and (
        case.validation_error_code
    ):
        raise ValueError(
            f"Case {case.case_id!r} carries a validation_error_code "
            f"but has outcome {case.outcome!r}"
        )


def _check_cases(cases: Sequence[CaseInput]) -> None:
    seen: set[str] = set()
    for case in cases:
        _check_case(case)
        if case.case_id in seen:
            raise ValueError(
                f"Duplicate case ID in metric input: {case.case_id!r}"
            )
        seen.add(case.case_id)


def _safe_div(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _f1(
    precision: float | None, recall: float | None
) -> float | None:
    """Micro F1 from micro precision and recall.

    Only used for micro averaging, which keeps its existing
    convention. Per-class classification F1 uses
    :func:`_class_f1`.
    """

    if precision is None or recall is None:
        return None
    total = precision + recall
    if total == 0.0:
        return 0.0
    return 2.0 * precision * recall / total


def _class_f1(
    true_positives: int, false_positives: int, false_negatives: int
) -> float | None:
    """Per-class classification F1 directly from counts.

    ``2 * TP / (2 * TP + FP + FN)``, ``None`` only when the
    denominator is zero. A class with reference support but no
    predictions scores 0.0; a class with false-positive predictions
    but no reference support also scores 0.0.
    """

    denominator = 2 * true_positives + false_positives + false_negatives
    if denominator == 0:
        return None
    return 2.0 * true_positives / denominator


def _macro(
    values: Sequence[float | None],
) -> tuple[float | None, int, int]:
    """Mean of defined values; returns (mean, eligible, excluded)."""

    defined = [value for value in values if value is not None]
    excluded = len(values) - len(defined)
    if not defined:
        return None, 0, excluded
    return mean(defined), len(defined), excluded


# --- Execution and validation metrics ---------------------------------


@dataclass(frozen=True)
class ExecutionMetrics:
    planned_count: int
    completed_count: int
    pending_count: int
    provisional: bool
    inference_success_count: int
    inference_failure_count: int
    valid_count: int
    invalid_count: int
    validation_pass_rate: float | None
    validation_pass_rate_denominator: int
    valid_coverage_of_completed: float | None
    valid_coverage_denominator: int
    validation_error_counts: dict[str, int]
    unfinished_case_ids: tuple[str, ...]
    notes: dict[str, str]


def execution_metrics(
    cases: Sequence[CaseInput],
    planned_case_ids: Sequence[str],
) -> ExecutionMetrics:
    """Execution and validation metrics for one experiment.

    ``cases`` contains completed outcomes only; ``planned_case_ids``
    is the full ordered case selection. Interrupted or unfinished
    cases are reported as pending and are never mixed into completed
    outcome counts.
    """

    _check_cases(cases)

    completed_ids = [case.case_id for case in cases]
    if len(set(completed_ids)) != len(completed_ids):
        raise ValueError("Duplicate completed case IDs")
    planned = list(planned_case_ids)
    if len(set(planned)) != len(planned):
        raise ValueError("Duplicate planned case IDs")
    unexpected = sorted(set(completed_ids) - set(planned))
    if unexpected:
        raise ValueError(
            "Completed cases outside the planned selection: "
            f"{', '.join(unexpected)}"
        )

    valid = [case for case in cases if case.outcome == "valid"]
    invalid = [
        case for case in cases if case.outcome == "invalid_response"
    ]
    failures = [
        case for case in cases if case.outcome == "inference_failure"
    ]
    returned = len(valid) + len(invalid)

    error_counts: dict[str, int] = {}
    for case in invalid:
        code = case.validation_error_code or "<unknown>"
        error_counts[code] = error_counts.get(code, 0) + 1

    unfinished = tuple(
        case_id for case_id in planned if case_id not in set(completed_ids)
    )

    notes: dict[str, str] = {}
    pass_rate = _safe_div(len(valid), returned)
    if pass_rate is None:
        notes["validation_pass_rate"] = (
            "undefined: no model responses were returned "
            "(denominator 0)"
        )
    coverage = _safe_div(len(valid), len(cases))
    if coverage is None:
        notes["valid_coverage_of_completed"] = (
            "undefined: no completed cases (denominator 0)"
        )

    return ExecutionMetrics(
        planned_count=len(planned),
        completed_count=len(cases),
        pending_count=len(unfinished),
        provisional=bool(unfinished),
        inference_success_count=returned,
        inference_failure_count=len(failures),
        valid_count=len(valid),
        invalid_count=len(invalid),
        validation_pass_rate=pass_rate,
        validation_pass_rate_denominator=returned,
        valid_coverage_of_completed=coverage,
        valid_coverage_denominator=len(cases),
        validation_error_counts=dict(sorted(error_counts.items())),
        unfinished_case_ids=unfinished,
        notes=notes,
    )


# --- Classification metrics ------------------------------------------


@dataclass(frozen=True)
class ClassStats:
    status: str
    reference_support: int
    predicted_support: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class ClassificationMetrics:
    completed_count: int
    valid_classified_count: int
    correct_count: int
    incorrect_valid_count: int
    valid_only_accuracy: float | None
    end_to_end_accuracy: float | None
    valid_only: dict[str, ClassStats]
    end_to_end: dict[str, ClassStats]
    macro_f1_valid_only: float | None
    macro_f1_valid_only_included: tuple[str, ...]
    macro_f1_valid_only_excluded: tuple[str, ...]
    macro_f1_end_to_end: float | None
    macro_f1_end_to_end_included: tuple[str, ...]
    macro_f1_end_to_end_excluded: tuple[str, ...]
    micro_f1_valid_only: float | None
    micro_f1_end_to_end: float | None
    confusion_matrix: dict[str, dict[str, int]]
    zero_reference_support_classes: tuple[str, ...]
    notes: dict[str, str]


def _class_stats(
    status: str,
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> ClassStats:
    precision = _safe_div(
        true_positives, true_positives + false_positives
    )
    recall = _safe_div(
        true_positives, true_positives + false_negatives
    )
    return ClassStats(
        status=status,
        reference_support=true_positives + false_negatives,
        predicted_support=true_positives + false_positives,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=_class_f1(
            true_positives, false_positives, false_negatives
        ),
    )


def _micro(
    stats: dict[str, ClassStats],
) -> tuple[float | None, float | None, float | None]:
    tp = sum(item.true_positives for item in stats.values())
    fp = sum(item.false_positives for item in stats.values())
    fn = sum(item.false_negatives for item in stats.values())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return precision, recall, _f1(precision, recall)


def classification_metrics(
    cases: Sequence[CaseInput],
) -> ClassificationMetrics:
    """Classification metrics over all three assessment statuses.

    Valid-only metrics use validated assessments alone; the valid-only
    scoring population is the set of valid classified responses. For
    end-to-end metrics, completed invalid responses and inference
    failures count as unsuccessful assessments: they contribute false
    negatives to their true reference class and are never counted as
    predictions of any status.

    Per-class F1 is computed directly from counts as
    ``2TP / (2TP + FP + FN)`` and is ``None`` only when that
    denominator is zero. Macro F1 averages the classes with positive
    reference support in the relevant scoring population; included and
    excluded classes are both reported. Micro F1 keeps its existing
    convention from summed TP/FP/FN.
    """

    _check_cases(cases)

    completed = list(cases)
    valid = [case for case in completed if case.outcome == "valid"]
    correct = [
        case
        for case in valid
        if case.predicted_status == case.reference_status
    ]
    non_valid = [
        case for case in completed if case.outcome != "valid"
    ]

    notes: dict[str, str] = {}
    valid_accuracy = _safe_div(len(correct), len(valid))
    if valid_accuracy is None:
        notes["valid_only_accuracy"] = (
            "undefined: no valid classified responses "
            "(denominator 0)"
        )
    end_to_end_accuracy = _safe_div(len(correct), len(completed))
    if end_to_end_accuracy is None:
        notes["end_to_end_accuracy"] = (
            "undefined: no completed cases (denominator 0)"
        )

    confusion: dict[str, dict[str, int]] = {
        ref: {column: 0 for column in PREDICTION_COLUMNS}
        for ref in STATUS_ORDER
    }
    for case in completed:
        column = (
            case.predicted_status
            if case.outcome == "valid"
            else case.outcome
        )
        confusion[case.reference_status][column] += 1

    valid_only: dict[str, ClassStats] = {}
    end_to_end: dict[str, ClassStats] = {}
    for status in STATUS_ORDER:
        tp = confusion[status][status]
        fp = sum(
            confusion[other][status]
            for other in STATUS_ORDER
            if other != status
        )
        fn_valid = sum(
            confusion[status][other]
            for other in STATUS_ORDER
            if other != status
        )
        valid_only[status] = _class_stats(status, tp, fp, fn_valid)
        fn_end_to_end = fn_valid + sum(
            confusion[status][column]
            for column in ("invalid_response", "inference_failure")
        )
        end_to_end[status] = _class_stats(
            status, tp, fp, fn_end_to_end
        )

    zero_support = tuple(
        status
        for status in STATUS_ORDER
        if end_to_end[status].reference_support == 0
    )

    # Primary macro F1 averages the classes with positive reference
    # support in the relevant scoring population. A reference-supported
    # class is never excluded because the model failed to predict it.
    included_valid_only = tuple(
        status
        for status in STATUS_ORDER
        if valid_only[status].reference_support > 0
    )
    excluded_valid_only = tuple(
        status
        for status in STATUS_ORDER
        if status not in included_valid_only
    )
    included_end_to_end = tuple(
        status
        for status in STATUS_ORDER
        if end_to_end[status].reference_support > 0
    )
    excluded_end_to_end = tuple(
        status
        for status in STATUS_ORDER
        if status not in included_end_to_end
    )

    macro_valid, _included_v, _excluded_v = _macro(
        [valid_only[status].f1 for status in included_valid_only]
    )
    macro_end, _included_e, _excluded_e = _macro(
        [end_to_end[status].f1 for status in included_end_to_end]
    )
    if macro_valid is None:
        notes["macro_f1_valid_only"] = (
            "undefined: no class has positive reference support "
            "in the valid classified population (denominator 0)"
        )
    if macro_end is None:
        notes["macro_f1_end_to_end"] = (
            "undefined: no class has positive reference support "
            "among completed cases (denominator 0)"
        )

    micro_valid = _micro(valid_only)
    micro_end = _micro(end_to_end)
    if micro_valid[2] is None:
        notes["micro_f1_valid_only"] = (
            "undefined: no defined micro precision/recall"
        )
    if micro_end[2] is None:
        notes["micro_f1_end_to_end"] = (
            "undefined: no defined micro precision/recall"
        )

    return ClassificationMetrics(
        completed_count=len(completed),
        valid_classified_count=len(valid),
        correct_count=len(correct),
        incorrect_valid_count=len(valid) - len(correct),
        valid_only_accuracy=valid_accuracy,
        end_to_end_accuracy=end_to_end_accuracy,
        valid_only=valid_only,
        end_to_end=end_to_end,
        macro_f1_valid_only=macro_valid,
        macro_f1_valid_only_included=included_valid_only,
        macro_f1_valid_only_excluded=excluded_valid_only,
        macro_f1_end_to_end=macro_end,
        macro_f1_end_to_end_included=included_end_to_end,
        macro_f1_end_to_end_excluded=excluded_end_to_end,
        micro_f1_valid_only=micro_valid[2],
        micro_f1_end_to_end=micro_end[2],
        confusion_matrix=confusion,
        zero_reference_support_classes=zero_support,
        notes=notes,
    )


# --- Directional classification errors --------------------------------


@dataclass(frozen=True)
class DirectionalErrorMetrics:
    denominator: int
    correct_count: int
    over_assessment_count: int
    over_assessment_rate: float | None
    under_assessment_count: int
    under_assessment_rate: float | None
    severe_over_assessment_count: int
    severe_under_assessment_count: int
    notes: dict[str, str]


def directional_error_metrics(
    cases: Sequence[CaseInput],
) -> DirectionalErrorMetrics:
    """Directional classification errors over valid classified cases.

    Ordinal relationship: insufficient_evidence (0) <
    partially_supported (1) < supported (2). Over-assessment means the
    predicted rank exceeds the reference rank; under-assessment means
    it is lower. Rates use valid classified responses as the
    denominator; the denominator is always reported. No numerical
    competency scores are assigned.
    """

    _check_cases(cases)

    valid = [case for case in cases if case.outcome == "valid"]
    over = under = correct = 0
    severe_over = severe_under = 0
    for case in valid:
        predicted = case.predicted_status
        reference = case.reference_status
        assert predicted is not None
        pred_rank = ORDINAL_RANK[predicted]
        ref_rank = ORDINAL_RANK[reference]
        if pred_rank > ref_rank:
            over += 1
            if (
                reference == "insufficient_evidence"
                and predicted == "supported"
            ):
                severe_over += 1
        elif pred_rank < ref_rank:
            under += 1
            if (
                reference == "supported"
                and predicted == "insufficient_evidence"
            ):
                severe_under += 1
        else:
            correct += 1

    notes: dict[str, str] = {}
    over_rate = _safe_div(over, len(valid))
    under_rate = _safe_div(under, len(valid))
    if over_rate is None:
        notes["over_assessment_rate"] = (
            "undefined: no valid classified responses "
            "(denominator 0)"
        )
        notes["under_assessment_rate"] = (
            "undefined: no valid classified responses "
            "(denominator 0)"
        )

    return DirectionalErrorMetrics(
        denominator=len(valid),
        correct_count=correct,
        over_assessment_count=over,
        over_assessment_rate=over_rate,
        under_assessment_count=under,
        under_assessment_rate=under_rate,
        severe_over_assessment_count=severe_over,
        severe_under_assessment_count=severe_under,
        notes=notes,
    )


# --- Evidence metrics -------------------------------------------------


@dataclass(frozen=True)
class CaseEvidenceMetrics:
    case_id: str
    predicted_count: int
    expected_count: int
    acceptable_count: int
    relevant_citations: int
    essential_citations: int
    relevance_precision: float | None
    essential_recall: float | None
    strict_precision: float | None
    strict_recall: float | None
    strict_f1: float
    irrelevant_citations: int
    missed_essential: int
    exact_match: bool
    all_essential_without_irrelevant: bool


@dataclass(frozen=True)
class EvidenceMetrics:
    scored_cases: int
    completed_count: int
    excluded_invalid_count: int
    excluded_inference_failure_count: int
    coverage_of_completed: float | None
    macro_relevance_precision: float | None
    macro_relevance_precision_eligible: int
    macro_essential_recall: float | None
    macro_essential_recall_eligible: int
    macro_strict_precision: float | None
    macro_strict_precision_eligible: int
    macro_strict_recall: float | None
    macro_strict_recall_eligible: int
    macro_strict_f1: float | None
    micro_relevance_precision: float | None
    micro_essential_recall: float | None
    micro_strict_precision: float | None
    micro_strict_recall: float | None
    micro_strict_f1: float | None
    irrelevant_citations_total: int
    missed_essential_total: int
    exact_match_count: int
    all_essential_without_irrelevant_count: int
    per_case: tuple[CaseEvidenceMetrics, ...]
    notes: dict[str, str]


def case_evidence_metrics(case: CaseInput) -> CaseEvidenceMetrics:
    """Evidence metrics for one valid assessment.

    E = expected evidence IDs, A = acceptable supplementary evidence
    IDs, P = predicted evidence IDs.

    * relevance precision = |P intersection (E union A)| / |P|,
      undefined (None) when P is empty.
    * essential recall = |P intersection E| / |E|, undefined (None)
      when E is empty.
    * strict precision = |P intersection E| / |P|, undefined (None)
      when P is empty.
    * strict recall = |P intersection E| / |E|, undefined (None) when
      E is empty.
    * strict F1 = 2 * |P intersection E| / (|P| + |E|), with the
      documented convention that two empty sets score 1.0.
    """

    _check_case(case)
    if case.outcome != "valid":
        raise ValueError(
            f"Case {case.case_id!r} has outcome {case.outcome!r}; "
            "evidence metrics are only defined for valid assessments"
        )

    expected = case.expected_evidence_ids
    acceptable = case.acceptable_evidence_ids
    predicted = case.predicted_evidence_ids
    relevant = predicted & (expected | acceptable)
    essential = predicted & expected

    if predicted and expected:
        strict_f1 = 2.0 * len(essential) / (
            len(predicted) + len(expected)
        )
    elif not predicted and not expected:
        strict_f1 = 1.0
    else:
        strict_f1 = 0.0

    return CaseEvidenceMetrics(
        case_id=case.case_id,
        predicted_count=len(predicted),
        expected_count=len(expected),
        acceptable_count=len(acceptable),
        relevant_citations=len(relevant),
        essential_citations=len(essential),
        relevance_precision=_safe_div(
            len(relevant), len(predicted)
        ),
        essential_recall=_safe_div(len(essential), len(expected)),
        strict_precision=_safe_div(len(essential), len(predicted)),
        strict_recall=_safe_div(len(essential), len(expected)),
        strict_f1=strict_f1,
        irrelevant_citations=len(predicted - relevant),
        missed_essential=len(expected - predicted),
        exact_match=predicted == expected,
        all_essential_without_irrelevant=(
            expected <= predicted and not (predicted - relevant)
        ),
    )


def evidence_metrics(
    cases: Sequence[CaseInput],
) -> EvidenceMetrics:
    """Per-case and aggregate evidence metrics.

    Only valid assessments are scored; completed invalid responses and
    inference failures are excluded and counted, and evidence-scoring
    coverage is reported against completed cases. Macro averages cover
    eligible cases only (non-empty P for precision, non-empty E for
    recall); micro averages aggregate the underlying counts. Relevance
    precision and essential recall are never combined into an F1.
    """

    _check_cases(cases)

    completed = list(cases)
    valid = [case for case in completed if case.outcome == "valid"]
    invalid = [
        case for case in completed if case.outcome == "invalid_response"
    ]
    failures = [
        case for case in completed if case.outcome == "inference_failure"
    ]

    per_case = tuple(case_evidence_metrics(case) for case in valid)

    notes: dict[str, str] = {}
    coverage = _safe_div(len(valid), len(completed))
    if coverage is None:
        notes["coverage_of_completed"] = (
            "undefined: no completed cases (denominator 0)"
        )

    def _macro_of(values: Sequence[float | None]) -> tuple[
        float | None, int
    ]:
        value, eligible, _ = _macro(values)
        return value, eligible

    macro_rel, rel_eligible = _macro_of(
        [item.relevance_precision for item in per_case]
    )
    macro_ess, ess_eligible = _macro_of(
        [item.essential_recall for item in per_case]
    )
    macro_sp, sp_eligible = _macro_of(
        [item.strict_precision for item in per_case]
    )
    macro_sr, sr_eligible = _macro_of(
        [item.strict_recall for item in per_case]
    )
    macro_sf1, sf1_eligible = _macro_of(
        [item.strict_f1 for item in per_case]
    )

    for name, value, denominator in (
        ("macro_relevance_precision", macro_rel, rel_eligible),
        ("macro_essential_recall", macro_ess, ess_eligible),
        ("macro_strict_precision", macro_sp, sp_eligible),
        ("macro_strict_recall", macro_sr, sr_eligible),
    ):
        if value is None:
            notes[name] = (
                f"undefined: no eligible cases (denominator "
                f"{denominator})"
            )

    total_predicted = sum(
        item.predicted_count for item in per_case
    )
    total_expected = sum(item.expected_count for item in per_case)
    total_relevant = sum(
        item.relevant_citations for item in per_case
    )
    total_essential = sum(
        item.essential_citations for item in per_case
    )

    micro_rel = _safe_div(total_relevant, total_predicted)
    micro_ess = _safe_div(total_essential, total_expected)
    micro_sp = _safe_div(total_essential, total_predicted)
    micro_sr = _safe_div(total_essential, total_expected)
    if total_predicted == 0 and total_expected == 0:
        micro_sf1 = 1.0
    elif total_predicted + total_expected == 0:
        micro_sf1 = None
    else:
        micro_sf1 = 2.0 * total_essential / (
            total_predicted + total_expected
        )

    for name, value, denominator in (
        ("micro_relevance_precision", micro_rel, total_predicted),
        ("micro_essential_recall", micro_ess, total_expected),
        ("micro_strict_precision", micro_sp, total_predicted),
        ("micro_strict_recall", micro_sr, total_expected),
    ):
        if value is None:
            notes[name] = (
                f"undefined: no eligible citations (denominator "
                f"{denominator})"
            )

    return EvidenceMetrics(
        scored_cases=len(valid),
        completed_count=len(completed),
        excluded_invalid_count=len(invalid),
        excluded_inference_failure_count=len(failures),
        coverage_of_completed=coverage,
        macro_relevance_precision=macro_rel,
        macro_relevance_precision_eligible=rel_eligible,
        macro_essential_recall=macro_ess,
        macro_essential_recall_eligible=ess_eligible,
        macro_strict_precision=macro_sp,
        macro_strict_precision_eligible=sp_eligible,
        macro_strict_recall=macro_sr,
        macro_strict_recall_eligible=sr_eligible,
        macro_strict_f1=macro_sf1,
        micro_relevance_precision=micro_rel,
        micro_essential_recall=micro_ess,
        micro_strict_precision=micro_sp,
        micro_strict_recall=micro_sr,
        micro_strict_f1=micro_sf1,
        irrelevant_citations_total=sum(
            item.irrelevant_citations for item in per_case
        ),
        missed_essential_total=sum(
            item.missed_essential for item in per_case
        ),
        exact_match_count=sum(
            1 for item in per_case if item.exact_match
        ),
        all_essential_without_irrelevant_count=sum(
            1
            for item in per_case
            if item.all_essential_without_irrelevant
        ),
        per_case=per_case,
        notes=notes,
    )


# --- Performance metrics ----------------------------------------------


@dataclass(frozen=True)
class PerformanceMetrics:
    attempted_cases: int
    measured_samples: int
    unmeasured_cases: int
    mean_latency_seconds: float | None
    median_latency_seconds: float | None
    p95_latency_seconds: float | None
    min_latency_seconds: float | None
    max_latency_seconds: float | None
    total_inference_seconds: float | None
    model_load_seconds_per_session: tuple[float, ...]
    total_model_load_seconds: float | None
    total_wall_clock_seconds: float | None
    input_tokens_total: int | None
    input_tokens_basis: str
    output_tokens_total: int | None
    output_tokens_basis: str
    percentile_method: str
    notes: dict[str, str]


def nearest_rank_percentile(
    values: Sequence[float], percentile: float
) -> float | None:
    """Nearest-rank percentile on ascending sorted samples.

    The value at 1-based index ``ceil(p / 100 * n)`` is returned,
    clamped to ``[1, n]``. A single sample returns that sample for
    every percentile.
    """

    if not values:
        return None
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be within [0, 100]")
    ordered = sorted(values)
    rank = math.ceil(percentile / 100.0 * len(ordered))
    rank = min(max(rank, 1), len(ordered))
    return ordered[rank - 1]


def performance_metrics(
    cases: Sequence[CaseInput],
    *,
    model_load_seconds: Sequence[float] = (),
    wall_clock_seconds: float | None = None,
    input_tokens_basis: str = "unavailable",
    output_tokens_basis: str = "unavailable",
) -> PerformanceMetrics:
    """Latency and token metrics over attempted cases.

    Model loading time is kept separate from per-case inference
    latency. Latency statistics use only measured samples; unmeasured
    attempted cases are reported, never silently dropped. Token counts
    are reported with their measurement basis; estimated and measured
    counts are never mixed without labelling.
    """

    _check_cases(cases)

    latencies = [
        case.inference_seconds
        for case in cases
        if case.inference_seconds is not None
    ]
    notes: dict[str, str] = {}
    if not latencies:
        notes["latency"] = (
            "undefined: no attempted case has a measured "
            "inference duration"
        )

    token_inputs = [
        case.input_tokens
        for case in cases
        if case.input_tokens is not None
    ]
    token_outputs = [
        case.output_tokens
        for case in cases
        if case.output_tokens is not None
    ]

    input_total: int | None = None
    if not cases:
        notes["input_tokens_total"] = (
            "undefined: no attempted cases"
        )
    elif len(token_inputs) == len(cases):
        input_total = sum(token_inputs)
    else:
        input_total = sum(token_inputs)
        notes["input_tokens_total"] = (
            f"partial: {len(token_inputs)} of {len(cases)} "
            "attempted cases have an input token count"
        )

    output_total: int | None = None
    if not token_outputs:
        notes["output_tokens_total"] = (
            "undefined: no output token measurements"
        )
    else:
        output_total = sum(token_outputs)
        if len(token_outputs) != len(cases):
            notes["output_tokens_total"] = (
                f"partial: {len(token_outputs)} of {len(cases)} "
                "attempted cases have an output token count"
            )

    load_times = tuple(model_load_seconds)
    if load_times:
        total_load: float | None = sum(load_times)
    else:
        total_load = None

    return PerformanceMetrics(
        attempted_cases=len(cases),
        measured_samples=len(latencies),
        unmeasured_cases=len(cases) - len(latencies),
        mean_latency_seconds=(
            mean(latencies) if latencies else None
        ),
        median_latency_seconds=(
            median(latencies) if latencies else None
        ),
        p95_latency_seconds=nearest_rank_percentile(latencies, 95.0),
        min_latency_seconds=(
            min(latencies) if latencies else None
        ),
        max_latency_seconds=(
            max(latencies) if latencies else None
        ),
        total_inference_seconds=(
            sum(latencies) if latencies else None
        ),
        model_load_seconds_per_session=load_times,
        total_model_load_seconds=total_load,
        total_wall_clock_seconds=wall_clock_seconds,
        input_tokens_total=input_total,
        input_tokens_basis=input_tokens_basis,
        output_tokens_total=output_total,
        output_tokens_basis=output_tokens_basis,
        percentile_method=PERCENTILE_METHOD,
        notes=notes,
    )
