"""Synthetic tests for the pure evaluation metrics.

Every expected value in this module is hand-calculated from the
fixture case sets. No real data is used.
"""

import pytest

from careerlens.metrics import (
    PREDICTION_COLUMNS,
    STATUS_ORDER,
    CaseInput,
    case_evidence_metrics,
    classification_metrics,
    directional_error_metrics,
    evidence_metrics,
    execution_metrics,
    nearest_rank_percentile,
    performance_metrics,
)


def case(
    case_id,
    reference,
    outcome="valid",
    predicted=None,
    expected=(),
    acceptable=(),
    predicted_evidence=(),
    error_code=None,
    latency=None,
    input_tokens=None,
    output_tokens=None,
    level="L3",
    pillar="Delivery",
):
    return CaseInput(
        case_id=case_id,
        level=level,
        pillar=pillar,
        reference_status=reference,
        outcome=outcome,
        predicted_status=predicted,
        expected_evidence_ids=frozenset(expected),
        acceptable_evidence_ids=frozenset(acceptable),
        predicted_evidence_ids=frozenset(predicted_evidence),
        validation_error_code=error_code,
        inference_seconds=latency,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


# --- Classification: perfect, incorrect, mixed -----------------------


def test_perfect_classification():
    cases = [
        case("C1", "supported", predicted="supported"),
        case(
            "C2",
            "partially_supported",
            predicted="partially_supported",
        ),
        case(
            "C3",
            "insufficient_evidence",
            predicted="insufficient_evidence",
        ),
    ]

    metrics = classification_metrics(cases)

    assert metrics.completed_count == 3
    assert metrics.valid_classified_count == 3
    assert metrics.correct_count == 3
    assert metrics.incorrect_valid_count == 0
    assert metrics.valid_only_accuracy == 1.0
    assert metrics.end_to_end_accuracy == 1.0
    for status in STATUS_ORDER:
        stats = metrics.valid_only[status]
        assert (stats.precision, stats.recall, stats.f1) == (
            1.0,
            1.0,
            1.0,
        )
        assert metrics.end_to_end[status].f1 == 1.0
    assert metrics.macro_f1_valid_only == 1.0
    assert metrics.macro_f1_valid_only_excluded == ()
    assert metrics.micro_f1_valid_only == 1.0
    assert metrics.micro_f1_end_to_end == 1.0
    for status in STATUS_ORDER:
        row = metrics.confusion_matrix[status]
        assert row[status] == 1
        assert sum(row.values()) == 1


def test_completely_incorrect_classification():
    cases = [
        case("C1", "supported", predicted="partially_supported"),
        case(
            "C2",
            "partially_supported",
            predicted="insufficient_evidence",
        ),
        case("C3", "insufficient_evidence", predicted="supported"),
    ]

    metrics = classification_metrics(cases)

    assert metrics.correct_count == 0
    assert metrics.valid_only_accuracy == 0.0
    assert metrics.end_to_end_accuracy == 0.0
    for status in STATUS_ORDER:
        stats = metrics.valid_only[status]
        assert (stats.precision, stats.recall, stats.f1) == (
            0.0,
            0.0,
            0.0,
        )
    assert metrics.macro_f1_valid_only == 0.0
    assert metrics.micro_f1_valid_only == 0.0


def test_mixed_classification_hand_calculated():
    cases = [
        case("C1", "supported", predicted="supported"),
        case("C2", "supported", predicted="partially_supported"),
        case("C3", "partially_supported", predicted="supported"),
        case(
            "C4",
            "insufficient_evidence",
            predicted="insufficient_evidence",
        ),
    ]

    metrics = classification_metrics(cases)

    # 2 of 4 valid classifications are correct.
    assert metrics.correct_count == 2
    assert metrics.valid_only_accuracy == 0.5
    assert metrics.end_to_end_accuracy == 0.5

    supported = metrics.valid_only["supported"]
    # tp=1 (C1), fp=1 (C3), fn=1 (C2)
    assert supported.true_positives == 1
    assert supported.false_positives == 1
    assert supported.false_negatives == 1
    assert supported.precision == 0.5
    assert supported.recall == 0.5
    assert supported.f1 == 0.5

    partial = metrics.valid_only["partially_supported"]
    # tp=0, fp=1 (C2), fn=1 (C3): both defined and zero.
    assert partial.precision == 0.0
    assert partial.recall == 0.0
    assert partial.f1 == 0.0

    insufficient = metrics.valid_only["insufficient_evidence"]
    assert insufficient.f1 == 1.0

    # macro = (0.5 + 0.0 + 1.0) / 3
    assert metrics.macro_f1_valid_only == pytest.approx(0.5)
    # micro: tp=2, fp=2, fn=2
    assert metrics.micro_f1_valid_only == pytest.approx(0.5)


# --- Invalid responses and inference failures -------------------------


def test_invalid_response_end_to_end_handling():
    cases = [
        case("C1", "supported", predicted="supported"),
        case(
            "C2",
            "supported",
            outcome="invalid_response",
            error_code="malformed_json",
        ),
    ]

    metrics = classification_metrics(cases)

    assert metrics.valid_only_accuracy == 1.0
    assert metrics.end_to_end_accuracy == 0.5

    supported = metrics.end_to_end["supported"]
    # The invalid response is a false negative for its true class.
    assert supported.true_positives == 1
    assert supported.false_negatives == 1
    assert supported.recall == 0.5
    # End-to-end F1 from counts: 2*1 / (2 + 0 + 1) = 2/3.
    assert supported.f1 == pytest.approx(2 / 3)
    # The invalid case's class stays reference-supported and in macro.
    assert "supported" in metrics.macro_f1_end_to_end_included

    # The invalid response is not a prediction of any status.
    assert metrics.confusion_matrix["supported"][
        "insufficient_evidence"
    ] == 0
    assert metrics.confusion_matrix["supported"][
        "invalid_response"
    ] == 1
    assert metrics.confusion_matrix["supported"][
        "inference_failure"
    ] == 0


def test_inference_failure_end_to_end_handling():
    cases = [
        case("C1", "partially_supported", predicted="supported"),
        case(
            "C2",
            "partially_supported",
            outcome="inference_failure",
        ),
    ]

    metrics = classification_metrics(cases)

    assert metrics.end_to_end_accuracy == 0.0
    partial = metrics.end_to_end["partially_supported"]
    assert partial.true_positives == 0
    assert partial.false_negatives == 2
    assert partial.recall == 0.0
    # Reference-supported class with no predictions: F1 = 0 and it
    # remains in macro averaging.
    assert partial.f1 == 0.0
    assert metrics.macro_f1_end_to_end == 0.0
    assert metrics.macro_f1_end_to_end_included == (
        "partially_supported",
    )
    assert metrics.macro_f1_end_to_end_excluded == (
        "supported",
        "insufficient_evidence",
    )
    # Not a prediction of insufficient_evidence.
    assert (
        metrics.confusion_matrix["partially_supported"][
            "insufficient_evidence"
        ]
        == 0
    )
    assert metrics.confusion_matrix["partially_supported"][
        "inference_failure"
    ] == 1

    supported = metrics.end_to_end["supported"]
    assert supported.false_positives == 1
    assert supported.precision == 0.0

    # micro end-to-end: tp=0, fp=1, fn=2
    assert metrics.micro_f1_end_to_end == 0.0


def test_no_valid_responses():
    cases = [
        case(
            "C1",
            "supported",
            outcome="invalid_response",
            error_code="malformed_json",
        ),
        case(
            "C2",
            "supported",
            outcome="inference_failure",
        ),
    ]

    metrics = classification_metrics(cases)

    assert metrics.valid_classified_count == 0
    assert metrics.valid_only_accuracy is None
    assert "valid_only_accuracy" in metrics.notes
    # Valid-only macro stays undefined: the valid population is
    # empty, so no class has reference support there.
    assert metrics.macro_f1_valid_only is None
    assert metrics.macro_f1_valid_only_included == ()
    assert "macro_f1_valid_only" in metrics.notes
    # Completed cases exist, so end-to-end accuracy is defined: 0/2,
    # and the reference-supported class scores F1 = 0.
    assert metrics.end_to_end_accuracy == 0.0
    assert metrics.end_to_end["supported"].f1 == 0.0
    assert metrics.macro_f1_end_to_end == 0.0

    directional = directional_error_metrics(cases)
    assert directional.denominator == 0
    assert directional.over_assessment_rate is None
    assert directional.under_assessment_rate is None
    assert "over_assessment_rate" in directional.notes

    evidence = evidence_metrics(cases)
    assert evidence.scored_cases == 0
    assert evidence.coverage_of_completed == 0.0
    assert evidence.micro_strict_f1 == 1.0


# --- Empty datasets and zero denominators ----------------------------


def test_empty_dataset():
    metrics = execution_metrics([], [])
    assert metrics.planned_count == 0
    assert metrics.completed_count == 0
    assert metrics.pending_count == 0
    assert metrics.provisional is False
    assert metrics.validation_pass_rate is None
    assert metrics.valid_coverage_of_completed is None
    assert "validation_pass_rate" in metrics.notes

    classification = classification_metrics([])
    assert classification.valid_only_accuracy is None
    assert classification.end_to_end_accuracy is None
    assert classification.macro_f1_valid_only is None
    assert classification.micro_f1_valid_only is None
    assert "end_to_end_accuracy" in classification.notes

    evidence = evidence_metrics([])
    assert evidence.scored_cases == 0
    assert evidence.coverage_of_completed is None
    assert evidence.macro_relevance_precision is None
    assert evidence.micro_strict_f1 == 1.0

    performance = performance_metrics([])
    assert performance.measured_samples == 0
    assert performance.mean_latency_seconds is None
    assert performance.p95_latency_seconds is None
    assert performance.total_inference_seconds is None
    assert performance.input_tokens_total is None


def test_absent_reference_class_excluded_from_macro():
    # Only two reference classes occur; the third has zero support.
    cases = [
        case("C1", "supported", predicted="supported"),
        case(
            "C2",
            "partially_supported",
            predicted="partially_supported",
        ),
    ]

    metrics = classification_metrics(cases)

    assert metrics.zero_reference_support_classes == (
        "insufficient_evidence",
    )
    insufficient = metrics.end_to_end["insufficient_evidence"]
    assert insufficient.reference_support == 0
    assert insufficient.precision is None
    assert insufficient.recall is None
    assert insufficient.f1 is None
    assert metrics.macro_f1_end_to_end == 1.0
    assert metrics.macro_f1_end_to_end_included == (
        "supported",
        "partially_supported",
    )
    assert metrics.macro_f1_end_to_end_excluded == (
        "insufficient_evidence",
    )


def test_reference_supported_class_never_predicted_scores_zero():
    # Regression: supported has reference support but is never
    # predicted. F1 must be 0 (from counts), not null, and macro F1
    # must include the class.
    cases = [
        case(
            "C1",
            "supported",
            predicted="insufficient_evidence",
        ),
    ]

    metrics = classification_metrics(cases)
    supported = metrics.valid_only["supported"]
    assert supported.reference_support == 1
    assert supported.precision is None
    assert supported.recall == 0.0
    assert supported.f1 == 0.0
    assert metrics.macro_f1_valid_only == 0.0
    assert metrics.macro_f1_valid_only_included == ("supported",)
    assert metrics.macro_f1_valid_only_excluded == (
        "partially_supported",
        "insufficient_evidence",
    )
    assert metrics.micro_f1_valid_only == 0.0


def test_false_positive_only_class_scores_zero():
    # Regression: insufficient_evidence has no reference support but
    # receives a false-positive prediction. F1 must be 0, not null.
    cases = [
        case(
            "C1",
            "supported",
            predicted="insufficient_evidence",
        ),
    ]

    metrics = classification_metrics(cases)
    insufficient = metrics.valid_only["insufficient_evidence"]
    assert insufficient.reference_support == 0
    assert insufficient.false_positives == 1
    assert insufficient.precision == 0.0
    assert insufficient.recall is None
    assert insufficient.f1 == 0.0


def test_class_with_no_support_and_no_predictions_is_null():
    cases = [case("C1", "supported", predicted="supported")]

    metrics = classification_metrics(cases)
    for status in ("partially_supported", "insufficient_evidence"):
        stats = metrics.valid_only[status]
        assert stats.reference_support == 0
        assert stats.predicted_support == 0
        assert stats.precision is None
        assert stats.recall is None
        assert stats.f1 is None
    # Excluded from macro (zero reference support), explicitly listed.
    assert metrics.macro_f1_valid_only == 1.0
    assert metrics.macro_f1_valid_only_included == ("supported",)
    assert metrics.macro_f1_valid_only_excluded == (
        "partially_supported",
        "insufficient_evidence",
    )


def test_regression_macro_includes_never_predicted_classes():
    """Required regression example.

    References: 6 supported, 7 partially_supported, 7
    insufficient_evidence (20 cases). The model predicts supported
    for every case.
    """

    cases = []
    cases.extend(
        case(f"S{index}", "supported", predicted="supported")
        for index in range(6)
    )
    cases.extend(
        case(
            f"P{index}",
            "partially_supported",
            predicted="supported",
        )
        for index in range(7)
    )
    cases.extend(
        case(
            f"I{index}",
            "insufficient_evidence",
            predicted="supported",
        )
        for index in range(7)
    )

    metrics = classification_metrics(cases)

    supported = metrics.valid_only["supported"]
    # TP=6, FP=14, FN=0 -> 2*6 / (12 + 14 + 0) = 12/26
    assert supported.true_positives == 6
    assert supported.false_positives == 14
    assert supported.false_negatives == 0
    assert supported.f1 == pytest.approx(12 / 26)

    partial = metrics.valid_only["partially_supported"]
    # TP=0, FP=0, FN=7 -> F1 = 0
    assert partial.f1 == 0.0
    insufficient = metrics.valid_only["insufficient_evidence"]
    assert insufficient.f1 == 0.0

    # All three classes have reference support: all are included.
    assert metrics.macro_f1_valid_only_included == (
        "supported",
        "partially_supported",
        "insufficient_evidence",
    )
    assert metrics.macro_f1_valid_only_excluded == ()
    assert metrics.macro_f1_valid_only == pytest.approx(
        (12 / 26) / 3
    )
    assert metrics.macro_f1_valid_only == pytest.approx(
        0.153846, abs=1e-6
    )
    assert metrics.end_to_end_accuracy == pytest.approx(0.30)
    # Micro F1 keeps its existing convention.
    assert metrics.micro_f1_valid_only == pytest.approx(0.3)
    assert metrics.macro_f1_end_to_end == pytest.approx(
        (12 / 26) / 3
    )


def test_all_invalid_outcomes_macro_end_to_end_zero():
    # Regression: every outcome is invalid or failed while all three
    # classes have reference support. End-to-end macro F1 is 0, not
    # null.
    cases = [
        case(
            "C1",
            "supported",
            outcome="invalid_response",
            error_code="malformed_json",
        ),
        case(
            "C2",
            "partially_supported",
            outcome="invalid_response",
            error_code="schema_violation",
        ),
        case("C3", "insufficient_evidence", outcome="inference_failure"),
    ]

    metrics = classification_metrics(cases)

    for status in STATUS_ORDER:
        stats = metrics.end_to_end[status]
        assert stats.reference_support == 1
        assert stats.f1 == 0.0
    assert metrics.macro_f1_end_to_end_included == (
        "supported",
        "partially_supported",
        "insufficient_evidence",
    )
    assert metrics.macro_f1_end_to_end == 0.0
    # Micro keeps its existing convention: no predictions at all
    # leaves micro precision and micro F1 undefined.
    assert metrics.micro_f1_end_to_end is None


# --- Confusion matrix orientation ------------------------------------


def test_confusion_matrix_orientation_and_counts():
    cases = [
        case("C1", "supported", predicted="insufficient_evidence"),
        case(
            "C2",
            "partially_supported",
            outcome="invalid_response",
            error_code="schema_violation",
        ),
        case("C3", "insufficient_evidence", predicted="supported"),
        case("C4", "supported", outcome="inference_failure"),
    ]

    metrics = classification_metrics(cases)
    matrix = metrics.confusion_matrix

    # Rows are reference classes, columns are predictions.
    assert matrix["supported"]["insufficient_evidence"] == 1
    assert matrix["insufficient_evidence"]["supported"] == 1
    assert matrix["partially_supported"]["invalid_response"] == 1
    assert matrix["supported"]["inference_failure"] == 1

    assert tuple(matrix["supported"].keys()) == PREDICTION_COLUMNS
    for status in STATUS_ORDER:
        assert sum(matrix[status].values()) == sum(
            1 for item in cases if item.reference_status == status
        )
    assert (
        sum(matrix[s]["invalid_response"] for s in STATUS_ORDER) == 1
    )
    assert (
        sum(matrix[s]["inference_failure"] for s in STATUS_ORDER)
        == 1
    )


# --- Directional classification errors -------------------------------


def test_directional_errors_hand_calculated():
    cases = [
        case("C1", "supported", predicted="supported"),
        case(
            "C2",
            "insufficient_evidence",
            predicted="insufficient_evidence",
        ),
        case(
            "C3",
            "partially_supported",
            predicted="supported",
        ),  # over
        case(
            "C4",
            "insufficient_evidence",
            predicted="supported",
        ),  # severe over
        case(
            "C5",
            "supported",
            predicted="insufficient_evidence",
        ),  # severe under
    ]

    metrics = directional_error_metrics(cases)

    assert metrics.denominator == 5
    assert metrics.correct_count == 2
    assert metrics.over_assessment_count == 2
    assert metrics.over_assessment_rate == pytest.approx(0.4)
    assert metrics.under_assessment_count == 1
    assert metrics.under_assessment_rate == pytest.approx(0.2)
    assert metrics.severe_over_assessment_count == 1
    assert metrics.severe_under_assessment_count == 1


def test_directional_ignores_unsuccessful_outcomes():
    cases = [
        case("C1", "supported", predicted="supported"),
        case(
            "C2",
            "supported",
            outcome="invalid_response",
            error_code="malformed_json",
        ),
        case("C3", "supported", outcome="inference_failure"),
    ]

    metrics = directional_error_metrics(cases)
    assert metrics.denominator == 1
    assert metrics.correct_count == 1
    assert metrics.over_assessment_count == 0
    assert metrics.under_assessment_count == 0


# --- Evidence metrics ------------------------------------------------


def test_evidence_expected_and_acceptable():
    item = case_evidence_metrics(
        case(
            "C1",
            "supported",
            predicted="supported",
            expected=("EXP-1",),
            acceptable=("EXP-2",),
            predicted_evidence=("EXP-1", "EXP-2"),
        )
    )

    assert item.relevance_precision == 1.0
    assert item.essential_recall == 1.0
    assert item.strict_precision == 0.5
    assert item.strict_recall == 1.0
    # 2 * 1 / (2 + 1)
    assert item.strict_f1 == pytest.approx(2 / 3)
    assert item.irrelevant_citations == 0
    assert item.missed_essential == 0
    assert item.exact_match is False
    assert item.all_essential_without_irrelevant is True


def test_evidence_irrelevant_citation():
    item = case_evidence_metrics(
        case(
            "C1",
            "supported",
            predicted="supported",
            expected=("EXP-1",),
            predicted_evidence=("EXP-1", "EXP-9"),
        )
    )

    assert item.relevance_precision == 0.5
    assert item.essential_recall == 1.0
    assert item.strict_precision == 0.5
    assert item.strict_recall == 1.0
    assert item.strict_f1 == pytest.approx(2 / 3)
    assert item.irrelevant_citations == 1
    assert item.missed_essential == 0
    assert item.all_essential_without_irrelevant is False


def test_evidence_missing_essential():
    item = case_evidence_metrics(
        case(
            "C1",
            "supported",
            predicted="supported",
            expected=("EXP-1", "EXP-2"),
            predicted_evidence=("EXP-1",),
        )
    )

    assert item.relevance_precision == 1.0
    assert item.essential_recall == 0.5
    assert item.strict_precision == 1.0
    assert item.strict_recall == 0.5
    assert item.strict_f1 == pytest.approx(2 / 3)
    assert item.irrelevant_citations == 0
    assert item.missed_essential == 1
    assert item.exact_match is False


def test_evidence_empty_reference_and_prediction_sets():
    item = case_evidence_metrics(
        case(
            "C1",
            "insufficient_evidence",
            predicted="insufficient_evidence",
            expected=(),
            predicted_evidence=(),
        )
    )

    assert item.relevance_precision is None
    assert item.essential_recall is None
    assert item.strict_precision is None
    assert item.strict_recall is None
    # Documented convention: both sets empty scores 1.0.
    assert item.strict_f1 == 1.0
    assert item.exact_match is True
    assert item.all_essential_without_irrelevant is True


def test_evidence_empty_prediction_nonempty_expected():
    item = case_evidence_metrics(
        case(
            "C1",
            "supported",
            predicted="supported",
            expected=("EXP-1",),
            predicted_evidence=(),
        )
    )

    assert item.relevance_precision is None
    assert item.essential_recall == 0.0
    assert item.strict_precision is None
    assert item.strict_recall == 0.0
    assert item.strict_f1 == 0.0
    assert item.missed_essential == 1


def test_evidence_empty_expected_nonempty_prediction():
    item = case_evidence_metrics(
        case(
            "C1",
            "insufficient_evidence",
            predicted="insufficient_evidence",
            expected=(),
            predicted_evidence=("EXP-9",),
        )
    )

    assert item.relevance_precision == 0.0
    assert item.essential_recall is None
    assert item.strict_precision == 0.0
    assert item.strict_recall is None
    assert item.strict_f1 == 0.0
    assert item.irrelevant_citations == 1


def test_evidence_metrics_require_valid_outcome():
    with pytest.raises(ValueError):
        case_evidence_metrics(
            case(
                "C1",
                "supported",
                outcome="invalid_response",
                error_code="malformed_json",
            )
        )


def test_evidence_aggregate_macro_and_micro():
    cases = [
        case(
            "C1",
            "supported",
            predicted="supported",
            expected=("EXP-1", "EXP-2"),
            predicted_evidence=("EXP-1", "EXP-2"),
        ),
        case(
            "C2",
            "supported",
            predicted="supported",
            expected=("EXP-1",),
            predicted_evidence=("EXP-2",),
        ),
    ]

    metrics = evidence_metrics(cases)

    assert metrics.scored_cases == 2
    assert metrics.coverage_of_completed == 1.0
    # macro strict F1 = (1.0 + 0.0) / 2
    assert metrics.macro_strict_f1 == pytest.approx(0.5)
    # relevance: C1 2/2, C2 0/1
    assert metrics.macro_relevance_precision == pytest.approx(0.5)
    assert metrics.macro_essential_recall == pytest.approx(0.5)
    assert metrics.macro_relevance_precision_eligible == 2
    # micro strict precision = 2 / 3, micro essential recall = 2 / 3
    assert metrics.micro_strict_precision == pytest.approx(2 / 3)
    assert metrics.micro_essential_recall == pytest.approx(2 / 3)
    # micro strict F1 = 2 * 2 / (3 + 3)
    assert metrics.micro_strict_f1 == pytest.approx(2 / 3)
    assert metrics.irrelevant_citations_total == 1
    assert metrics.missed_essential_total == 1
    assert metrics.exact_match_count == 1
    assert metrics.all_essential_without_irrelevant_count == 1


def test_evidence_scoring_coverage():
    cases = [
        case(
            "C1",
            "supported",
            predicted="supported",
            expected=("EXP-1",),
            predicted_evidence=("EXP-1",),
        ),
        case(
            "C2",
            "supported",
            outcome="invalid_response",
            error_code="malformed_json",
        ),
        case("C3", "supported", outcome="inference_failure"),
    ]

    metrics = evidence_metrics(cases)

    assert metrics.scored_cases == 1
    assert metrics.completed_count == 3
    assert metrics.excluded_invalid_count == 1
    assert metrics.excluded_inference_failure_count == 1
    assert metrics.coverage_of_completed == pytest.approx(1 / 3)


def test_evidence_macro_undefined_without_eligible_cases():
    cases = [
        case(
            "C1",
            "insufficient_evidence",
            predicted="insufficient_evidence",
            expected=(),
            predicted_evidence=(),
        ),
    ]

    metrics = evidence_metrics(cases)
    assert metrics.macro_relevance_precision is None
    assert metrics.macro_relevance_precision_eligible == 0
    assert "macro_relevance_precision" in metrics.notes
    assert metrics.macro_essential_recall is None
    assert metrics.micro_relevance_precision is None
    assert "micro_relevance_precision" in metrics.notes
    assert metrics.macro_strict_f1 == 1.0


# --- Performance metrics ---------------------------------------------


def test_known_latency_calculations():
    cases = [
        case("C1", "supported", predicted="supported", latency=1.0),
        case(
            "C2",
            "supported",
            predicted="supported",
            latency=2.0,
        ),
        case(
            "C3",
            "supported",
            predicted="supported",
            latency=3.0,
        ),
        case(
            "C4",
            "supported",
            predicted="supported",
            latency=4.0,
        ),
        case(
            "C5",
            "supported",
            predicted="supported",
            latency=5.0,
        ),
    ]

    metrics = performance_metrics(
        cases,
        model_load_seconds=(2.5,),
        wall_clock_seconds=20.0,
    )

    assert metrics.attempted_cases == 5
    assert metrics.measured_samples == 5
    assert metrics.mean_latency_seconds == 3.0
    assert metrics.median_latency_seconds == 3.0
    # nearest-rank p95 of 5 samples: ceil(0.95 * 5) = 5 -> 5.0
    assert metrics.p95_latency_seconds == 5.0
    assert metrics.min_latency_seconds == 1.0
    assert metrics.max_latency_seconds == 5.0
    assert metrics.total_inference_seconds == 15.0
    assert metrics.total_model_load_seconds == 2.5
    assert metrics.total_wall_clock_seconds == 20.0
    assert metrics.model_load_seconds_per_session == (2.5,)


def test_single_sample_percentile():
    metrics = performance_metrics(
        [case("C1", "supported", predicted="supported", latency=7.0)]
    )

    assert metrics.measured_samples == 1
    assert metrics.mean_latency_seconds == 7.0
    assert metrics.median_latency_seconds == 7.0
    assert metrics.p95_latency_seconds == 7.0
    assert metrics.min_latency_seconds == 7.0
    assert metrics.max_latency_seconds == 7.0
    assert nearest_rank_percentile([7.0], 50.0) == 7.0


def test_even_sample_median_and_percentile():
    values = [1.0, 2.0, 3.0, 4.0]
    cases = [
        case(
            f"C{index}",
            "supported",
            predicted="supported",
            latency=value,
        )
        for index, value in enumerate(values, start=1)
    ]

    metrics = performance_metrics(cases)
    assert metrics.median_latency_seconds == 2.5
    # ceil(0.95 * 4) = 4 -> 4.0
    assert metrics.p95_latency_seconds == 4.0


def test_nearest_rank_percentile_validation():
    assert nearest_rank_percentile([], 95.0) is None
    with pytest.raises(ValueError):
        nearest_rank_percentile([1.0], 101.0)


def test_token_totals_and_measurement_basis():
    cases = [
        case(
            "C1",
            "supported",
            predicted="supported",
            latency=1.0,
            input_tokens=10,
            output_tokens=4,
        ),
        case(
            "C2",
            "supported",
            outcome="inference_failure",
            latency=2.0,
            input_tokens=12,
        ),
    ]

    metrics = performance_metrics(
        cases,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )

    assert metrics.input_tokens_total == 22
    assert metrics.input_tokens_basis == "test-input-basis"
    assert metrics.output_tokens_total == 4
    assert metrics.output_tokens_basis == "test-output-basis"
    assert "output_tokens_total" in metrics.notes
    assert metrics.unmeasured_cases == 0


# --- Execution metrics and denominators ------------------------------


def test_execution_metrics_counts_and_rates():
    cases = [
        case("C1", "supported", predicted="supported"),
        case(
            "C2",
            "supported",
            outcome="invalid_response",
            error_code="malformed_json",
        ),
        case(
            "C3",
            "supported",
            outcome="invalid_response",
            error_code="schema_violation",
        ),
        case("C4", "supported", outcome="inference_failure"),
    ]

    metrics = execution_metrics(
        cases, ["C1", "C2", "C3", "C4", "C5", "C6"]
    )

    assert metrics.planned_count == 6
    assert metrics.completed_count == 4
    assert metrics.pending_count == 2
    assert metrics.provisional is True
    assert metrics.unfinished_case_ids == ("C5", "C6")
    assert metrics.inference_success_count == 3
    assert metrics.inference_failure_count == 1
    assert metrics.valid_count == 1
    assert metrics.invalid_count == 2
    assert metrics.validation_pass_rate == pytest.approx(1 / 3)
    assert metrics.validation_pass_rate_denominator == 3
    assert metrics.valid_coverage_of_completed == pytest.approx(
        1 / 4
    )
    assert metrics.valid_coverage_denominator == 4
    assert metrics.validation_error_counts == {
        "malformed_json": 1,
        "schema_violation": 1,
    }


def test_incomplete_experiment_denominators():
    cases = [
        case("C1", "supported", predicted="supported"),
    ]

    metrics = execution_metrics(cases, ["C1", "C2", "C3"])
    assert metrics.provisional is True
    assert metrics.pending_count == 2
    # Denominators only include completed cases and say so.
    assert metrics.valid_coverage_denominator == 1
    assert metrics.validation_pass_rate_denominator == 1


def test_execution_rejects_unplanned_cases():
    with pytest.raises(ValueError):
        execution_metrics(
            [case("X1", "supported", predicted="supported")],
            ["C1"],
        )
    with pytest.raises(ValueError):
        execution_metrics([], ["C1", "C1"])


# --- CaseInput consistency -------------------------------------------


def test_case_input_consistency_enforced():
    with pytest.raises(ValueError):
        case("C1", "supported", outcome="valid", predicted=None)
    with pytest.raises(ValueError):
        case(
            "C1",
            "supported",
            outcome="invalid_response",
            predicted="supported",
            error_code="malformed_json",
        )
    with pytest.raises(ValueError):
        case(
            "C1",
            "supported",
            outcome="invalid_response",
            error_code=None,
        )
    with pytest.raises(ValueError):
        case(
            "C1",
            "supported",
            outcome="valid",
            predicted="supported",
            error_code="malformed_json",
        )
    with pytest.raises(ValueError):
        case("C1", "supported", outcome="mystery")
