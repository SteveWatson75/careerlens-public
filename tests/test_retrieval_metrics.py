"""Synthetic tests for retrieval-quality metrics.

Hand-calculated examples only. These tests score plain ID sets; no
real evidence, competencies, annotations or model outputs are read,
and no model weights are loaded. The conventions under test are the
frozen retrieval-specific conventions of commit 14:

- precision undefined when the retrieved set is empty;
- recall and F1 undefined when the annotated relevant set is empty;
- recall and F1 zero when annotated relevant evidence exists but
  retrieval is empty;
- hit rate and complete coverage undefined when their gold set is
  empty;
- undefined values stay None through aggregation, with eligible and
  excluded counts reported per metric;
- false-positive retrievals from cases without annotated relevant
  evidence are never silently excluded from precision.
"""

import pytest

from careerlens.retrieval_metrics import (
    aggregate_retrieval_scores,
    mean_or_none,
    median_or_none,
    score_retrieval_case,
    token_reduction,
)


# --- Hand-calculated per-case example --------------------------------


def test_hand_calculated_case_score():
    # S = {a, b}; E = {b, c}; A = {d}; R = {b, c, d}
    # |S ∩ R| = 1 -> precision 1/2, recall 1/3, F1 2·1/(2+3) = 0.4
    score = score_retrieval_case(
        "CASE-1",
        retrieved_ids=["a", "b"],
        required_ids=["b", "c"],
        supplementary_ids=["d"],
    )
    assert score.retrieved_count == 2
    assert score.required_count == 2
    assert score.supplementary_count == 1
    assert score.relevant_count == 3
    assert score.relevant_matches == 1
    assert score.required_matches == 1
    assert score.relevant_precision == pytest.approx(0.5)
    assert score.relevant_recall == pytest.approx(1 / 3)
    assert score.relevant_f1 == pytest.approx(0.4)
    assert score.hit is True
    assert score.complete_relevant_coverage is False
    assert score.required_recall == pytest.approx(0.5)
    assert score.required_hit is True
    assert score.complete_required_coverage is False
    assert score.retrieved_relevant_ids == ("b",)
    assert score.missing_relevant_ids == ("c", "d")
    assert score.missing_required_ids == ("c",)
    assert score.missing_supplementary_ids == ("d",)


# --- Empty-set and eligibility conventions ---------------------------


def test_empty_retrieval_with_non_empty_gold():
    score = score_retrieval_case(
        "CASE-1",
        retrieved_ids=[],
        required_ids=["c"],
        supplementary_ids=[],
    )
    assert score.relevant_precision is None  # undefined, not zero
    assert score.relevant_recall == 0.0
    assert score.relevant_f1 == 0.0
    assert score.hit is False
    assert score.complete_relevant_coverage is False
    assert score.required_recall == 0.0
    assert score.required_hit is False
    assert score.complete_required_coverage is False
    assert score.missing_required_ids == ("c",)


def test_no_gold_with_false_positive_retrieval():
    # Precision is defined (0.0) and the false positives count; the
    # case is never silently excluded from precision. Recall, F1, hit
    # and coverage are undefined because the gold sets are empty.
    score = score_retrieval_case(
        "CASE-1",
        retrieved_ids=["x", "y"],
        required_ids=[],
        supplementary_ids=[],
    )
    assert score.relevant_precision == 0.0
    assert score.relevant_recall is None
    assert score.relevant_f1 is None
    assert score.hit is None
    assert score.complete_relevant_coverage is None
    assert score.required_recall is None
    assert score.required_hit is None
    assert score.complete_required_coverage is None
    assert score.missing_relevant_ids == ()
    assert score.missing_required_ids == ()
    assert score.missing_supplementary_ids == ()


def test_both_sets_empty():
    score = score_retrieval_case(
        "CASE-1",
        retrieved_ids=[],
        required_ids=[],
        supplementary_ids=[],
    )
    assert score.relevant_precision is None  # retrieved set empty
    assert score.relevant_recall is None  # gold set empty
    assert score.relevant_f1 is None  # gold set empty
    assert score.hit is None
    assert score.complete_relevant_coverage is None


def test_required_metrics_undefined_without_required_evidence():
    # E empty but A non-empty: required-evidence metrics are
    # undefined (never zero or one), relevant metrics are defined.
    score = score_retrieval_case(
        "CASE-1",
        retrieved_ids=["d"],
        required_ids=[],
        supplementary_ids=["d"],
    )
    assert score.required_recall is None
    assert score.required_hit is None
    assert score.complete_required_coverage is None
    assert score.relevant_precision == pytest.approx(1.0)
    assert score.relevant_recall == pytest.approx(1.0)
    assert score.complete_relevant_coverage is True


def test_complete_coverage_requires_all_gold():
    score = score_retrieval_case(
        "CASE-1",
        retrieved_ids=["a", "b", "c"],
        required_ids=["b", "c"],
        supplementary_ids=["d"],
    )
    assert score.complete_required_coverage is True
    assert score.complete_relevant_coverage is False
    assert score.missing_supplementary_ids == ("d",)
    assert score.missing_required_ids == ()


def test_missing_ids_are_sorted():
    score = score_retrieval_case(
        "CASE-1",
        retrieved_ids=[],
        required_ids=["z", "a"],
        supplementary_ids=["m", "b"],
    )
    assert score.missing_required_ids == ("a", "z")
    assert score.missing_supplementary_ids == ("b", "m")
    assert score.missing_relevant_ids == ("a", "b", "m", "z")


# --- Token-reduction arithmetic --------------------------------------


def test_token_reduction_arithmetic():
    reduction = token_reduction(100, 40)
    assert reduction.absolute_reduction == 60
    assert reduction.percentage_reduction == pytest.approx(60.0)

    zero_reduction = token_reduction(50, 50)
    assert zero_reduction.absolute_reduction == 0
    assert zero_reduction.percentage_reduction == pytest.approx(0.0)

    undefined = token_reduction(0, 0)
    assert undefined.absolute_reduction == 0
    assert undefined.percentage_reduction is None


def test_token_reduction_rejects_negative_counts():
    with pytest.raises(ValueError):
        token_reduction(-1, 0)
    with pytest.raises(ValueError):
        token_reduction(0, -1)


# --- Mean and median helpers -----------------------------------------


def test_mean_and_median_helpers():
    assert mean_or_none([]) is None
    assert median_or_none([]) is None
    assert mean_or_none([2.0]) == pytest.approx(2.0)
    assert median_or_none([2.0]) == pytest.approx(2.0)
    assert mean_or_none([1.0, 2.0, 3.0]) == pytest.approx(2.0)
    assert median_or_none([1.0, 2.0, 3.0]) == pytest.approx(2.0)
    assert median_or_none([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.5)


# --- Hand-calculated macro and micro aggregation ---------------------


def four_case_scores():
    # C1: S={a,b}, E={b,c}, A={d} -> precision 1/2, recall 1/3,
    #     F1 2/5, hit, no coverage; required recall 1/2.
    # C2: S={}, E={c}, A={} -> precision None, recall 0, F1 0,
    #     miss; required recall 0.
    # C3: S={x,y}, E={}, A={} -> precision 0 (two false positives),
    #     recall/F1/hit/coverage/required metrics undefined.
    # C4: S={a,b,c,d}, E={b,c}, A={d} -> precision 3/4, recall 1,
    #     F1 2·3/(4+3) = 6/7, hit, full coverage; required recall 1.
    return [
        score_retrieval_case(
            "C1", ["a", "b"], ["b", "c"], ["d"]
        ),
        score_retrieval_case("C2", [], ["c"], []),
        score_retrieval_case("C3", ["x", "y"], [], []),
        score_retrieval_case(
            "C4", ["a", "b", "c", "d"], ["b", "c"], ["d"]
        ),
    ]


def test_hand_calculated_macro_aggregates():
    aggregate = aggregate_retrieval_scores(four_case_scores())
    assert aggregate.case_count == 4

    # Precision defined for C1, C3, C4 (C2 has empty retrieval):
    # (0.5 + 0.0 + 0.75) / 3 = 1.25 / 3
    assert aggregate.relevant_precision_macro == pytest.approx(
        1.25 / 3
    )
    assert aggregate.relevant_precision_eligible_count == 3
    assert aggregate.relevant_precision_excluded_count == 1

    # Recall defined for C1, C2, C4 (C3 has empty gold):
    # (1/3 + 0 + 1) / 3 = 4/9
    assert aggregate.relevant_recall_macro == pytest.approx(4 / 9)
    assert aggregate.relevant_recall_eligible_count == 3
    assert aggregate.relevant_recall_excluded_count == 1

    # F1: (2/5 + 0 + 6/7) / 3 = 44/105
    assert aggregate.relevant_f1_macro == pytest.approx(44 / 105)
    assert aggregate.relevant_f1_eligible_count == 3
    assert aggregate.relevant_f1_excluded_count == 1

    # Hit rate over the three cases with non-empty gold: 2/3
    assert aggregate.hit_rate == pytest.approx(2 / 3)
    assert aggregate.hit_rate_eligible_count == 3
    assert aggregate.hit_rate_excluded_count == 1

    # Complete relevant coverage: only C4 -> 1/3
    assert aggregate.complete_relevant_coverage_rate == (
        pytest.approx(1 / 3)
    )
    assert (
        aggregate.complete_relevant_coverage_eligible_count == 3
    )

    # Required recall macro: (1/2 + 0 + 1) / 3 = 1/2
    assert aggregate.required_recall_macro == pytest.approx(0.5)
    assert aggregate.required_recall_eligible_count == 3
    assert aggregate.required_recall_excluded_count == 1

    assert aggregate.required_hit_rate == pytest.approx(2 / 3)
    assert (
        aggregate.complete_required_coverage_rate
        == pytest.approx(1 / 3)
    )
    assert (
        aggregate.complete_required_coverage_eligible_count == 3
    )
    assert (
        aggregate.complete_required_coverage_excluded_count == 1
    )


def test_hand_calculated_micro_aggregates():
    aggregate = aggregate_retrieval_scores(four_case_scores())
    counts = aggregate.micro_counts

    # TP = 1 + 0 + 0 + 3 = 4; Σ|S| = 2 + 0 + 2 + 4 = 8;
    # Σ|R| over non-empty gold = 3 + 1 + 3 = 7;
    # Σ|E| over non-empty required = 2 + 1 + 2 = 5;
    # TP_required = 1 + 0 + 2 = 3
    assert counts.relevant_true_positives == 4
    assert counts.required_true_positives == 3
    assert counts.retrieved_total == 8
    assert counts.relevant_total == 7
    assert counts.required_total == 5
    assert counts.false_positives == 4  # includes C3's two FPs
    assert counts.false_negatives == 3

    # Micro precision = 4/8 (C3's false positives are included)
    assert aggregate.relevant_recall_micro == pytest.approx(4 / 7)
    assert aggregate.relevant_precision_micro == pytest.approx(0.5)
    # Micro F1 = 2·4 / (8 + 4 + 3) = 8/15
    assert aggregate.relevant_f1_micro == pytest.approx(8 / 15)
    # Micro required recall = 3/5
    assert aggregate.required_recall_micro == pytest.approx(0.6)


def test_micro_precision_never_excludes_false_positive_cases():
    # Without C3 the micro precision would be (1+3)/(2+4) = 4/6;
    # the frozen convention keeps C3's two false positives.
    with_c3 = aggregate_retrieval_scores(four_case_scores())
    without_c3 = aggregate_retrieval_scores(
        [score for score in four_case_scores() if score.case_id != "C3"]
    )
    assert with_c3.relevant_precision_micro == pytest.approx(0.5)
    assert without_c3.relevant_precision_micro == pytest.approx(
        4 / 6
    )
    assert (
        with_c3.micro_counts.retrieved_total
        == without_c3.micro_counts.retrieved_total + 2
    )


def test_micro_f1_undefined_without_any_gold():
    scores = [
        score_retrieval_case("C1", ["x"], [], []),
        score_retrieval_case("C2", [], [], []),
    ]
    aggregate = aggregate_retrieval_scores(scores)
    assert aggregate.relevant_f1_micro is None
    assert aggregate.relevant_recall_micro is None
    # Precision still defined: the false positive is not dropped.
    assert aggregate.relevant_precision_micro == pytest.approx(0.0)


def test_aggregates_with_no_eligible_cases_are_null():
    scores = [
        score_retrieval_case("C1", [], [], []),
        score_retrieval_case("C2", [], [], []),
    ]
    aggregate = aggregate_retrieval_scores(scores)
    assert aggregate.case_count == 2
    assert aggregate.relevant_precision_macro is None
    assert aggregate.relevant_precision_eligible_count == 0
    assert aggregate.relevant_precision_excluded_count == 2
    assert aggregate.relevant_recall_macro is None
    assert aggregate.relevant_f1_macro is None
    assert aggregate.hit_rate is None
    assert aggregate.complete_relevant_coverage_rate is None
    assert aggregate.required_recall_macro is None
    assert aggregate.required_recall_micro is None
    assert aggregate.required_hit_rate is None
    assert aggregate.complete_required_coverage_rate is None
    assert aggregate.micro_counts.retrieved_total == 0
    assert aggregate.micro_counts.relevant_total == 0
    assert aggregate.micro_counts.required_total == 0


def test_aggregation_is_order_independent():
    forward = aggregate_retrieval_scores(four_case_scores())
    reversed_ = aggregate_retrieval_scores(
        list(reversed(four_case_scores()))
    )
    assert forward == reversed_


def test_aggregation_is_deterministic():
    assert aggregate_retrieval_scores(
        four_case_scores()
    ) == aggregate_retrieval_scores(four_case_scores())
