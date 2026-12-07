"""Pure retrieval-quality metrics for CareerLens.

This module scores deterministic retrieval selections against the
approved evaluation annotations. It is separate from
``careerlens.metrics`` on purpose: those are model-evaluation metrics
(classification, model citation quality, performance) with their own
frozen conventions, and retrieval quality must never be merged into
them. Retrieval metrics measure the retriever, not the model.

Definitions used throughout (see docs/retrieval.md and the commit 14
experiment documentation):

- ``S`` — the retrieved evidence ID set for one case.
- ``E`` — the *required* evidence ID set (the annotation's expected
  evidence: the directly relevant, decisive core).
- ``A`` — the *supplementary* evidence ID set (the annotation's
  acceptable additional evidence).
- ``R = E ∪ A`` — the *annotated relevant* evidence ID set.

Eligibility and undefined-value conventions (frozen for these new
retrieval-specific metrics):

- Precision is ``None`` when the retrieved set is empty. When the
  retrieved set is non-empty, precision is ``|S ∩ R| / |S|`` — a case
  with no annotated relevant evidence still contributes its full
  retrieved set as false positives; such retrievals are never silently
  excluded from precision.
- Recall is ``None`` when the annotated relevant set is empty.
- F1 is ``None`` when the annotated relevant set is empty.
- When annotated relevant evidence exists but retrieval is empty,
  recall and F1 are ``0.0``.
- Hit rate and complete coverage are ``None`` when their gold set is
  empty (``R`` for the relevant family, ``E`` for the required family).
- Required-evidence recall, hit and coverage are ``None`` when the
  required set is empty; they are never reported as zero or one.
- Undefined values stay ``None`` through aggregation and are never
  converted into scores. Every aggregate reports its eligible and
  excluded case counts.

Micro aggregation populations are explicit:

- Micro relevant precision = ``Σ|S ∩ R| / Σ|S|`` over **all** cases:
  every case with a non-empty retrieved set contributes to the
  denominator, including cases with no annotated relevant evidence
  (their retrievals are false positives). Empty retrievals contribute
  nothing to either side.
- Micro relevant recall = ``Σ|S ∩ R| / Σ|R|`` over cases with a
  non-empty annotated relevant set (cases with an empty relevant set
  contribute 0/0 and are reported as excluded).
- Micro relevant F1 = ``2·TP / (2·TP + FP + FN)`` with TP = ``Σ|S ∩ R|``
  over all cases, FP = ``Σ(|S| − |S ∩ R|)`` over all cases and
  FN = ``Σ(|R| − |S ∩ R|)`` over cases with non-empty ``R``. It is
  undefined (``None``) when no case has a non-empty annotated relevant
  set, mirroring the per-case rule.
- Micro required recall = ``Σ|S ∩ E| / Σ|E|`` over cases with a
  non-empty required set.

Nothing here reads annotations, prompts or datasets: callers pass plain
ID sets, so ranking and selection stay independent of the reference
data. All arithmetic is deterministic. The module performs no I/O and
never loads model weights.

Important interpretive caveat (repeated from docs/retrieval.md):
unannotated evidence is not necessarily semantically irrelevant. The
annotations record required and acceptable evidence; a retrieved record
outside those sets is counted as a false positive here only relative to
the annotated sets, which may not be an exhaustive account of every
relevant record. Retrieval metrics must be read with that limitation in
mind and are never mixed with the model citation metrics computed by
``careerlens.metrics``.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TokenReduction:
    """Prompt-token reduction from full context to retrieved context."""

    full_context_tokens: int
    retrieved_context_tokens: int
    absolute_reduction: int
    percentage_reduction: float | None


@dataclass(frozen=True)
class CaseRetrievalScore:
    """Retrieval quality for one case at one retrieval configuration.

    Sets are stored sorted for stable serialisation. ``None`` marks an
    undefined metric (see the module docstring for the exact rules).
    """

    case_id: str
    retrieved_count: int
    required_count: int
    supplementary_count: int
    relevant_count: int
    relevant_matches: int
    required_matches: int
    relevant_precision: float | None
    relevant_recall: float | None
    relevant_f1: float | None
    hit: bool | None
    complete_relevant_coverage: bool | None
    required_recall: float | None
    required_hit: bool | None
    complete_required_coverage: bool | None
    retrieved_relevant_ids: tuple[str, ...]
    missing_relevant_ids: tuple[str, ...]
    missing_required_ids: tuple[str, ...]
    missing_supplementary_ids: tuple[str, ...]


@dataclass(frozen=True)
class MicroRetrievalCounts:
    """Raw summed counts behind the micro aggregates.

    ``retrieved_total`` sums ``|S|`` over all cases; ``relevant_total``
    sums ``|R|`` over cases with a non-empty relevant set;
    ``required_total`` sums ``|E|`` over cases with a non-empty required
    set. ``false_positives`` and ``false_negatives`` follow the micro
    populations documented in the module docstring.
    """

    relevant_true_positives: int
    required_true_positives: int
    retrieved_total: int
    relevant_total: int
    required_total: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True)
class RetrievalAggregate:
    """Macro and micro retrieval quality over a set of cases.

    Every rate carries its eligible and excluded case counts. Macro
    averages cover only the cases where the metric is defined; micro
    aggregates use the explicit populations documented in the module
    docstring.
    """

    case_count: int

    relevant_precision_macro: float | None
    relevant_precision_micro: float | None
    relevant_precision_eligible_count: int
    relevant_precision_excluded_count: int

    relevant_recall_macro: float | None
    relevant_recall_micro: float | None
    relevant_recall_eligible_count: int
    relevant_recall_excluded_count: int

    relevant_f1_macro: float | None
    relevant_f1_micro: float | None
    relevant_f1_eligible_count: int
    relevant_f1_excluded_count: int

    hit_rate: float | None
    hit_rate_eligible_count: int
    hit_rate_excluded_count: int

    complete_relevant_coverage_rate: float | None
    complete_relevant_coverage_eligible_count: int
    complete_relevant_coverage_excluded_count: int

    required_recall_macro: float | None
    required_recall_micro: float | None
    required_recall_eligible_count: int
    required_recall_excluded_count: int

    required_hit_rate: float | None
    required_hit_rate_eligible_count: int
    required_hit_rate_excluded_count: int

    complete_required_coverage_rate: float | None
    complete_required_coverage_eligible_count: int
    complete_required_coverage_excluded_count: int

    micro_counts: MicroRetrievalCounts


def _as_id_set(ids: Iterable[str]) -> frozenset[str]:
    return frozenset(ids)


def token_reduction(
    full_context_tokens: int, retrieved_context_tokens: int
) -> TokenReduction:
    """Compute the prompt-token reduction between two measurements.

    The percentage is ``None`` when the full-context count is zero
    (undefined denominator); it is never reported as zero.
    """

    if full_context_tokens < 0 or retrieved_context_tokens < 0:
        raise ValueError("token counts must be non-negative")
    absolute = full_context_tokens - retrieved_context_tokens
    percentage = (
        100.0 * absolute / full_context_tokens
        if full_context_tokens
        else None
    )
    return TokenReduction(
        full_context_tokens=full_context_tokens,
        retrieved_context_tokens=retrieved_context_tokens,
        absolute_reduction=absolute,
        percentage_reduction=percentage,
    )


def score_retrieval_case(
    case_id: str,
    retrieved_ids: Iterable[str],
    required_ids: Iterable[str],
    supplementary_ids: Iterable[str],
) -> CaseRetrievalScore:
    """Score one retrieval selection against one approved annotation.

    ``required_ids`` and ``supplementary_ids`` come from the approved
    annotation (expected and acceptable evidence); they are used only
    for scoring, never for constructing queries or rankings. Sets may
    overlap in malformed input; matches are computed against each gold
    set independently.
    """

    retrieved = _as_id_set(retrieved_ids)
    required = _as_id_set(required_ids)
    supplementary = _as_id_set(supplementary_ids)
    relevant = required | supplementary

    relevant_matches = retrieved & relevant
    required_matches = retrieved & required

    if retrieved:
        relevant_precision: float | None = (
            len(relevant_matches) / len(retrieved)
        )
    else:
        relevant_precision = None

    if not relevant:
        relevant_recall: float | None = None
        relevant_f1: float | None = None
        hit: bool | None = None
        complete_relevant: bool | None = None
    elif not retrieved:
        relevant_recall = 0.0
        relevant_f1 = 0.0
        hit = False
        complete_relevant = False
    else:
        relevant_recall = len(relevant_matches) / len(relevant)
        relevant_f1 = (
            2.0
            * len(relevant_matches)
            / (len(retrieved) + len(relevant))
        )
        hit = bool(relevant_matches)
        complete_relevant = relevant <= retrieved

    if not required:
        required_recall: float | None = None
        required_hit: bool | None = None
        complete_required: bool | None = None
    elif not retrieved:
        required_recall = 0.0
        required_hit = False
        complete_required = False
    else:
        required_recall = len(required_matches) / len(required)
        required_hit = bool(required_matches)
        complete_required = required <= retrieved

    return CaseRetrievalScore(
        case_id=case_id,
        retrieved_count=len(retrieved),
        required_count=len(required),
        supplementary_count=len(supplementary),
        relevant_count=len(relevant),
        relevant_matches=len(relevant_matches),
        required_matches=len(required_matches),
        relevant_precision=relevant_precision,
        relevant_recall=relevant_recall,
        relevant_f1=relevant_f1,
        hit=hit,
        complete_relevant_coverage=complete_relevant,
        required_recall=required_recall,
        required_hit=required_hit,
        complete_required_coverage=complete_required,
        retrieved_relevant_ids=tuple(sorted(relevant_matches)),
        missing_relevant_ids=tuple(sorted(relevant - retrieved)),
        missing_required_ids=tuple(sorted(required - retrieved)),
        missing_supplementary_ids=tuple(
            sorted(supplementary - retrieved)
        ),
    )


def _mean_or_none(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def mean_or_none(values: Sequence[float]) -> float | None:
    """Public mean helper: ``None`` for an empty sample, never 0."""

    return _mean_or_none(values)


def median_or_none(values: Sequence[float]) -> float | None:
    """Public median helper: ``None`` for an empty sample, never 0."""

    return _median_or_none(values)


def _macro_or_none(
    values: Sequence[float | None],
) -> tuple[float | None, int, int]:
    defined = [value for value in values if value is not None]
    return (
        _mean_or_none(defined),
        len(defined),
        len(values) - len(defined),
    )


def _rate_or_none(
    values: Sequence[bool | None],
) -> tuple[float | None, int, int]:
    defined = [1.0 if value else 0.0 for value in values if value is not None]
    return (
        _mean_or_none(defined),
        len(defined),
        len(values) - len(defined),
    )


def aggregate_retrieval_scores(
    scores: Sequence[CaseRetrievalScore],
) -> RetrievalAggregate:
    """Aggregate per-case retrieval scores.

    The result is independent of the input order. Macro rates average
    only the cases where the metric is defined; eligible and excluded
    counts are always reported. Micro aggregates use the explicit
    populations documented in the module docstring and always include
    false-positive retrievals from cases without annotated relevant
    evidence.
    """

    ordered = sorted(scores, key=lambda item: item.case_id)
    case_count = len(ordered)

    precision_macro, precision_ok, precision_excluded = _macro_or_none(
        [item.relevant_precision for item in ordered]
    )
    recall_macro, recall_ok, recall_excluded = _macro_or_none(
        [item.relevant_recall for item in ordered]
    )
    f1_macro, f1_ok, f1_excluded = _macro_or_none(
        [item.relevant_f1 for item in ordered]
    )
    hit_rate, hit_ok, hit_excluded = _rate_or_none(
        [item.hit for item in ordered]
    )
    (
        coverage_rate,
        coverage_ok,
        coverage_excluded,
    ) = _rate_or_none(
        [item.complete_relevant_coverage for item in ordered]
    )
    (
        required_recall_macro,
        required_recall_ok,
        required_recall_excluded,
    ) = _macro_or_none([item.required_recall for item in ordered])
    (
        required_hit_rate,
        required_hit_ok,
        required_hit_excluded,
    ) = _rate_or_none([item.required_hit for item in ordered])
    (
        required_coverage_rate,
        required_coverage_ok,
        required_coverage_excluded,
    ) = _rate_or_none(
        [item.complete_required_coverage for item in ordered]
    )

    # Micro populations (see the module docstring): retrieved totals
    # over all cases; relevant and required totals over cases where
    # those gold sets are non-empty (empty gold sets contribute 0/0).
    tp_relevant = sum(item.relevant_matches for item in ordered)
    tp_required = sum(item.required_matches for item in ordered)
    retrieved_total = sum(item.retrieved_count for item in ordered)
    relevant_total = sum(
        item.relevant_count
        for item in ordered
        if item.relevant_count > 0
    )
    required_total = sum(
        item.required_count
        for item in ordered
        if item.required_count > 0
    )
    false_positives = retrieved_total - tp_relevant
    false_negatives = relevant_total - tp_relevant

    micro_counts = MicroRetrievalCounts(
        relevant_true_positives=tp_relevant,
        required_true_positives=tp_required,
        retrieved_total=retrieved_total,
        relevant_total=relevant_total,
        required_total=required_total,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )

    def safe_div(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    relevant_precision_micro = safe_div(tp_relevant, retrieved_total)
    relevant_recall_micro = safe_div(tp_relevant, relevant_total)
    if relevant_total == 0:
        # No annotated relevant evidence anywhere: mirroring the
        # per-case rule, micro F1 is undefined rather than zero.
        relevant_f1_micro: float | None = None
    else:
        f1_denominator = (
            2 * tp_relevant + false_positives + false_negatives
        )
        relevant_f1_micro = safe_div(2 * tp_relevant, f1_denominator)
    required_recall_micro = safe_div(tp_required, required_total)

    return RetrievalAggregate(
        case_count=case_count,
        relevant_precision_macro=precision_macro,
        relevant_precision_micro=relevant_precision_micro,
        relevant_precision_eligible_count=precision_ok,
        relevant_precision_excluded_count=precision_excluded,
        relevant_recall_macro=recall_macro,
        relevant_recall_micro=relevant_recall_micro,
        relevant_recall_eligible_count=recall_ok,
        relevant_recall_excluded_count=recall_excluded,
        relevant_f1_macro=f1_macro,
        relevant_f1_micro=relevant_f1_micro,
        relevant_f1_eligible_count=f1_ok,
        relevant_f1_excluded_count=f1_excluded,
        hit_rate=hit_rate,
        hit_rate_eligible_count=hit_ok,
        hit_rate_excluded_count=hit_excluded,
        complete_relevant_coverage_rate=coverage_rate,
        complete_relevant_coverage_eligible_count=coverage_ok,
        complete_relevant_coverage_excluded_count=coverage_excluded,
        required_recall_macro=required_recall_macro,
        required_recall_micro=required_recall_micro,
        required_recall_eligible_count=required_recall_ok,
        required_recall_excluded_count=required_recall_excluded,
        required_hit_rate=required_hit_rate,
        required_hit_rate_eligible_count=required_hit_ok,
        required_hit_rate_excluded_count=required_hit_excluded,
        complete_required_coverage_rate=required_coverage_rate,
        complete_required_coverage_eligible_count=required_coverage_ok,
        complete_required_coverage_excluded_count=(
            required_coverage_excluded
        ),
        micro_counts=micro_counts,
    )
