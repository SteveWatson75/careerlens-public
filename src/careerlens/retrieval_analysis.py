"""Development-only retrieval-quality analysis for CareerLens.

This module executes the retrieval-only analysis of commit 14: for each
development case it runs the deterministic BM25 retriever at the
planned inference configuration and across the approved sensitivity
grid, scores the selections against the approved annotations, measures
prompt-token reduction, and records everything reproducibly.

Hard constraints enforced here:

- **No model inference and no model weights.** Token measurement uses
  an injected tokenizer-only counter (same chat formatting as the
  assessment pipeline); when no counter is supplied, token metrics are
  honestly ``null`` with an explicit basis. Nothing here ever calls the
  model.
- **Development split only.** Holdout execution is refused at the
  programmatic entry point before any dataset content is loaded, and
  holdout annotations are never read by the analysis.
- **Annotations are scoring-only.** Queries come exclusively from the
  target competency requirement and the corpus exclusively from the
  career evidence records; ranking cannot observe annotation data.
- **No parameter auto-selection.** The primary planned inference
  configuration (:data:`PRIMARY_TOP_K`) is fixed; the sensitivity grid
  (:data:`SENSITIVITY_TOP_K`) is exploratory and never changes the
  primary configuration automatically.

The analysis artifact is private (the results directory is
Git-ignored). It is written atomically without overwriting. Full
retrieval precision is preserved; nothing is rounded for storage.

Interpretive caveats that callers must preserve when reporting:

- Unannotated evidence is not necessarily semantically irrelevant; the
  annotated sets may not be exhaustive, so retrieval precision is
  measured against the annotated sets only.
- ``top_k = 14`` (the full corpus size) is **not** equivalent to
  Configuration A: zero-score evidence is excluded and retrieval
  ordering replaces original corpus ordering. Retrieval changes both
  evidence selection and evidence ordering, so any later performance
  difference must not be attributed to context reduction alone.
- Insufficient retrieved evidence is not equivalent to insufficient
  evidence in the complete corpus.
"""

import hashlib
import json
import os
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from careerlens.assessment import build_assessment_prompt
from careerlens.evaluation import (
    check_evaluation_readiness,
    load_evaluation_dataset,
)
from careerlens.project import (
    ProjectPaths,
    format_validation_errors,
    load_technology_scope,
)
from careerlens.retrieval import (
    DEFAULT_B,
    DEFAULT_K1,
    DEFAULT_TOP_K,
    BM25Index,
    RetrievalConfig,
)
from careerlens.retrieval_metrics import (
    aggregate_retrieval_scores,
    mean_or_none,
    median_or_none,
    score_retrieval_case,
    token_reduction,
)


ANALYSIS_SCHEMA_VERSION = 1
ANALYSIS_NAME = "retrieval-quality-development-analysis"

#: Primary planned Configuration B inference parameter. Changing it
#: requires explicit owner approval; the sensitivity grid below never
#: changes it automatically.
PRIMARY_TOP_K = DEFAULT_TOP_K

#: Approved exploratory sensitivity grid. ``14`` is the corpus size of
#: the project evidence set; if the corpus size ever differs, the
#: maximum value adapts to the corpus size and the difference is
#: documented in the report.
SENSITIVITY_TOP_K = (1, 3, 5, 7, 10, 14)

RETRIEVAL_ALGORITHM = "bm25-positive-idf"
RETRIEVAL_TOKENISATION = (
    "NFKC + Unicode casefold + maximal letter/digit runs; no "
    "stemming, stop-word removal, synonym expansion or semantic "
    "enrichment"
)

DEFAULT_INPUT_TOKENS_BASIS = (
    "tokenizer-counted formatted chat prompt (model tokenizer)"
)


class RetrievalAnalysisError(ValueError):
    """Raised when the retrieval analysis cannot run.

    ``code`` is a stable machine-readable identifier; ``message`` is a
    fixed human-readable explanation that never embeds annotation
    content or raw dataset text.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _fail(code: str, message: str) -> None:
    raise RetrievalAnalysisError(code=code, message=message)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _validate_top_k_values(
    sensitivity_top_k: Sequence[int], primary_top_k: int
) -> tuple[int, ...]:
    values = tuple(sensitivity_top_k)
    if not values:
        raise ValueError("sensitivity_top_k must not be empty")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                "sensitivity top_k values must be positive integers"
            )
        if value < 1:
            raise ValueError(
                "sensitivity top_k values must be positive integers"
            )
    if len(set(values)) != len(values):
        raise ValueError("sensitivity top_k values must be unique")
    if primary_top_k not in values:
        raise ValueError(
            "the primary top_k must appear in the sensitivity grid"
        )
    return values


def _require_development_split(split: str) -> None:
    """Refuse non-development analysis before any dataset access.

    Holdout annotations must never inform retrieval in any commit; the
    holdout split is reserved for the final comparative evaluation.
    """

    if split == "development":
        return
    if split == "holdout":
        _fail(
            "holdout_not_permitted",
            "retrieval analysis is development-only; the holdout "
            "split is reserved for the final comparative evaluation "
            "and holdout annotations must never inform retrieval",
        )
    _fail(
        "invalid_split",
        f"unknown split {split!r}; retrieval analysis accepts only "
        "'development'",
    )


def analyse_retrieval(
    paths: ProjectPaths,
    split: str,
    *,
    count_input_tokens: Callable[[str], int] | None = None,
    input_tokens_basis: str = DEFAULT_INPUT_TOKENS_BASIS,
    primary_top_k: int = PRIMARY_TOP_K,
    sensitivity_top_k: Sequence[int] = SENSITIVITY_TOP_K,
) -> dict:
    """Run the retrieval-only analysis for one split (development).

    Returns a JSON-serialisable analysis payload and writes nothing.
    No model weights are loaded and no inference is executed: the only
    permitted measurement helper is the injected tokenizer-only token
    counter. When ``count_input_tokens`` is None, all token metrics are
    ``null`` with basis ``"unavailable"``.

    Gold evidence sets come from the approved annotations and are used
    exclusively for scoring retrieved results.
    """

    _require_development_split(split)
    values = _validate_top_k_values(sensitivity_top_k, primary_top_k)

    technology_scope, _ = load_technology_scope(paths)
    if technology_scope.ambiguous_context:
        _fail(
            "ambiguous_context",
            f"{len(technology_scope.ambiguous_context)} unresolved "
            "ambiguous framework context record(s); refusing "
            "retrieval analysis",
        )

    try:
        dataset = load_evaluation_dataset(
            paths.evaluation_file,
            technology_scope.competencies
            + technology_scope.excluded_competencies,
            technology_scope.evidence,
        )
        check_evaluation_readiness(dataset)
    except ValidationError as exc:
        raise ValueError(
            f"Invalid evaluation dataset in "
            f"{paths.evaluation_file.name}: "
            f"{format_validation_errors(exc)}"
        ) from None

    selected = sorted(
        (
            case
            for case in dataset.cases
            if case.split == "development"
        ),
        key=lambda case: case.id,
    )
    if not selected:
        _fail(
            "empty_split",
            "No development evaluation cases to analyse",
        )

    competency_by_id = {
        record.id: record for record in technology_scope.competencies
    }
    index = BM25Index(technology_scope.evidence)
    corpus_size = index.corpus_size

    def measure(prompt: str) -> int | None:
        return count_input_tokens(prompt) if count_input_tokens else None

    case_entries: list[dict] = []
    scores_by_top_k: dict[int, list] = {value: [] for value in values}
    selections_by_top_k: dict[int, list[int]] = {
        value: [] for value in values
    }
    matches_by_top_k: dict[int, list[int]] = {
        value: [] for value in values
    }
    empty_by_top_k: dict[int, int] = {value: 0 for value in values}
    absolute_reductions: dict[int, list[float]] = {
        value: [] for value in values
    }
    percentage_reductions: dict[int, list[float]] = {
        value: [] for value in values
    }

    for case in selected:
        competency = competency_by_id[case.competency_id]
        full_prompt = build_assessment_prompt(
            competency,
            technology_scope.evidence,
            technology_scope.context,
        )
        full_tokens = measure(full_prompt)

        configuration_entries: list[dict] = []
        for top_k in values:
            config = RetrievalConfig(
                k1=DEFAULT_K1, b=DEFAULT_B, top_k=top_k
            )
            result = index.search(
                competency.requirement, config=config
            )
            retrieved_prompt = build_assessment_prompt(
                competency,
                result.records,
                technology_scope.context,
            )
            retrieved_tokens = measure(retrieved_prompt)
            if (
                full_tokens is not None
                and retrieved_tokens is not None
            ):
                reduction = token_reduction(
                    full_tokens, retrieved_tokens
                )
                absolute = reduction.absolute_reduction
                percentage = reduction.percentage_reduction
                absolute_reductions[top_k].append(absolute)
                if percentage is not None:
                    percentage_reductions[top_k].append(percentage)
            else:
                absolute = None
                percentage = None

            score = score_retrieval_case(
                case.id,
                (item.evidence_id for item in result.selected),
                case.expected_evidence_ids,
                case.acceptable_evidence_ids,
            )
            scores_by_top_k[top_k].append(score)
            selections_by_top_k[top_k].append(
                result.selected_count
            )
            matches_by_top_k[top_k].append(result.matched_count)
            empty = result.selected_count == 0
            if empty:
                empty_by_top_k[top_k] += 1

            configuration_entries.append(
                {
                    "top_k": top_k,
                    "k1": config.k1,
                    "b": config.b,
                    "retrieval": result.metadata(),
                    "empty_retrieval": empty,
                    "annotated_relevant_ids": [
                        item
                        for item in sorted(
                            set(case.expected_evidence_ids)
                            | set(case.acceptable_evidence_ids)
                        )
                    ],
                    "required_evidence_ids": sorted(
                        set(case.expected_evidence_ids)
                    ),
                    "supplementary_evidence_ids": sorted(
                        set(case.acceptable_evidence_ids)
                    ),
                    "retrieved_annotated_evidence_ids": list(
                        score.retrieved_relevant_ids
                    ),
                    "missing_annotated_evidence_ids": list(
                        score.missing_relevant_ids
                    ),
                    "missing_required_evidence_ids": list(
                        score.missing_required_ids
                    ),
                    "missing_supplementary_evidence_ids": list(
                        score.missing_supplementary_ids
                    ),
                    "relevant_precision": (
                        score.relevant_precision
                    ),
                    "relevant_recall": score.relevant_recall,
                    "relevant_f1": score.relevant_f1,
                    "hit": score.hit,
                    "complete_relevant_coverage": (
                        score.complete_relevant_coverage
                    ),
                    "required_recall": score.required_recall,
                    "required_hit": score.required_hit,
                    "complete_required_coverage": (
                        score.complete_required_coverage
                    ),
                    "retrieved_context_prompt_tokens": (
                        retrieved_tokens
                    ),
                    "token_reduction_absolute": absolute,
                    "token_reduction_percent": percentage,
                }
            )

        case_entries.append(
            {
                "case_id": case.id,
                "competency_id": case.competency_id,
                "split": "development",
                "full_context_prompt_tokens": full_tokens,
                "configurations": configuration_entries,
            }
        )

    configuration_summaries: list[dict] = []
    for top_k in values:
        config = RetrievalConfig(
            k1=DEFAULT_K1, b=DEFAULT_B, top_k=top_k
        )
        aggregate = aggregate_retrieval_scores(
            scores_by_top_k[top_k]
        )
        summary = {
            "top_k": top_k,
            "k1": config.k1,
            "b": config.b,
            "case_count": aggregate.case_count,
            "selected_record_count": {
                "mean": mean_or_none(
                    [float(v) for v in selections_by_top_k[top_k]]
                ),
                "median": median_or_none(
                    [float(v) for v in selections_by_top_k[top_k]]
                ),
            },
            "positive_score_matches": {
                "mean": mean_or_none(
                    [float(v) for v in matches_by_top_k[top_k]]
                ),
                "median": median_or_none(
                    [float(v) for v in matches_by_top_k[top_k]]
                ),
            },
            "empty_retrieval_count": empty_by_top_k[top_k],
            "token_reduction": {
                "absolute_mean": mean_or_none(
                    absolute_reductions[top_k]
                ),
                "absolute_median": median_or_none(
                    absolute_reductions[top_k]
                ),
                "percent_mean": mean_or_none(
                    percentage_reductions[top_k]
                ),
                "percent_median": median_or_none(
                    percentage_reductions[top_k]
                ),
                "basis": (
                    input_tokens_basis
                    if count_input_tokens is not None
                    else "unavailable"
                ),
            },
            "cases_with_missing_required_evidence": sum(
                1
                for score in scores_by_top_k[top_k]
                if score.missing_required_ids
            ),
            "cases_with_missing_supplementary_evidence": sum(
                1
                for score in scores_by_top_k[top_k]
                if score.missing_supplementary_ids
            ),
        }
        summary.update(asdict(aggregate))
        configuration_summaries.append(summary)

    return {
        "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis": ANALYSIS_NAME,
        "created_at_utc": _utc_now(),
        "split": "development",
        "case_ids": [case.id for case in selected],
        "corpus_size": corpus_size,
        "primary_top_k": primary_top_k,
        "sensitivity_top_k": list(values),
        "retrieval": {
            "algorithm": RETRIEVAL_ALGORITHM,
            "k1": DEFAULT_K1,
            "b": DEFAULT_B,
            "tokenisation": RETRIEVAL_TOKENISATION,
            "query_construction": (
                "target competency requirement text only"
            ),
            "searchable_fields": [
                "title",
                "organisation",
                "situation",
                "action",
                "outcome",
                "limitations",
            ],
            "ranking": (
                "descending score; ties broken by ascending "
                "evidence ID; zero-score records excluded"
            ),
            "empty_result_policy": (
                "explicit empty result; the full corpus is never a "
                "fallback"
            ),
            "retrieval_source_sha256": _sha256_file(
                Path(__file__).resolve().parent / "retrieval.py"
            ),
            "retrieval_metrics_source_sha256": _sha256_file(
                Path(__file__).resolve().parent
                / "retrieval_metrics.py"
            ),
            "prompt_builder_source_sha256": _sha256_file(
                Path(__file__).resolve().parent / "assessment.py"
            ),
        },
        "input_fingerprints": {
            "evaluation_dataset_sha256": _sha256_file(
                paths.evaluation_file
            ),
            "career_evidence_sha256": _sha256_file(
                paths.evidence_file
            ),
            "competencies_sha256": _sha256_file(
                paths.competencies_file
            ),
        },
        "measurement": {
            "input_tokens_basis": (
                input_tokens_basis
                if count_input_tokens is not None
                else "unavailable"
            ),
            "model_weights_loaded": False,
            "inference_executed": False,
            "annotations_used_for": "scoring only",
        },
        "interpretation_notes": [
            "Unannotated evidence is not necessarily semantically "
            "irrelevant; retrieval metrics are measured against the "
            "annotated sets only.",
            "top_k equal to the corpus size is not equivalent to the "
            "full-context configuration: zero-score evidence remains "
            "excluded and retrieval ordering may differ from the "
            "original corpus ordering. Retrieval changes both "
            "evidence selection and evidence ordering.",
            "Insufficient retrieved evidence is not equivalent to "
            "insufficient evidence in the complete corpus.",
            "The sensitivity grid is exploratory; it never changes "
            "the primary configuration automatically.",
        ],
        "cases": case_entries,
        "configurations": configuration_summaries,
    }


def write_retrieval_analysis(
    paths: ProjectPaths, payload: dict
) -> Path:
    """Persist one analysis payload atomically without overwriting.

    Uses the established safe pattern: write a temporary file, then
    link it into place exclusively. An existing artifact is never
    overwritten.
    """

    analysis_dir = paths.root / "results" / "retrieval_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    name = (
        f"retrieval-analysis-{now.strftime('%Y%m%dT%H%M%SZ')}"
        f"-{uuid.uuid4().hex[:8]}.json"
    )
    final_path = analysis_dir / name
    tmp_path = analysis_dir / f".{name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("x", encoding="utf-8") as handle:
            json.dump(
                payload, handle, ensure_ascii=False, indent=2
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp_path, final_path)
    except FileExistsError:
        raise RetrievalAnalysisError(
            "analysis_exists",
            f"Analysis artifact {name} already exists; refusing to "
            "overwrite it",
        ) from None
    finally:
        tmp_path.unlink(missing_ok=True)
    return final_path
