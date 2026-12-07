
import argparse
import hashlib
import json
import os
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Sequence, get_args

from careerlens.adapter import adapter_fingerprint, base_snapshot_fingerprint
from careerlens.assessment import build_assessment_prompt
from careerlens.inference import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
    LocalModel,
    count_tokens,
    format_chat_prompt,
    load_tokenizer,
    read_context_limit,
)
from careerlens.evaluation import EvaluationReadinessError
from careerlens.eval_runner import (
    BASE_RETRIEVAL_CONFIG,
    EXPERIMENT_CONFIGURATION,
    RETRIEVAL_EXPERIMENT_CONFIGURATION,
    TUNED_EXPERIMENT_CONFIGURATION,
    TUNED_RETRIEVAL_EXPERIMENT_CONFIGURATION,
    RETRIEVAL_CONFIGURATIONS,
    TUNED_CONFIGURATIONS,
    adapter_directory_for_resume,
    EvalExperimentError,
    PreparedExperiment,
    PredictionSession,
    estimate_runtime_seconds,
    prepare_experiment,
    resume_experiment,
    run_experiment,
    write_reports,
)
from careerlens.project import (
    CONTEXT_CONFIGURATION,
    ProjectPaths,
    default_project_paths,
    load_technology_scope as _load_scope,
    model_info as _model_info,
)
from careerlens.retrieval import (
    DEFAULT_B,
    DEFAULT_K1,
    DEFAULT_TOP_K,
    BM25Index,
    RetrievalConfig,
    RetrievalResult,
)
from careerlens.retrieval_analysis import (
    PRIMARY_TOP_K,
    SENSITIVITY_TOP_K,
    RetrievalAnalysisError,
    analyse_retrieval,
    write_retrieval_analysis,
)
from careerlens.schemas import (
    Assessment,
    CareerEvidence,
    CareerLevel,
    Competency,
)
from careerlens.scope import (
    CONTEXT_SCOPE_AMBIGUOUS,
    CONTEXT_SCOPE_PD,
    CONTEXT_SCOPE_PPM,
    CONTEXT_SCOPE_SHARED,
    CONTEXT_SCOPE_TECH,
)
from careerlens.validation import (
    AssessmentValidationError,
    validate_assessment,
)


EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_DATA = 3
EXIT_CONTEXT_LIMIT = 4
EXIT_VALIDATION = 5
EXIT_INTERRUPTED = 130

_DISPLAY_SCOPE_ORDER = (
    CONTEXT_SCOPE_TECH,
    CONTEXT_SCOPE_SHARED,
    CONTEXT_SCOPE_PPM,
    CONTEXT_SCOPE_PD,
    CONTEXT_SCOPE_AMBIGUOUS,
)

# Fixed, safe explanations for validation failures. Nothing produced by
# the model is ever echoed into default error output.
_VALIDATION_EXPLANATIONS = {
    "malformed_json": (
        "The model response was not a single valid JSON object."
    ),
    "markdown_wrapper": (
        "The model response was wrapped in a Markdown code block."
    ),
    "trailing_commentary": (
        "The model response contained text outside the JSON object."
    ),
    "duplicate_json_keys": (
        "The response JSON object contained duplicate keys."
    ),
    "nonstandard_json_constant": (
        "The response JSON used non-standard constants such as NaN "
        "or Infinity."
    ),
    "not_json_object": (
        "The response was not a single JSON object."
    ),
    "schema_violation": (
        "The response did not match the required assessment output "
        "schema."
    ),
    "competency_id_mismatch": (
        "The response targeted a different competency than requested."
    ),
    "unknown_evidence_reference": (
        "The response cited evidence that was not supplied in this "
        "request."
    ),
    "duplicate_evidence_reference": (
        "The response cited the same evidence record more than once."
    ),
    "empty_reasoning": (
        "The response contained no reasoning."
    ),
    "evidence_reference_required": (
        "The reported status requires at least one evidence reference."
    ),
    "empty_missing_evidence_entry": (
        "The response contained an empty missing-evidence entry."
    ),
    "id_only_missing_evidence_entry": (
        "The response listed evidence record IDs in missing_evidence "
        "instead of describing evidence gaps."
    ),
}


@dataclass(frozen=True)
class Preflight:
    competency: Competency
    prompt: str
    framework_context_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    input_tokens: int
    reserved_output_tokens: int
    context_limit: int

    @property
    def remaining_tokens(self) -> int:
        return (
            self.context_limit
            - self.input_tokens
            - self.reserved_output_tokens
        )

    @property
    def exceeds_context_limit(self) -> bool:
        return self.remaining_tokens < 0


# --- Mocking seams: tests replace these to avoid the real model -------


def _load_tokenizer(model_dir: Path):
    return load_tokenizer(model_dir)


def _load_model(model_dir: Path, adapter_dir: Path | None = None) -> LocalModel:
    if adapter_dir is None:
        return LocalModel(model_dir)
    return LocalModel(model_dir, adapter_dir=adapter_dir)


# --- Dataset loading --------------------------------------------------


# --- Preflight --------------------------------------------------------


def _build_preflight(
    paths: ProjectPaths,
    tokenizer,
    technology_scope,
    competency: Competency,
) -> Preflight:
    prompt = build_assessment_prompt(
        competency,
        technology_scope.evidence,
        technology_scope.context,
    )
    input_tokens = count_tokens(
        tokenizer, format_chat_prompt(tokenizer, prompt)
    )
    context_limit = read_context_limit(paths.model_dir)

    return Preflight(
        competency=competency,
        prompt=prompt,
        framework_context_ids=tuple(
            record.id for record in technology_scope.context
        ),
        evidence_ids=tuple(
            record.id for record in technology_scope.evidence
        ),
        input_tokens=input_tokens,
        reserved_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
        context_limit=context_limit,
    )


def _print_preflight(
    preflight: Preflight, dry_run: bool
) -> None:
    if dry_run:
        print(
            "Assessment preflight (dry run: no model weights "
            "loaded, no inference performed)"
        )
    else:
        print("Assessment preflight")

    print(
        f"Target competency: {preflight.competency.id} "
        f"— {preflight.competency.requirement}"
    )
    print(f"Context configuration: {CONTEXT_CONFIGURATION}")
    print(
        "Framework context records: "
        f"{len(preflight.framework_context_ids)}"
    )
    print(f"Evidence records: {len(preflight.evidence_ids)}")
    print(f"Input tokens: {preflight.input_tokens}")
    print(
        "Reserved output budget: "
        f"{preflight.reserved_output_tokens}"
    )
    print(f"Configured context limit: {preflight.context_limit}")
    print(
        "Remaining token capacity: "
        f"{preflight.remaining_tokens}"
    )


# --- Result persistence -----------------------------------------------


def _new_run_id(now: datetime) -> str:
    return (
        f"assessment-{now.strftime('%Y%m%dT%H%M%SZ')}"
        f"-{uuid.uuid4().hex[:8]}"
    )


def _write_result(
    assessments_dir: Path, record: dict
) -> Path:
    """Write one result file atomically without overwriting.

    The record is written to a temporary file first, then linked into
    place under the run ID. An existing file with the same name is
    never overwritten: the write fails instead.
    """

    assessments_dir.mkdir(parents=True, exist_ok=True)

    run_id = record["run_id"]
    final_path = assessments_dir / f"{run_id}.json"
    tmp_path = assessments_dir / (
        f".{run_id}.{uuid.uuid4().hex[:8]}.tmp"
    )

    try:
        with tmp_path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp_path, final_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return final_path


# --- Commands ---------------------------------------------------------


def _cmd_list(args: argparse.Namespace, paths: ProjectPaths) -> int:
    try:
        technology_scope, _ = _load_scope(paths)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return EXIT_DATA

    competencies = [
        record
        for record in technology_scope.competencies
        if (args.level is None or record.level == args.level)
        and (args.pillar is None or record.pillar == args.pillar)
    ]
    competencies.sort(key=lambda record: record.id)

    if not competencies:
        print("No applicable competencies match the given filters.")
        return EXIT_OK

    for record in competencies:
        requirement = record.requirement.replace("\n", " ")
        print(
            f"{record.id}  {record.level}  {record.pillar}  "
            f"{requirement}"
        )
    return EXIT_OK


def _cmd_scope(args: argparse.Namespace, paths: ProjectPaths) -> int:
    try:
        technology_scope, scope_counts = _load_scope(paths)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return EXIT_DATA

    ambiguous = len(technology_scope.ambiguous_context)

    print("Technology assessment scope")
    print(
        "  Competencies retained: "
        f"{len(technology_scope.competencies)}"
    )
    print(
        "  Competencies excluded: "
        f"{len(technology_scope.excluded_competencies)}"
    )
    print(
        "  Framework context retained: "
        f"{len(technology_scope.context)}"
    )
    print(
        "  Framework context excluded: "
        f"{len(technology_scope.excluded_context)}"
    )
    counts = " ".join(
        f"{label}={scope_counts.get(label, 0)}"
        for label in _DISPLAY_SCOPE_ORDER
    )
    print(f"  Framework context by scope: {counts}")
    print(f"  Ambiguous context records: {ambiguous}")
    print(
        "  Career evidence records: "
        f"{len(technology_scope.evidence)}"
    )

    if ambiguous:
        print(
            "  Scope validation: FAILED "
            f"({ambiguous} unresolved ambiguous context record(s))"
        )
        return EXIT_DATA

    print("  Scope validation: OK")
    return EXIT_OK


# --- Retrieval inspection --------------------------------------------


def _print_retrieval_tokens(
    paths: ProjectPaths,
    technology_scope,
    competency: Competency,
    result: RetrievalResult,
) -> None:
    """Report prompt token counts without loading model weights.

    Uses the same chat formatting and tokenizer-only loading as the
    assessment pipeline. When no local tokenizer is available the
    measurements are reported as unavailable; a download is never
    initiated.
    """

    print(
        "Token measurements (same chat formatting as the "
        "assessment pipeline):"
    )

    if not paths.model_dir.is_dir():
        print(
            "  Unavailable: no local model tokenizer found; "
            "no download is attempted."
        )
        return

    try:
        tokenizer = _load_tokenizer(paths.model_dir)
    except (OSError, ValueError):
        print(
            "  Unavailable: the local tokenizer could not be "
            "loaded; no download is attempted."
        )
        return

    def count_input_tokens(prompt: str) -> int:
        return count_tokens(
            tokenizer, format_chat_prompt(tokenizer, prompt)
        )

    full_prompt = build_assessment_prompt(
        competency,
        technology_scope.evidence,
        technology_scope.context,
    )
    retrieved_prompt = build_assessment_prompt(
        competency,
        result.records,
        technology_scope.context,
    )

    full_tokens = count_input_tokens(full_prompt)
    retrieved_tokens = count_input_tokens(retrieved_prompt)
    reduction = full_tokens - retrieved_tokens
    percentage = (
        100.0 * reduction / full_tokens if full_tokens else 0.0
    )

    print(f"  Full-context prompt tokens: {full_tokens}")
    print(
        f"  Retrieved-context prompt tokens: {retrieved_tokens}"
    )
    print(f"  Absolute token reduction: {reduction}")
    print(
        f"  Percentage token reduction: "
        f"{round(percentage, 2)}%"
    )


def _cmd_retrieve(args: argparse.Namespace, paths: ProjectPaths) -> int:
    try:
        technology_scope, _ = _load_scope(paths)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return EXIT_DATA

    if technology_scope.ambiguous_context:
        print(
            "Refusing retrieval inspection: "
            f"{len(technology_scope.ambiguous_context)} unresolved "
            "ambiguous framework context record(s). Run "
            "'careerlens scope' for details.",
            file=sys.stderr,
        )
        return EXIT_DATA

    competency = next(
        (
            record
            for record in technology_scope.competencies
            if record.id == args.competency_id
        ),
        None,
    )
    if competency is None:
        excluded = any(
            record.id == args.competency_id
            for record in technology_scope.excluded_competencies
        )
        if excluded:
            print(
                f"Competency {args.competency_id} is excluded from "
                "the Technology assessment scope.",
                file=sys.stderr,
            )
        else:
            print(
                f"Unknown competency ID: {args.competency_id}",
                file=sys.stderr,
            )
        return EXIT_USAGE

    try:
        config = RetrievalConfig(
            k1=args.k1, b=args.b, top_k=args.top_k
        )
    except ValueError as exc:
        print(
            f"Invalid retrieval configuration: {exc}",
            file=sys.stderr,
        )
        return EXIT_USAGE

    index = BM25Index(technology_scope.evidence)
    result = index.search(competency.requirement, config=config)

    print("Retrieval inspection (no model weights are loaded)")
    requirement = competency.requirement.replace("\n", " ")
    print(
        f"Target competency: {competency.id} — {requirement}"
    )
    print(
        f"Retrieval configuration: k1={config.k1} "
        f"b={config.b} top_k={config.top_k}"
    )
    print(f"Query tokens: {len(result.query_tokens)}")
    print(f"Total evidence records: {result.corpus_size}")
    print(f"Positive-score matches: {result.matched_count}")
    print(f"Selected records: {result.selected_count}")
    print(f"Excluded records: {result.excluded_count}")

    if result.selected:
        print("Ranked selection:")
        for item in result.selected:
            print(
                f"  {item.rank}. {item.evidence_id}  "
                f"score {round(item.score, 4)}"
            )
    elif result.status == "empty_query":
        print(
            "No query tokens were produced from the competency "
            "requirement; retrieval returned an explicit empty "
            "result. The full evidence corpus is never used as a "
            "fallback."
        )
    elif result.status == "empty_corpus":
        print(
            "The evidence corpus is empty; retrieval returned an "
            "explicit empty result. The full evidence corpus is "
            "never used as a fallback."
        )
    else:
        print(
            "No evidence matched the query; retrieval returned an "
            "explicit empty result. The full evidence corpus is "
            "never used as a fallback."
        )

    _print_retrieval_tokens(
        paths, technology_scope, competency, result
    )
    return EXIT_OK


def _print_retrieval_analysis(payload: dict) -> None:
    """Print aggregate retrieval-analysis results.

    Case-level detail stays in the private artifact: this output
    contains counts and rates only, never evidence IDs, annotation
    content, competency text or prompts.
    """

    print(
        "Retrieval-quality analysis (development only; no model "
        "inference)"
    )
    print(
        f"Corpus size: {payload['corpus_size']} | cases: "
        f"{len(payload['case_ids'])} | primary top_k: "
        f"{payload['primary_top_k']} | sensitivity: "
        + ", ".join(
            str(value) for value in payload["sensitivity_top_k"]
        )
    )
    print(
        "Token measurement basis: "
        f"{payload['measurement']['input_tokens_basis']}"
    )

    primary = next(
        (
            entry
            for entry in payload["configurations"]
            if entry["top_k"] == payload["primary_top_k"]
        ),
        None,
    )
    if primary is not None:
        print(
            f"Per-case overview at top_k = {primary['top_k']}:"
        )
        primary_by_case = {
            case["case_id"]: next(
                (
                    entry
                    for entry in case["configurations"]
                    if entry["top_k"] == primary["top_k"]
                ),
                None,
            )
            for case in payload["cases"]
        }
        for case_id in payload["case_ids"]:
            entry = primary_by_case[case_id]
            required_recall = entry["required_recall"]
            recall_text = (
                "undefined"
                if required_recall is None
                else f"{required_recall:.3f}"
            )
            coverage = entry["complete_required_coverage"]
            coverage_text = (
                "undefined"
                if coverage is None
                else ("complete" if coverage else "incomplete")
            )
            full_tokens = next(
                case["full_context_prompt_tokens"]
                for case in payload["cases"]
                if case["case_id"] == case_id
            )
            retrieved_tokens = entry[
                "retrieved_context_prompt_tokens"
            ]
            if full_tokens is None or retrieved_tokens is None:
                token_text = "tokens unavailable"
            else:
                percent = entry["token_reduction_percent"]
                token_text = (
                    f"tokens {full_tokens} -> {retrieved_tokens} "
                    f"(-{percent:.2f}%)"
                )
            print(
                f"  {case_id}  selected {entry['retrieval']['selected_count']}  "
                f"matched {entry['retrieval']['matched_count']}  "
                f"required recall {recall_text}  "
                f"required coverage {coverage_text}  "
                f"{token_text}"
            )

    print(
        "Sensitivity grid (k1="
        f"{payload['retrieval']['k1']}, b={payload['retrieval']['b']}; "
        "macro over eligible cases, micro over documented "
        "populations):"
    )
    header = (
        "  top_k | sel mean/med | prec macro | rec macro/micro | "
        "F1 macro/micro | hit | cov R | req rec macro/micro | "
        "cov E | empty | token red mean/med %"
    )
    print(header)
    for entry in payload["configurations"]:
        selection = entry["selected_record_count"]
        token = entry["token_reduction"]

        def fmt(value, digits=3):
            return "undef" if value is None else f"{value:.{digits}f}"

        percent_mean = token["percent_mean"]
        percent_median = token["percent_median"]
        token_text = (
            "undef/undef"
            if percent_mean is None or percent_median is None
            else f"{percent_mean:.1f}/{percent_median:.1f}"
        )
        print(
            f"  {entry['top_k']:>5} | "
            f"{fmt(selection['mean'], 2)}/"
            f"{fmt(selection['median'], 2)} | "
            f"{fmt(entry['relevant_precision_macro'])} | "
            f"{fmt(entry['relevant_recall_macro'])}/"
            f"{fmt(entry['relevant_recall_micro'])} | "
            f"{fmt(entry['relevant_f1_macro'])}/"
            f"{fmt(entry['relevant_f1_micro'])} | "
            f"{fmt(entry['hit_rate'])} | "
            f"{fmt(entry['complete_relevant_coverage_rate'])} | "
            f"{fmt(entry['required_recall_macro'])}/"
            f"{fmt(entry['required_recall_micro'])} | "
            f"{fmt(entry['complete_required_coverage_rate'])} | "
            f"{entry['empty_retrieval_count']} | "
            f"{token_text}"
        )


def _cmd_retrieval_eval(args: argparse.Namespace, paths: ProjectPaths) -> int:
    if args.split != "development":
        print(
            "Retrieval analysis is development-only. The holdout "
            "split is reserved for the final comparative "
            "evaluation; holdout annotations must never inform "
            "retrieval.",
            file=sys.stderr,
        )
        return EXIT_DATA

    count_input_tokens = None
    input_tokens_basis = "unavailable"
    if paths.model_dir.is_dir():
        try:
            tokenizer = _load_tokenizer(paths.model_dir)
        except (OSError, ValueError):
            tokenizer = None
        if tokenizer is not None:
            count_input_tokens, _ = _evaluation_token_counters(
                tokenizer
            )
            input_tokens_basis = INPUT_TOKENS_BASIS

    try:
        payload = analyse_retrieval(
            paths,
            args.split,
            count_input_tokens=count_input_tokens,
            input_tokens_basis=input_tokens_basis,
        )
    except RetrievalAnalysisError as exc:
        print(
            f"Retrieval analysis error ({exc.code}): {exc.message}",
            file=sys.stderr,
        )
        return EXIT_DATA
    except EvaluationReadinessError as exc:
        print(
            f"Evaluation error (dataset_not_ready): {exc}",
            file=sys.stderr,
        )
        return EXIT_DATA
    except (OSError, ValueError, KeyError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return EXIT_DATA

    _print_retrieval_analysis(payload)

    try:
        artifact = write_retrieval_analysis(paths, payload)
    except RetrievalAnalysisError as exc:
        print(
            f"Retrieval analysis error ({exc.code}): {exc.message}",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    except OSError as exc:
        print(
            f"Failed to persist analysis artifact: {exc}",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    print(
        "Private analysis artifact (Git-ignored): "
        f"{artifact.relative_to(paths.root)}"
    )
    return EXIT_OK


def _cmd_assess(args: argparse.Namespace, paths: ProjectPaths) -> int:
    try:
        technology_scope, _ = _load_scope(paths)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return EXIT_DATA

    if technology_scope.ambiguous_context:
        print(
            "Refusing assessment: "
            f"{len(technology_scope.ambiguous_context)} unresolved "
            "ambiguous framework context record(s). Run "
            "'careerlens scope' for details.",
            file=sys.stderr,
        )
        return EXIT_DATA

    competency = next(
        (
            record
            for record in technology_scope.competencies
            if record.id == args.competency_id
        ),
        None,
    )
    if competency is None:
        excluded = any(
            record.id == args.competency_id
            for record in technology_scope.excluded_competencies
        )
        if excluded:
            print(
                f"Competency {args.competency_id} is excluded from "
                "the Technology assessment scope.",
                file=sys.stderr,
            )
        else:
            print(
                f"Unknown competency ID: {args.competency_id}",
                file=sys.stderr,
            )
        return EXIT_USAGE

    try:
        tokenizer = _load_tokenizer(paths.model_dir)
        preflight = _build_preflight(
            paths, tokenizer, technology_scope, competency
        )
    except (OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_DATA

    _print_preflight(preflight, dry_run=args.dry_run)

    if preflight.exceeds_context_limit:
        sys.stdout.flush()
        print(
            "Context budget exceeded: input tokens "
            f"{preflight.input_tokens} plus reserved output "
            f"{preflight.reserved_output_tokens} exceed the "
            f"configured context limit {preflight.context_limit}.",
            file=sys.stderr,
        )
        return EXIT_CONTEXT_LIMIT

    if args.dry_run:
        print("Dry run complete. No model weights were loaded.")
        return EXIT_OK

    return _run_assessment(
        paths, technology_scope, preflight, tokenizer
    )


def _run_assessment(
    paths: ProjectPaths,
    technology_scope,
    preflight: Preflight,
    tokenizer,
) -> int:
    now = datetime.now(timezone.utc)
    record = {
        "run_id": _new_run_id(now),
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "context_configuration": CONTEXT_CONFIGURATION,
        "competency_id": preflight.competency.id,
        "framework_context_ids": list(
            preflight.framework_context_ids
        ),
        "evidence_ids": list(preflight.evidence_ids),
        "prompt": preflight.prompt,
        "prompt_sha256": hashlib.sha256(
            preflight.prompt.encode("utf-8")
        ).hexdigest(),
        "model": _model_info(paths),
        "generation": {
            "temperature": DEFAULT_TEMPERATURE,
            "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
            "thinking": "disabled",
        },
        "input_tokens": preflight.input_tokens,
        "output_tokens": None,
        "output_tokens_basis": "unavailable",
        "model_load_seconds": None,
        "inference_seconds": None,
        "validation": None,
        "assessment": None,
        "raw_response": None,
        "failure": None,
    }

    stage = "model_load"
    try:
        load_start = perf_counter()
        model = _load_model(paths.model_dir)
        record["model_load_seconds"] = round(
            perf_counter() - load_start, 3
        )
        stage = "inference"
        inference_start = perf_counter()
        raw_response = model.respond(
            preflight.prompt,
            max_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
            temperature=DEFAULT_TEMPERATURE,
        )
        record["inference_seconds"] = round(
            perf_counter() - inference_start, 3
        )
    except Exception as exc:
        record["failure"] = {
            "stage": stage,
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        return _persist_attempt(
            paths,
            record,
            failure_exit=EXIT_FAILURE,
            failure_text=(
                f"Inference failed ({type(exc).__name__})."
            ),
        )

    record["raw_response"] = raw_response
    record["output_tokens"] = count_tokens(
        tokenizer, raw_response
    )
    record["output_tokens_basis"] = (
        "estimated: retokenised raw response text"
    )

    try:
        assessment = validate_assessment(
            raw_response,
            preflight.competency,
            technology_scope.evidence,
        )
    except AssessmentValidationError as exc:
        record["validation"] = {
            "success": False,
            "error_code": exc.code,
            "message": exc.message,
        }
        return _persist_attempt(
            paths,
            record,
            failure_exit=EXIT_VALIDATION,
            failure_text=(
                "Assessment rejected: the model response failed "
                "deterministic validation.\n"
                f"Error code: {exc.code}\n"
                "Explanation: "
                f"{_VALIDATION_EXPLANATIONS.get(exc.code, 'The response did not satisfy the assessment output contract.')}"
            ),
        )

    record["validation"] = {
        "success": True,
        "error_code": None,
        "message": None,
    }
    record["assessment"] = assessment.model_dump(mode="json")

    return _persist_attempt(
        paths,
        record,
        failure_exit=None,
        failure_text=None,
    )


def _persist_attempt(
    paths: ProjectPaths,
    record: dict,
    failure_exit: int | None,
    failure_text: str | None,
) -> int:
    """Persist one inference attempt, then report its outcome.

    Persistence failure always wins: the assessment is never reported
    as successfully completed without a stored result.
    """

    try:
        result_path = _write_result(
            paths.assessments_dir, record
        )
    except OSError:
        print(
            "Error: the assessment result could not be saved; "
            "the assessment is not reported as completed.",
            file=sys.stderr,
        )
        return EXIT_FAILURE

    saved_note = f"Result saved: {result_path}"

    if failure_exit is not None:
        sys.stdout.flush()
        print(failure_text, file=sys.stderr)
        print(saved_note, file=sys.stderr)
        return failure_exit

    assessment = Assessment.model_validate(record["assessment"])
    print(
        "Assessment structurally accepted (not necessarily "
        "factually correct)."
    )
    print(f"Competency: {assessment.competency_id}")
    print(f"Status: {assessment.status}")
    print(f"Reasoning: {assessment.reasoning}")
    cited = ", ".join(assessment.evidence_ids) or "(none)"
    print(f"Cited evidence: {cited}")
    print("Missing evidence:")
    if assessment.missing_evidence:
        for entry in assessment.missing_evidence:
            print(f"  - {entry}")
    else:
        print("  (none)")
    print(saved_note)
    return EXIT_OK


# --- Evaluation commands ---------------------------------------------


def _evaluation_error(exc: EvalExperimentError) -> int:
    if exc.code == "context_budget_exceeded":
        sys.stdout.flush()
        print(
            f"Context budget exceeded: {exc.message}",
            file=sys.stderr,
        )
        return EXIT_CONTEXT_LIMIT
    sys.stdout.flush()
    print(
        f"Evaluation error ({exc.code}): {exc.message}",
        file=sys.stderr,
    )
    return EXIT_DATA


def _print_evaluation_preflight(
    prepared: PreparedExperiment, dry_run: bool
) -> None:
    if dry_run:
        print(
            "Evaluation preflight (dry run: no model weights "
            "loaded, no experiment results created)"
        )
    else:
        print("Evaluation preflight")

    print(
        f"Experiment configuration: "
        f"{prepared.experiment_configuration}"
    )
    print(f"Split: {prepared.split}")
    print(
        f"Context configuration: "
        f"{prepared.context_configuration}"
    )
    print(f"Planned cases: {len(prepared.cases)}")
    print(
        "Framework context records: "
        f"{len(prepared.cases[0].supplied_context_ids)}"
    )
    if prepared.retrieval_config is None:
        print(
            f"Evidence records: "
            f"{len(prepared.cases[0].supplied_evidence_ids)}"
        )
    else:
        config = prepared.retrieval_config
        selected_counts = [
            len(case.supplied_evidence_ids)
            for case in prepared.cases
        ]
        print(
            f"Retrieval configuration: k1={config.k1} "
            f"b={config.b} top_k={config.top_k}"
        )
        print(
            f"Evidence records (corpus): {len(prepared.evidence)}"
        )
        print(
            "Selected evidence records (min/max): "
            f"{min(selected_counts)}/{max(selected_counts)}"
        )
    token_counts = [
        case.input_tokens for case in prepared.cases
    ]
    print(
        "Input tokens (min/max/total): "
        f"{min(token_counts)}/{max(token_counts)}/"
        f"{sum(token_counts)}"
    )
    print(
        f"Reserved output budget: {prepared.reserved_output_tokens}"
    )
    print(f"Configured context limit: {prepared.context_limit}")


def _evaluation_token_counters(tokenizer):
    def count_input_tokens(prompt: str) -> int:
        return count_tokens(
            tokenizer, format_chat_prompt(tokenizer, prompt)
        )

    def count_output_tokens(text: str) -> int:
        return count_tokens(tokenizer, text)

    return count_input_tokens, count_output_tokens


def _open_prediction_session(paths: ProjectPaths, adapter_dir: Path | None = None):
    adapter_dir = adapter_dir.resolve() if adapter_dir is not None else None
    identity = adapter_fingerprint(adapter_dir) if adapter_dir is not None else None
    base_identity = (
        base_snapshot_fingerprint(paths.model_dir)
        if adapter_dir is not None
        else None
    )

    def open_session() -> PredictionSession:
        if adapter_dir is not None:
            if adapter_fingerprint(adapter_dir) != identity:
                raise ValueError(
                    'Adapter changed before prediction session loading'
                )
            if base_snapshot_fingerprint(paths.model_dir) != base_identity:
                raise ValueError(
                    'Base changed before prediction session loading'
                )
        load_start = perf_counter()
        model = (
            _load_model(paths.model_dir)
            if adapter_dir is None
            else _load_model(paths.model_dir, adapter_dir)
        )
        load_seconds = round(perf_counter() - load_start, 3)
        if adapter_dir is not None:
            if adapter_fingerprint(adapter_dir) != identity:
                raise ValueError(
                    'Adapter changed during prediction session loading'
                )
            if base_snapshot_fingerprint(paths.model_dir) != base_identity:
                raise ValueError(
                    'Base changed during prediction session loading'
                )

        def predict(prompt: str) -> str:
            return model.respond(
                prompt,
                max_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
                temperature=DEFAULT_TEMPERATURE,
            )

        return PredictionSession(
            predict=predict,
            model_load_seconds=load_seconds,
            adapter_identity=identity,
            base_snapshot_identity=base_identity,
        )

    return open_session


INPUT_TOKENS_BASIS = (
    "tokenizer-counted formatted chat prompt (model tokenizer)"
)
OUTPUT_TOKENS_BASIS = (
    "estimated: retokenised raw response text"
)


def _cmd_evaluate(args: argparse.Namespace, paths: ProjectPaths) -> int:
    if args.resume is not None:
        if (
            args.split is not None
            or args.dry_run
            or args.configuration is not None
            or args.adapter_dir is not None
        ):
            print(
                "Error: --resume cannot be combined with --split, "
                "--configuration, --adapter-dir or --dry-run; resume uses the "
                "original manifest configuration.",
                file=sys.stderr,
            )
            return EXIT_USAGE
    elif args.split is None:
        print(
            "Error: --split (development|holdout) is required for "
            "a new evaluation experiment; there is no default "
            "benchmark run.",
            file=sys.stderr,
        )
        return EXIT_USAGE

    configuration = args.configuration or EXPERIMENT_CONFIGURATION
    retrieval_config = (
        BASE_RETRIEVAL_CONFIG
        if configuration in RETRIEVAL_CONFIGURATIONS
        else None
    )
    adapter_dir = args.adapter_dir
    if args.resume is not None:
        try:
            adapter_dir = adapter_directory_for_resume(paths, args.resume)
        except EvalExperimentError as exc:
            return _evaluation_error(exc)
        except (OSError, ValueError, KeyError) as exc:
            print(f"Adapter configuration error: {exc}", file=sys.stderr)
            return EXIT_DATA
    elif configuration in TUNED_CONFIGURATIONS:
        if args.split != 'development':
            print(
                'Tuned configurations are development-only until final '
                'holdout approval.',
                file=sys.stderr,
            )
            return EXIT_DATA
        if adapter_dir is None:
            print('Tuned configurations require --adapter-dir.', file=sys.stderr)
            return EXIT_USAGE
        try:
            adapter_fingerprint(adapter_dir)
        except (OSError, ValueError) as exc:
            print(f"Adapter configuration error: {exc}", file=sys.stderr)
            return EXIT_DATA
    elif adapter_dir is not None:
        print('Base configurations cannot use --adapter-dir.', file=sys.stderr)
        return EXIT_USAGE
    if retrieval_config is not None and args.split == "holdout":
        print(
            "Configuration B is development-only: the holdout "
            "split is reserved for the final comparative "
            "evaluation and holdout annotations must never inform "
            "retrieval.",
            file=sys.stderr,
        )
        return EXIT_DATA

    try:
        tokenizer = _load_tokenizer(paths.model_dir)
        context_limit = read_context_limit(paths.model_dir)
    except (OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return EXIT_DATA

    count_input_tokens, count_output_tokens = (
        _evaluation_token_counters(tokenizer)
    )

    if args.resume is not None:
        try:
            run_dir = resume_experiment(
                paths,
                args.resume,
                session_factory=_open_prediction_session(paths, adapter_dir),
                count_input_tokens=count_input_tokens,
                count_output_tokens=count_output_tokens,
                input_tokens_basis=INPUT_TOKENS_BASIS,
                output_tokens_basis=OUTPUT_TOKENS_BASIS,
                progress=print,
            )
        except EvalExperimentError as exc:
            return _evaluation_error(exc)
        except EvaluationReadinessError as exc:
            print(
                f"Evaluation error (dataset_not_ready): {exc}",
                file=sys.stderr,
            )
            return EXIT_DATA
        except (OSError, ValueError, KeyError) as exc:
            print(f"Data error: {exc}", file=sys.stderr)
            return EXIT_DATA
        print(f"Experiment complete: {run_dir.name}")
        print("Reports: summary.json, report.md, review_template.md")
        return EXIT_OK

    try:
        prepared = prepare_experiment(
            paths,
            args.split,
            count_input_tokens=count_input_tokens,
            context_limit=context_limit,
            retrieval_config=retrieval_config,
            adapter_dir=adapter_dir,
        )
    except EvalExperimentError as exc:
        return _evaluation_error(exc)
    except EvaluationReadinessError as exc:
        print(
            f"Evaluation error (dataset_not_ready): {exc}",
            file=sys.stderr,
        )
        return EXIT_DATA
    except (OSError, ValueError, KeyError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return EXIT_DATA

    _print_evaluation_preflight(prepared, dry_run=args.dry_run)

    if args.dry_run:
        estimate, basis = estimate_runtime_seconds(
            paths, len(prepared.cases)
        )
        if estimate is None:
            print(f"Estimated runtime: unavailable ({basis})")
        else:
            print(f"Estimated runtime: {estimate:.0f}s — {basis}")
        print(
            "Dry run complete. No model weights were loaded and "
            "no experiment results were created."
        )
        return EXIT_OK

    try:
        run_dir = run_experiment(
            paths,
            prepared,
            session_factory=_open_prediction_session(paths, adapter_dir),
            count_output_tokens=count_output_tokens,
            input_tokens_basis=INPUT_TOKENS_BASIS,
            output_tokens_basis=OUTPUT_TOKENS_BASIS,
            progress=print,
        )
    except EvalExperimentError as exc:
        return _evaluation_error(exc)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return EXIT_FAILURE

    print(f"Experiment complete: {run_dir.name}")
    print("Reports: summary.json, report.md, review_template.md")
    return EXIT_OK


def _cmd_eval_report(
    args: argparse.Namespace, paths: ProjectPaths
) -> int:
    try:
        summary = write_reports(paths, args.run_id)
    except EvalExperimentError as exc:
        return _evaluation_error(exc)
    except EvaluationReadinessError as exc:
        print(
            f"Evaluation error (dataset_not_ready): {exc}",
            file=sys.stderr,
        )
        return EXIT_DATA
    except (OSError, ValueError, KeyError) as exc:
        print(f"Data error: {exc}", file=sys.stderr)
        return EXIT_DATA

    execution = summary["execution"]
    completion = summary["completion"]
    print(f"Evaluation report: {summary['run_id']}")
    print(f"State: {completion['state']}")
    print(
        f"Planned cases: {execution['planned_count']}; "
        f"completed: {execution['completed_count']}; "
        f"pending: {execution['pending_count']}"
    )
    print(
        f"Valid responses: {execution['valid_count']}; "
        f"invalid: {execution['invalid_count']}; "
        f"inference failures: "
        f"{execution['inference_failure_count']}"
    )
    classification = summary["classification"]
    accuracy = classification["end_to_end_accuracy"]
    accuracy_text = (
        "null (undefined)" if accuracy is None else f"{accuracy:.3f}"
    )
    print(f"End-to-end classification accuracy: {accuracy_text}")
    print("Reports written: summary.json, report.md, review_template.md")
    return EXIT_OK


# --- Argument parsing -------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="careerlens",
        description=(
            "Local evidence-based competency assessment "
            "experiments."
        ),
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True
    )

    list_parser = subparsers.add_parser(
        "list",
        help="List applicable Technology-scope competencies.",
    )
    list_parser.add_argument(
        "--level",
        choices=get_args(CareerLevel),
        help="Only show competencies at this career level.",
    )
    list_parser.add_argument(
        "--pillar",
        choices=get_args(
            Competency.model_fields["pillar"].annotation
        ),
        help="Only show competencies in this pillar.",
    )

    subparsers.add_parser(
        "scope",
        help="Show the Technology assessment scope summary.",
    )

    assess_parser = subparsers.add_parser(
        "assess",
        help="Assess one competency against supplied evidence.",
    )
    assess_parser.add_argument(
        "competency_id",
        help="Target competency ID (see 'careerlens list').",
    )
    assess_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run the complete preflight (token measurement and "
            "context budget check) without loading model weights "
            "or generating a response."
        ),
    )

    retrieve_parser = subparsers.add_parser(
        "retrieve",
        help=(
            "Inspect deterministic evidence retrieval for one "
            "competency without loading model weights."
        ),
    )
    retrieve_parser.add_argument(
        "competency_id",
        help="Target competency ID (see 'careerlens list').",
    )
    retrieve_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=(
            "Maximum number of evidence records to select "
            f"(default: {DEFAULT_TOP_K})."
        ),
    )
    retrieve_parser.add_argument(
        "--k1",
        type=float,
        default=DEFAULT_K1,
        help=(
            "BM25 term-frequency saturation parameter "
            f"(default: {DEFAULT_K1})."
        ),
    )
    retrieve_parser.add_argument(
        "--b",
        type=float,
        default=DEFAULT_B,
        help=(
            "BM25 length normalisation parameter "
            f"(default: {DEFAULT_B})."
        ),
    )

    retrieval_eval_parser = subparsers.add_parser(
        "retrieval-eval",
        help=(
            "Development-only retrieval-quality analysis and "
            "top-k sensitivity without model inference."
        ),
    )
    retrieval_eval_parser.add_argument(
        "--split",
        choices=("development", "holdout"),
        required=True,
        help=(
            "Case split to analyse. Only 'development' is "
            "permitted; holdout analysis is reserved for the final "
            "comparative evaluation and holdout annotations must "
            "never inform retrieval. Retrieval parameters are "
            "fixed to the frozen configuration (primary top_k "
            f"{PRIMARY_TOP_K}, k1 {DEFAULT_K1}, b {DEFAULT_B}) and "
            "the approved sensitivity grid ("
            + ", ".join(
                str(value) for value in SENSITIVITY_TOP_K
            )
            + ")."
        ),
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help=(
            "Run an evaluation experiment on an approved case "
            "split."
        ),
    )
    evaluate_parser.add_argument(
        "--split",
        choices=("development", "holdout"),
        help=(
            "Case split to execute. Required for new experiments; "
            "there is no default benchmark run."
        ),
    )
    evaluate_parser.add_argument(
        "--configuration",
        choices=(
            EXPERIMENT_CONFIGURATION,
            RETRIEVAL_EXPERIMENT_CONFIGURATION,
            TUNED_EXPERIMENT_CONFIGURATION,
            TUNED_RETRIEVAL_EXPERIMENT_CONFIGURATION,
        ),
        default=None,
        help=(
            "Experiment configuration for a new experiment "
            "(default: "
            f"{EXPERIMENT_CONFIGURATION}). "
            f"{RETRIEVAL_EXPERIMENT_CONFIGURATION} runs the frozen "
            "Configuration B retrieval experiment with exactly the "
            f"protocol parameters (k1 {BASE_RETRIEVAL_CONFIG.k1}, "
            f"b {BASE_RETRIEVAL_CONFIG.b}, "
            f"top_k {BASE_RETRIEVAL_CONFIG.top_k}); those "
            "parameters are fixed and cannot be changed here. "
            "Cannot be combined with --resume."
        ),
    )
    evaluate_parser.add_argument(
        '--adapter-dir',
        type=Path,
        help=(
            'Local LoRA directory, required only for '
            'tuned-full/tuned-retrieval. Restored from the manifest on '
            'resume.'
        ),
    )
    evaluate_parser.add_argument(
        "--resume",
        metavar="RUN_ID",
        help=(
            "Resume an existing experiment using its original "
            "manifest configuration."
        ),
    )
    evaluate_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Validate evaluation readiness, case selection, token "
            "counts and context budgets without loading model "
            "weights or creating experiment results."
        ),
    )

    report_parser = subparsers.add_parser(
        "eval-report",
        help=(
            "Reconstruct evaluation metrics and reports from "
            "persisted case outcomes without inference."
        ),
    )
    report_parser.add_argument(
        "run_id",
        help="Experiment run ID (results/evaluations/<run_id>).",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    paths: ProjectPaths | None = None,
) -> int:
    parser = _build_parser()

    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else EXIT_USAGE

    paths = paths or default_project_paths()

    try:
        if args.command == "list":
            return _cmd_list(args, paths)
        if args.command == "scope":
            return _cmd_scope(args, paths)
        if args.command == "retrieve":
            return _cmd_retrieve(args, paths)
        if args.command == "retrieval-eval":
            return _cmd_retrieval_eval(args, paths)
        if args.command == "evaluate":
            return _cmd_evaluate(args, paths)
        if args.command == "eval-report":
            return _cmd_eval_report(args, paths)
        return _cmd_assess(args, paths)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED
    except Exception as exc:
        print(
            f"Unexpected error ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return EXIT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
