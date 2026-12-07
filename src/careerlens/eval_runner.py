"""Deterministic evaluation runner for CareerLens experiments.

The runner executes approved evaluation cases against a prediction
callable, validates each returned response, persists every case
outcome immediately, and computes metrics from persisted outcomes
plus the verified reference dataset.

Leakage prevention is structural: prompts are built only from the
assessment instructions, the target competency, the applicable
framework context and the career evidence. The prediction callable
receives only the prompt string. Reference annotations are read only
after prediction execution, when metrics are computed.

Configurations A/B retain their original full/retrieval paths. Explicit local
LoRA adapters enable development-only C/D (``tuned-full``/``tuned-retrieval``)
with identical prompt/generation/validation rules and separate byte-level
adapter/base provenance. Final holdout approval is still required. Programmatic
session factories are trusted prediction seams: callers must bind the declared
adapter to their model; the CLI performs that wiring and verifies identity.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import uuid
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import ValidationError

import careerlens.assessment as assessment_module
import careerlens.retrieval as retrieval_module
from careerlens.adapter import adapter_fingerprint, base_snapshot_fingerprint
from careerlens.assessment import (
    ASSESSMENT_INSTRUCTIONS,
    build_assessment_prompt,
)
from careerlens.evaluation import (
    EvaluationDataset,
    EvaluationSplit,
    check_evaluation_readiness,
    load_evaluation_dataset,
)
from careerlens.inference import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
)
from careerlens.metrics import (
    PREDICTION_COLUMNS,
    STATUS_ORDER,
    ZERO_DIVISION_CONVENTION,
    CaseInput,
    classification_metrics,
    directional_error_metrics,
    evidence_metrics,
    execution_metrics,
    performance_metrics,
)
from careerlens.project import (
    CONTEXT_CONFIGURATION,
    ProjectPaths,
    format_validation_errors,
    load_technology_scope,
    model_info,
)
from careerlens.retrieval import BM25Index, RetrievalConfig
from careerlens.schemas import Assessment, CareerEvidence, Competency
from careerlens.validation import (
    VALIDATION_ERROR_CODES,
    AssessmentValidationError,
    validate_assessment,
)


EXPERIMENT_CONFIGURATION = "base-full"
RETRIEVAL_EXPERIMENT_CONFIGURATION = "base-retrieval"
TUNED_EXPERIMENT_CONFIGURATION = "tuned-full"
TUNED_RETRIEVAL_EXPERIMENT_CONFIGURATION = "tuned-retrieval"
TUNED_CONFIGURATIONS = (
    TUNED_EXPERIMENT_CONFIGURATION,
    TUNED_RETRIEVAL_EXPERIMENT_CONFIGURATION,
)
RETRIEVAL_CONFIGURATIONS = (
    RETRIEVAL_EXPERIMENT_CONFIGURATION,
    TUNED_RETRIEVAL_EXPERIMENT_CONFIGURATION,
)
CONTEXT_CONFIGURATION_RETRIEVAL = "retrieval"
MANIFEST_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = 1
LOCK_FILENAME = ".lock"
MAX_FAILURE_MESSAGE_CHARS = 200

RETRIEVAL_ALGORITHM = "bm25-positive-idf"

#: Frozen Configuration B retrieval parameters (commit 14 protocol).
#: The primary retrieval experiment always executes with exactly
#: these values; changing them requires a new frozen protocol and
#: explicit owner approval.
BASE_RETRIEVAL_CONFIG = RetrievalConfig(k1=1.5, b=0.75, top_k=7)

PredictFn = Callable[[str], str]


class EvalExperimentError(ValueError):
    """Raised when an experiment cannot start, resume or report.

    ``code`` is a stable machine-readable identifier; ``message`` is
    a fixed human-readable explanation that never embeds raw model
    output or confidential dataset content.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _fail(code: str, message: str) -> None:
    raise EvalExperimentError(code=code, message=message)


def _adapter_identity(directory: Path) -> dict:
    try:
        return adapter_fingerprint(directory)
    except (OSError, ValueError):
        _fail(
            "adapter_unavailable",
            "The local adapter is missing, symlinked or invalid",
        )


def _base_identity(paths: ProjectPaths) -> str:
    try:
        return base_snapshot_fingerprint(paths.model_dir)
    except (OSError, ValueError):
        _fail(
            "base_unavailable",
            "The local base model snapshot is missing, symlinked or invalid",
        )


@dataclass(frozen=True)
class PredictionSession:
    """One model execution session.

    ``predict`` receives only the formatted assessment prompt and
    returns the raw model response. ``model_load_seconds`` is the
    measured model loading duration, or None when loading is not
    applicable (for example with fake prediction callables).
    """

    predict: PredictFn
    model_load_seconds: float | None = None
    adapter_identity: dict | None = None
    base_snapshot_identity: str | None = None


def _verify_session_adapter(prepared, session):
    if prepared.adapter_dir is not None:
        if session.base_snapshot_identity != prepared.base_snapshot_identity:
            _fail(
                'base_session_mismatch',
                'Prediction session does not attest the prepared base '
                'snapshot',
            )
        if session.adapter_identity != prepared.adapter_identity:
            _fail(
                'adapter_session_mismatch',
                'Prediction session does not attest the prepared adapter '
                'identity',
            )
    elif session.adapter_identity is not None:
        _fail(
            'unexpected_adapter',
            'Base prediction session unexpectedly attests an adapter',
        )


SessionFactory = Callable[[], PredictionSession]


@dataclass(frozen=True)
class PreparedCase:
    """One case prepared for inference.

    Deliberately contains no reference annotation fields: the
    prediction seam cannot receive expected answers. ``evidence``
    holds exactly the evidence records supplied in the prompt (the
    full Technology-scoped set for Configuration A, the per-case
    retrieval selection for Configuration B) and is what response
    validation checks citations against. ``retrieval`` carries the
    reproducible retrieval trace (full-precision scores and order)
    for retrieval-based runs and is ``None`` for Configuration A.
    """

    case_id: str
    competency_id: str
    competency: Competency
    prompt: str
    prompt_sha256: str
    input_tokens: int
    supplied_context_ids: tuple[str, ...]
    supplied_evidence_ids: tuple[str, ...]
    evidence: tuple[CareerEvidence, ...]
    retrieval: dict | None = None
    retrieval_seconds: float | None = None


@dataclass(frozen=True)
class PreparedExperiment:
    split: EvaluationSplit
    cases: tuple[PreparedCase, ...]
    evidence: tuple[CareerEvidence, ...]
    context_limit: int
    reserved_output_tokens: int
    experiment_configuration: str = EXPERIMENT_CONFIGURATION
    context_configuration: str = CONTEXT_CONFIGURATION
    retrieval_config: RetrievalConfig | None = None
    adapter_dir: Path | None = None
    adapter_identity: dict | None = None
    base_snapshot_identity: str | None = None

    @property
    def exceeds_context_limit(self) -> bool:
        return any(
            case.input_tokens + self.reserved_output_tokens
            > self.context_limit
            for case in self.cases
        )


# --- Time and hashing helpers ----------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _canonical_sha256(payload: Any) -> str:
    return sha256_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )


def _new_run_id(now: datetime) -> str:
    return (
        f"evaluation-{now.strftime('%Y%m%dT%H%M%SZ')}"
        f"-{uuid.uuid4().hex[:8]}"
    )


# --- Input loading and preparation -----------------------------------


def _load_dataset(
    paths: ProjectPaths,
    competencies: Sequence[Competency],
    evidence: Sequence[CareerEvidence],
) -> EvaluationDataset:
    try:
        dataset = load_evaluation_dataset(
            paths.evaluation_file, competencies, evidence
        )
    except ValidationError as exc:
        raise ValueError(
            f"Invalid evaluation dataset in "
            f"{paths.evaluation_file.name}: "
            f"{format_validation_errors(exc)}"
        ) from None
    check_evaluation_readiness(dataset)
    return dataset


def prepare_experiment(
    paths: ProjectPaths,
    split: EvaluationSplit,
    *,
    count_input_tokens: Callable[[str], int],
    context_limit: int,
    retrieval_config: RetrievalConfig | None = None,
    adapter_dir: Path | None = None,
) -> PreparedExperiment:
    """Steps 1-5: validate, select, order, load and preflight.

    Validates the approved evaluation dataset, selects the explicitly
    requested split in deterministic case-ID order, loads and validates
    the assessment inputs, and verifies per-case context budgets. No
    model weights are loaded here and nothing is written to disk.

    When ``retrieval_config`` is None (the default) every case is
    prepared with the full Technology-scoped evidence set exactly as
    before (Configuration A). When it is set, career evidence is
    selected per case by the deterministic BM25 retriever: only the
    selected records enter prompt construction and response
    validation, and the full retrieval trace is recorded for
    reproducibility. Retrieval-based experiments are development-only.
    """

    if adapter_dir is not None and split != "development":
        _fail(
            'adapter_split_not_permitted',
            'Adapter research is development-only until final holdout '
            'approval',
        )
    if (
        adapter_dir is not None
        and retrieval_config is not None
        and retrieval_config != BASE_RETRIEVAL_CONFIG
    ):
        _fail(
            'retrieval_configuration_mismatch',
            'Tuned retrieval requires the frozen Configuration B parameters',
        )
    adapter_identity = (
        _adapter_identity(adapter_dir) if adapter_dir is not None else None
    )

    if retrieval_config is not None and split != "development":
        _fail(
            "retrieval_split_not_permitted",
            "retrieval-based experiments are development-only; the "
            "holdout split is reserved for the final comparative "
            "evaluation and holdout annotations must never inform "
            "retrieval",
        )

    technology_scope, _ = load_technology_scope(paths)
    if technology_scope.ambiguous_context:
        _fail(
            "ambiguous_context",
            f"{len(technology_scope.ambiguous_context)} unresolved "
            "ambiguous framework context record(s); refusing "
            "evaluation execution",
        )

    dataset = _load_dataset(
        paths,
        technology_scope.competencies
        + technology_scope.excluded_competencies,
        technology_scope.evidence,
    )

    selected = sorted(
        (case for case in dataset.cases if case.split == split),
        key=lambda case: case.id,
    )
    if not selected:
        _fail(
            "empty_split",
            f"No evaluation cases in split {split!r}",
        )

    competency_by_id = {
        record.id: record for record in technology_scope.competencies
    }
    supplied_context_ids = tuple(
        record.id for record in technology_scope.context
    )
    corpus_evidence_ids = tuple(
        record.id for record in technology_scope.evidence
    )
    index = (
        BM25Index(technology_scope.evidence)
        if retrieval_config is not None
        else None
    )

    prepared_cases: list[PreparedCase] = []
    for case in selected:
        competency = competency_by_id.get(case.competency_id)
        if competency is None:
            _fail(
                "excluded_competency_reference",
                f"Case {case.id!r} targets competency "
                f"{case.competency_id!r}, which is not in the "
                "Technology assessment scope",
            )
        if retrieval_config is None:
            case_evidence = tuple(technology_scope.evidence)
            supplied_evidence_ids = corpus_evidence_ids
            retrieval_metadata = None
            retrieval_seconds = None
        else:
            started = perf_counter()
            result = index.search(
                competency.requirement, config=retrieval_config
            )
            retrieval_seconds = round(
                perf_counter() - started, 6
            )
            case_evidence = result.records
            supplied_evidence_ids = tuple(
                item.evidence_id for item in result.selected
            )
            retrieval_metadata = result.metadata()
        prompt = build_assessment_prompt(
            competency,
            list(case_evidence),
            technology_scope.context,
        )
        input_tokens = count_input_tokens(prompt)
        if input_tokens + DEFAULT_MAX_OUTPUT_TOKENS > context_limit:
            _fail(
                "context_budget_exceeded",
                f"Case {case.id!r}: input tokens {input_tokens} plus "
                f"reserved output {DEFAULT_MAX_OUTPUT_TOKENS} exceed "
                f"the configured context limit {context_limit}",
            )
        prepared_cases.append(
            PreparedCase(
                case_id=case.id,
                competency_id=case.competency_id,
                competency=competency,
                prompt=prompt,
                prompt_sha256=sha256_text(prompt),
                input_tokens=input_tokens,
                supplied_context_ids=supplied_context_ids,
                supplied_evidence_ids=supplied_evidence_ids,
                evidence=case_evidence,
                retrieval=retrieval_metadata,
                retrieval_seconds=retrieval_seconds,
            )
        )

    retrieval = retrieval_config is not None
    if adapter_dir is not None:
        experiment_configuration = (
            TUNED_RETRIEVAL_EXPERIMENT_CONFIGURATION
            if retrieval
            else TUNED_EXPERIMENT_CONFIGURATION
        )
    else:
        experiment_configuration = (
            RETRIEVAL_EXPERIMENT_CONFIGURATION
            if retrieval
            else EXPERIMENT_CONFIGURATION
        )

    return PreparedExperiment(
        split=split,
        cases=tuple(prepared_cases),
        evidence=tuple(technology_scope.evidence),
        context_limit=context_limit,
        reserved_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
        experiment_configuration=experiment_configuration,
        context_configuration=(
            CONTEXT_CONFIGURATION_RETRIEVAL
            if retrieval
            else CONTEXT_CONFIGURATION
        ),
        retrieval_config=retrieval_config,
        adapter_dir=adapter_dir.resolve() if adapter_dir is not None else None,
        adapter_identity=adapter_identity,
        base_snapshot_identity=(
            _base_identity(paths) if adapter_dir is not None else None
        ),
    )


# --- Fingerprints and manifest ---------------------------------------


def _generation_settings() -> dict:
    return {
        "temperature": DEFAULT_TEMPERATURE,
        "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
        "thinking": "disabled",
    }


def _prompt_fingerprints() -> dict:
    schema_json = json.dumps(
        Assessment.model_json_schema(),
        ensure_ascii=False,
        indent=2,
    )
    return {
        "assessment_instructions_sha256": sha256_text(
            ASSESSMENT_INSTRUCTIONS
        ),
        "assessment_output_schema_sha256": sha256_text(schema_json),
        "prompt_builder_source_sha256": _sha256_file(
            Path(assessment_module.__file__)
        ),
    }


def _model_configuration_fingerprints(
    paths: ProjectPaths, context_limit: int
) -> dict:
    return {
        "max_position_embeddings": context_limit,
        "config_sha256": _sha256_file(
            paths.model_dir / "config.json"
        ),
        "tokenizer_config_sha256": _sha256_file(
            paths.model_dir / "tokenizer_config.json"
        ),
        "model_index_sha256": _sha256_file(
            paths.model_dir / "model.safetensors.index.json"
        ),
    }


def _retrieval_fingerprints(
    retrieval_config: RetrievalConfig,
) -> dict:
    return {
        "algorithm": RETRIEVAL_ALGORITHM,
        "k1": retrieval_config.k1,
        "b": retrieval_config.b,
        "top_k": retrieval_config.top_k,
        "retrieval_source_sha256": _sha256_file(
            Path(retrieval_module.__file__)
        ),
    }


def _input_fingerprints(
    paths: ProjectPaths,
    prepared: PreparedExperiment,
    technology_scope,
) -> dict:
    context_records = [
        record.model_dump(mode="json")
        for record in technology_scope.context
    ]
    fingerprints = {
        "evaluation_dataset_sha256": _sha256_file(
            paths.evaluation_file
        ),
        "career_evidence_sha256": _sha256_file(paths.evidence_file),
        "framework": {
            "competencies_sha256": _sha256_file(
                paths.competencies_file
            ),
            "competencies_review_sha256": _sha256_file(
                paths.context_files[0]
            ),
            "framework_guidance_sha256": _sha256_file(
                paths.context_files[1]
            ),
            "context_scope_sha256": _sha256_file(
                paths.context_scope_file
            ),
            "framework_context_combined_sha256": _canonical_sha256(
                context_records
            ),
        },
        "prompt": _prompt_fingerprints(),
        "model_configuration": _model_configuration_fingerprints(
            paths, prepared.context_limit
        ),
    }
    if prepared.adapter_dir is not None:
        identity = _adapter_identity(prepared.adapter_dir)
        if identity != prepared.adapter_identity:
            _fail('adapter_fingerprint_mismatch',
                  'Adapter changed after experiment preparation')
        fingerprints['adapter'] = identity
        base_identity = _base_identity(paths)
        if base_identity != prepared.base_snapshot_identity:
            _fail('base_fingerprint_mismatch',
                  'Base snapshot changed after experiment preparation')
        fingerprints['base_snapshot_sha256'] = base_identity
    if prepared.retrieval_config is not None:
        fingerprints["retrieval"] = _retrieval_fingerprints(
            prepared.retrieval_config
        )
    return fingerprints


def _git_info(root: Path) -> dict:
    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    working_tree = None if status is None else (
        "dirty" if status else "clean"
    )
    return {"commit": commit, "working_tree": working_tree}


def _environment_info() -> dict:
    dependencies = {}
    for name in ("pydantic", "mlx-lm", "mlx", "huggingface-hub"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    return {
        "python": platform.python_version(),
        "dependencies": dependencies,
    }


def _create_manifest(
    paths: ProjectPaths, prepared: PreparedExperiment
) -> Path:
    """Create a new experiment directory and manifest.

    An existing experiment is never overwritten: the run directory is
    created exclusively and a duplicate run ID is refused.
    """

    technology_scope, _ = load_technology_scope(paths)
    run_id = _new_run_id(datetime.now(timezone.utc))
    run_dir = paths.evaluations_dir / run_id
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        _fail(
            "experiment_exists",
            f"Experiment directory {run_id} already exists; "
            "refusing to overwrite it",
        )
    (run_dir / "cases").mkdir()

    manifest = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at_utc": _utc_now(),
        "experiment_configuration": prepared.experiment_configuration,
        "split": prepared.split,
        "case_ids": [case.case_id for case in prepared.cases],
        "model": model_info(paths),
        "model_configuration": _model_configuration_fingerprints(
            paths, prepared.context_limit
        ),
        "generation": _generation_settings(),
        "context_configuration": {
            "name": prepared.context_configuration,
            "reserved_output_tokens": prepared.reserved_output_tokens,
            "framework_context_ids": list(
                prepared.cases[0].supplied_context_ids
            ),
            "evidence_ids": (
                list(prepared.cases[0].supplied_evidence_ids)
                if prepared.retrieval_config is None
                else [record.id for record in prepared.evidence]
            ),
        },
        "input_fingerprints": _input_fingerprints(
            paths, prepared, technology_scope
        ),
        "git": _git_info(paths.root),
        "environment": _environment_info(),
        "state": "created",
        "execution_sessions": [],
    }
    if prepared.adapter_dir is not None:
        manifest['adapter'] = {
            'directory': str(prepared.adapter_dir),
            'fingerprints': prepared.adapter_identity,
        }
    if prepared.retrieval_config is not None:
        manifest["retrieval"] = {
            **_retrieval_fingerprints(prepared.retrieval_config),
            "query_construction": (
                "target competency requirement text only"
            ),
            "ranking": (
                "descending score; ties broken by ascending "
                "evidence ID; zero-score records excluded"
            ),
            "empty_result_policy": (
                "explicit empty result; the full evidence corpus "
                "is never a fallback"
            ),
            "corpus_size": len(prepared.evidence),
            "cases": [
                {
                    "case_id": case.case_id,
                    "retrieval_seconds": case.retrieval_seconds,
                    "result": case.retrieval,
                }
                for case in prepared.cases
            ],
        }
    _write_json_exclusive(run_dir / "manifest.json", manifest)
    return run_dir


def _write_json_exclusive(path: Path, payload: dict) -> None:
    tmp_path = path.parent / (
        f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        with tmp_path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _read_manifest(run_dir: Path) -> dict:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        _fail(
            "missing_manifest",
            f"No manifest in experiment directory {run_dir.name}",
        )
    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        _fail(
            "invalid_manifest",
            f"Manifest of experiment {run_dir.name} is not valid "
            "JSON",
        )
    if not isinstance(manifest, dict):
        _fail(
            "invalid_manifest",
            f"Manifest of experiment {run_dir.name} is not a JSON "
            "object",
        )
    if (
        manifest.get("manifest_schema_version")
        != MANIFEST_SCHEMA_VERSION
    ):
        _fail(
            "invalid_manifest",
            f"Manifest of experiment {run_dir.name} has an "
            "unsupported schema version",
        )
    if manifest.get("run_id") != run_dir.name:
        _fail(
            "invalid_manifest",
            f"Manifest run_id does not match directory "
            f"{run_dir.name}",
        )
    return manifest


def _update_manifest(run_dir: Path, updates: dict) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = _read_manifest(run_dir)
    manifest.update(updates)
    tmp_path = run_dir / (
        f".manifest.{uuid.uuid4().hex[:8]}.tmp"
    )
    with tmp_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, manifest_path)


# --- Concurrency lock ------------------------------------------------


@contextmanager
def _experiment_lock(run_dir: Path):
    """Minimal local concurrency protection for one experiment.

    The lock file is created exclusively and removed on exit. A
    crashed session can leave a stale lock behind; it must be removed
    manually before the experiment can run again (documented crash
    recovery limitation).
    """

    lock_path = run_dir / LOCK_FILENAME
    payload = json.dumps(
        {"pid": os.getpid(), "acquired_at_utc": _utc_now()}
    )
    try:
        fd = os.open(
            lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY
        )
    except FileExistsError:
        _fail(
            "concurrent_execution",
            f"Experiment {run_dir.name} already has an active "
            "execution session (lock file present); refusing "
            "concurrent execution",
        )
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    try:
        yield
    finally:
        lock_path.unlink(missing_ok=True)


# --- Case result persistence -----------------------------------------


def _sanitise_failure_message(message: str) -> str:
    collapsed = " ".join(message.split())
    return collapsed[:MAX_FAILURE_MESSAGE_CHARS]


def _case_record(
    run_dir: Path,
    prepared_case: PreparedCase,
    *,
    session_id: str,
    experiment_configuration: str,
    outcome: str,
    raw_response: str | None,
    assessment: dict | None,
    validation: dict | None,
    failure: dict | None,
    inference_seconds: float | None,
    output_tokens: int | None,
    output_tokens_basis: str,
    input_tokens_basis: str,
) -> dict:
    record = {
        "run_id": run_dir.name,
        "case_id": prepared_case.case_id,
        "competency_id": prepared_case.competency_id,
        "completed_at_utc": _utc_now(),
        "session_id": session_id,
        "experiment_configuration": experiment_configuration,
        "outcome": outcome,
        "raw_response": raw_response,
        "assessment": assessment,
        "validation": validation,
        "failure": failure,
        "prompt": prepared_case.prompt,
        "prompt_sha256": prepared_case.prompt_sha256,
        "input_tokens": prepared_case.input_tokens,
        "input_tokens_basis": input_tokens_basis,
        "output_tokens": output_tokens,
        "output_tokens_basis": output_tokens_basis,
        "inference_seconds": inference_seconds,
        "supplied_evidence_ids": list(
            prepared_case.supplied_evidence_ids
        ),
        "supplied_context_ids": list(
            prepared_case.supplied_context_ids
        ),
        "generation": _generation_settings(),
    }
    if prepared_case.retrieval is not None:
        # Retrieval-based runs record the reproducible retrieval
        # trace and its measured search time. Configuration A
        # records keep their original structure unchanged.
        record["retrieval"] = prepared_case.retrieval
        record["retrieval_seconds"] = prepared_case.retrieval_seconds
    return record


def _write_case_result(run_dir: Path, record: dict) -> Path:
    """Write one case outcome atomically without overwriting.

    Uses the established safe persistence pattern: write a temporary
    file, then link it into place. An existing completed case result
    is never overwritten; the write fails instead.
    """

    cases_dir = run_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    case_id = record["case_id"]
    final_path = cases_dir / f"{case_id}.json"
    tmp_path = cases_dir / (
        f".{case_id}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        with tmp_path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp_path, final_path)
    except FileExistsError:
        raise EvalExperimentError(
            "case_result_exists",
            f"Case result {case_id} already exists; completed "
            "outcomes are never overwritten",
        ) from None
    finally:
        tmp_path.unlink(missing_ok=True)
    return final_path


def _verify_case_record(
    record: Any,
    *,
    run_id: str,
    case_id: str,
    retrieval_expected: bool = False,
) -> None:
    """Verify the integrity of one persisted case outcome.

    ``retrieval_expected`` marks runs whose manifest records a
    retrieval configuration: their case outcomes must carry the
    retrieval trace, and the trace must agree with the supplied
    evidence IDs and their rank order.
    """

    def corrupt(reason: str) -> None:
        _fail(
            "corrupt_case_result",
            f"Case result {case_id} failed integrity verification: "
            f"{reason}",
        )

    if not isinstance(record, dict):
        corrupt("not a JSON object")
    if record.get("run_id") != run_id:
        corrupt("run_id mismatch")
    if record.get("case_id") != case_id:
        corrupt("case_id mismatch")
    if not isinstance(record.get("prompt"), str):
        corrupt("missing prompt")
    if record.get("prompt_sha256") != sha256_text(
        record["prompt"]
    ):
        corrupt("prompt hash mismatch")
    if not isinstance(record.get("completed_at_utc"), str):
        corrupt("missing completion timestamp")
    if not isinstance(record.get("input_tokens"), int):
        corrupt("missing input token count")
    if not isinstance(record.get("supplied_evidence_ids"), list):
        corrupt("missing supplied evidence IDs")
    if not isinstance(record.get("supplied_context_ids"), list):
        corrupt("missing supplied context IDs")

    retrieval = record.get("retrieval")
    if retrieval is not None:
        if not retrieval_expected:
            corrupt("retrieval trace in a non-retrieval experiment")
        if not isinstance(retrieval, dict):
            corrupt("malformed retrieval trace")
        ranked = retrieval.get("ranked")
        if not isinstance(ranked, list) or any(
            not isinstance(item, dict)
            or not isinstance(item.get("evidence_id"), str)
            for item in ranked
        ):
            corrupt("malformed retrieval ranking")
        elif record["supplied_evidence_ids"] != [
            item["evidence_id"] for item in ranked
        ]:
            corrupt(
                "retrieval ranking does not match the supplied "
                "evidence IDs"
            )
        seconds = record.get("retrieval_seconds")
        if seconds is not None and not isinstance(
            seconds, (int, float)
        ):
            corrupt("malformed retrieval duration")
    elif retrieval_expected:
        corrupt("retrieval experiment without a retrieval trace")

    outcome = record.get("outcome")
    if outcome == "valid":
        if not isinstance(record.get("raw_response"), str):
            corrupt("valid outcome without raw response")
        if not isinstance(record.get("assessment"), dict):
            corrupt("valid outcome without assessment")
        try:
            Assessment.model_validate(
                record["assessment"], strict=True
            )
        except ValidationError:
            corrupt("assessment does not match the schema")
    elif outcome == "invalid_response":
        if not isinstance(record.get("raw_response"), str):
            corrupt("invalid outcome without raw response")
        validation = record.get("validation")
        if not isinstance(validation, dict):
            corrupt("invalid outcome without validation details")
        if validation.get("error_code") not in VALIDATION_ERROR_CODES:
            corrupt("unknown validation error code")
    elif outcome == "inference_failure":
        if record.get("raw_response") is not None:
            corrupt("failure outcome carries a raw response")
        failure = record.get("failure")
        if not isinstance(failure, dict) or not failure.get(
            "error_type"
        ):
            corrupt("failure outcome without failure details")
    else:
        corrupt(f"unknown outcome {outcome!r}")


def _load_case_records(
    run_dir: Path, manifest: dict
) -> dict[str, dict]:
    """Load and verify all persisted case outcomes of an experiment."""

    run_id = manifest["run_id"]
    planned = list(manifest["case_ids"])
    cases_dir = run_dir / "cases"
    records: dict[str, dict] = {}
    if not cases_dir.is_dir():
        return records
    for path in sorted(cases_dir.glob("*.json")):
        case_id = path.stem
        if case_id not in planned:
            _fail(
                "unexpected_case_result",
                f"Case result {case_id} is not part of the planned "
                f"selection of experiment {run_id}",
            )
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _fail(
                "corrupt_case_result",
                f"Case result {case_id} is not valid JSON",
            )
        _verify_case_record(
            record,
            run_id=run_id,
            case_id=case_id,
            retrieval_expected=manifest.get("retrieval") is not None,
        )
        records[case_id] = record
    return records


# --- Execution sessions ----------------------------------------------


@dataclass
class _SessionHandle:
    session_id: str
    perf_start: float


def _start_session(run_dir: Path) -> _SessionHandle:
    session_id = uuid.uuid4().hex[:8]
    _update_manifest(
        run_dir,
        {
            "state": "in_progress",
            "execution_sessions": _read_manifest(run_dir)[
                "execution_sessions"
            ]
            + [
                {
                    "session_id": session_id,
                    "started_at_utc": _utc_now(),
                    "finished_at_utc": None,
                    "status": "in_progress",
                    "model_load_seconds": None,
                    "cases_attempted": 0,
                    "cases_completed": 0,
                    "wall_seconds": None,
                }
            ],
        },
    )
    return _SessionHandle(
        session_id=session_id, perf_start=perf_counter()
    )


def _update_session(
    run_dir: Path, session_id: str, updates: dict
) -> None:
    manifest = _read_manifest(run_dir)
    sessions = manifest["execution_sessions"]
    for session in sessions:
        if session["session_id"] == session_id:
            session.update(updates)
    _update_manifest(run_dir, {"execution_sessions": sessions})


def _finish_session(
    run_dir: Path,
    handle: _SessionHandle,
    status: str,
    *,
    target_case_ids: Sequence[str],
    cases_attempted: int,
) -> None:
    completed = sum(
        1
        for case_id in target_case_ids
        if (run_dir / "cases" / f"{case_id}.json").is_file()
    )
    _update_session(
        run_dir,
        handle.session_id,
        {
            "finished_at_utc": _utc_now(),
            "status": status,
            "cases_attempted": cases_attempted,
            "cases_completed": completed,
            "wall_seconds": round(
                perf_counter() - handle.perf_start, 3
            ),
        },
    )
    manifest = _read_manifest(run_dir)
    all_completed = all(
        (run_dir / "cases" / f"{case_id}.json").is_file()
        for case_id in manifest["case_ids"]
    )
    if all_completed:
        state = "completed"
    elif status == "interrupted":
        state = "interrupted"
    else:
        state = "in_progress"
    _update_manifest(run_dir, {"state": state})


def _execute_cases(
    run_dir: Path,
    prepared: PreparedExperiment,
    case_ids: Sequence[str],
    *,
    session_id: str,
    predict: PredictFn,
    count_output_tokens: Callable[[str], int],
    input_tokens_basis: str,
    output_tokens_basis: str,
    progress: Callable[[str], None] | None,
    attempt_log: list[str],
) -> None:
    """Execute each requested case exactly once and persist outcomes.

    No retry and no repair: a rejected response is persisted as a
    completed ``invalid_response`` outcome and an exception from
    prediction is persisted as a completed ``inference_failure``
    outcome. Both remain visible in aggregate metrics.
    """

    prepared_by_id = {
        case.case_id: case for case in prepared.cases
    }
    total = len(case_ids)

    for index, case_id in enumerate(case_ids, start=1):
        prepared_case = prepared_by_id[case_id]
        attempt_log.append(case_id)

        started = perf_counter()
        try:
            raw_response = predict(prepared_case.prompt)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            inference_seconds = round(
                perf_counter() - started, 3
            )
            record = _case_record(
                run_dir,
                prepared_case,
                session_id=session_id,
                experiment_configuration=(
                    prepared.experiment_configuration
                ),
                outcome="inference_failure",
                raw_response=None,
                assessment=None,
                validation=None,
                failure={
                    "stage": "inference",
                    "error_type": type(exc).__name__,
                    "message": _sanitise_failure_message(
                        str(exc)
                    ),
                },
                inference_seconds=inference_seconds,
                output_tokens=None,
                output_tokens_basis="unavailable",
                input_tokens_basis=input_tokens_basis,
            )
            _write_case_result(run_dir, record)
            if progress is not None:
                progress(
                    f"[{index}/{total}] {case_id} — "
                    f"inference_failure — {type(exc).__name__}"
                )
            continue

        inference_seconds = round(perf_counter() - started, 3)
        output_tokens = count_output_tokens(raw_response)

        try:
            assessment = validate_assessment(
                raw_response,
                prepared_case.competency,
                prepared_case.evidence,
            )
        except AssessmentValidationError as exc:
            record = _case_record(
                run_dir,
                prepared_case,
                session_id=session_id,
                experiment_configuration=(
                    prepared.experiment_configuration
                ),
                outcome="invalid_response",
                raw_response=raw_response,
                assessment=None,
                validation={
                    "error_code": exc.code,
                    "message": exc.message,
                },
                failure=None,
                inference_seconds=inference_seconds,
                output_tokens=output_tokens,
                output_tokens_basis=output_tokens_basis,
                input_tokens_basis=input_tokens_basis,
            )
            _write_case_result(run_dir, record)
            if progress is not None:
                progress(
                    f"[{index}/{total}] {case_id} — "
                    f"invalid_response — {exc.code}"
                )
            continue

        record = _case_record(
            run_dir,
            prepared_case,
            session_id=session_id,
            experiment_configuration=prepared.experiment_configuration,
            outcome="valid",
            raw_response=raw_response,
            assessment=assessment.model_dump(mode="json"),
            validation={"error_code": None, "message": None},
            failure=None,
            inference_seconds=inference_seconds,
            output_tokens=output_tokens,
            output_tokens_basis=output_tokens_basis,
            input_tokens_basis=input_tokens_basis,
        )
        _write_case_result(run_dir, record)
        if progress is not None:
            progress(
                f"[{index}/{total}] {case_id} — valid — "
                f"{inference_seconds:.1f}s"
            )


# --- Experiment lifecycle --------------------------------------------


def run_experiment(
    paths: ProjectPaths,
    prepared: PreparedExperiment,
    *,
    session_factory: SessionFactory,
    count_output_tokens: Callable[[str], int],
    input_tokens_basis: str,
    output_tokens_basis: str,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Create and execute a new experiment (steps 6-12).

    The prediction session is opened exactly once per execution
    session. Every case is executed exactly once and its outcome is
    persisted immediately. Interruption is recorded as an interrupted
    session and the experiment remains resumable. Retrieval-based
    experiments are development-only.
    """

    if prepared.experiment_configuration in TUNED_CONFIGURATIONS:
        if prepared.split != 'development':
            _fail(
                'adapter_split_not_permitted',
                'Adapter research is development-only until final holdout '
                'approval',
            )
        if prepared.adapter_dir is None:
            _fail(
                'missing_adapter',
                'Tuned experiments require an explicit local adapter',
            )
        retrieval = prepared.retrieval_config is not None
        expected = (
            TUNED_RETRIEVAL_EXPERIMENT_CONFIGURATION
            if retrieval
            else TUNED_EXPERIMENT_CONFIGURATION
        )
        if retrieval and prepared.retrieval_config != BASE_RETRIEVAL_CONFIG:
            _fail(
                'retrieval_configuration_mismatch',
                'Tuned retrieval requires the frozen Configuration B '
                'parameters',
            )
        if prepared.experiment_configuration != expected:
            _fail(
                'invalid_configuration',
                'Tuned configuration and context selection disagree',
            )
        if _adapter_identity(prepared.adapter_dir) != prepared.adapter_identity:
            _fail(
                'adapter_fingerprint_mismatch',
                'Adapter changed after experiment preparation',
            )
        if _base_identity(paths) != prepared.base_snapshot_identity:
            _fail(
                'base_fingerprint_mismatch',
                'Base snapshot changed after experiment preparation',
            )
    elif prepared.adapter_dir is not None:
        _fail(
            'unexpected_adapter',
            'Base configurations cannot use an adapter',
        )

    if (
        prepared.retrieval_config is not None
        and prepared.split != "development"
    ):
        _fail(
            "retrieval_split_not_permitted",
            "retrieval-based experiments are development-only; the "
            "holdout split is reserved for the final comparative "
            "evaluation",
        )

    run_dir = _create_manifest(paths, prepared)
    target_ids = [case.case_id for case in prepared.cases]
    attempt_log: list[str] = []

    with _experiment_lock(run_dir):
        handle = _start_session(run_dir)
        try:
            session = session_factory()
            _verify_session_adapter(prepared, session)
            _update_session(
                run_dir,
                handle.session_id,
                {"model_load_seconds": session.model_load_seconds},
            )
            _execute_cases(
                run_dir,
                prepared,
                target_ids,
                session_id=handle.session_id,
                predict=session.predict,
                count_output_tokens=count_output_tokens,
                input_tokens_basis=input_tokens_basis,
                output_tokens_basis=output_tokens_basis,
                progress=progress,
                attempt_log=attempt_log,
            )
        except KeyboardInterrupt:
            _finish_session(
                run_dir,
                handle,
                "interrupted",
                target_case_ids=target_ids,
                cases_attempted=len(attempt_log),
            )
            raise
        except BaseException:
            _finish_session(
                run_dir,
                handle,
                "failed",
                target_case_ids=target_ids,
                cases_attempted=len(attempt_log),
            )
            raise
        else:
            _finish_session(
                run_dir,
                handle,
                "completed",
                target_case_ids=target_ids,
                cases_attempted=len(attempt_log),
            )

    write_reports(paths, run_dir.name)
    return run_dir


def _verify_input_fingerprints(
    paths: ProjectPaths,
    prepared: PreparedExperiment,
    manifest: dict,
) -> None:
    technology_scope, _ = load_technology_scope(paths)
    current = _input_fingerprints(
        paths, prepared, technology_scope
    )
    recorded = manifest.get("input_fingerprints")

    def differences(
        left: dict, right: dict, prefix: str
    ) -> list[str]:
        keys: list[str] = []
        for key in sorted(set(left) | set(right)):
            name = f"{prefix}{key}"
            left_value = left.get(key)
            right_value = right.get(key)
            if isinstance(left_value, dict) and isinstance(
                right_value, dict
            ):
                keys.extend(
                    differences(left_value, right_value, f"{name}.")
                )
            elif left_value != right_value:
                keys.append(name)
        return keys

    if not isinstance(recorded, dict):
        _fail(
            "input_fingerprint_mismatch",
            "Manifest has no input fingerprints to verify",
        )
    changed = differences(recorded, current, "")
    if changed:
        _fail(
            "input_fingerprint_mismatch",
            "Material experimental inputs changed since this "
            f"experiment was created: {', '.join(changed)}",
        )

    # Retrieval-based experiments additionally verify the recorded
    # retrieval configuration and every per-case retrieval result
    # (selection, order and full-precision scores).
    recorded_retrieval = manifest.get("retrieval")
    if prepared.retrieval_config is None:
        if recorded_retrieval is not None:
            _fail(
                "retrieval_result_mismatch",
                "Manifest records a retrieval trace but the "
                "experiment was prepared without retrieval",
            )
        return
    if not isinstance(recorded_retrieval, dict):
        _fail(
            "retrieval_configuration_mismatch",
            "Manifest has no retrieval configuration to verify",
        )
    config = prepared.retrieval_config
    if (
        recorded_retrieval.get("k1") != config.k1
        or recorded_retrieval.get("b") != config.b
        or recorded_retrieval.get("top_k") != config.top_k
    ):
        _fail(
            "retrieval_configuration_mismatch",
            "Retrieval parameters differ from the manifest "
            "configuration; resume uses the original manifest "
            "configuration",
        )
    recorded_cases = {
        entry.get("case_id"): entry
        for entry in recorded_retrieval.get("cases", [])
        if isinstance(entry, dict)
    }
    for case in prepared.cases:
        entry = recorded_cases.get(case.case_id)
        if entry is None or entry.get("result") != case.retrieval:
            _fail(
                "retrieval_result_mismatch",
                f"Retrieval result of case {case.case_id!r} differs "
                "from the recorded manifest retrieval trace; "
                "refusing to mix experiments",
            )


def adapter_directory_for_resume(paths: ProjectPaths, run_id: str) -> Path | None:
    manifest = _read_manifest(paths.evaluations_dir / run_id)
    configuration = manifest.get('experiment_configuration')
    block = manifest.get('adapter')
    if configuration not in TUNED_CONFIGURATIONS:
        if block is not None:
            _fail(
                'invalid_manifest',
                'Base configuration unexpectedly records an adapter',
            )
        return None
    if manifest.get('split') != 'development':
        _fail(
            'adapter_split_not_permitted',
            'Adapter research is development-only until final holdout '
            'approval',
        )
    if not isinstance(block, dict) or not isinstance(
        block.get('directory'), str
    ):
        _fail(
            'invalid_manifest',
            'Tuned experiment has no local adapter provenance',
        )
    directory = Path(block['directory'])
    if _adapter_identity(directory) != block.get('fingerprints'):
        _fail(
            'adapter_fingerprint_mismatch',
            'Adapter content changed since the experiment was created',
        )
    return directory


def resume_experiment(
    paths: ProjectPaths,
    run_id: str,
    *,
    session_factory: SessionFactory,
    count_input_tokens: Callable[[str], int],
    count_output_tokens: Callable[[str], int],
    input_tokens_basis: str,
    output_tokens_basis: str,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Resume an interrupted or incomplete experiment.

    The original manifest configuration is restored: case selection,
    ordering and generation settings come from the manifest, and all
    material input fingerprints are verified before any execution.
    Completed cases are skipped regardless of outcome; they are never
    silently rerun. Only cases without a persisted outcome are
    executed.
    """

    run_dir = paths.evaluations_dir / run_id
    manifest = _read_manifest(run_dir)

    if manifest.get("generation") != _generation_settings():
        _fail(
            "generation_settings_mismatch",
            f"Generation settings differ from experiment {run_id}; "
            "resume uses the original manifest configuration",
        )

    experiment_configuration = manifest.get(
        "experiment_configuration"
    )
    if experiment_configuration not in (
        EXPERIMENT_CONFIGURATION,
        RETRIEVAL_EXPERIMENT_CONFIGURATION,
        *TUNED_CONFIGURATIONS,
    ):
        _fail(
            "invalid_manifest",
            f"Manifest of experiment {run_id} has no known "
            "experiment configuration",
        )
    retrieval_block = manifest.get("retrieval")
    retrieval_config: RetrievalConfig | None = None
    if retrieval_block is not None:
        if experiment_configuration not in RETRIEVAL_CONFIGURATIONS:
            _fail(
                "invalid_manifest",
                f"Manifest of experiment {run_id} records a "
                "retrieval trace without a retrieval experiment "
                "configuration",
            )
        try:
            retrieval_config = RetrievalConfig(
                k1=retrieval_block["k1"],
                b=retrieval_block["b"],
                top_k=retrieval_block["top_k"],
            )
        except (KeyError, TypeError, ValueError):
            _fail(
                "invalid_manifest",
                f"Manifest of experiment {run_id} has no valid "
                "retrieval configuration",
            )
    elif experiment_configuration in RETRIEVAL_CONFIGURATIONS:
        _fail(
            "invalid_manifest",
            f"Manifest of experiment {run_id} lacks the retrieval "
            "configuration of a retrieval experiment",
        )

    split = manifest.get("split")
    if split not in ("development", "holdout"):
        _fail(
            "invalid_manifest",
            f"Manifest of experiment {run_id} has no valid split",
        )

    adapter_dir = adapter_directory_for_resume(paths, run_id)
    prepared = prepare_experiment(
        paths,
        split,
        count_input_tokens=count_input_tokens,
        context_limit=manifest["model_configuration"][
            "max_position_embeddings"
        ],
        retrieval_config=retrieval_config,
        adapter_dir=adapter_dir,
    )
    planned_ids = list(manifest["case_ids"])
    prepared_ids = [case.case_id for case in prepared.cases]
    if prepared_ids != planned_ids:
        _fail(
            "case_selection_mismatch",
            f"Prepared case selection of experiment {run_id} does "
            "not match the manifest case selection",
        )

    _verify_input_fingerprints(paths, prepared, manifest)

    with _experiment_lock(run_dir):
        records = _load_case_records(run_dir, manifest)
        prepared_by_id = {
            case.case_id: case for case in prepared.cases
        }
        for case_id, record in records.items():
            if record["prompt_sha256"] != prepared_by_id[
                case_id
            ].prompt_sha256:
                _fail(
                    "prompt_fingerprint_mismatch",
                    f"Case result {case_id} was produced from a "
                    "different prompt than the current inputs "
                    "produce; refusing to mix experiments",
                )

        remaining = [
            case_id
            for case_id in planned_ids
            if case_id not in records
        ]

        if remaining:
            handle = _start_session(run_dir)
            attempt_log: list[str] = []
            try:
                session = session_factory()
                _verify_session_adapter(prepared, session)
                _update_session(
                    run_dir,
                    handle.session_id,
                    {
                        "model_load_seconds": (
                            session.model_load_seconds
                        )
                    },
                )
                _execute_cases(
                    run_dir,
                    prepared,
                    remaining,
                    session_id=handle.session_id,
                    predict=session.predict,
                    count_output_tokens=count_output_tokens,
                    input_tokens_basis=input_tokens_basis,
                    output_tokens_basis=output_tokens_basis,
                    progress=progress,
                    attempt_log=attempt_log,
                )
            except KeyboardInterrupt:
                _finish_session(
                    run_dir,
                    handle,
                    "interrupted",
                    target_case_ids=planned_ids,
                    cases_attempted=len(attempt_log),
                )
                raise
            except BaseException:
                _finish_session(
                    run_dir,
                    handle,
                    "failed",
                    target_case_ids=planned_ids,
                    cases_attempted=len(attempt_log),
                )
                raise
            else:
                _finish_session(
                    run_dir,
                    handle,
                    "completed",
                    target_case_ids=planned_ids,
                    cases_attempted=len(attempt_log),
                )

    write_reports(paths, run_id)
    return run_dir


# --- Metrics assembly and reports ------------------------------------


def _metric_inputs(
    manifest: dict,
    records: dict[str, dict],
    dataset: EvaluationDataset,
    competency_by_id: dict[str, Competency],
) -> list[CaseInput]:
    case_by_id = {case.id: case for case in dataset.cases}
    inputs: list[CaseInput] = []
    for case_id in manifest["case_ids"]:
        record = records.get(case_id)
        if record is None:
            continue
        reference = case_by_id[case_id]
        competency = competency_by_id[record["competency_id"]]
        assessment = record.get("assessment")
        validation = record.get("validation") or {}
        inputs.append(
            CaseInput(
                case_id=case_id,
                level=competency.level,
                pillar=competency.pillar,
                reference_status=reference.expected_status,
                outcome=record["outcome"],
                predicted_status=(
                    assessment["status"] if assessment else None
                ),
                expected_evidence_ids=frozenset(
                    reference.expected_evidence_ids
                ),
                acceptable_evidence_ids=frozenset(
                    reference.acceptable_evidence_ids
                ),
                predicted_evidence_ids=frozenset(
                    assessment["evidence_ids"]
                    if assessment
                    else []
                ),
                validation_error_code=validation.get("error_code"),
                inference_seconds=record.get("inference_seconds"),
                input_tokens=record.get("input_tokens"),
                output_tokens=record.get("output_tokens"),
            )
        )
    return inputs


def _subgroup_summary(
    inputs: Sequence[CaseInput],
    planned_count: int,
) -> dict:
    classification = classification_metrics(inputs)
    directional = directional_error_metrics(inputs)
    evidence = evidence_metrics(inputs)
    return {
        "planned_count": planned_count,
        "completed_count": classification.completed_count,
        "valid_count": classification.valid_classified_count,
        "correct_count": classification.correct_count,
        "end_to_end_accuracy": classification.end_to_end_accuracy,
        "macro_f1_valid_only": classification.macro_f1_valid_only,
        "over_assessment_count": (
            directional.over_assessment_count
        ),
        "under_assessment_count": (
            directional.under_assessment_count
        ),
        "macro_strict_f1": evidence.macro_strict_f1,
    }


LIMITATION_NOTES = (
    "Single-profile benchmark: all cases annotate one career "
    "profile, so results do not generalise across profiles.",
    "Small samples: every subgroup percentage is reported with its "
    "counts and must not be over-interpreted.",
    "Automatic metrics check structure and set overlap only; "
    "semantic quality requires the manual review template.",
    "Invalid responses and inference failures are completed "
    "experimental outcomes scored as unsuccessful assessments; they "
    "are never repaired or retried.",
    "Evaluation annotations are reference data only and never enter "
    "model prompts, retrieval inputs or training sources.",
)


def _basis_label(bases: set[str]) -> str:
    """One honest label for the recorded token measurement bases."""

    if not bases:
        return "unavailable"
    if len(bases) == 1:
        return next(iter(bases))
    return "mixed: multiple measurement bases recorded"


def write_reports(
    paths: ProjectPaths, run_id: str
) -> dict:
    """Reconstruct metrics and reports from persisted case outcomes.

    No inference is performed. Metrics are computed from the verified
    case results and the verified reference dataset; a dataset whose
    fingerprint differs from the manifest is refused. Reports are
    reproducible: rerunning this function on the same persisted
    outcomes produces the same metrics.
    """

    run_dir = paths.evaluations_dir / run_id
    manifest = _read_manifest(run_dir)
    records = _load_case_records(run_dir, manifest)

    technology_scope, _ = load_technology_scope(paths)
    dataset = _load_dataset(
        paths,
        technology_scope.competencies
        + technology_scope.excluded_competencies,
        technology_scope.evidence,
    )
    expected_dataset_sha = manifest.get("input_fingerprints", {}).get(
        "evaluation_dataset_sha256"
    )
    actual_dataset_sha = _sha256_file(paths.evaluation_file)
    if expected_dataset_sha != actual_dataset_sha:
        _fail(
            "dataset_fingerprint_mismatch",
            "The evaluation dataset fingerprint differs from the "
            f"manifest of experiment {run_id}; refusing to score "
            "against a different reference dataset",
        )

    competency_by_id = {
        record.id: record
        for record in technology_scope.competencies
    }
    case_by_id = {case.id: case for case in dataset.cases}
    for case_id in manifest["case_ids"]:
        if case_id not in case_by_id:
            _fail(
                "case_selection_mismatch",
                f"Case {case_id} from experiment {run_id} is not in "
                "the verified reference dataset",
            )

    inputs = _metric_inputs(
        manifest, records, dataset, competency_by_id
    )

    execution = execution_metrics(inputs, manifest["case_ids"])
    classification = classification_metrics(inputs)
    directional = directional_error_metrics(inputs)
    evidence = evidence_metrics(inputs)

    sessions = manifest.get("execution_sessions", [])
    load_times = tuple(
        session["model_load_seconds"]
        for session in sessions
        if session.get("model_load_seconds") is not None
    )
    wall_times = [
        session["wall_seconds"]
        for session in sessions
        if session.get("wall_seconds") is not None
    ]
    wall_clock = sum(wall_times) if wall_times else None
    input_bases = {
        record.get("input_tokens_basis")
        for record in records.values()
        if record.get("input_tokens_basis")
    }
    output_bases = {
        record.get("output_tokens_basis")
        for record in records.values()
        if record.get("output_tokens") is not None
        and record.get("output_tokens_basis")
    }
    performance = performance_metrics(
        inputs,
        model_load_seconds=load_times,
        wall_clock_seconds=wall_clock,
        input_tokens_basis=_basis_label(input_bases),
        output_tokens_basis=_basis_label(output_bases),
    )

    by_level: dict[str, dict] = {}
    by_pillar: dict[str, dict] = {}
    for attribute, target in (("level", by_level), ("pillar", by_pillar)):
        groups: dict[str, list[CaseInput]] = {}
        planned_groups: dict[str, int] = {}
        for case_id in manifest["case_ids"]:
            competency = competency_by_id[
                case_by_id[case_id].competency_id
            ]
            key = getattr(competency, attribute)
            planned_groups[key] = planned_groups.get(key, 0) + 1
        for item in inputs:
            groups.setdefault(getattr(item, attribute), []).append(
                item
            )
        for key in sorted(groups):
            target[key] = _subgroup_summary(
                groups[key], planned_groups.get(key, 0)
            )

    per_case = []
    evidence_by_id = {
        item.case_id: item for item in evidence.per_case
    }
    for case_id in manifest["case_ids"]:
        record = records.get(case_id)
        reference = case_by_id[case_id]
        competency = competency_by_id[reference.competency_id]
        if record is None:
            per_case.append(
                {
                    "case_id": case_id,
                    "competency_id": reference.competency_id,
                    "level": competency.level,
                    "pillar": competency.pillar,
                    "outcome": "pending",
                    "reference_status": reference.expected_status,
                    "predicted_status": None,
                    "validation_error_code": None,
                    "inference_seconds": None,
                    "prompt_sha256": None,
                    "evidence": None,
                }
            )
            continue
        assessment = record.get("assessment")
        case_evidence = evidence_by_id.get(case_id)
        per_case.append(
            {
                "case_id": case_id,
                "competency_id": record["competency_id"],
                "level": competency.level,
                "pillar": competency.pillar,
                "outcome": record["outcome"],
                "reference_status": reference.expected_status,
                "predicted_status": (
                    assessment["status"] if assessment else None
                ),
                "validation_error_code": (
                    record.get("validation") or {}
                ).get("error_code"),
                "inference_seconds": record.get(
                    "inference_seconds"
                ),
                "prompt_sha256": record["prompt_sha256"],
                "evidence": (
                    asdict(case_evidence)
                    if case_evidence is not None
                    else None
                ),
            }
        )

    state = (
        "complete"
        if execution.pending_count == 0
        else "provisional"
    )
    limitations = list(LIMITATION_NOTES)
    if state == "provisional":
        limitations.insert(
            0,
            "Provisional: "
            f"{execution.pending_count} of "
            f"{execution.planned_count} planned cases have no "
            "completed outcome; all metrics use completed-case "
            "denominators that are reported explicitly.",
        )

    summary = {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "run_id": run_id,
        "generated_at_utc": _utc_now(),
        "experiment_configuration": manifest[
            "experiment_configuration"
        ],
        "split": manifest["split"],
        "completion": {
            "state": state,
            "planned_count": execution.planned_count,
            "completed_count": execution.completed_count,
            "pending_count": execution.pending_count,
            "unfinished_case_ids": list(
                execution.unfinished_case_ids
            ),
            "manifest_state": manifest.get("state"),
        },
        "model": manifest["model"],
        "fingerprints": manifest["input_fingerprints"],
        "execution": asdict(execution),
        "classification": {
            **{
                key: value
                for key, value in asdict(classification).items()
                if key != "confusion_matrix"
            },
            "confusion_matrix": classification.confusion_matrix,
            "confusion_matrix_columns": list(PREDICTION_COLUMNS),
        },
        "directional_errors": asdict(directional),
        "evidence": asdict(evidence),
        "performance": asdict(performance),
        "per_case": per_case,
        "breakdowns": {"by_level": by_level, "by_pillar": by_pillar},
        "conventions": {
            "zero_division": ZERO_DIVISION_CONVENTION,
            "percentile_method": performance.percentile_method,
            "status_order": list(STATUS_ORDER),
            "ordinal_order": "insufficient_evidence < "
            "partially_supported < supported",
            "strict_evidence_f1_both_empty": 1.0,
            "end_to_end_unsuccessful_outcomes": (
                "invalid responses and inference failures count "
                "as unsuccessful assessments and contribute false "
                "negatives to their true reference class; they are "
                "never treated as predictions of "
                "insufficient_evidence"
            ),
        },
        "limitations": limitations,
    }

    _write_json_atomic(run_dir / "summary.json", summary)
    (run_dir / "report.md").write_text(
        _render_report(summary, manifest),
        encoding="utf-8",
    )
    (run_dir / "review_template.md").write_text(
        _render_review_template(summary),
        encoding="utf-8",
    )
    return summary


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp_path = path.parent / (
        f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    )
    with tmp_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


# --- Report rendering ------------------------------------------------


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "null (undefined)"
    return f"{value:.{digits}f}"


def _fmt_count_rate(count: int, rate: float | None) -> str:
    return f"{count} (rate {_fmt(rate)})"


def _render_report(summary: dict, manifest: dict) -> str:
    execution = summary["execution"]
    classification = summary["classification"]
    directional = summary["directional_errors"]
    evidence = summary["evidence"]
    performance = summary["performance"]
    completion = summary["completion"]

    lines: list[str] = []
    lines.append(f"# Evaluation report — {summary['run_id']}")
    lines.append("")
    lines.append(
        f"Generated: {summary['generated_at_utc']} "
        f"(report schema {summary['report_schema_version']})"
    )
    if completion["state"] == "provisional":
        lines.append("")
        lines.append(
            "**PROVISIONAL — this experiment is incomplete: "
            f"{completion['completed_count']} of "
            f"{completion['planned_count']} planned cases have "
            "completed outcomes. All metrics below use "
            "completed-case denominators, reported explicitly.**"
        )
    else:
        lines.append("")
        lines.append(
            "**COMPLETE — all planned cases have completed "
            "outcomes.**"
        )

    lines.append("")
    lines.append("## Experiment configuration")
    lines.append("")
    lines.append(f"- Run ID: {summary['run_id']}")
    lines.append(
        f"- Configuration: {summary['experiment_configuration']}"
    )
    lines.append(f"- Split: {summary['split']}")
    lines.append(f"- Created: {manifest['created_at_utc']}")
    lines.append(
        f"- Manifest state: {completion['manifest_state']}"
    )
    model = summary["model"]
    lines.append(
        f"- Model: {model['identifier']} "
        f"(revision {model['revision'] or 'unavailable'})"
    )
    lines.append(
        f"- Generation: temperature "
        f"{manifest['generation']['temperature']}, max output "
        f"tokens {manifest['generation']['max_output_tokens']}, "
        f"thinking {manifest['generation']['thinking']}"
    )
    lines.append(
        f"- Context configuration: "
        f"{manifest['context_configuration']['name']}"
    )

    lines.append("")
    lines.append("## Fingerprints")
    lines.append("")
    fingerprints = summary["fingerprints"]
    lines.append("| Input | SHA-256 |")
    lines.append("|---|---|")
    lines.append(
        f"| Evaluation dataset | "
        f"{fingerprints['evaluation_dataset_sha256']} |"
    )
    lines.append(
        f"| Career evidence | "
        f"{fingerprints['career_evidence_sha256']} |"
    )
    for key, value in sorted(fingerprints["framework"].items()):
        lines.append(f"| {key} | {value} |")
    for key, value in sorted(fingerprints["prompt"].items()):
        lines.append(f"| {key} | {value} |")
    for key, value in sorted(
        fingerprints["model_configuration"].items()
    ):
        lines.append(f"| model {key} | {value} |")

    lines.append("")
    lines.append("## Execution and validation metrics")
    lines.append("")
    lines.append(f"- Planned cases: {execution['planned_count']}")
    lines.append(f"- Completed cases: {execution['completed_count']}")
    lines.append(f"- Pending cases: {execution['pending_count']}")
    if completion["unfinished_case_ids"]:
        lines.append(
            "- Pending case IDs: "
            + ", ".join(completion["unfinished_case_ids"])
        )
    lines.append(
        f"- Inference successes (responses returned): "
        f"{execution['inference_success_count']}"
    )
    lines.append(
        f"- Inference failures: "
        f"{execution['inference_failure_count']}"
    )
    lines.append(f"- Valid responses: {execution['valid_count']}")
    lines.append(
        f"- Invalid responses: {execution['invalid_count']}"
    )
    lines.append(
        f"- Validation pass rate among returned responses: "
        f"{_fmt(execution['validation_pass_rate'])} "
        f"(n={execution['validation_pass_rate_denominator']})"
    )
    lines.append(
        f"- End-to-end valid-response coverage: "
        f"{_fmt(execution['valid_coverage_of_completed'])} "
        f"(n={execution['valid_coverage_denominator']})"
    )
    if execution["validation_error_counts"]:
        lines.append("- Validation error counts:")
        for code, count in execution[
            "validation_error_counts"
        ].items():
            lines.append(f"  - {code}: {count}")
    for key, note in execution["notes"].items():
        lines.append(f"- {key}: {note}")

    lines.append("")
    lines.append("## Classification metrics")
    lines.append("")
    lines.append(
        f"- Completed cases: {classification['completed_count']}"
    )
    lines.append(
        "- Valid classified responses: "
        f"{classification['valid_classified_count']}"
    )
    lines.append(
        f"- Correct classifications: "
        f"{classification['correct_count']}"
    )
    lines.append(
        "- Incorrect valid classifications: "
        f"{classification['incorrect_valid_count']}"
    )
    lines.append(
        f"- Valid-only accuracy: "
        f"{_fmt(classification['valid_only_accuracy'])}"
    )
    lines.append(
        f"- End-to-end accuracy: "
        f"{_fmt(classification['end_to_end_accuracy'])}"
    )
    lines.append(
        f"- Macro F1 (valid-only): "
        f"{_fmt(classification['macro_f1_valid_only'])} "
        f"(included classes: "
        f"{', '.join(classification['macro_f1_valid_only_included']) or 'none'}; "
        f"excluded classes: "
        f"{', '.join(classification['macro_f1_valid_only_excluded']) or 'none'})"
    )
    lines.append(
        f"- Macro F1 (end-to-end): "
        f"{_fmt(classification['macro_f1_end_to_end'])} "
        f"(included classes: "
        f"{', '.join(classification['macro_f1_end_to_end_included']) or 'none'}; "
        f"excluded classes: "
        f"{', '.join(classification['macro_f1_end_to_end_excluded']) or 'none'})"
    )
    lines.append(
        f"- Micro F1 (valid-only): "
        f"{_fmt(classification['micro_f1_valid_only'])}"
    )
    lines.append(
        f"- Micro F1 (end-to-end): "
        f"{_fmt(classification['micro_f1_end_to_end'])}"
    )
    if classification["zero_reference_support_classes"]:
        lines.append(
            "- Classes with zero reference support among completed "
            "cases (excluded from end-to-end macro averaging; their "
            "F1 is 0 when predicted and null when never predicted): "
            + ", ".join(
                classification["zero_reference_support_classes"]
            )
        )

    lines.append("")
    lines.append("### Per-class metrics (valid-only)")
    lines.append("")
    lines.append(
        "| Status | Ref support | Predicted | TP | FP | FN "
        "| Precision | Recall | F1 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for status, stats in classification["valid_only"].items():
        lines.append(
            f"| {status} | {stats['reference_support']} | "
            f"{stats['predicted_support']} | "
            f"{stats['true_positives']} | "
            f"{stats['false_positives']} | "
            f"{stats['false_negatives']} | "
            f"{_fmt(stats['precision'])} | "
            f"{_fmt(stats['recall'])} | {_fmt(stats['f1'])} |"
        )

    lines.append("")
    lines.append("### Per-class metrics (end-to-end)")
    lines.append("")
    lines.append(
        "| Status | Ref support | Predicted | TP | FP | FN "
        "| Precision | Recall | F1 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for status, stats in classification["end_to_end"].items():
        lines.append(
            f"| {status} | {stats['reference_support']} | "
            f"{stats['predicted_support']} | "
            f"{stats['true_positives']} | "
            f"{stats['false_positives']} | "
            f"{stats['false_negatives']} | "
            f"{_fmt(stats['precision'])} | "
            f"{_fmt(stats['recall'])} | {_fmt(stats['f1'])} |"
        )

    lines.append("")
    lines.append("### Confusion matrix")
    lines.append("")
    columns = classification["confusion_matrix_columns"]
    lines.append(
        "| Reference \\ Prediction | " + " | ".join(columns) + " |"
    )
    lines.append(
        "|---|" + "---|" * len(columns)
    )
    for status, row in classification["confusion_matrix"].items():
        lines.append(
            f"| {status} | "
            + " | ".join(str(row[column]) for column in columns)
            + " |"
        )
    lines.append("")
    lines.append(
        "Rows are reference classes; columns are predicted classes "
        "with separate columns for invalid responses and inference "
        "failures (never counted as predictions of "
        "insufficient_evidence)."
    )

    lines.append("")
    lines.append("## Directional error analysis")
    lines.append("")
    lines.append(
        f"- Denominator (valid classified responses): "
        f"{directional['denominator']}"
    )
    lines.append(
        f"- Correct: {directional['correct_count']}"
    )
    lines.append(
        "- Over-assessment: "
        f"{_fmt_count_rate(directional['over_assessment_count'], directional['over_assessment_rate'])}"
    )
    lines.append(
        "- Under-assessment: "
        f"{_fmt_count_rate(directional['under_assessment_count'], directional['under_assessment_rate'])}"
    )
    lines.append(
        "- Severe over-assessment (insufficient_evidence predicted "
        f"as supported): "
        f"{directional['severe_over_assessment_count']}"
    )
    lines.append(
        "- Severe under-assessment (supported predicted as "
        f"insufficient_evidence): "
        f"{directional['severe_under_assessment_count']}"
    )
    lines.append(
        "Ordinal order: insufficient_evidence < "
        "partially_supported < supported. No numerical competency "
        "scores are assigned."
    )

    lines.append("")
    lines.append("## Evidence selection metrics")
    lines.append("")
    lines.append(
        f"- Evidence-scored cases (valid assessments): "
        f"{evidence['scored_cases']}"
    )
    lines.append(
        f"- Completed cases: {evidence['completed_count']} "
        f"(excluded: {evidence['excluded_invalid_count']} invalid, "
        f"{evidence['excluded_inference_failure_count']} inference "
        "failures)"
    )
    lines.append(
        f"- Evidence-scoring coverage of completed cases: "
        f"{_fmt(evidence['coverage_of_completed'])}"
    )
    lines.append("")
    lines.append("| Metric | Macro | Eligible | Micro |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| Relevance precision | "
        f"{_fmt(evidence['macro_relevance_precision'])} | "
        f"{evidence['macro_relevance_precision_eligible']} | "
        f"{_fmt(evidence['micro_relevance_precision'])} |"
    )
    lines.append(
        f"| Essential recall | "
        f"{_fmt(evidence['macro_essential_recall'])} | "
        f"{evidence['macro_essential_recall_eligible']} | "
        f"{_fmt(evidence['micro_essential_recall'])} |"
    )
    lines.append(
        f"| Strict precision | "
        f"{_fmt(evidence['macro_strict_precision'])} | "
        f"{evidence['macro_strict_precision_eligible']} | "
        f"{_fmt(evidence['micro_strict_precision'])} |"
    )
    lines.append(
        f"| Strict recall | "
        f"{_fmt(evidence['macro_strict_recall'])} | "
        f"{evidence['macro_strict_recall_eligible']} | "
        f"{_fmt(evidence['micro_strict_recall'])} |"
    )
    lines.append(
        f"| Strict F1 | "
        f"{_fmt(evidence['macro_strict_f1'])} | "
        f"{evidence['scored_cases']} | "
        f"{_fmt(evidence['micro_strict_f1'])} |"
    )
    lines.append("")
    lines.append(
        f"- Irrelevant citations (total): "
        f"{evidence['irrelevant_citations_total']}"
    )
    lines.append(
        f"- Missed essential evidence (total): "
        f"{evidence['missed_essential_total']}"
    )
    lines.append(
        f"- Exact expected-evidence matches: "
        f"{evidence['exact_match_count']} of "
        f"{evidence['scored_cases']}"
    )
    lines.append(
        "- All essential evidence found without irrelevant "
        f"citations: "
        f"{evidence['all_essential_without_irrelevant_count']} of "
        f"{evidence['scored_cases']}"
    )
    lines.append(
        "Relevance precision and essential recall are never "
        "combined into a conventional F1 score. Empty-set "
        "conventions: relevance precision and strict precision are "
        "null for empty predictions, essential recall and strict "
        "recall are null for empty expected sets, and strict set F1 "
        "is 1.0 when both sets are empty."
    )

    lines.append("")
    lines.append("## Performance metrics")
    lines.append("")
    lines.append(
        f"- Attempted cases: {performance['attempted_cases']}"
    )
    lines.append(
        f"- Measured latency samples: "
        f"{performance['measured_samples']}"
    )
    lines.append(
        f"- Mean latency: "
        f"{_fmt(performance['mean_latency_seconds'])}s"
    )
    lines.append(
        f"- Median latency: "
        f"{_fmt(performance['median_latency_seconds'])}s"
    )
    lines.append(
        f"- p95 latency: "
        f"{_fmt(performance['p95_latency_seconds'])}s"
    )
    lines.append(
        f"- Min latency: "
        f"{_fmt(performance['min_latency_seconds'])}s"
    )
    lines.append(
        f"- Max latency: "
        f"{_fmt(performance['max_latency_seconds'])}s"
    )
    lines.append(
        f"- Total inference time: "
        f"{_fmt(performance['total_inference_seconds'])}s"
    )
    lines.append(
        f"- Model loading (per session): "
        f"{performance['model_load_seconds_per_session']} — kept "
        "separate from per-case inference latency"
    )
    lines.append(
        f"- Total model loading: "
        f"{_fmt(performance['total_model_load_seconds'])}s"
    )
    lines.append(
        f"- Total wall-clock experiment duration: "
        f"{_fmt(performance['total_wall_clock_seconds'])}s "
        "(sum of execution session durations)"
    )
    lines.append(
        f"- Input tokens (total): "
        f"{performance['input_tokens_total']} "
        f"[{performance['input_tokens_basis']}]"
    )
    lines.append(
        f"- Output tokens (total): "
        f"{performance['output_tokens_total']} "
        f"[{performance['output_tokens_basis']}]"
    )
    lines.append(
        f"- Percentile method: {performance['percentile_method']}"
    )

    for title, key in (
        ("Breakdown by level", "by_level"),
        ("Breakdown by pillar", "by_pillar"),
    ):
        lines.append("")
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Group | Planned | Completed | Valid | Correct "
            "| End-to-end accuracy | Macro F1 (valid-only) "
            "| Macro strict evidence F1 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for group, values in summary["breakdowns"][key].items():
            lines.append(
                f"| {group} | {values['planned_count']} | "
                f"{values['completed_count']} | "
                f"{values['valid_count']} | "
                f"{values['correct_count']} | "
                f"{_fmt(values['end_to_end_accuracy'])} | "
                f"{_fmt(values['macro_f1_valid_only'])} | "
                f"{_fmt(values['macro_strict_f1'])} |"
            )
        lines.append("")
        lines.append(
            "Subgroup percentages are always shown with counts; "
            "subgroups with very small counts must not be "
            "over-interpreted."
        )

    lines.append("")
    lines.append("## Per-case outcomes")
    lines.append("")
    lines.append(
        "| Case | Outcome | Reference | Predicted | Error code "
        "| Latency (s) |"
    )
    lines.append("|---|---|---|---|---|---|")
    for item in summary["per_case"]:
        latency = item["inference_seconds"]
        lines.append(
            f"| {item['case_id']} | {item['outcome']} | "
            f"{item['reference_status']} | "
            f"{item['predicted_status'] or '—'} | "
            f"{item['validation_error_code'] or '—'} | "
            f"{'—' if latency is None else f'{latency:.1f}'} |"
        )

    lines.append("")
    lines.append("## Conventions")
    lines.append("")
    conventions = summary["conventions"]
    lines.append(f"- Zero-division: {conventions['zero_division']}")
    lines.append(
        f"- Percentiles: {conventions['percentile_method']}"
    )
    lines.append(
        f"- Status order: {', '.join(conventions['status_order'])}"
    )
    lines.append(f"- Ordinal order: {conventions['ordinal_order']}")
    lines.append(
        "- Strict evidence F1 when both sets are empty: "
        f"{conventions['strict_evidence_f1_both_empty']}"
    )
    lines.append(
        "- End-to-end handling of unsuccessful outcomes: "
        f"{conventions['end_to_end_unsuccessful_outcomes']}"
    )

    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for note in summary["limitations"]:
        lines.append(f"- {note}")
    lines.append("")

    return "\n".join(lines)


def _render_review_template(summary: dict) -> str:
    valid_cases = [
        item
        for item in summary["per_case"]
        if item["outcome"] == "valid"
    ]
    lines: list[str] = []
    lines.append(
        f"# Manual semantic review template — {summary['run_id']}"
    )
    lines.append("")
    lines.append(
        "Manual semantic review is kept separate from automatic "
        "metrics. Do not merge these scores into summary.json and "
        "do not auto-fill them: every score requires human "
        "judgement, and string matching is not a substitute."
    )
    lines.append("")
    lines.append("Rubric for each dimension:")
    lines.append("")
    lines.append(
        "- 0 = incorrect, unsupported or absent."
    )
    lines.append(
        "- 1 = partially correct or incomplete."
    )
    lines.append(
        "- 2 = correct and adequately grounded."
    )
    lines.append("")
    lines.append(
        "Dimensions: reasoning correctness, evidence grounding, "
        "missing-evidence quality."
    )
    lines.append("")

    if not valid_cases:
        lines.append(
            "No valid predictions in this experiment; there is "
            "nothing to review."
        )
        lines.append("")
        return "\n".join(lines)

    for item in valid_cases:
        lines.append(
            f"## {item['case_id']} — {item['competency_id']}"
        )
        lines.append("")
        lines.append(
            f"- Predicted status: {item['predicted_status']}"
        )
        lines.append(
            f"- Reference status: {item['reference_status']}"
        )
        evidence = item.get("evidence") or {}
        lines.append(
            f"- Predicted citations: {evidence.get('predicted_count', 0)}"
        )
        lines.append(
            f"- Expected evidence IDs: "
            f"{evidence.get('expected_count', 0)}"
        )
        lines.append(
            "See the case result file in cases/ for the full "
            "validated assessment and the verified reference "
            "annotation."
        )
        lines.append("")
        lines.append("| Dimension | Score (0-2) | Reviewer rationale |")
        lines.append("|---|---|---|")
        lines.append("| Reasoning correctness |  |  |")
        lines.append("| Evidence grounding |  |  |")
        lines.append("| Missing-evidence quality |  |  |")
        lines.append("")
    return "\n".join(lines)


# --- Dry-run estimation ----------------------------------------------


def estimate_runtime_seconds(
    paths: ProjectPaths, case_count: int
) -> tuple[float | None, str]:
    """Estimate experiment runtime from prior measured latency.

    Returns the estimate in seconds and a basis description. Returns
    None with an explicit basis when no prior measured latency
    exists; estimates are never invented.
    """

    means: list[float] = []
    for summary_path in paths.evaluations_dir.glob(
        "*/summary.json"
    ):
        try:
            data = json.loads(
                summary_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            continue
        value = (
            data.get("performance", {}).get(
                "mean_latency_seconds"
            )
        )
        if isinstance(value, (int, float)):
            means.append(float(value))
    if not means:
        return None, "no prior measured inference latency"
    mean_latency = sum(means) / len(means)
    return (
        mean_latency * case_count,
        f"mean of {len(means)} prior measured per-case latency "
        f"sample group(s) ({mean_latency:.1f}s/case) x "
        f"{case_count} cases, excluding model loading",
    )
