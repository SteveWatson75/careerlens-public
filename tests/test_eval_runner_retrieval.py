"""Synthetic tests for the Configuration B evaluation-runner seam.

Everything runs against synthetic datasets, temporary directories and
fake prediction callables. No real model weights are loaded, no real
inference is executed and no real evaluation data is read.

Covered here: Configuration A regression (default behaviour, prompt
and manifest/case-record structure), Configuration B per-case
evidence selection (prompt construction, validation against exactly
the supplied subset, full gold annotations retained for evaluation,
explicit empty retrieval), manifest retrieval traces, resume
compatibility and incompatibility, development-only enforcement on
every entry point, and the frozen protocol parameters.
"""

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from careerlens import cli, eval_runner
from careerlens.assessment import build_assessment_prompt
from careerlens.cli import ProjectPaths, main
from careerlens.eval_runner import (
    BASE_RETRIEVAL_CONFIG,
    EXPERIMENT_CONFIGURATION,
    RETRIEVAL_EXPERIMENT_CONFIGURATION,
    EvalExperimentError,
    PredictionSession,
    prepare_experiment,
    resume_experiment,
    run_experiment,
)
from careerlens.retrieval import BM25Index, RetrievalConfig
from careerlens.validation import AssessmentValidationError


CONTEXT_LIMIT = 40960

# --- Synthetic project fixtures ---------------------------------------

COMPETENCIES = [
    {
        "id": "COMP-T-L3-D-001",
        "track": "TECH",
        "level": "L3",
        "pillar": "Delivery",
        "requirement": "Alphabeta platform migration",
        "source_page": 1,
    },
    {
        "id": "COMP-T-L4-P-002",
        "track": "TECH",
        "level": "L4",
        "pillar": "People",
        "requirement": "Quarterly budget forecasting",
        "source_page": 2,
    },
    {
        "id": "COMP-T-L1-D-003",
        "track": "TECH",
        "level": "L1",
        "pillar": "Delivery",
        "requirement": "Zzz quantum synergy",
        "source_page": 3,
    },
    {
        "id": "COMP-T-L2-V-004",
        "track": "TECH",
        "level": "L2",
        "pillar": "Value",
        "requirement": "Monitoring dashboard visibility",
        "source_page": 4,
    },
    {
        "id": "COMP-T-L5-V-005",
        "track": "TECH",
        "level": "L5",
        "pillar": "Value",
        "requirement": "Release automation pipelines",
        "source_page": 5,
    },
]

# Retrieval behaviour is hand-designed per query:
# "Alphabeta platform migration" matches EXP-901/902/903/904
# (EXP-905 scores zero); "Quarterly budget forecasting" and
# "Monitoring dashboard visibility" match EXP-902 only;
# "Zzz quantum synergy" matches nothing; "Release automation
# pipelines" matches EXP-905.
EVIDENCE = [
    {
        "id": "EXP-901",
        "title": "Alphabeta platform migration",
        "organisation": "Example organisation",
        "situation": "The alphabeta platform migration began",
        "action": "Ran the alphabeta platform migration",
        "outcome": "Alphabeta platform migration finished",
        "source": "Synthetic test fixture",
        "limitations": [],
    },
    {
        "id": "EXP-902",
        "title": "Monitoring dashboard",
        "organisation": "Example organisation",
        "situation": (
            "Quarterly budget forecasting needed a platform "
            "dashboard"
        ),
        "action": (
            "Built the quarterly budget forecasting monitoring "
            "dashboard"
        ),
        "outcome": None,
        "source": "Synthetic test fixture",
        "limitations": [],
    },
    {
        "id": "EXP-903",
        "title": "Mentorship coaching sessions",
        "organisation": "Example organisation",
        "situation": (
            "Held mentorship coaching sessions during the "
            "datacenter migration"
        ),
        "action": "Ran mentorship coaching sessions",
        "outcome": "Mentorship coaching continued",
        "source": "Synthetic test fixture",
        "limitations": [],
    },
    {
        "id": "EXP-904",
        "title": "Finance planning cycle",
        "organisation": "Example organisation",
        "situation": "Owned the finance planning platform cycle",
        "action": "Predicted spend across the finance cycle",
        "outcome": "Finance planning cycle completed",
        "source": "Synthetic test fixture",
        "limitations": [],
    },
    {
        "id": "EXP-905",
        "title": "Release automation pipelines",
        "organisation": "Example organisation",
        "situation": "Created release automation pipelines",
        "action": "Maintained release automation pipelines",
        "outcome": "Release automation in use",
        "source": "Synthetic test fixture",
        "limitations": [],
    },
]

CONTEXT_RECORDS = [
    {
        "id": "CTX-R-001",
        "category": "level_persona",
        "section": "Synthetic section",
        "requirement": "Synthetic context alpha",
        "source_page": 5,
        "level": None,
        "pillar": None,
        "track": None,
        "review_reason": "Synthetic test fixture",
        "status": "manual_review",
    }
]

GUIDANCE_RECORDS = [
    {
        "id": "CTX-G-001",
        "category": "assessment_guidance",
        "section": "Synthetic section",
        "requirement": "Synthetic context beta",
        "source_page": 6,
        "level": None,
        "pillar": None,
        "track": None,
        "review_reason": "Synthetic test fixture",
        "status": "manual_review",
    }
]


def evaluation_case(
    case_id,
    competency_id,
    split="development",
    status="supported",
    expected=(),
    acceptable=(),
):
    return {
        "id": case_id,
        "competency_id": competency_id,
        "split": split,
        "expected_status": status,
        "expected_evidence_ids": list(expected),
        "acceptable_evidence_ids": list(acceptable),
        "expected_reasoning_points": [
            f"SECRET-REASONING-MARKER {case_id}"
        ],
        "expected_missing_evidence": [
            f"SECRET-GAP-MARKER {case_id}"
        ],
        "annotation_rationale": f"SECRET-RATIONALE-MARKER {case_id}",
        "annotation_confidence": "high",
        "review_status": "approved",
    }


DEFAULT_CASES = [
    evaluation_case(
        "EVAL-001",
        "COMP-T-L3-D-001",
        expected=("EXP-901",),
        acceptable=("EXP-905",),
    ),
    evaluation_case(
        "EVAL-002",
        "COMP-T-L4-P-002",
        status="partially_supported",
        expected=("EXP-904",),
    ),
    evaluation_case(
        "EVAL-003",
        "COMP-T-L1-D-003",
        status="insufficient_evidence",
        expected=("EXP-905",),
    ),
    evaluation_case(
        "EVAL-004",
        "COMP-T-L2-V-004",
        status="insufficient_evidence",
    ),
    evaluation_case(
        "EVAL-005",
        "COMP-T-L5-V-005",
        split="holdout",
        expected=("EXP-905",),
    ),
]


def make_project(tmp_path, *, cases=None):
    root = Path(tmp_path)
    framework = root / "data" / "framework"
    evidence_dir = root / "data" / "evidence"
    evaluation_dir = root / "data" / "evaluation"
    for directory in (framework, evidence_dir, evaluation_dir):
        directory.mkdir(parents=True)

    (framework / "competencies.json").write_text(
        json.dumps(COMPETENCIES)
    )
    (framework / "competencies_review.json").write_text(
        json.dumps(CONTEXT_RECORDS)
    )
    (framework / "framework_guidance.json").write_text(
        json.dumps(GUIDANCE_RECORDS)
    )
    (framework / "context_scope.json").write_text(
        json.dumps(
            [
                {"id": "CTX-R-001", "scope": "TECH"},
                {"id": "CTX-G-001", "scope": "SHARED"},
            ]
        )
    )
    (evidence_dir / "career.json").write_text(json.dumps(EVIDENCE))
    (evaluation_dir / "cases.json").write_text(
        json.dumps(
            {
                "previously_exposed_targets": [],
                "cases": DEFAULT_CASES if cases is None else cases,
            }
        )
    )
    model_dir = root / "models" / "qwen3-4b-4bit"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"max_position_embeddings": CONTEXT_LIMIT})
    )
    return ProjectPaths(root=root)


# --- Fake inference components ---------------------------------------


def fake_count_tokens(text):
    return len(text.split())


class FakePredict:
    """Queue-based fake prediction callable."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def __call__(self, prompt):
        self.calls.append(prompt)
        if not self._responses:
            raise AssertionError("unexpected inference call")
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def interrupting_predict(responses, interrupt_at):
    queued = list(responses)
    queued.insert(interrupt_at, KeyboardInterrupt())
    return FakePredict(queued)


class FakeSessionFactory:
    def __init__(self, predict, load_seconds=None):
        self.predict = predict
        self.load_seconds = load_seconds
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return PredictionSession(
            predict=self.predict,
            model_load_seconds=self.load_seconds,
        )


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        return "FORMATTED[" + messages[0]["content"] + "]"

    def encode(self, text):
        return text.split()


class FakeModel:
    def __init__(self, responses):
        self.predict = FakePredict(responses)
        self.calls = []

    def respond(self, prompt, max_tokens=512, temperature=0.0):
        self.calls.append(prompt)
        return self.predict(prompt)


def valid_raw(
    competency_id,
    status="supported",
    evidence_ids=(),
):
    return json.dumps(
        {
            "competency_id": competency_id,
            "evidence_ids": list(evidence_ids),
            "status": status,
            "reasoning": "Synthetic reasoning grounded in evidence.",
            "missing_evidence": [
                "Synthetic missing evidence description"
            ],
        }
    )


def wire_cli(monkeypatch, *, model=None):
    monkeypatch.setattr(
        cli,
        "_load_tokenizer",
        lambda model_dir: FakeTokenizer(),
    )
    monkeypatch.setattr(
        cli,
        "_load_model",
        lambda model_dir: model if model is not None else FakeModel([]),
    )


def read_manifest(run_dir):
    return json.loads((run_dir / "manifest.json").read_text())


def read_case(run_dir, case_id):
    return json.loads(
        (run_dir / "cases" / f"{case_id}.json").read_text()
    )


def run_b(paths, predict, *, load_seconds=None):
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    factory = FakeSessionFactory(predict, load_seconds)
    run_dir = run_experiment(
        paths,
        prepared,
        session_factory=factory,
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )
    return run_dir, factory, prepared


def citing_responses(prepared, *, statuses=None):
    """One valid response per prepared case citing its selection."""

    statuses = statuses or {}
    return [
        valid_raw(
            case.competency_id,
            status=statuses.get(
                case.case_id,
                "insufficient_evidence"
                if not case.supplied_evidence_ids
                else "partially_supported",
            ),
            evidence_ids=case.supplied_evidence_ids,
        )
        for case in prepared.cases
    ]


# --- Configuration A regression --------------------------------------


def test_config_a_default_is_full_context(tmp_path):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
    )
    corpus_ids = tuple(record.id for record in prepared.evidence)
    assert prepared.experiment_configuration == (
        EXPERIMENT_CONFIGURATION
    )
    assert prepared.context_configuration == "technology-full"
    assert prepared.retrieval_config is None
    for case in prepared.cases:
        assert case.supplied_evidence_ids == corpus_ids
        assert case.retrieval is None
        assert case.retrieval_seconds is None
        assert tuple(record.id for record in case.evidence) == (
            corpus_ids
        )


def test_config_a_prompt_and_record_structure_unchanged(tmp_path):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
    )
    run_dir = run_experiment(
        paths,
        prepared,
        session_factory=FakeSessionFactory(
            FakePredict(
                [
                    valid_raw("COMP-T-L3-D-001", evidence_ids=("EXP-901",)),
                    valid_raw(
                        "COMP-T-L4-P-002",
                        status="partially_supported",
                        evidence_ids=("EXP-904",),
                    ),
                    valid_raw(
                        "COMP-T-L1-D-003",
                        status="insufficient_evidence",
                    ),
                    valid_raw(
                        "COMP-T-L2-V-004",
                        status="insufficient_evidence",
                    ),
                ]
            )
        ),
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )

    manifest = read_manifest(run_dir)
    assert set(manifest) == {
        "manifest_schema_version",
        "run_id",
        "created_at_utc",
        "experiment_configuration",
        "split",
        "case_ids",
        "model",
        "model_configuration",
        "generation",
        "context_configuration",
        "input_fingerprints",
        "git",
        "environment",
        "state",
        "execution_sessions",
    }
    assert manifest["experiment_configuration"] == "base-full"
    assert manifest["context_configuration"]["name"] == (
        "technology-full"
    )
    assert "retrieval" not in manifest
    assert "retrieval" not in manifest["input_fingerprints"]

    record = read_case(run_dir, "EVAL-001")
    assert set(record) == {
        "run_id",
        "case_id",
        "competency_id",
        "completed_at_utc",
        "session_id",
        "experiment_configuration",
        "outcome",
        "raw_response",
        "assessment",
        "validation",
        "failure",
        "prompt",
        "prompt_sha256",
        "input_tokens",
        "input_tokens_basis",
        "output_tokens",
        "output_tokens_basis",
        "inference_seconds",
        "supplied_evidence_ids",
        "supplied_context_ids",
        "generation",
    }
    # The Configuration A prompt is the exact full-context prompt.
    prepared_case = next(
        case for case in prepared.cases if case.case_id == "EVAL-001"
    )
    from careerlens.project import load_technology_scope

    technology_scope, _ = load_technology_scope(paths)
    expected_prompt = build_assessment_prompt(
        prepared_case.competency,
        technology_scope.evidence,
        technology_scope.context,
    )
    assert record["prompt"] == expected_prompt
    assert record["prompt_sha256"] == eval_runner.sha256_text(
        expected_prompt
    )


def test_historical_configuration_a_manifests_remain_readable(tmp_path):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
    )
    run_dir = run_experiment(
        paths,
        prepared,
        session_factory=FakeSessionFactory(
            FakePredict(
                [
                    valid_raw("COMP-T-L3-D-001", evidence_ids=("EXP-901",)),
                    valid_raw(
                        "COMP-T-L4-P-002",
                        status="partially_supported",
                        evidence_ids=("EXP-904",),
                    ),
                    valid_raw(
                        "COMP-T-L1-D-003",
                        status="insufficient_evidence",
                    ),
                    valid_raw(
                        "COMP-T-L2-V-004",
                        status="insufficient_evidence",
                    ),
                ]
            )
        ),
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )

    # A completed Configuration A run remains resumable and
    # reportable: the historical manifest/case schema is unchanged,
    # so old artifacts stay readable.
    resumed = resume_experiment(
        paths,
        run_dir.name,
        session_factory=FakeSessionFactory(FakePredict([])),
        count_input_tokens=fake_count_tokens,
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )
    assert resumed == run_dir
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["experiment_configuration"] == "base-full"


# --- Configuration B selection, validation and gold retention --------


def test_config_b_prompt_contains_only_selected_evidence(tmp_path):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    assert prepared.experiment_configuration == (
        RETRIEVAL_EXPERIMENT_CONFIGURATION
    )
    assert prepared.context_configuration == "retrieval"
    corpus_ids = {record.id for record in prepared.evidence}
    for case in prepared.cases:
        selected = set(case.supplied_evidence_ids)
        assert selected <= corpus_ids
        for evidence_id in selected:
            assert evidence_id in case.prompt
        for evidence_id in corpus_ids - selected:
            assert evidence_id not in case.prompt
        # Rank order is preserved in the supplied IDs.
        ranked = [
            item["evidence_id"]
            for item in case.retrieval["ranked"]
        ]
        assert list(case.supplied_evidence_ids) == ranked


def test_config_b_validation_rejects_excluded_evidence_citations(
    tmp_path,
):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    case = next(
        item for item in prepared.cases if item.case_id == "EVAL-001"
    )
    excluded = sorted(
        corpus_id
        for corpus_id in (record.id for record in prepared.evidence)
        if corpus_id not in case.supplied_evidence_ids
    )
    assert excluded  # the zero-score record is excluded

    raw = valid_raw(
        "COMP-T-L3-D-001",
        evidence_ids=(case.supplied_evidence_ids[0], excluded[0]),
    )
    predict = FakePredict(
        [
            raw,
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-T-L1-D-003",
                status="insufficient_evidence",
            ),
            valid_raw(
                "COMP-T-L2-V-004",
                status="insufficient_evidence",
                evidence_ids=("EXP-902",),
            ),
        ]
    )
    run_dir, factory, _ = run_b(paths, predict)
    record = read_case(run_dir, "EVAL-001")
    assert record["outcome"] == "invalid_response"
    assert record["validation"]["error_code"] == (
        "unknown_evidence_reference"
    )
    assert record["raw_response"] == raw
    assert len(predict.calls) == 4  # never repaired, never retried


def test_config_b_evaluation_retains_full_gold_annotations(tmp_path):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    responses = citing_responses(
        prepared,
        statuses={"EVAL-001": "partially_supported"},
    )
    run_dir, _, _ = run_b(paths, FakePredict(responses))
    summary = json.loads((run_dir / "summary.json").read_text())

    # Gold stays the complete approved annotation: EVAL-002's
    # required EXP-904 and EVAL-003's required EXP-905 were not
    # retrieved (and EVAL-003 retrieved nothing), yet they remain in
    # the scoring denominators.
    evidence = summary["evidence"]
    assert evidence["missed_essential_total"] == 2
    assert evidence["micro_essential_recall"] == pytest.approx(
        1 / 3
    )
    assert evidence["macro_essential_recall_eligible"] == 3

    # The gold annotation file itself is untouched.
    cases_path = paths.evaluation_file
    assert json.loads(cases_path.read_text())["cases"] == (
        DEFAULT_CASES
    )


def test_config_b_empty_retrieval_no_fallback(tmp_path):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    case = next(
        item for item in prepared.cases if item.case_id == "EVAL-003"
    )
    assert case.supplied_evidence_ids == ()
    assert case.retrieval["status"] == "no_matching_evidence"
    assert case.retrieval["selected_count"] == 0
    for record in prepared.evidence:
        assert record.id not in case.prompt  # never a full fallback

    run_dir, _, _ = run_b(
        paths,
        FakePredict(citing_responses(prepared)),
    )
    record = read_case(run_dir, "EVAL-003")
    assert record["outcome"] == "valid"
    assert record["assessment"]["status"] == "insufficient_evidence"
    assert record["assessment"]["evidence_ids"] == []


# --- Manifest retrieval traces ----------------------------------------


def test_config_b_manifest_records_selection_ordering_scores(tmp_path):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    run_dir, _, _ = run_b(
        paths, FakePredict(citing_responses(prepared))
    )
    manifest = read_manifest(run_dir)
    retrieval = manifest["retrieval"]
    assert retrieval["algorithm"] == "bm25-positive-idf"
    assert retrieval["k1"] == 1.5
    assert retrieval["b"] == 0.75
    assert retrieval["top_k"] == 7
    assert retrieval["corpus_size"] == 5
    assert retrieval["retrieval_source_sha256"] == (
        hashlib.sha256(
            (
                Path(eval_runner.retrieval_module.__file__)
            ).read_bytes()
        ).hexdigest()
    )
    assert manifest["input_fingerprints"]["retrieval"]["k1"] == 1.5
    assert manifest["context_configuration"]["name"] == "retrieval"

    index = BM25Index(prepared.evidence)
    by_id = {
        case.case_id: case for case in prepared.cases
    }
    for entry in retrieval["cases"]:
        case = by_id[entry["case_id"]]
        expected = index.search(
            case.competency.requirement,
            config=BASE_RETRIEVAL_CONFIG,
        ).metadata()
        assert entry["result"] == expected  # full precision
        record = read_case(run_dir, entry["case_id"])
        assert record["supplied_evidence_ids"] == [
            item["evidence_id"] for item in expected["ranked"]
        ]
        assert record["retrieval"] == expected
        assert isinstance(record["retrieval_seconds"], float)


# --- Development-only enforcement -------------------------------------


def test_config_b_dev_only_programmatic_entry_points(tmp_path):
    paths = make_project(tmp_path)
    with pytest.raises(EvalExperimentError) as excinfo:
        prepare_experiment(
            paths,
            "holdout",
            count_input_tokens=fake_count_tokens,
            context_limit=CONTEXT_LIMIT,
            retrieval_config=BASE_RETRIEVAL_CONFIG,
        )
    assert excinfo.value.code == "retrieval_split_not_permitted"

    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    holdout_prepared = dataclasses.replace(
        prepared, split="holdout"
    )
    with pytest.raises(EvalExperimentError) as excinfo:
        run_experiment(
            paths,
            holdout_prepared,
            session_factory=FakeSessionFactory(FakePredict([])),
            count_output_tokens=fake_count_tokens,
            input_tokens_basis="test-input-basis",
            output_tokens_basis="test-output-basis",
        )
    assert excinfo.value.code == "retrieval_split_not_permitted"
    assert not (paths.root / "results").exists()


def test_config_b_dev_only_resume_entry_point(tmp_path):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    run_dir, _, _ = run_b(
        paths,
        FakePredict(
            [
                valid_raw(
                    "COMP-T-L3-D-001",
                    evidence_ids=prepared.cases[0].supplied_evidence_ids,
                ),
                valid_raw(
                    "COMP-T-L4-P-002",
                    status="partially_supported",
                    evidence_ids=prepared.cases[1].supplied_evidence_ids,
                ),
                valid_raw(
                    "COMP-T-L1-D-003",
                    status="insufficient_evidence",
                ),
                valid_raw(
                    "COMP-T-L2-V-004",
                    status="insufficient_evidence",
                    evidence_ids=prepared.cases[3].supplied_evidence_ids,
                ),
            ]
        ),
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["split"] = "holdout"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(EvalExperimentError) as excinfo:
        resume_experiment(
            paths,
            run_dir.name,
            session_factory=FakeSessionFactory(FakePredict([])),
            count_input_tokens=fake_count_tokens,
            count_output_tokens=fake_count_tokens,
            input_tokens_basis="test-input-basis",
            output_tokens_basis="test-output-basis",
        )
    assert excinfo.value.code == "retrieval_split_not_permitted"


def test_config_b_dev_only_cli_and_dry_run(tmp_path, monkeypatch, capsys):
    paths = make_project(tmp_path)
    wire_cli(monkeypatch)
    for argv in (
        ["evaluate", "--configuration", "base-retrieval", "--split", "holdout"],
        [
            "evaluate",
            "--configuration",
            "base-retrieval",
            "--split",
            "holdout",
            "--dry-run",
        ],
    ):
        assert main(argv, paths=paths) == 3
        captured = capsys.readouterr()
        assert "development-only" in captured.err
    assert not (paths.root / "results").exists()


# --- Resume: compatibility and incompatibility ------------------------


def test_resume_completes_remaining_without_rerunning(tmp_path):
    paths = make_project(tmp_path)
    first = interrupting_predict(
        [
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-T-L1-D-003",
                status="insufficient_evidence",
            ),
            valid_raw(
                "COMP-T-L2-V-004",
                status="insufficient_evidence",
                evidence_ids=("EXP-902",),
            ),
        ],
        interrupt_at=1,
    )
    with pytest.raises(KeyboardInterrupt):
        run_b(paths, first)

    run_dir = next(
        (paths.root / "results" / "evaluations").iterdir()
    )
    before = (run_dir / "cases" / "EVAL-001.json").read_bytes()
    assert not (run_dir / "cases" / "EVAL-002.json").is_file()

    second = FakePredict(
        [
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-T-L1-D-003",
                status="insufficient_evidence",
            ),
            valid_raw(
                "COMP-T-L2-V-004",
                status="insufficient_evidence",
                evidence_ids=("EXP-902",),
            ),
        ]
    )
    factory = FakeSessionFactory(second, load_seconds=0.5)
    resumed = resume_experiment(
        paths,
        run_dir.name,
        session_factory=factory,
        count_input_tokens=fake_count_tokens,
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )
    assert resumed == run_dir
    assert (run_dir / "cases" / "EVAL-001.json").read_bytes() == before
    assert len(second.calls) == 3  # only the remaining cases
    assert factory.calls == 1
    assert read_manifest(run_dir)["state"] == "completed"


def _completed_b_run(tmp_path):
    paths = make_project(tmp_path)
    run_dir, _, _ = run_b(
        paths,
        FakePredict(
            [
                valid_raw("COMP-T-L3-D-001", evidence_ids=("EXP-901",)),
                valid_raw(
                    "COMP-T-L4-P-002",
                    status="partially_supported",
                    evidence_ids=("EXP-902",),
                ),
                valid_raw(
                    "COMP-T-L1-D-003",
                    status="insufficient_evidence",
                ),
                valid_raw(
                    "COMP-T-L2-V-004",
                    status="insufficient_evidence",
                    evidence_ids=("EXP-902",),
                ),
            ]
        ),
    )
    return paths, run_dir


def _resume(paths, run_id):
    return resume_experiment(
        paths,
        run_id,
        session_factory=FakeSessionFactory(FakePredict([])),
        count_input_tokens=fake_count_tokens,
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )


def _mutate_manifest(run_dir, mutate):
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest))


def test_resume_rejects_changed_retrieval_parameters(tmp_path):
    paths, run_dir = _completed_b_run(tmp_path)

    def change_top_k(manifest):
        manifest["retrieval"]["top_k"] = 3

    _mutate_manifest(run_dir, change_top_k)
    with pytest.raises(EvalExperimentError) as excinfo:
        _resume(paths, run_dir.name)
    assert excinfo.value.code == "input_fingerprint_mismatch"


def test_resume_rejects_consistent_parameter_forgery(tmp_path):
    # Even if both recorded places are edited consistently, the
    # recomputed per-case retrieval results (EVAL-001 matches four
    # records, so top_k 3 truncates while top_k 7 does not) expose
    # the change.
    paths, run_dir = _completed_b_run(tmp_path)

    def change_top_k_everywhere(manifest):
        manifest["retrieval"]["top_k"] = 3
        manifest["input_fingerprints"]["retrieval"]["top_k"] = 3

    _mutate_manifest(run_dir, change_top_k_everywhere)
    with pytest.raises(EvalExperimentError) as excinfo:
        _resume(paths, run_dir.name)
    assert excinfo.value.code == "retrieval_result_mismatch"


def test_resume_rejects_changed_retrieval_source_fingerprint(tmp_path):
    paths, run_dir = _completed_b_run(tmp_path)

    def change_source(manifest):
        manifest["input_fingerprints"]["retrieval"][
            "retrieval_source_sha256"
        ] = "0" * 64

    _mutate_manifest(run_dir, change_source)
    with pytest.raises(EvalExperimentError) as excinfo:
        _resume(paths, run_dir.name)
    assert excinfo.value.code == "input_fingerprint_mismatch"


def test_resume_rejects_changed_corpus(tmp_path):
    paths, run_dir = _completed_b_run(tmp_path)
    evidence_path = paths.evidence_file
    records = json.loads(evidence_path.read_text())
    records[0]["situation"] = "Changed synthetic situation"
    evidence_path.write_text(json.dumps(records))
    with pytest.raises(EvalExperimentError) as excinfo:
        _resume(paths, run_dir.name)
    assert excinfo.value.code == "input_fingerprint_mismatch"


def test_resume_rejects_changed_per_case_retrieval_results(tmp_path):
    paths, run_dir = _completed_b_run(tmp_path)

    def change_score(manifest):
        entry = manifest["retrieval"]["cases"][0]
        entry["result"]["ranked"][0]["score"] += 0.001

    _mutate_manifest(run_dir, change_score)
    with pytest.raises(EvalExperimentError) as excinfo:
        _resume(paths, run_dir.name)
    assert excinfo.value.code == "retrieval_result_mismatch"


def test_resume_rejects_changed_prompt_builder_fingerprint(tmp_path):
    paths, run_dir = _completed_b_run(tmp_path)

    def change_prompt_builder(manifest):
        manifest["input_fingerprints"]["prompt"][
            "prompt_builder_source_sha256"
        ] = "0" * 64

    _mutate_manifest(run_dir, change_prompt_builder)
    with pytest.raises(EvalExperimentError) as excinfo:
        _resume(paths, run_dir.name)
    assert excinfo.value.code == "input_fingerprint_mismatch"


# --- Frozen protocol parameters ---------------------------------------


def test_primary_configuration_matches_frozen_protocol():
    assert BASE_RETRIEVAL_CONFIG == RetrievalConfig(
        k1=1.5, b=0.75, top_k=7
    )


def test_cli_has_no_retrieval_parameter_overrides(tmp_path, capsys):
    paths = make_project(tmp_path)
    code = main(
        [
            "evaluate",
            "--configuration",
            "base-retrieval",
            "--split",
            "development",
            "--top-k",
            "3",
        ],
        paths=paths,
    )
    assert code == 2  # unknown argument: argparse usage error


def test_cli_base_retrieval_run_uses_frozen_parameters(
    tmp_path, monkeypatch, capsys
):
    paths = make_project(tmp_path)
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
        retrieval_config=BASE_RETRIEVAL_CONFIG,
    )
    model = FakeModel(citing_responses(prepared))
    wire_cli(monkeypatch, model=model)
    code = main(
        [
            "evaluate",
            "--configuration",
            "base-retrieval",
            "--split",
            "development",
        ],
        paths=paths,
    )
    assert code == 0
    run_dir = next(
        (paths.root / "results" / "evaluations").iterdir()
    )
    manifest = read_manifest(run_dir)
    assert manifest["experiment_configuration"] == (
        "base-retrieval"
    )
    assert manifest["retrieval"]["k1"] == 1.5
    assert manifest["retrieval"]["b"] == 0.75
    assert manifest["retrieval"]["top_k"] == 7
    assert manifest["state"] == "completed"
    assert len(model.calls) == 4


def test_cli_resume_rejects_configuration_argument(
    tmp_path, monkeypatch, capsys
):
    paths = make_project(tmp_path)
    wire_cli(monkeypatch)
    code = main(
        [
            "evaluate",
            "--resume",
            "evaluation-20260101T000000Z-ab12cd34",
            "--configuration",
            "base-retrieval",
        ],
        paths=paths,
    )
    assert code == 2
    captured = capsys.readouterr()
    assert "--resume" in captured.err


def test_no_model_loading_during_dry_run(tmp_path, monkeypatch, capsys):
    paths = make_project(tmp_path)

    def bomb(model_dir):
        raise AssertionError("model weights must not be loaded")

    monkeypatch.setattr(cli, "_load_model", bomb)
    monkeypatch.setattr(
        cli, "_load_tokenizer", lambda model_dir: FakeTokenizer()
    )
    code = main(
        [
            "evaluate",
            "--configuration",
            "base-retrieval",
            "--split",
            "development",
            "--dry-run",
        ],
        paths=paths,
    )
    assert code == 0
    assert not (paths.root / "results").exists()
