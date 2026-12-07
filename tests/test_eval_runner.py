"""Synthetic tests for the CareerLens evaluation runner.

Everything runs against synthetic datasets, temporary directories and
fake prediction callables. No real model weights are loaded, no real
inference is executed, and no real evaluation data is read.
"""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from careerlens import cli, eval_runner
from careerlens.cli import ProjectPaths, main
from careerlens.evaluation import EvaluationReadinessError
from careerlens.eval_runner import (
    EvalExperimentError,
    PredictionSession,
    prepare_experiment,
    resume_experiment,
    run_experiment,
    write_reports,
)


CONTEXT_LIMIT = 40960

# --- Synthetic project fixtures ---------------------------------------

COMPETENCIES = [
    {
        "id": "COMP-T-L3-D-001",
        "track": "TECH",
        "level": "L3",
        "pillar": "Delivery",
        "requirement": "Synthetic requirement alpha",
        "source_page": 1,
    },
    {
        "id": "COMP-T-L4-P-002",
        "track": "TECH",
        "level": "L4",
        "pillar": "People",
        "requirement": "Synthetic requirement beta",
        "source_page": 2,
    },
    {
        "id": "COMP-A-L2-V-003",
        "track": "ALL",
        "level": "L2",
        "pillar": "Value",
        "requirement": "Synthetic requirement gamma",
        "source_page": 3,
    },
    {
        "id": "COMP-T-L1-D-004",
        "track": "TECH",
        "level": "L1",
        "pillar": "Delivery",
        "requirement": "Synthetic requirement delta",
        "source_page": 4,
    },
    {
        "id": "COMP-T-L5-V-005",
        "track": "TECH",
        "level": "L5",
        "pillar": "Value",
        "requirement": "Synthetic requirement epsilon",
        "source_page": 5,
    },
    {
        "id": "COMP-P-L2-D-006",
        "track": "PPM",
        "level": "L2",
        "pillar": "Delivery",
        "requirement": "Synthetic requirement zeta",
        "source_page": 6,
    },
]

EVIDENCE = [
    {
        "id": "EXP-901",
        "title": "Synthetic project one",
        "organisation": "Example organisation",
        "situation": "Synthetic situation one",
        "action": "Synthetic action one",
        "outcome": "Synthetic outcome one",
        "source": "Synthetic test fixture",
    },
    {
        "id": "EXP-902",
        "title": "Synthetic project two",
        "organisation": "Example organisation",
        "situation": "Synthetic situation two",
        "action": "Synthetic action two",
        "outcome": None,
        "source": "Synthetic test fixture",
    },
    {
        "id": "EXP-903",
        "title": "Synthetic project three",
        "organisation": "Example organisation",
        "situation": "Synthetic situation three",
        "action": "Synthetic action three",
        "outcome": "Synthetic outcome three",
        "source": "Synthetic test fixture",
    },
]


def context_record(record_id, requirement, page, category):
    return {
        "id": record_id,
        "category": category,
        "section": "Synthetic section",
        "requirement": requirement,
        "source_page": page,
        "level": None,
        "pillar": None,
        "track": None,
        "review_reason": "Synthetic test fixture",
        "status": "manual_review",
    }


def evaluation_case(
    case_id,
    competency_id,
    split="development",
    status="supported",
    expected=(),
    acceptable=(),
    review="approved",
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
        "review_status": review,
    }


DEFAULT_CASES = [
    evaluation_case(
        "EVAL-001",
        "COMP-T-L3-D-001",
        expected=("EXP-901",),
    ),
    evaluation_case(
        "EVAL-002",
        "COMP-T-L4-P-002",
        status="partially_supported",
        expected=("EXP-902",),
        acceptable=("EXP-903",),
    ),
    evaluation_case(
        "EVAL-003",
        "COMP-A-L2-V-003",
        status="insufficient_evidence",
    ),
    evaluation_case(
        "EVAL-004",
        "COMP-T-L1-D-004",
        expected=("EXP-903",),
    ),
    evaluation_case(
        "EVAL-005",
        "COMP-T-L5-V-005",
        split="holdout",
        expected=("EXP-901",),
    ),
]


def make_project(
    tmp_path,
    *,
    cases=None,
    review="approved",
    context_limit=CONTEXT_LIMIT,
):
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
        json.dumps(
            [
                context_record(
                    "CTX-R-001",
                    "Synthetic context alpha",
                    5,
                    "level_persona",
                )
            ]
        )
    )
    (framework / "framework_guidance.json").write_text(
        json.dumps(
            [
                context_record(
                    "CTX-G-001",
                    "Synthetic context beta",
                    6,
                    "assessment_guidance",
                )
            ]
        )
    )
    (framework / "context_scope.json").write_text(
        json.dumps(
            [
                {"id": "CTX-R-001", "scope": "TECH"},
                {"id": "CTX-G-001", "scope": "SHARED"},
            ]
        )
    )
    (evidence_dir / "career.json").write_text(
        json.dumps(EVIDENCE)
    )

    case_records = DEFAULT_CASES if cases is None else cases
    if review != "approved":
        case_records = [
            {**record, "review_status": review}
            for record in case_records
        ]
    (evaluation_dir / "cases.json").write_text(
        json.dumps(
            {
                "previously_exposed_targets": [],
                "cases": case_records,
            }
        )
    )

    model_dir = root / "models" / "qwen3-4b-4bit"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"max_position_embeddings": context_limit})
    )

    return ProjectPaths(root=root)


# --- Fake inference components ---------------------------------------


def fake_count_tokens(text):
    return len(text.split())


class FakePredict:
    """Queue-based fake prediction callable.

    Each entry is a raw response string or an exception instance to
    raise. Records every received prompt.
    """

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
    def __init__(self, response=None, error=None):
        self.response = (
            response if response is not None else valid_raw()
        )
        self.error = error
        self.calls = []

    def respond(self, prompt, max_tokens=512, temperature=0.0):
        self.calls.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


def valid_raw(
    competency_id="COMP-T-L3-D-001",
    status="supported",
    evidence_ids=("EXP-901",),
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


def wire_cli(monkeypatch, *, model=None, tokenizer=None):
    monkeypatch.setattr(
        cli,
        "_load_tokenizer",
        lambda model_dir: (
            tokenizer if tokenizer is not None else FakeTokenizer()
        ),
    )
    monkeypatch.setattr(
        cli,
        "_load_model",
        lambda model_dir: model if model is not None else FakeModel(),
    )


def run_development(paths, predict, *, load_seconds=None):
    prepared = prepare_experiment(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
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
    return run_dir, factory


def read_manifest(run_dir):
    return json.loads((run_dir / "manifest.json").read_text())


def read_case(run_dir, case_id):
    return json.loads(
        (run_dir / "cases" / f"{case_id}.json").read_text()
    )


# --- Dataset approval and split selection -----------------------------


def test_approved_dataset_required(tmp_path):
    project = make_project(tmp_path)
    prepared = prepare_experiment(
        project,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
    )
    assert [case.case_id for case in prepared.cases] == [
        "EVAL-001",
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    ]


def test_pending_dataset_refused(tmp_path):
    project = make_project(tmp_path, review="pending")

    with pytest.raises(EvaluationReadinessError):
        prepare_experiment(
            project,
            "development",
            count_input_tokens=fake_count_tokens,
            context_limit=CONTEXT_LIMIT,
        )


def test_pending_dataset_refused_by_cli(tmp_path, monkeypatch):
    project = make_project(tmp_path, review="pending")
    model_loader = Mock()
    monkeypatch.setattr(
        cli, "_load_tokenizer", lambda model_dir: FakeTokenizer()
    )
    monkeypatch.setattr(cli, "_load_model", model_loader)

    code = main(
        ["evaluate", "--split", "development", "--dry-run"],
        paths=project,
    )

    assert code == cli.EXIT_DATA
    model_loader.assert_not_called()
    assert not (project.root / "results" / "evaluations").exists()


def test_split_selection(tmp_path):
    project = make_project(tmp_path)

    dev = prepare_experiment(
        project,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
    )
    holdout = prepare_experiment(
        project,
        "holdout",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
    )

    assert [case.case_id for case in dev.cases] == [
        "EVAL-001",
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    ]
    assert [case.case_id for case in holdout.cases] == [
        "EVAL-005"
    ]


def test_deterministic_case_ordering(tmp_path):
    shuffled = [
        DEFAULT_CASES[2],
        DEFAULT_CASES[0],
        DEFAULT_CASES[4],
        DEFAULT_CASES[3],
        DEFAULT_CASES[1],
    ]
    project = make_project(tmp_path, cases=shuffled)

    prepared = prepare_experiment(
        project,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
    )
    assert [case.case_id for case in prepared.cases] == [
        "EVAL-001",
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    ]


# --- Leakage prevention -----------------------------------------------


def test_reference_annotations_excluded_from_prompts(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )

    run_development(project, predict)

    assert len(predict.calls) == 4
    for prompt in predict.calls:
        assert "SECRET-REASONING-MARKER" not in prompt
        assert "SECRET-GAP-MARKER" not in prompt
        assert "SECRET-RATIONALE-MARKER" not in prompt
        assert "EVAL-0" not in prompt
        assert "expected_status" not in prompt
        assert "expected_evidence_ids" not in prompt
        assert "acceptable_evidence_ids" not in prompt
        assert "annotation_" not in prompt
        assert "review_status" not in prompt
        assert '"split"' not in prompt


# --- Context budget preflight -----------------------------------------


def test_context_budget_preflight_refused(tmp_path):
    project = make_project(tmp_path, context_limit=10)

    with pytest.raises(EvalExperimentError) as excinfo:
        prepare_experiment(
            project,
            "development",
            count_input_tokens=fake_count_tokens,
            context_limit=10,
        )
    assert excinfo.value.code == "context_budget_exceeded"
    assert not (project.root / "results" / "evaluations").exists()


def test_context_budget_preflight_cli_exit_code(
    tmp_path, monkeypatch
):
    project = make_project(tmp_path, context_limit=10)
    model_loader = Mock()
    monkeypatch.setattr(
        cli, "_load_tokenizer", lambda model_dir: FakeTokenizer()
    )
    monkeypatch.setattr(cli, "_load_model", model_loader)

    code = main(["evaluate", "--split", "development"], paths=project)

    assert code == cli.EXIT_CONTEXT_LIMIT
    model_loader.assert_not_called()


# --- Dry-run behaviour -------------------------------------------------


def test_dry_run_without_model_weights(tmp_path, monkeypatch, capsys):
    project = make_project(tmp_path)
    model_loader = Mock()
    monkeypatch.setattr(
        cli, "_load_tokenizer", lambda model_dir: FakeTokenizer()
    )
    monkeypatch.setattr(cli, "_load_model", model_loader)

    code = main(
        ["evaluate", "--split", "development", "--dry-run"],
        paths=project,
    )

    captured = capsys.readouterr()
    assert code == cli.EXIT_OK
    model_loader.assert_not_called()
    assert "Planned cases: 4" in captured.out
    assert "Estimated runtime:" in captured.out
    assert "no experiment results were created" in captured.out
    assert not (project.root / "results" / "evaluations").exists()


def test_dry_run_estimated_runtime_uses_prior_runs(
    tmp_path, monkeypatch, capsys
):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_development(project, predict, load_seconds=1.25)

    wire_cli(monkeypatch)
    code = main(
        ["evaluate", "--split", "development", "--dry-run"],
        paths=project,
    )

    captured = capsys.readouterr()
    assert code == cli.EXIT_OK
    assert "Estimated runtime: unavailable" not in captured.out
    assert "prior measured" in captured.out


# --- Execution and persistence ----------------------------------------


def test_model_loaded_once_per_execution_session(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )

    _, factory = run_development(project, predict)

    assert factory.calls == 1
    assert len(predict.calls) == 4


def test_valid_result_persistence(tmp_path):
    project = make_project(tmp_path)
    raw = valid_raw("COMP-T-L3-D-001")
    predict = FakePredict(
        [
            raw,
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )

    run_dir, _ = run_development(project, predict, load_seconds=1.5)
    record = read_case(run_dir, "EVAL-001")

    assert record["run_id"] == run_dir.name
    assert record["case_id"] == "EVAL-001"
    assert record["competency_id"] == "COMP-T-L3-D-001"
    assert record["completed_at_utc"].endswith("Z")
    assert record["outcome"] == "valid"
    assert record["raw_response"] == raw
    assert record["assessment"]["status"] == "supported"
    assert record["validation"] == {
        "error_code": None,
        "message": None,
    }
    assert record["failure"] is None
    assert record["prompt_sha256"] == hashlib.sha256(
        record["prompt"].encode("utf-8")
    ).hexdigest()
    assert record["input_tokens"] == len(record["prompt"].split())
    assert record["input_tokens_basis"] == "test-input-basis"
    assert record["output_tokens"] == len(raw.split())
    assert record["output_tokens_basis"] == "test-output-basis"
    assert record["inference_seconds"] is not None
    assert record["supplied_evidence_ids"] == [
        "EXP-901",
        "EXP-902",
        "EXP-903",
    ]
    assert record["supplied_context_ids"] == [
        "CTX-R-001",
        "CTX-G-001",
    ]
    assert record["generation"] == {
        "temperature": 0.0,
        "max_output_tokens": 512,
        "thinking": "disabled",
    }


def test_invalid_response_persistence_without_retry(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            "SYNTHETIC-RAW-MARKER not json at all",
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )

    run_dir, _ = run_development(project, predict)
    record = read_case(run_dir, "EVAL-001")

    assert record["outcome"] == "invalid_response"
    assert record["validation"]["error_code"] == "malformed_json"
    assert record["assessment"] is None
    assert record["raw_response"] == (
        "SYNTHETIC-RAW-MARKER not json at all"
    )
    # Exactly one inference for this case: no retry, no repair.
    assert len(predict.calls) == 4


def test_inference_failure_persistence_without_retry(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            RuntimeError("SYNTHETIC-FAILURE-MARKER boom"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )

    run_dir, _ = run_development(project, predict)
    record = read_case(run_dir, "EVAL-001")

    assert record["outcome"] == "inference_failure"
    assert record["raw_response"] is None
    assert record["assessment"] is None
    assert record["validation"] is None
    assert record["failure"]["stage"] == "inference"
    assert record["failure"]["error_type"] == "RuntimeError"
    assert "SYNTHETIC-FAILURE-MARKER" in record["failure"]["message"]
    assert len(record["failure"]["message"]) <= 200
    assert len(predict.calls) == 4


def test_progress_lines_are_sanitised(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            RuntimeError("SYNTHETIC-FAILURE-MARKER boom"),
            "SYNTHETIC-RAW-MARKER garbage",
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    lines = []
    prepared = prepare_experiment(
        project,
        "development",
        count_input_tokens=fake_count_tokens,
        context_limit=CONTEXT_LIMIT,
    )
    run_experiment(
        project,
        prepared,
        session_factory=FakeSessionFactory(predict),
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
        progress=lines.append,
    )

    joined = "\n".join(lines)
    assert "[1/4] EVAL-001 — inference_failure — RuntimeError" in joined
    assert "[2/4] EVAL-002 — invalid_response — malformed_json" in joined
    assert "[3/4] EVAL-003 — valid — " in joined
    assert "SYNTHETIC-FAILURE-MARKER" not in joined
    assert "SYNTHETIC-RAW-MARKER" not in joined


def test_unique_experiment_directories(tmp_path):
    project = make_project(tmp_path)
    responses = [
        valid_raw("COMP-T-L3-D-001"),
        valid_raw(
            "COMP-T-L4-P-002",
            status="partially_supported",
            evidence_ids=("EXP-902",),
        ),
        valid_raw(
            "COMP-A-L2-V-003",
            status="insufficient_evidence",
            evidence_ids=(),
        ),
        valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
    ]
    run_dir_one, _ = run_development(project, FakePredict(responses))
    run_dir_two, _ = run_development(project, FakePredict(responses))

    assert run_dir_one != run_dir_two
    assert read_manifest(run_dir_one)["run_id"] != read_manifest(
        run_dir_two
    )["run_id"]


def test_manifest_never_overwritten(tmp_path, monkeypatch):
    project = make_project(tmp_path)
    monkeypatch.setattr(
        eval_runner,
        "_new_run_id",
        lambda now: "evaluation-fixed",
    )
    responses = [
        valid_raw("COMP-T-L3-D-001"),
        valid_raw(
            "COMP-T-L4-P-002",
            status="partially_supported",
            evidence_ids=("EXP-902",),
        ),
        valid_raw(
            "COMP-A-L2-V-003",
            status="insufficient_evidence",
            evidence_ids=(),
        ),
        valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
    ]
    run_development(project, FakePredict(responses))

    with pytest.raises(EvalExperimentError) as excinfo:
        run_development(project, FakePredict(responses))
    assert excinfo.value.code == "experiment_exists"


def test_manifest_fingerprints(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )

    run_dir, _ = run_development(project, predict, load_seconds=2.0)
    manifest = read_manifest(run_dir)
    fingerprints = manifest["input_fingerprints"]

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    assert fingerprints["evaluation_dataset_sha256"] == sha(
        project.evaluation_file
    )
    assert fingerprints["career_evidence_sha256"] == sha(
        project.evidence_file
    )
    assert fingerprints["framework"]["competencies_sha256"] == sha(
        project.competencies_file
    )
    assert (
        fingerprints["framework"]["context_scope_sha256"]
        == sha(project.context_scope_file)
    )
    assert (
        fingerprints["prompt"]["assessment_instructions_sha256"]
        == hashlib.sha256(
            eval_runner.ASSESSMENT_INSTRUCTIONS.encode("utf-8")
        ).hexdigest()
    )
    assert (
        fingerprints["model_configuration"]["config_sha256"]
        == sha(project.model_dir / "config.json")
    )

    assert manifest["manifest_schema_version"] == 1
    assert manifest["experiment_configuration"] == "base-full"
    assert manifest["split"] == "development"
    assert manifest["case_ids"] == [
        "EVAL-001",
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    ]
    assert manifest["state"] == "completed"
    assert manifest["model"]["identifier"] == "qwen3-4b-4bit"
    assert manifest["generation"] == {
        "temperature": 0.0,
        "max_output_tokens": 512,
        "thinking": "disabled",
    }
    assert manifest["environment"]["python"]
    assert "pydantic" in manifest["environment"]["dependencies"]
    assert manifest["git"]["commit"] is None or isinstance(
        manifest["git"]["commit"], str
    )
    assert len(manifest["execution_sessions"]) == 1
    session = manifest["execution_sessions"][0]
    assert session["status"] == "completed"
    assert session["model_load_seconds"] == 2.0
    assert session["cases_attempted"] == 4
    assert session["cases_completed"] == 4
    assert session["wall_seconds"] is not None


def test_case_result_integrity_checks(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_dir, _ = run_development(project, predict)

    record = read_case(run_dir, "EVAL-001")
    record["prompt_sha256"] = "0" * 64
    with pytest.raises(EvalExperimentError) as excinfo:
        eval_runner._verify_case_record(
            record, run_id=run_dir.name, case_id="EVAL-001"
        )
    assert excinfo.value.code == "corrupt_case_result"

    record = read_case(run_dir, "EVAL-001")
    record["outcome"] = "mystery"
    with pytest.raises(EvalExperimentError):
        eval_runner._verify_case_record(
            record, run_id=run_dir.name, case_id="EVAL-001"
        )


def test_no_overwrite_of_completed_results(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_dir, _ = run_development(project, predict)

    record = read_case(run_dir, "EVAL-001")
    with pytest.raises(EvalExperimentError) as excinfo:
        eval_runner._write_case_result(run_dir, record)
    assert excinfo.value.code == "case_result_exists"

    unchanged = read_case(run_dir, "EVAL-001")
    assert unchanged["completed_at_utc"] == record["completed_at_utc"]


# --- Interruption, resumption and concurrency --------------------------


def interrupting_predict(responses, interrupt_at):
    """Build a FakePredict that interrupts at the given call index."""

    queued = list(responses)
    queued.insert(interrupt_at, KeyboardInterrupt())
    return FakePredict(queued)


def test_interruption_recorded_separately(tmp_path):
    project = make_project(tmp_path)
    predict = interrupting_predict(
        [
            valid_raw("COMP-T-L4-P-002"),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ],
        interrupt_at=1,
    )

    with pytest.raises(KeyboardInterrupt):
        run_development(project, predict)

    run_dirs = list((project.root / "results" / "evaluations").iterdir())
    assert len(run_dirs) == 1
    manifest = read_manifest(run_dirs[0])

    assert manifest["state"] == "interrupted"
    assert len(manifest["execution_sessions"]) == 1
    session = manifest["execution_sessions"][0]
    assert session["status"] == "interrupted"
    assert session["cases_completed"] == 1
    assert session["cases_attempted"] == 2
    assert (run_dirs[0] / "cases" / "EVAL-001.json").is_file()
    assert not (run_dirs[0] / "cases" / "EVAL-002.json").is_file()


def test_resume_skips_completed_cases(tmp_path):
    project = make_project(tmp_path)
    first = interrupting_predict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ],
        interrupt_at=1,
    )

    with pytest.raises(KeyboardInterrupt):
        run_development(project, first)

    run_dir = next(
        (project.root / "results" / "evaluations").iterdir()
    )
    before = (run_dir / "cases" / "EVAL-001.json").read_bytes()

    second = FakePredict(
        [
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    factory = FakeSessionFactory(second, load_seconds=0.5)
    resumed = resume_experiment(
        project,
        run_dir.name,
        session_factory=factory,
        count_input_tokens=fake_count_tokens,
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )

    assert resumed == run_dir
    # The completed case is byte-identical and never rerun.
    assert (run_dir / "cases" / "EVAL-001.json").read_bytes() == before
    assert len(second.calls) == 3
    assert factory.calls == 1

    manifest = read_manifest(run_dir)
    assert manifest["state"] == "completed"
    assert len(manifest["execution_sessions"]) == 2
    assert manifest["execution_sessions"][1]["status"] == "completed"

    for case_id in ("EVAL-001", "EVAL-002", "EVAL-003", "EVAL-004"):
        assert (run_dir / "cases" / f"{case_id}.json").is_file()


def test_resume_does_not_rerun_completed_invalid_or_failed(
    tmp_path,
):
    project = make_project(tmp_path)
    first = interrupting_predict(
        [
            "SYNTHETIC-RAW-MARKER garbage",
            RuntimeError("SYNTHETIC-FAILURE-MARKER boom"),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ],
        interrupt_at=2,
    )
    with pytest.raises(KeyboardInterrupt):
        run_development(project, first)

    run_dir = next(
        (project.root / "results" / "evaluations").iterdir()
    )
    invalid = read_case(run_dir, "EVAL-001")
    failure = read_case(run_dir, "EVAL-002")

    second = FakePredict(
        [
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    resume_experiment(
        project,
        run_dir.name,
        session_factory=FakeSessionFactory(second),
        count_input_tokens=fake_count_tokens,
        count_output_tokens=fake_count_tokens,
        input_tokens_basis="test-input-basis",
        output_tokens_basis="test-output-basis",
    )

    # Only the unfinished cases are executed; the invalid response and
    # the inference failure are completed outcomes and are not rerun.
    assert len(second.calls) == 2
    assert read_case(run_dir, "EVAL-001") == invalid
    assert read_case(run_dir, "EVAL-002") == failure


def test_resume_refuses_changed_experimental_inputs(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_dir, _ = run_development(project, predict)

    changed = json.loads(project.evidence_file.read_text())
    changed[0]["action"] = "SYNTHETIC-CHANGED-MARKER"
    project.evidence_file.write_text(json.dumps(changed))

    with pytest.raises(EvalExperimentError) as excinfo:
        resume_experiment(
            project,
            run_dir.name,
            session_factory=FakeSessionFactory(FakePredict([])),
            count_input_tokens=fake_count_tokens,
            count_output_tokens=fake_count_tokens,
            input_tokens_basis="test-input-basis",
            output_tokens_basis="test-output-basis",
        )
    assert excinfo.value.code == "input_fingerprint_mismatch"
    assert "career_evidence_sha256" in excinfo.value.message


def test_resume_refuses_corrupt_results(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_dir, _ = run_development(project, predict)

    (run_dir / "cases" / "EVAL-002.json").write_text(
        json.dumps({"case_id": "EVAL-002"})
    )

    with pytest.raises(EvalExperimentError) as excinfo:
        resume_experiment(
            project,
            run_dir.name,
            session_factory=FakeSessionFactory(FakePredict([])),
            count_input_tokens=fake_count_tokens,
            count_output_tokens=fake_count_tokens,
            input_tokens_basis="test-input-basis",
            output_tokens_basis="test-output-basis",
        )
    assert excinfo.value.code == "corrupt_case_result"


def test_resume_unknown_experiment_refused(tmp_path):
    project = make_project(tmp_path)

    with pytest.raises(EvalExperimentError) as excinfo:
        resume_experiment(
            project,
            "evaluation-does-not-exist",
            session_factory=FakeSessionFactory(FakePredict([])),
            count_input_tokens=fake_count_tokens,
            count_output_tokens=fake_count_tokens,
            input_tokens_basis="test-input-basis",
            output_tokens_basis="test-output-basis",
        )
    assert excinfo.value.code == "missing_manifest"


def test_concurrent_execution_protection(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_dir, _ = run_development(project, predict)

    (run_dir / eval_runner.LOCK_FILENAME).write_text("{}")

    with pytest.raises(EvalExperimentError) as excinfo:
        resume_experiment(
            project,
            run_dir.name,
            session_factory=FakeSessionFactory(FakePredict([])),
            count_input_tokens=fake_count_tokens,
            count_output_tokens=fake_count_tokens,
            input_tokens_basis="test-input-basis",
            output_tokens_basis="test-output-basis",
        )
    assert excinfo.value.code == "concurrent_execution"

    with pytest.raises(EvalExperimentError):
        with eval_runner._experiment_lock(run_dir):
            pass


# --- Reports ------------------------------------------------------------


def test_complete_synthetic_experiment_metrics(tmp_path):
    """Known four-outcome experiment with hand-verified metrics.

    Case outcomes: correct valid prediction, incorrect valid
    prediction, invalid response, inference failure.
    """

    project = make_project(tmp_path)
    predict = FakePredict(
        [
            # EVAL-001: reference supported, predicted supported.
            valid_raw("COMP-T-L3-D-001", evidence_ids=("EXP-901",)),
            # EVAL-002: reference partially_supported, predicted
            # supported (over-assessment).
            valid_raw(
                "COMP-T-L4-P-002",
                status="supported",
                evidence_ids=("EXP-902",),
            ),
            # EVAL-003: invalid response.
            "SYNTHETIC-RAW-MARKER garbage",
            # EVAL-004: inference failure.
            RuntimeError("SYNTHETIC-FAILURE-MARKER boom"),
        ]
    )

    run_dir, _ = run_development(project, predict)
    summary = json.loads((run_dir / "summary.json").read_text())

    assert summary["completion"]["state"] == "complete"
    execution = summary["execution"]
    assert execution["planned_count"] == 4
    assert execution["completed_count"] == 4
    assert execution["pending_count"] == 0
    assert execution["valid_count"] == 2
    assert execution["invalid_count"] == 1
    assert execution["inference_failure_count"] == 1
    assert execution["inference_success_count"] == 3
    assert execution["validation_pass_rate"] == pytest.approx(2 / 3)
    assert execution["valid_coverage_of_completed"] == pytest.approx(
        0.5
    )
    assert execution["validation_error_counts"] == {
        "malformed_json": 1
    }

    classification = summary["classification"]
    assert classification["correct_count"] == 1
    assert classification["incorrect_valid_count"] == 1
    assert classification["valid_only_accuracy"] == 0.5
    assert classification["end_to_end_accuracy"] == 0.25

    supported = classification["end_to_end"]["supported"]
    assert supported["true_positives"] == 1
    assert supported["false_positives"] == 1
    assert supported["false_negatives"] == 1
    assert supported["precision"] == 0.5
    assert supported["recall"] == 0.5
    assert supported["f1"] == 0.5
    # Per-class F1 from counts: reference-supported classes with no
    # correct predictions score 0, not null.
    assert (
        classification["end_to_end"]["partially_supported"]["f1"]
        == 0.0
    )
    assert (
        classification["end_to_end"]["insufficient_evidence"]["f1"]
        == 0.0
    )
    # Valid-only macro: (2/3 + 0) / 2 — partial is reference-supported
    # in the valid population and stays in the average.
    assert classification["macro_f1_valid_only"] == pytest.approx(
        1 / 3
    )
    assert classification["macro_f1_valid_only_included"] == [
        "supported",
        "partially_supported",
    ]
    assert classification["macro_f1_valid_only_excluded"] == [
        "insufficient_evidence",
    ]
    # End-to-end macro: (0.5 + 0 + 0) / 3 — all three classes have
    # reference support among completed cases.
    assert classification["macro_f1_end_to_end"] == pytest.approx(
        1 / 6
    )
    assert classification["macro_f1_end_to_end_included"] == [
        "supported",
        "partially_supported",
        "insufficient_evidence",
    ]
    assert classification["macro_f1_end_to_end_excluded"] == []
    assert classification["micro_f1_end_to_end"] == pytest.approx(
        1 / 3
    )
    matrix = classification["confusion_matrix"]
    assert matrix["supported"]["supported"] == 1
    assert matrix["supported"]["inference_failure"] == 1
    assert matrix["partially_supported"]["supported"] == 1
    assert matrix["insufficient_evidence"]["invalid_response"] == 1

    directional = summary["directional_errors"]
    assert directional["denominator"] == 2
    assert directional["correct_count"] == 1
    assert directional["over_assessment_count"] == 1
    assert directional["over_assessment_rate"] == 0.5
    assert directional["under_assessment_count"] == 0
    assert directional["severe_over_assessment_count"] == 0

    evidence = summary["evidence"]
    assert evidence["scored_cases"] == 2
    assert evidence["coverage_of_completed"] == 0.5
    assert evidence["macro_strict_f1"] == 1.0
    assert evidence["micro_strict_precision"] == 1.0
    assert evidence["micro_essential_recall"] == 1.0
    assert evidence["irrelevant_citations_total"] == 0
    assert evidence["missed_essential_total"] == 0
    assert evidence["exact_match_count"] == 2

    performance = summary["performance"]
    assert performance["measured_samples"] == 4
    assert performance["attempted_cases"] == 4
    assert performance["output_tokens_basis"] == "test-output-basis"

    assert {item["case_id"] for item in summary["per_case"]} == {
        "EVAL-001",
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    }


def test_breakdowns_by_level_and_pillar(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_dir, _ = run_development(project, predict)
    summary = json.loads((run_dir / "summary.json").read_text())

    by_level = summary["breakdowns"]["by_level"]
    assert set(by_level) == {"L1", "L2", "L3", "L4"}
    assert by_level["L3"]["planned_count"] == 1
    assert by_level["L3"]["completed_count"] == 1
    assert by_level["L3"]["correct_count"] == 1

    by_pillar = summary["breakdowns"]["by_pillar"]
    assert set(by_pillar) == {"Delivery", "People", "Value"}
    assert by_pillar["Delivery"]["planned_count"] == 2


def test_incomplete_reports_marked_provisional(tmp_path):
    project = make_project(tmp_path)
    predict = interrupting_predict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ],
        interrupt_at=1,
    )
    with pytest.raises(KeyboardInterrupt):
        run_development(project, predict)

    run_dir = next(
        (project.root / "results" / "evaluations").iterdir()
    )
    summary = write_reports(project, run_dir.name)

    assert summary["completion"]["state"] == "provisional"
    assert summary["execution"]["pending_count"] == 3
    assert list(summary["execution"]["unfinished_case_ids"]) == [
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    ]
    report = (run_dir / "report.md").read_text()
    assert "PROVISIONAL" in report
    assert "provisional" in " ".join(summary["limitations"]).lower()


def test_reports_reconstructed_without_inference(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_dir, _ = run_development(project, predict)
    first = json.loads((run_dir / "summary.json").read_text())

    # Reconstruction performs no inference: only persisted outcomes
    # and the verified reference dataset are read. Compare after a
    # JSON round trip so tuples and lists are equivalent.
    second = json.loads(json.dumps(write_reports(project, run_dir.name)))

    for key in (
        "execution",
        "classification",
        "directional_errors",
        "evidence",
        "performance",
        "per_case",
        "breakdowns",
    ):
        assert second[key] == first[key]

    # Raw model responses stay in case files, not in reports.
    summary_text = (run_dir / "summary.json").read_text()
    report_text = (run_dir / "report.md").read_text()
    assert "Synthetic reasoning grounded" not in summary_text
    assert "Synthetic reasoning grounded" not in report_text
    assert "SECRET-REASONING-MARKER" not in report_text


def test_reports_refuse_changed_reference_dataset(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            valid_raw("COMP-T-L1-D-004", evidence_ids=("EXP-903",)),
        ]
    )
    run_dir, _ = run_development(project, predict)

    changed = json.loads(project.evaluation_file.read_text())
    changed["cases"][0]["annotation_confidence"] = "low"
    project.evaluation_file.write_text(json.dumps(changed))

    with pytest.raises(EvalExperimentError) as excinfo:
        write_reports(project, run_dir.name)
    assert excinfo.value.code == "dataset_fingerprint_mismatch"


def test_review_template_covers_valid_predictions(tmp_path):
    project = make_project(tmp_path)
    predict = FakePredict(
        [
            valid_raw("COMP-T-L3-D-001"),
            valid_raw(
                "COMP-T-L4-P-002",
                status="partially_supported",
                evidence_ids=("EXP-902",),
            ),
            valid_raw(
                "COMP-A-L2-V-003",
                status="insufficient_evidence",
                evidence_ids=(),
            ),
            "SYNTHETIC-RAW-MARKER garbage",
        ]
    )
    run_dir, _ = run_development(project, predict)
    template = (run_dir / "review_template.md").read_text()

    assert "Reasoning correctness" in template
    assert "Evidence grounding" in template
    assert "Missing-evidence quality" in template
    assert "0 = incorrect" in template
    assert "1 = partially correct" in template
    assert "2 = correct" in template
    assert "EVAL-001" in template
    assert "EVAL-002" in template
    assert "EVAL-003" in template
    # The invalid case is not a valid prediction: nothing to review.
    assert "EVAL-004" not in template


# --- CLI behaviour ------------------------------------------------------


def test_cli_usage_errors(tmp_path, monkeypatch, capsys):
    project = make_project(tmp_path)
    wire_cli(monkeypatch)

    assert (
        main(["evaluate"], paths=project) == cli.EXIT_USAGE
    )
    assert (
        main(
            ["evaluate", "--resume", "x", "--split", "development"],
            paths=project,
        )
        == cli.EXIT_USAGE
    )
    assert (
        main(
            ["evaluate", "--resume", "x", "--dry-run"],
            paths=project,
        )
        == cli.EXIT_USAGE
    )
    assert "Error:" in capsys.readouterr().err


def test_cli_evaluate_and_eval_report(tmp_path, monkeypatch, capsys):
    project = make_project(tmp_path)
    model = FakeModel(
        response=valid_raw("COMP-T-L3-D-001", evidence_ids=("EXP-901",))
    )
    wire_cli(monkeypatch, model=model)

    code = main(["evaluate", "--split", "development"], paths=project)
    captured = capsys.readouterr()

    assert code == cli.EXIT_OK
    assert "Experiment complete: evaluation-" in captured.out
    assert "[1/4] EVAL-001 — valid —" in captured.out
    # Exactly one model load and one inference per case.
    assert len(model.calls) == 4

    run_dirs = list((project.root / "results" / "evaluations").iterdir())
    assert len(run_dirs) == 1
    run_id = run_dirs[0].name

    code = main(["eval-report", run_id], paths=project)
    captured = capsys.readouterr()
    assert code == cli.EXIT_OK
    assert f"Evaluation report: {run_id}" in captured.out
    assert "State: complete" in captured.out
    assert "Planned cases: 4" in captured.out

    code = main(["eval-report", "evaluation-nope"], paths=project)
    assert code == cli.EXIT_DATA


def test_cli_resume_uses_manifest_configuration(
    tmp_path, monkeypatch, capsys
):
    project = make_project(tmp_path)
    first_model = FakeModel(
        error=KeyboardInterrupt()
    )
    wire_cli(monkeypatch, model=first_model)

    code = main(["evaluate", "--split", "development"], paths=project)
    assert code == cli.EXIT_INTERRUPTED
    assert "Interrupted." in capsys.readouterr().err

    run_dirs = list((project.root / "results" / "evaluations").iterdir())
    run_id = run_dirs[0].name

    second_model = FakeModel(
        response=valid_raw("COMP-T-L3-D-001", evidence_ids=("EXP-901",))
    )
    wire_cli(monkeypatch, model=second_model)

    code = main(["evaluate", "--resume", run_id], paths=project)
    captured = capsys.readouterr()

    assert code == cli.EXIT_OK
    assert f"Experiment complete: {run_id}" in captured.out
    manifest = read_manifest(run_dirs[0])
    assert manifest["state"] == "completed"
    assert len(manifest["execution_sessions"]) == 2


def test_confidential_error_content_not_printed(
    tmp_path, monkeypatch, capsys
):
    project = make_project(tmp_path)
    model = FakeModel(
        error=RuntimeError("SYNTHETIC-FAILURE-MARKER boom")
    )
    wire_cli(monkeypatch, model=model)

    code = main(["evaluate", "--split", "development"], paths=project)
    captured = capsys.readouterr()

    # Completed inference failures are experimental outcomes, not
    # infrastructure failures.
    assert code == cli.EXIT_OK
    assert "SYNTHETIC-FAILURE-MARKER" not in captured.out
    assert "SYNTHETIC-FAILURE-MARKER" not in captured.err
    assert "inference_failure" in captured.out


def test_existing_cli_functionality_preserved(tmp_path, monkeypatch):
    project = make_project(tmp_path)
    model = FakeModel(
        response=valid_raw("COMP-T-L3-D-001", evidence_ids=("EXP-901",))
    )
    wire_cli(monkeypatch, model=model)

    assert main(["list"], paths=project) == cli.EXIT_OK
    assert main(["scope"], paths=project) == cli.EXIT_OK
    assert (
        main(["assess", "COMP-T-L3-D-001"], paths=project)
        == cli.EXIT_OK
    )
    assert (
        len(list(project.assessments_dir.glob("*.json"))) == 1
    )
