
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from careerlens import cli
from careerlens.cli import ProjectPaths, main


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
        "id": "COMP-P-L2-D-001",
        "track": "PPM",
        "level": "L2",
        "pillar": "Delivery",
        "requirement": "Synthetic requirement delta",
        "source_page": 4,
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
]


def context_record(
    record_id, requirement, page, category="level_persona"
):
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


def make_project(
    tmp_path,
    *,
    ambiguous=False,
    context_limit=40960,
    revision=None,
    duplicate_context=False,
    invalid_evidence=False,
):
    root = Path(tmp_path)
    framework = root / "data" / "framework"
    evidence_dir = root / "data" / "evidence"
    framework.mkdir(parents=True)
    evidence_dir.mkdir(parents=True)

    (framework / "competencies.json").write_text(
        json.dumps(COMPETENCIES)
    )

    review = [
        context_record("CTX-R-001", "Synthetic context alpha", 5)
    ]
    guidance = [
        context_record(
            "CTX-G-001",
            "Synthetic context beta",
            6,
            category="assessment_guidance",
        )
    ]
    scope = [
        {"id": "CTX-R-001", "scope": "TECH", "reason": "Synthetic"},
        {"id": "CTX-G-001", "scope": "SHARED", "reason": "Synthetic"},
    ]

    if ambiguous:
        review.append(
            context_record(
                "CTX-X-001", "Synthetic context gamma", 7
            )
        )
        scope.append(
            {
                "id": "CTX-X-001",
                "scope": "AMBIGUOUS",
                "reason": "Synthetic",
            }
        )

    if duplicate_context:
        guidance.append(
            context_record(
                "CTX-R-001",
                "Synthetic duplicate",
                8,
                category="assessment_guidance",
            )
        )

    (framework / "competencies_review.json").write_text(
        json.dumps(review)
    )
    (framework / "framework_guidance.json").write_text(
        json.dumps(guidance)
    )
    (framework / "context_scope.json").write_text(
        json.dumps(scope)
    )

    if invalid_evidence:
        evidence = [
            {
                "id": "EXP-903",
                "title": ["MARKER-SENSITIVE"],
                "organisation": "Example organisation",
                "situation": "Synthetic situation",
                "action": "Synthetic action",
                "source": "Synthetic test fixture",
            }
        ]
    else:
        evidence = EVIDENCE
    (evidence_dir / "career.json").write_text(
        json.dumps(evidence)
    )

    model_dir = root / "models" / "qwen3-4b-4bit"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"max_position_embeddings": context_limit})
    )
    if revision:
        metadata_dir = (
            model_dir / ".cache" / "huggingface" / "download"
        )
        metadata_dir.mkdir(parents=True)
        (metadata_dir / "config.json.metadata").write_text(
            f"{revision}\netag\n1700000000.0\n"
        )

    return ProjectPaths(root=root)


# --- Fake inference components ----------------------------------------


class FakeTokenizer:
    def __init__(self, tokens_per_call=None):
        self.tokens_per_call = tokens_per_call
        self.template_calls = []

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        self.template_calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": enable_thinking,
            }
        )
        return "FORMATTED[" + messages[0]["content"] + "]"

    def encode(self, text):
        if self.tokens_per_call is not None:
            return list(range(self.tokens_per_call))
        return text.split()


class FakeModel:
    def __init__(self, response=None, error=None):
        self.response = (
            response if response is not None else valid_raw()
        )
        self.error = error
        self.calls = []

    def respond(self, prompt, max_tokens=512, temperature=0.0):
        self.calls.append(
            {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if self.error is not None:
            raise self.error
        return self.response


def valid_raw(
    competency_id="COMP-T-L4-P-002",
    evidence_ids=("EXP-901",),
    status="partially_supported",
    reasoning="Synthetic reasoning grounded in evidence.",
    missing_evidence=None,
):
    return json.dumps(
        {
            "competency_id": competency_id,
            "evidence_ids": list(evidence_ids),
            "status": status,
            "reasoning": reasoning,
            "missing_evidence": (
                missing_evidence
                if missing_evidence is not None
                else ["A synthetic gap description."]
            ),
        }
    )


def wire(monkeypatch, *, tokenizer=None, model=None):
    tokenizer = tokenizer if tokenizer is not None else FakeTokenizer()
    model = model if model is not None else FakeModel()
    monkeypatch.setattr(
        cli, "_load_tokenizer", lambda model_dir: tokenizer
    )
    monkeypatch.setattr(
        cli, "_load_model", lambda model_dir: model
    )
    return tokenizer, model


def result_files(paths):
    return sorted(paths.assessments_dir.glob("*.json"))


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path)


# --- Help and argument parsing ----------------------------------------


def test_help_exits_zero_and_lists_commands(capsys):
    code = main(["--help"])
    out = capsys.readouterr().out

    assert code == 0
    assert "usage:" in out
    for command in ("list", "scope", "assess"):
        assert command in out


def test_assess_help_exits_zero(capsys):
    code = main(["assess", "--help"])
    out = capsys.readouterr().out

    assert code == 0
    assert "--dry-run" in out


def test_missing_subcommand_is_usage_error():
    assert main([]) == cli.EXIT_USAGE


def test_unknown_subcommand_is_usage_error():
    assert main(["compute"]) == cli.EXIT_USAGE


def test_invalid_level_filter_is_usage_error():
    assert main(["list", "--level", "L9"]) == cli.EXIT_USAGE


def test_assess_rejects_list_filters():
    code = main(
        ["assess", "COMP-T-L4-P-002", "--level", "L4"]
    )
    assert code == cli.EXIT_USAGE


# --- List command ------------------------------------------------------


def test_list_shows_applicable_competencies(project, capsys):
    assert main(["list"], paths=project) == cli.EXIT_OK
    out = capsys.readouterr().out

    assert (
        "COMP-T-L3-D-001  L3  Delivery  Synthetic requirement alpha"
        in out
    )
    assert "COMP-T-L4-P-002" in out
    assert "COMP-A-L2-V-003" in out
    assert "COMP-P-L2-D-001" not in out


def test_list_level_filter(project, capsys):
    assert (
        main(["list", "--level", "L4"], paths=project) == cli.EXIT_OK
    )
    out = capsys.readouterr().out

    assert "COMP-T-L4-P-002" in out
    assert "COMP-T-L3-D-001" not in out
    assert "COMP-A-L2-V-003" not in out


def test_list_pillar_filter(project, capsys):
    assert (
        main(["list", "--pillar", "Value"], paths=project)
        == cli.EXIT_OK
    )
    out = capsys.readouterr().out

    assert "COMP-A-L2-V-003" in out
    assert "COMP-T-L3-D-001" not in out


def test_list_combined_filters(project, capsys):
    assert (
        main(
            ["list", "--level", "L2", "--pillar", "Value"],
            paths=project,
        )
        == cli.EXIT_OK
    )
    out = capsys.readouterr().out

    assert "COMP-A-L2-V-003" in out
    assert "COMP-T-L3-D-001" not in out
    assert "COMP-T-L4-P-002" not in out


def test_list_empty_filter_result(project, capsys):
    assert (
        main(
            ["list", "--level", "L3", "--pillar", "People"],
            paths=project,
        )
        == cli.EXIT_OK
    )
    out = capsys.readouterr().out

    assert (
        "No applicable competencies match the given filters." in out
    )


def test_list_is_deterministically_ordered(project, capsys):
    main(["list"], paths=project)
    first = capsys.readouterr().out
    main(["list"], paths=project)
    second = capsys.readouterr().out

    assert first == second
    ids = [
        line.split("  ", 1)[0] for line in first.splitlines()
    ]
    assert ids == sorted(ids)


# --- Scope command -----------------------------------------------------


def test_scope_reports_counts(project, capsys):
    assert main(["scope"], paths=project) == cli.EXIT_OK
    out = capsys.readouterr().out

    assert "Competencies retained: 3" in out
    assert "Competencies excluded: 1" in out
    assert "Framework context retained: 2" in out
    assert "Framework context excluded: 0" in out
    assert "TECH=1 SHARED=1 PPM=0 PD=0 AMBIGUOUS=0" in out
    assert "Ambiguous context records: 0" in out
    assert "Career evidence records: 2" in out
    assert "Scope validation: OK" in out


def test_scope_uses_both_context_files(project, capsys):
    assert main(["scope"], paths=project) == cli.EXIT_OK
    out = capsys.readouterr().out

    # One record per context file: retained counts prove that both
    # files are loaded and combined.
    assert "Framework context retained: 2" in out


def test_duplicate_context_ids_across_files_rejected(
    tmp_path, capsys
):
    project = make_project(tmp_path, duplicate_context=True)

    assert main(["scope"], paths=project) == cli.EXIT_DATA
    err = capsys.readouterr().err

    assert "Data error" in err
    assert "Duplicate framework context ID" in err


def test_missing_dataset_fails_with_exit_3(project, capsys):
    project.competencies_file.unlink()

    assert main(["list"], paths=project) == cli.EXIT_DATA
    assert "Data error" in capsys.readouterr().err


def test_invalid_dataset_record_never_leaks_input_values(
    tmp_path, capsys
):
    project = make_project(tmp_path, invalid_evidence=True)

    assert main(["list"], paths=project) == cli.EXIT_DATA
    captured = capsys.readouterr()

    assert "Invalid dataset record" in captured.err
    assert "MARKER-SENSITIVE" not in captured.out + captured.err


def test_ambiguous_scope_refuses_assessment(
    tmp_path, monkeypatch, capsys
):
    project = make_project(tmp_path, ambiguous=True)
    tokenizer_loader = Mock(
        side_effect=AssertionError("tokenizer loaded")
    )
    model_loader = Mock(
        side_effect=AssertionError("model loaded")
    )
    monkeypatch.setattr(cli, "_load_tokenizer", tokenizer_loader)
    monkeypatch.setattr(cli, "_load_model", model_loader)

    code = main(
        ["assess", "COMP-T-L4-P-002", "--dry-run"], paths=project
    )

    assert code == cli.EXIT_DATA
    assert "Refusing assessment" in capsys.readouterr().err
    tokenizer_loader.assert_not_called()
    model_loader.assert_not_called()


def test_ambiguous_scope_reported_by_scope_command(
    tmp_path, capsys
):
    project = make_project(tmp_path, ambiguous=True)

    assert main(["scope"], paths=project) == cli.EXIT_DATA
    out = capsys.readouterr().out

    assert "AMBIGUOUS=1" in out
    assert "Scope validation: FAILED" in out


def test_list_succeeds_with_ambiguous_scope(tmp_path, capsys):
    project = make_project(tmp_path, ambiguous=True)

    assert main(["list"], paths=project) == cli.EXIT_OK
    assert "COMP-T-L4-P-002" in capsys.readouterr().out


# --- Competency resolution --------------------------------------------


def test_unknown_competency_id(project, monkeypatch, capsys):
    model_loader = Mock()
    monkeypatch.setattr(cli, "_load_model", model_loader)

    assert (
        main(["assess", "COMP-NOPE-001"], paths=project)
        == cli.EXIT_USAGE
    )
    assert "Unknown competency ID" in capsys.readouterr().err
    model_loader.assert_not_called()


def test_excluded_competency_id(project, monkeypatch, capsys):
    model_loader = Mock()
    monkeypatch.setattr(cli, "_load_model", model_loader)

    assert (
        main(["assess", "COMP-P-L2-D-001"], paths=project)
        == cli.EXIT_USAGE
    )
    assert "excluded" in capsys.readouterr().err
    model_loader.assert_not_called()


# --- Dry-run preflight -------------------------------------------------


def test_dry_run_reports_token_measurement(
    project, monkeypatch, capsys
):
    tokenizer = FakeTokenizer(tokens_per_call=1000)
    model = FakeModel()
    wire(monkeypatch, tokenizer=tokenizer, model=model)

    code = main(
        ["assess", "COMP-T-L4-P-002", "--dry-run"], paths=project
    )
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "Target competency: COMP-T-L4-P-002" in out
    assert "Context configuration: technology-full" in out
    assert "Framework context records: 2" in out
    assert "Evidence records: 2" in out
    assert "Input tokens: 1000" in out
    assert "Reserved output budget: 512" in out
    assert "Configured context limit: 40960" in out
    assert "Remaining token capacity: 39448" in out
    assert "Dry run complete" in out
    assert model.calls == []


def test_dry_run_uses_generation_chat_formatting(
    project, monkeypatch
):
    tokenizer, _ = wire(monkeypatch)

    main(
        ["assess", "COMP-T-L4-P-002", "--dry-run"], paths=project
    )

    call = tokenizer.template_calls[0]
    assert call["tokenize"] is False
    assert call["add_generation_prompt"] is True
    assert call["enable_thinking"] is False
    assert len(call["messages"]) == 1
    assert call["messages"][0]["role"] == "user"
    assert "target_competency" in call["messages"][0]["content"]


def test_dry_run_does_not_load_model_or_write_results(
    project, monkeypatch, capsys
):
    model_loader = Mock()
    monkeypatch.setattr(cli, "_load_model", model_loader)
    wire(monkeypatch)

    code = main(
        ["assess", "COMP-T-L4-P-002", "--dry-run"], paths=project
    )

    assert code == cli.EXIT_OK
    model_loader.assert_not_called()
    assert not project.assessments_dir.exists()


def test_context_budget_exact_fit_succeeds(
    tmp_path, monkeypatch, capsys
):
    project = make_project(tmp_path, context_limit=1000)
    wire(
        monkeypatch,
        tokenizer=FakeTokenizer(tokens_per_call=488),
    )

    code = main(
        ["assess", "COMP-T-L4-P-002", "--dry-run"], paths=project
    )
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert "Remaining token capacity: 0" in out


def test_context_overflow_fails_with_exit_4(
    tmp_path, monkeypatch, capsys
):
    project = make_project(tmp_path, context_limit=1000)
    _, model = wire(
        monkeypatch,
        tokenizer=FakeTokenizer(tokens_per_call=489),
    )

    code = main(
        ["assess", "COMP-T-L4-P-002", "--dry-run"], paths=project
    )
    err = capsys.readouterr().err

    assert code == cli.EXIT_CONTEXT_LIMIT
    assert "Context budget exceeded" in err
    assert model.calls == []
    assert not project.assessments_dir.exists()


def test_list_and_scope_do_not_load_model(
    project, monkeypatch, capsys
):
    model_loader = Mock(
        side_effect=AssertionError("model loaded")
    )
    tokenizer_loader = Mock(
        side_effect=AssertionError("tokenizer loaded")
    )
    monkeypatch.setattr(cli, "_load_model", model_loader)
    monkeypatch.setattr(cli, "_load_tokenizer", tokenizer_loader)

    assert main(["list"], paths=project) == cli.EXIT_OK
    assert main(["scope"], paths=project) == cli.EXIT_OK

    model_loader.assert_not_called()
    tokenizer_loader.assert_not_called()


# --- Assessment execution ----------------------------------------------


def test_successful_assessment_end_to_end(
    project, monkeypatch, capsys
):
    _, model = wire(monkeypatch)

    code = main(["assess", "COMP-T-L4-P-002"], paths=project)
    out = capsys.readouterr().out

    assert code == cli.EXIT_OK
    assert (
        "structurally accepted (not necessarily factually correct)"
        in out
    )
    assert "Status: partially_supported" in out
    assert "Cited evidence: EXP-901" in out
    assert "A synthetic gap description." in out
    assert len(model.calls) == 1
    assert model.calls[0]["max_tokens"] == 512
    assert model.calls[0]["temperature"] == 0.0
    assert len(result_files(project)) == 1


def test_prompt_builder_receives_full_context_and_evidence(
    project, monkeypatch
):
    captured = {}
    real_builder = cli.build_assessment_prompt

    def spy(competency, evidence, context):
        captured["evidence"] = [record.id for record in evidence]
        captured["context"] = [record.id for record in context]
        return real_builder(competency, evidence, context)

    monkeypatch.setattr(cli, "build_assessment_prompt", spy)
    wire(monkeypatch)

    assert (
        main(["assess", "COMP-T-L4-P-002"], paths=project)
        == cli.EXIT_OK
    )
    assert sorted(captured["context"]) == [
        "CTX-G-001",
        "CTX-R-001",
    ]
    assert sorted(captured["evidence"]) == ["EXP-901", "EXP-902"]


def test_validator_receives_exact_supplied_evidence(
    project, monkeypatch
):
    captured = {}
    real_validator = cli.validate_assessment

    def spy(raw_response, competency, evidence):
        captured["evidence"] = [record.id for record in evidence]
        captured["raw"] = raw_response
        return real_validator(raw_response, competency, evidence)

    monkeypatch.setattr(cli, "validate_assessment", spy)
    _, model = wire(monkeypatch)

    assert (
        main(["assess", "COMP-T-L4-P-002"], paths=project)
        == cli.EXIT_OK
    )
    assert sorted(captured["evidence"]) == ["EXP-901", "EXP-902"]
    assert captured["raw"] == model.response


def test_invalid_model_response_rejected_with_exit_5(
    project, monkeypatch, capsys
):
    raw = json.dumps(
        {
            "competency_id": "COMP-T-L4-P-002",
            "evidence_ids": ["EXP-901"],
            "status": "partially_supported",
            "reasoning": "Synthetic reasoning.",
            "missing_evidence": ["EXP-902"],
        }
    )
    _, model = wire(
        monkeypatch, model=FakeModel(response=raw)
    )

    code = main(["assess", "COMP-T-L4-P-002"], paths=project)
    err = capsys.readouterr().err

    assert code == cli.EXIT_VALIDATION
    assert "id_only_missing_evidence_entry" in err
    assert "instead of describing evidence gaps" in err
    assert len(model.calls) == 1
    assert len(result_files(project)) == 1


def test_raw_response_preserved_and_not_leaked(
    project, monkeypatch, capsys
):
    raw = valid_raw() + "\nSYNTHETIC-RAW-MARKER trailing note."
    wire(monkeypatch, model=FakeModel(response=raw))

    code = main(["assess", "COMP-T-L4-P-002"], paths=project)
    captured = capsys.readouterr()

    assert code == cli.EXIT_VALIDATION
    assert "SYNTHETIC-RAW-MARKER" not in captured.out + captured.err

    record = json.loads(result_files(project)[0].read_text())
    assert record["raw_response"] == raw


def test_no_raw_response_leak_on_success(
    project, monkeypatch, capsys
):
    wire(monkeypatch, model=FakeModel(response=valid_raw()))

    main(["assess", "COMP-T-L4-P-002"], paths=project)
    out = capsys.readouterr().out

    assert valid_raw() not in out
    assert "Reasoning: Synthetic reasoning grounded in evidence." in out


# --- Failure handling --------------------------------------------------


def test_inference_failure_recorded(project, monkeypatch, capsys):
    model = FakeModel(
        error=RuntimeError("SYNTHETIC-FAILURE-MARKER boom")
    )
    wire(monkeypatch, model=model)

    code = main(["assess", "COMP-T-L4-P-002"], paths=project)
    err = capsys.readouterr().err

    assert code == cli.EXIT_FAILURE
    assert "Inference failed (RuntimeError)" in err
    assert "SYNTHETIC-FAILURE-MARKER" not in err

    record = json.loads(result_files(project)[0].read_text())
    assert record["failure"]["stage"] == "inference"
    assert record["failure"]["error_type"] == "RuntimeError"
    assert record["raw_response"] is None
    assert record["validation"] is None
    assert len(model.calls) == 1


def test_model_load_failure_recorded(project, monkeypatch, capsys):
    wire(monkeypatch)
    model_loader = Mock(
        side_effect=RuntimeError("load exploded")
    )
    monkeypatch.setattr(cli, "_load_model", model_loader)

    code = main(["assess", "COMP-T-L4-P-002"], paths=project)

    assert code == cli.EXIT_FAILURE
    record = json.loads(result_files(project)[0].read_text())
    assert record["failure"]["stage"] == "model_load"
    assert len(result_files(project)) == 1


def test_persistence_failure_not_reported_as_success(
    project, monkeypatch, capsys
):
    wire(monkeypatch)
    monkeypatch.setattr(
        cli,
        "_write_result",
        Mock(side_effect=OSError("synthetic disk failure")),
    )

    code = main(["assess", "COMP-T-L4-P-002"], paths=project)
    captured = capsys.readouterr()

    assert code == cli.EXIT_FAILURE
    assert "could not be saved" in captured.err
    assert "not reported as completed" in captured.err
    assert "structurally accepted" not in captured.out


# --- Result persistence ------------------------------------------------


def test_result_filenames_unique(project, monkeypatch):
    wire(monkeypatch)

    assert (
        main(["assess", "COMP-T-L4-P-002"], paths=project)
        == cli.EXIT_OK
    )
    assert (
        main(["assess", "COMP-T-L4-P-002"], paths=project)
        == cli.EXIT_OK
    )

    files = result_files(project)
    assert len(files) == 2
    assert files[0].name != files[1].name


def test_existing_results_never_overwritten(
    project, monkeypatch, capsys
):
    wire(monkeypatch)
    monkeypatch.setattr(
        cli, "_new_run_id", lambda now: "fixed-run-id"
    )

    project.assessments_dir.mkdir(parents=True)
    existing = project.assessments_dir / "fixed-run-id.json"
    sentinel = {"run_id": "fixed-run-id", "sentinel": True}
    existing.write_text(json.dumps(sentinel))

    code = main(["assess", "COMP-T-L4-P-002"], paths=project)
    err = capsys.readouterr().err

    assert code == cli.EXIT_FAILURE
    assert "could not be saved" in err
    assert json.loads(existing.read_text()) == sentinel
    assert list(project.assessments_dir.glob(".*.tmp")) == []
    assert len(result_files(project)) == 1


def test_result_metadata_and_prompt_hash(
    project, monkeypatch
):
    raw = valid_raw()
    wire(monkeypatch, model=FakeModel(response=raw))

    main(["assess", "COMP-T-L4-P-002"], paths=project)

    result_file = result_files(project)[0]
    record = json.loads(result_file.read_text())

    assert record["run_id"] in result_file.name
    assert record["timestamp_utc"].endswith("Z")
    assert record["competency_id"] == "COMP-T-L4-P-002"
    assert record["context_configuration"] == "technology-full"
    assert record["framework_context_ids"] == [
        "CTX-R-001",
        "CTX-G-001",
    ]
    assert record["evidence_ids"] == ["EXP-901", "EXP-902"]
    assert record["prompt_sha256"] == hashlib.sha256(
        record["prompt"].encode("utf-8")
    ).hexdigest()
    assert record["generation"] == {
        "temperature": 0.0,
        "max_output_tokens": 512,
        "thinking": "disabled",
    }
    assert record["input_tokens"] > 0
    assert record["output_tokens"] == len(raw.split())
    assert "estimated" in record["output_tokens_basis"]
    assert record["model_load_seconds"] is not None
    assert record["inference_seconds"] is not None
    assert record["validation"] == {
        "success": True,
        "error_code": None,
        "message": None,
    }
    assert record["assessment"]["status"] == "partially_supported"
    assert record["raw_response"] == raw
    assert record["failure"] is None


def test_model_revision_recorded_from_local_metadata(
    tmp_path, monkeypatch
):
    project = make_project(
        tmp_path, revision="abc123def456"
    )
    wire(monkeypatch)

    main(["assess", "COMP-T-L4-P-002"], paths=project)

    record = json.loads(result_files(project)[0].read_text())
    assert record["model"]["revision"] == "abc123def456"
    assert (
        record["model"]["revision_source"]
        == "local huggingface download metadata"
    )


def test_model_revision_unavailable_is_null(project, monkeypatch):
    wire(monkeypatch)

    main(["assess", "COMP-T-L4-P-002"], paths=project)

    record = json.loads(result_files(project)[0].read_text())
    assert record["model"]["revision"] is None
    assert record["model"]["revision_source"] == "unavailable"


def test_dry_run_creates_no_result_file(project, monkeypatch):
    wire(monkeypatch)

    main(
        ["assess", "COMP-T-L4-P-002", "--dry-run"], paths=project
    )

    assert not project.assessments_dir.exists()


# --- Exit codes --------------------------------------------------------


def test_documented_exit_codes():
    assert cli.EXIT_OK == 0
    assert cli.EXIT_FAILURE == 1
    assert cli.EXIT_USAGE == 2
    assert cli.EXIT_DATA == 3
    assert cli.EXIT_CONTEXT_LIMIT == 4
    assert cli.EXIT_VALIDATION == 5
