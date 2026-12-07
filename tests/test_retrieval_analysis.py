"""Synthetic tests for the development-only retrieval analysis.

Everything runs against synthetic datasets and temporary directories.
No real model weights are loaded, no inference is executed and no real
evaluation data is read. The holdout fixtures carry sentinel markers
that must never reach any analysis output.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from careerlens import cli, retrieval_analysis
from careerlens.assessment import build_assessment_prompt
from careerlens.cli import ProjectPaths, main
from careerlens.retrieval import BM25Index, RetrievalConfig
from careerlens.retrieval_analysis import (
    PRIMARY_TOP_K,
    SENSITIVITY_TOP_K,
    RetrievalAnalysisError,
    analyse_retrieval,
    write_retrieval_analysis,
)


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

EVIDENCE = [
    {
        "id": "EXP-901",
        "title": "Alphabeta platform migration",
        "organisation": "Example organisation",
        "situation": "Alphabeta platform needed migration",
        "action": "Ran the alphabeta platform migration",
        "outcome": "Alphabeta platform migration finished",
        "source": "Synthetic test fixture",
        "limitations": [],
    },
    {
        "id": "EXP-902",
        "title": "Monitoring dashboard",
        "organisation": "Example organisation",
        "situation": "Quarterly budget forecasting needed dashboards",
        "action": "Built the quarterly budget forecasting dashboard",
        "outcome": None,
        "source": "Synthetic test fixture",
        "limitations": [],
    },
    {
        "id": "EXP-903",
        "title": "Mentorship coaching sessions",
        "organisation": "Example organisation",
        "situation": "Held mentorship coaching sessions",
        "action": "Ran mentorship coaching sessions",
        "outcome": "Mentorship coaching continued",
        "source": "Synthetic test fixture",
        "limitations": [],
    },
    {
        "id": "EXP-904",
        "title": "Finance planning cycle",
        "organisation": "Example organisation",
        "situation": "Owned the finance planning cycle",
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


# Development cases with hand-designed retrieval behaviour:
# EVAL-001: required evidence is retrieved; supplementary is not.
# EVAL-002: vocabulary mismatch; only a non-annotated record matches.
# EVAL-003: no lexical overlap at all (empty retrieval).
# EVAL-004: no annotated gold evidence (annotations say out of scope).
DEFAULT_CASES = [
    evaluation_case(
        "EVAL-001",
        "COMP-T-L3-D-001",
        expected=("EXP-901",),
        acceptable=("EXP-902",),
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
    (evidence_dir / "career.json").write_text(
        json.dumps(EVIDENCE)
    )
    (evaluation_dir / "cases.json").write_text(
        json.dumps(
            {
                "previously_exposed_targets": [],
                "cases": DEFAULT_CASES if cases is None else cases,
            }
        )
    )
    return ProjectPaths(root=root)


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


def fake_count_tokens(prompt):
    return len(prompt.split())


def artifact_payloads(paths):
    analysis_dir = paths.root / "results" / "retrieval_analysis"
    return [
        json.loads(path.read_text())
        for path in sorted(analysis_dir.glob("*.json"))
    ]


def config_entry(payload, case_id, top_k):
    case = next(
        entry
        for entry in payload["cases"]
        if entry["case_id"] == case_id
    )
    return next(
        entry
        for entry in case["configurations"]
        if entry["top_k"] == top_k
    )


def summary_entry(payload, top_k):
    return next(
        entry
        for entry in payload["configurations"]
        if entry["top_k"] == top_k
    )


# --- Development-only execution and holdout refusal -------------------


def test_development_analysis_record_shape(tmp_path):
    paths = make_project(tmp_path)
    payload = analyse_retrieval(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
    )
    assert payload["split"] == "development"
    assert payload["case_ids"] == [
        "EVAL-001",
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    ]
    assert payload["corpus_size"] == 5
    assert payload["primary_top_k"] == 5
    assert payload["sensitivity_top_k"] == [
        1,
        3,
        5,
        7,
        10,
        14,
    ]
    assert payload["measurement"]["model_weights_loaded"] is False
    assert payload["measurement"]["inference_executed"] is False

    entry = config_entry(payload, "EVAL-001", 5)
    for key in (
        "retrieval",
        "empty_retrieval",
        "annotated_relevant_ids",
        "required_evidence_ids",
        "supplementary_evidence_ids",
        "retrieved_annotated_evidence_ids",
        "missing_annotated_evidence_ids",
        "missing_required_evidence_ids",
        "missing_supplementary_evidence_ids",
        "relevant_precision",
        "relevant_recall",
        "relevant_f1",
        "hit",
        "complete_relevant_coverage",
        "required_recall",
        "required_hit",
        "complete_required_coverage",
        "retrieved_context_prompt_tokens",
        "token_reduction_absolute",
        "token_reduction_percent",
    ):
        assert key in entry


def test_hand_designed_retrieval_outcomes_at_top_k_5(tmp_path):
    paths = make_project(tmp_path)
    payload = analyse_retrieval(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
    )

    one = config_entry(payload, "EVAL-001", 5)
    assert [
        item["evidence_id"]
        for item in one["retrieval"]["ranked"]
    ] == ["EXP-901"]
    assert one["relevant_precision"] == pytest.approx(1.0)
    assert one["relevant_recall"] == pytest.approx(0.5)
    assert one["relevant_f1"] == pytest.approx(2 / 3)
    assert one["hit"] is True
    assert one["complete_relevant_coverage"] is False
    assert one["required_recall"] == pytest.approx(1.0)
    assert one["required_hit"] is True
    assert one["complete_required_coverage"] is True
    assert one["missing_required_evidence_ids"] == []
    assert one["missing_supplementary_evidence_ids"] == [
        "EXP-902"
    ]

    two = config_entry(payload, "EVAL-002", 5)
    assert [
        item["evidence_id"]
        for item in two["retrieval"]["ranked"]
    ] == ["EXP-902"]
    assert two["relevant_precision"] == pytest.approx(0.0)
    assert two["relevant_recall"] == pytest.approx(0.0)
    assert two["relevant_f1"] == pytest.approx(0.0)
    assert two["hit"] is False
    assert two["required_recall"] == pytest.approx(0.0)
    assert two["required_hit"] is False
    assert two["complete_required_coverage"] is False
    assert two["missing_required_evidence_ids"] == ["EXP-904"]

    three = config_entry(payload, "EVAL-003", 5)
    assert three["empty_retrieval"] is True
    assert three["retrieval"]["status"] == "no_matching_evidence"
    assert three["retrieval"]["selected_count"] == 0
    assert three["relevant_precision"] is None
    assert three["relevant_recall"] == pytest.approx(0.0)
    assert three["relevant_f1"] == pytest.approx(0.0)
    assert three["hit"] is False
    assert three["complete_relevant_coverage"] is False
    assert three["required_recall"] == pytest.approx(0.0)
    assert three["missing_required_evidence_ids"] == ["EXP-905"]

    four = config_entry(payload, "EVAL-004", 5)
    assert four["relevant_precision"] == pytest.approx(0.0)
    assert four["relevant_recall"] is None
    assert four["relevant_f1"] is None
    assert four["hit"] is None
    assert four["complete_relevant_coverage"] is None
    assert four["required_recall"] is None
    assert four["required_hit"] is None
    assert four["complete_required_coverage"] is None


def test_holdout_refused_before_dataset_access(tmp_path):
    paths = make_project(tmp_path)
    # Corrupt the dataset: the holdout refusal must fire before any
    # dataset content is read, so the failure code cannot depend on
    # the dataset.
    paths.evaluation_file.write_text("{ not valid json")
    with pytest.raises(RetrievalAnalysisError) as excinfo:
        analyse_retrieval(paths, "holdout")
    assert excinfo.value.code == "holdout_not_permitted"
    with pytest.raises(RetrievalAnalysisError) as excinfo:
        analyse_retrieval(paths, "nonsense")
    assert excinfo.value.code == "invalid_split"


def test_holdout_refused_by_cli(tmp_path, capsys):
    paths = make_project(tmp_path)
    code = main(
        ["retrieval-eval", "--split", "holdout"], paths=paths
    )
    assert code == 3
    captured = capsys.readouterr()
    assert "development-only" in captured.err
    assert "SECRET" not in captured.out
    assert "SECRET" not in captured.err
    assert not (paths.root / "results").exists()


def test_holdout_annotations_never_exposed(tmp_path, capsys):
    paths = make_project(tmp_path)
    code = main(
        ["retrieval-eval", "--split", "development"], paths=paths
    )
    assert code == 0
    captured = capsys.readouterr()
    payloads = artifact_payloads(paths)
    assert len(payloads) == 1
    artifact_text = json.dumps(payloads[0])
    assert "SECRET" not in artifact_text
    assert "SECRET" not in captured.out
    assert "EVAL-005" not in artifact_text
    assert "COMP-T-L5-V-005" not in artifact_text
    assert payloads[0]["case_ids"] == [
        "EVAL-001",
        "EVAL-002",
        "EVAL-003",
        "EVAL-004",
    ]


def test_cli_missing_split_is_usage_error(tmp_path, capsys):
    paths = make_project(tmp_path)
    assert main(["retrieval-eval"], paths=paths) == 2


def test_cli_stdout_contains_no_evidence_ids(tmp_path, capsys):
    paths = make_project(tmp_path)
    assert (
        main(
            ["retrieval-eval", "--split", "development"],
            paths=paths,
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "EXP-" not in captured.out
    assert "SECRET" not in captured.out


# --- No model loading -------------------------------------------------


def test_no_model_loading_during_analysis(tmp_path, monkeypatch):
    paths = make_project(tmp_path)

    def bomb(model_dir):
        raise AssertionError("model weights must not be loaded")

    monkeypatch.setattr(cli, "_load_model", bomb)
    monkeypatch.setattr(
        cli, "_load_tokenizer", lambda model_dir: FakeTokenizer()
    )
    code = main(
        ["retrieval-eval", "--split", "development"], paths=paths
    )
    assert code == 0


def test_token_counts_unavailable_without_tokenizer(
    tmp_path, monkeypatch
):
    paths = make_project(tmp_path)
    model_dir = paths.root / "models" / "qwen3-4b-4bit"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"max_position_embeddings": 40960})
    )

    def failing_tokenizer(model_dir):
        raise OSError("tokenizer unavailable")

    monkeypatch.setattr(cli, "_load_tokenizer", failing_tokenizer)
    code = main(
        ["retrieval-eval", "--split", "development"], paths=paths
    )
    assert code == 0
    payload = artifact_payloads(paths)[0]
    assert (
        payload["measurement"]["input_tokens_basis"]
        == "unavailable"
    )
    entry = config_entry(payload, "EVAL-001", 5)
    assert entry["retrieved_context_prompt_tokens"] is None
    assert entry["token_reduction_absolute"] is None
    assert entry["token_reduction_percent"] is None


def test_token_measurement_arithmetic_with_fake_tokenizer(
    tmp_path, monkeypatch
):
    paths = make_project(tmp_path)
    model_dir = paths.root / "models" / "qwen3-4b-4bit"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"max_position_embeddings": 40960})
    )
    monkeypatch.setattr(
        cli, "_load_tokenizer", lambda model_dir: FakeTokenizer()
    )
    code = main(
        ["retrieval-eval", "--split", "development"], paths=paths
    )
    assert code == 0
    payload = artifact_payloads(paths)[0]

    # Recompute the expected token counts from the same synthetic
    # inputs using the same counting rules and the same pipeline
    # pieces the analysis uses.
    from careerlens.project import load_technology_scope

    technology_scope, _ = load_technology_scope(paths)
    competency = next(
        record
        for record in technology_scope.competencies
        if record.id == "COMP-T-L3-D-001"
    )

    def count(prompt):
        formatted = FakeTokenizer().apply_chat_template(
            [{"role": "user", "content": prompt}]
        )
        return len(FakeTokenizer().encode(formatted))

    full_prompt = build_assessment_prompt(
        competency,
        technology_scope.evidence,
        technology_scope.context,
    )
    index = BM25Index(technology_scope.evidence)
    result = index.search(competency.requirement)
    retrieved_prompt = build_assessment_prompt(
        competency,
        result.records,
        technology_scope.context,
    )
    full_tokens = count(full_prompt)
    retrieved_tokens = count(retrieved_prompt)

    case = next(
        entry
        for entry in payload["cases"]
        if entry["case_id"] == "EVAL-001"
    )
    assert case["full_context_prompt_tokens"] == full_tokens
    entry = config_entry(payload, "EVAL-001", 5)
    assert (
        entry["retrieved_context_prompt_tokens"]
        == retrieved_tokens
    )
    assert entry["token_reduction_absolute"] == (
        full_tokens - retrieved_tokens
    )
    assert entry["token_reduction_percent"] == pytest.approx(
        100.0
        * (full_tokens - retrieved_tokens)
        / full_tokens
    )
    summary = summary_entry(payload, 5)
    assert summary["token_reduction"]["basis"] == (
        "tokenizer-counted formatted chat prompt (model tokenizer)"
    )


# --- Aggregation and denominators -------------------------------------


def test_macro_micro_denominators_reported(tmp_path):
    paths = make_project(tmp_path)
    payload = analyse_retrieval(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
    )
    summary = summary_entry(payload, 5)

    # Eligibility on this synthetic set: relevant gold non-empty for
    # EVAL-001/002/003 (EVAL-004 has none); retrieved set non-empty
    # for EVAL-001/002/004 (EVAL-003 is an empty retrieval); required
    # evidence non-empty for EVAL-001/002/003.
    assert summary["relevant_recall_eligible_count"] == 3
    assert summary["relevant_recall_excluded_count"] == 1
    assert summary["relevant_precision_eligible_count"] == 3
    assert summary["relevant_precision_excluded_count"] == 1
    assert summary["relevant_f1_eligible_count"] == 3
    assert summary["hit_rate_eligible_count"] == 3
    assert summary["complete_relevant_coverage_eligible_count"] == 3
    assert summary["required_recall_eligible_count"] == 3
    assert summary["required_recall_excluded_count"] == 1
    assert summary["required_hit_rate_eligible_count"] == 3
    assert (
        summary["complete_required_coverage_eligible_count"] == 3
    )
    assert summary["case_count"] == 4

    counts = summary["micro_counts"]
    # EVAL-001: |S|=1, |R|=2, |E|=1, TP_R=1, TP_E=1
    # EVAL-002: |S|=1, |R|=1, |E|=1, TP_R=0, TP_E=0
    # EVAL-003: |S|=0, |R|=1, |E|=1, TP_R=0, TP_E=0
    # EVAL-004: |S|=1, |R|=0, |E|=0, TP_R=0, TP_E=0
    assert counts["relevant_true_positives"] == 1
    assert counts["required_true_positives"] == 1
    assert counts["retrieved_total"] == 3
    assert counts["relevant_total"] == 4
    assert counts["required_total"] == 3
    assert counts["false_positives"] == 2
    assert counts["false_negatives"] == 3

    assert summary["relevant_precision_micro"] == pytest.approx(
        1 / 3
    )
    assert summary["relevant_recall_micro"] == pytest.approx(1 / 4)
    assert summary["required_recall_micro"] == pytest.approx(1 / 3)
    assert summary["empty_retrieval_count"] == 1


def test_sensitivity_grid_and_primary_configuration(tmp_path):
    paths = make_project(tmp_path)
    payload = analyse_retrieval(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
    )
    assert payload["primary_top_k"] == PRIMARY_TOP_K == 5
    assert tuple(payload["sensitivity_top_k"]) == (
        SENSITIVITY_TOP_K
    )
    for entry in payload["configurations"]:
        assert entry["k1"] == 1.5
        assert entry["b"] == 0.75
    assert [entry["top_k"] for entry in payload["configurations"]] == [
        1,
        3,
        5,
        7,
        10,
        14,
    ]


def test_retrieval_metadata_matches_direct_recomputation(tmp_path):
    paths = make_project(tmp_path)
    payload = analyse_retrieval(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
    )
    from careerlens.project import load_technology_scope

    technology_scope, _ = load_technology_scope(paths)
    index = BM25Index(technology_scope.evidence)
    competency_by_id = {
        record.id: record
        for record in technology_scope.competencies
    }
    for case in payload["cases"]:
        competency = competency_by_id[case["competency_id"]]
        for top_k in payload["sensitivity_top_k"]:
            expected = index.search(
                competency.requirement,
                config=RetrievalConfig(top_k=top_k),
            ).metadata()
            entry = config_entry(payload, case["case_id"], top_k)
            assert entry["retrieval"] == expected


def test_annotation_independence_of_ranking(tmp_path):
    paths_a = make_project(tmp_path / "a")
    paths_b = make_project(tmp_path / "b")
    # Rewrite the second dataset with different annotations only.
    swapped = [
        evaluation_case(
            "EVAL-001",
            "COMP-T-L3-D-001",
            expected=("EXP-903",),
            acceptable=("EXP-905",),
        ),
        evaluation_case(
            "EVAL-002",
            "COMP-T-L4-P-002",
            status="partially_supported",
            expected=("EXP-901",),
            acceptable=("EXP-903",),
        ),
        evaluation_case(
            "EVAL-003",
            "COMP-T-L1-D-003",
            status="insufficient_evidence",
            expected=("EXP-902", "EXP-904"),
        ),
        evaluation_case(
            "EVAL-004",
            "COMP-T-L2-V-004",
            status="insufficient_evidence",
            expected=("EXP-905",),
        ),
        evaluation_case(
            "EVAL-005",
            "COMP-T-L5-V-005",
            split="holdout",
            expected=("EXP-905",),
        ),
    ]
    paths_b.evaluation_file.write_text(
        json.dumps(
            {"previously_exposed_targets": [], "cases": swapped}
        )
    )

    payload_a = analyse_retrieval(
        paths_a,
        "development",
        count_input_tokens=fake_count_tokens,
    )
    payload_b = analyse_retrieval(
        paths_b,
        "development",
        count_input_tokens=fake_count_tokens,
    )

    def retrieval_traces(payload):
        return {
            case["case_id"]: [
                entry["retrieval"]
                for entry in case["configurations"]
            ]
            for case in payload["cases"]
        }

    assert retrieval_traces(payload_a) == retrieval_traces(
        payload_b
    )
    # The scoring does differ: annotations affect scores, never
    # rankings.
    entry_a = config_entry(payload_a, "EVAL-001", 5)
    entry_b = config_entry(payload_b, "EVAL-001", 5)
    assert entry_a["required_evidence_ids"] != (
        entry_b["required_evidence_ids"]
    )


def test_sensitivity_analysis_is_deterministic(tmp_path):
    paths = make_project(tmp_path)
    first = analyse_retrieval(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
    )
    second = analyse_retrieval(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
    )
    first.pop("created_at_utc")
    second.pop("created_at_utc")
    assert first == second


# --- Persistence ------------------------------------------------------


def test_artifact_written_atomically_without_overwrite(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    paths = make_project(tmp_path)
    payload = analyse_retrieval(
        paths,
        "development",
        count_input_tokens=fake_count_tokens,
    )

    # Freeze the generated name so both writes collide.
    class FixedUUID:
        hex = "abcdef0123456789abcdef0123456789"

    class FixedDateTime:
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(
        retrieval_analysis,
        "uuid",
        SimpleNamespace(uuid4=lambda: FixedUUID()),
    )
    monkeypatch.setattr(
        retrieval_analysis, "datetime", FixedDateTime
    )

    first = write_retrieval_analysis(paths, payload)
    assert first.name == (
        "retrieval-analysis-20260101T000000Z-abcdef01.json"
    )
    assert first.is_file()
    analysis_dir = first.parent
    assert not list(analysis_dir.glob("*.tmp"))

    with pytest.raises(RetrievalAnalysisError) as excinfo:
        write_retrieval_analysis(paths, payload)
    assert excinfo.value.code == "analysis_exists"
    assert not list(analysis_dir.glob("*.tmp"))
    persisted = json.loads(first.read_text())
    assert persisted["case_ids"] == payload["case_ids"]


def test_analysis_writes_no_artifact_when_refused(tmp_path):
    paths = make_project(tmp_path)
    with pytest.raises(RetrievalAnalysisError):
        analyse_retrieval(paths, "holdout")
    assert not (paths.root / "results").exists()
