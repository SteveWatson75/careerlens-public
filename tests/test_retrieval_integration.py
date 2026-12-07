"""Integration tests for deterministic BM25 evidence retrieval.

Covers the Configuration A/B seams: Configuration A prompt output is
pinned and unchanged, Configuration B passes only retrieved evidence
into prompt construction, validation rejects citations to evidence
that was not supplied in the prompt, retrieval inspection loads no
model weights and writes no files, and retrieval metadata is
reproducible.

Synthetic evidence and competency fixtures only.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

from careerlens import inference
from careerlens.assessment import build_assessment_prompt
from careerlens.cli import ProjectPaths, main
from careerlens.retrieval import BM25Index, RetrievalConfig
from careerlens.schemas import (
    Assessment,
    CareerEvidence,
    Competency,
    FrameworkContext,
)
from careerlens.validation import (
    AssessmentValidationError,
    validate_assessment,
)


# --- Synthetic project fixtures ---------------------------------------

COMPETENCIES = [
    {
        "id": "COMP-T-L3-D-001",
        "track": "TECH",
        "level": "L3",
        "pillar": "Delivery",
        "requirement": (
            "Led a container platform migration and "
            "mentoring for engineers."
        ),
        "source_page": 1,
    },
    {
        "id": "COMP-T-L4-P-002",
        "track": "TECH",
        "level": "L4",
        "pillar": "People",
        "requirement": "Completely unrelated focus area",
        "source_page": 2,
    },
]

EVIDENCE = [
    {
        "id": "EXP-TEST-001",
        "title": "Container platform migration",
        "organisation": "Example organisation",
        "situation": "SYNTH-S1 the legacy platform blocked delivery",
        "action": "SYNTH-A1 planned and led the container migration",
        "outcome": "SYNTH-O1 completed migration with outcomes",
        "source": "Synthetic test fixture",
        "limitations": ["SYNTH-L1 cost impact not measured"],
    },
    {
        "id": "EXP-TEST-002",
        "title": "Engineer mentoring programme",
        "organisation": "Example organisation",
        "situation": "SYNTH-S2 engineers needed mentoring support",
        "action": "SYNTH-A2 designed the mentoring programme",
        "outcome": "SYNTH-O2 engineers completed mentoring",
        "source": "Synthetic test fixture",
        "limitations": ["SYNTH-L2 participation was voluntary"],
    },
    {
        "id": "EXP-TEST-003",
        "title": "Vendor cost review",
        "organisation": "Example organisation",
        "situation": "SYNTH-S3 quarterly spend oversight",
        "action": "SYNTH-A3 reviewed supplier contracts",
        "outcome": "SYNTH-O3 reported savings",
        "source": "Synthetic test fixture",
        "limitations": ["SYNTH-L3 scope limited to one quarter"],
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
    tmp_path, *, ambiguous=False, with_model_dir=True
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

    (framework / "competencies_review.json").write_text(
        json.dumps(review)
    )
    (framework / "framework_guidance.json").write_text(
        json.dumps(guidance)
    )
    (framework / "context_scope.json").write_text(json.dumps(scope))

    (evidence_dir / "career.json").write_text(
        json.dumps(EVIDENCE)
    )

    if with_model_dir:
        model_dir = root / "models" / "qwen3-4b-4bit"
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps({"max_position_embeddings": 40960})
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


def tree_snapshot(root: Path) -> dict:
    return {
        str(path.relative_to(root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def project(tmp_path):
    return make_project(tmp_path)


# --- Configured synthetic inputs ---------------------------------------

COMPETENCY = Competency.model_validate(COMPETENCIES[0])
NO_MATCH_COMPETENCY = Competency.model_validate(COMPETENCIES[1])
EVIDENCE_RECORDS = [
    CareerEvidence.model_validate(record) for record in EVIDENCE
]
CONTEXT_RECORDS = [
    FrameworkContext.model_validate(
        context_record("CTX-R-001", "Synthetic context alpha", 5)
    ),
    FrameworkContext.model_validate(
        context_record(
            "CTX-G-001",
            "Synthetic context beta",
            6,
            category="assessment_guidance",
        )
    ),
]

# SHA-256 of the Configuration A prompt for the fixed synthetic inputs
# above. Pinned at implementation time; any change to prompt
# construction, assessment instructions or the output schema changes
# this hash and fails the test.
CONFIG_A_PROMPT_SHA256 = (
    "bd5e625ba0284d553c071b5a370c80c13411e37881acff6741bbd44b48aa3716"
)


# --- Configuration A remains unchanged ---------------------------------


def test_config_a_prompt_output_is_pinned():
    prompt = build_assessment_prompt(
        COMPETENCY, EVIDENCE_RECORDS, CONTEXT_RECORDS
    )

    assert (
        hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        == CONFIG_A_PROMPT_SHA256
    )
    # Full evidence, in input order.
    positions = [
        prompt.index(f'"id": "{record.id}"')
        for record in EVIDENCE_RECORDS
    ]
    assert positions == sorted(positions)


def test_retrieval_use_does_not_change_config_a_prompt():
    before = build_assessment_prompt(
        COMPETENCY, EVIDENCE_RECORDS, CONTEXT_RECORDS
    )

    index = BM25Index(EVIDENCE_RECORDS)
    index.search(COMPETENCY.requirement)
    index.search("another query")

    after = build_assessment_prompt(
        COMPETENCY, EVIDENCE_RECORDS, CONTEXT_RECORDS
    )
    assert before == after


# --- Configuration B uses selected evidence only -----------------------


def test_config_b_prompt_contains_only_selected_evidence():
    index = BM25Index(EVIDENCE_RECORDS)
    result = index.search(
        COMPETENCY.requirement, config=RetrievalConfig(top_k=2)
    )

    prompt = build_assessment_prompt(
        COMPETENCY, result.records, CONTEXT_RECORDS
    )

    selected_ids = {
        record.id for record in result.records
    }
    assert selected_ids == {"EXP-TEST-001", "EXP-TEST-002"}
    for record in result.records:
        assert record.id in prompt
    assert "EXP-TEST-003" not in prompt
    assert "Vendor cost review" not in prompt
    assert "SYNTH-S3" not in prompt


def test_config_b_validation_accepts_prompt_evidence_citations():
    index = BM25Index(EVIDENCE_RECORDS)
    result = index.search(
        COMPETENCY.requirement, config=RetrievalConfig(top_k=2)
    )

    raw = json.dumps(
        {
            "competency_id": COMPETENCY.id,
            "evidence_ids": ["EXP-TEST-001"],
            "status": "partially_supported",
            "reasoning": "Synthetic reasoning.",
            "missing_evidence": ["A synthetic gap description."],
        }
    )

    assessment = validate_assessment(
        raw, COMPETENCY, result.records
    )
    assert isinstance(assessment, Assessment)


def test_config_b_validation_rejects_citations_to_excluded_evidence():
    index = BM25Index(EVIDENCE_RECORDS)
    result = index.search(
        COMPETENCY.requirement, config=RetrievalConfig(top_k=2)
    )
    # EXP-TEST-003 exists in the full corpus but not in the prompt.
    assert "EXP-TEST-003" not in {
        record.id for record in result.records
    }

    raw = json.dumps(
        {
            "competency_id": COMPETENCY.id,
            "evidence_ids": ["EXP-TEST-003"],
            "status": "partially_supported",
            "reasoning": "Synthetic reasoning.",
            "missing_evidence": ["A synthetic gap description."],
        }
    )

    with pytest.raises(
        AssessmentValidationError, match="unknown_evidence_reference"
    ):
        validate_assessment(raw, COMPETENCY, result.records)


# --- Empty retrieval result -------------------------------------------


def test_empty_retrieval_result_never_falls_back_to_full_context():
    index = BM25Index(EVIDENCE_RECORDS)
    result = index.search(NO_MATCH_COMPETENCY.requirement)

    assert result.records == ()
    assert result.status == "no_matching_evidence"

    prompt = build_assessment_prompt(
        NO_MATCH_COMPETENCY, result.records, CONTEXT_RECORDS
    )
    assert '"career_evidence": []' in prompt
    for record in EVIDENCE_RECORDS:
        assert record.id not in prompt


def test_empty_evidence_set_validation_semantics():
    # With no evidence supplied the only valid assessment is
    # insufficient_evidence without citations.
    raw = json.dumps(
        {
            "competency_id": NO_MATCH_COMPETENCY.id,
            "evidence_ids": [],
            "status": "insufficient_evidence",
            "reasoning": "Synthetic reasoning.",
            "missing_evidence": ["A synthetic gap description."],
        }
    )
    assert validate_assessment(
        raw, NO_MATCH_COMPETENCY, ()
    )

    citing = json.dumps(
        {
            "competency_id": NO_MATCH_COMPETENCY.id,
            "evidence_ids": ["EXP-TEST-001"],
            "status": "insufficient_evidence",
            "reasoning": "Synthetic reasoning.",
            "missing_evidence": ["A synthetic gap description."],
        }
    )
    with pytest.raises(
        AssessmentValidationError, match="unknown_evidence_reference"
    ):
        validate_assessment(citing, NO_MATCH_COMPETENCY, ())

    claiming_support = json.dumps(
        {
            "competency_id": NO_MATCH_COMPETENCY.id,
            "evidence_ids": [],
            "status": "supported",
            "reasoning": "Synthetic reasoning.",
            "missing_evidence": [],
        }
    )
    with pytest.raises(
        AssessmentValidationError,
        match="evidence_reference_required",
    ):
        validate_assessment(
            claiming_support, NO_MATCH_COMPETENCY, ()
        )


# --- Retrieval metadata reproducibility --------------------------------


def test_retrieval_metadata_can_be_recorded_reproducibly():
    index = BM25Index(EVIDENCE_RECORDS)

    first = index.search(COMPETENCY.requirement).metadata()
    second = index.search(COMPETENCY.requirement).metadata()

    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True
    )
    assert first["ranked"] == second["ranked"]
    assert first["status"] == "matched"


# --- CLI retrieval inspection ------------------------------------------


def wire_tokenizer(monkeypatch, tokenizer=None):
    tokenizer = tokenizer if tokenizer is not None else FakeTokenizer()
    monkeypatch.setattr(
        "careerlens.cli._load_tokenizer",
        lambda model_dir: tokenizer,
    )
    monkeypatch.setattr(
        inference, "load_tokenizer", lambda model_dir: tokenizer
    )
    return tokenizer


def forbid_model_loading(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError(
            "model weights must never be loaded by retrieval "
            "inspection"
        )

    monkeypatch.setattr(
        "careerlens.cli._load_model", refuse
    )
    monkeypatch.setattr(inference, "load", refuse)
    monkeypatch.setattr(inference, "LocalModel", refuse)


def test_retrieval_inspection_does_not_load_model_weights(
    project, monkeypatch, capsys
):
    forbid_model_loading(monkeypatch)
    wire_tokenizer(monkeypatch)

    code = main(
        ["retrieve", "COMP-T-L3-D-001"], paths=project
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Retrieval inspection" in out
    assert "no model weights are loaded" in out


def test_retrieval_inspection_reports_ranked_selection(
    project, monkeypatch, capsys
):
    wire_tokenizer(monkeypatch)

    code = main(
        ["retrieve", "COMP-T-L3-D-001"], paths=project
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Retrieval configuration: k1=1.5 b=0.75 top_k=5" in out
    assert "Total evidence records: 3" in out
    assert "Selected records: 2" in out
    assert "Excluded records: 1" in out
    assert re.search(
        r"1\. EXP-TEST-00[12]  score \d", out
    )
    assert re.search(
        r"2\. EXP-TEST-00[12]  score \d", out
    )
    assert "EXP-TEST-003" not in out


def test_retrieval_inspection_has_no_evaluation_dataset_dependency(
    project, monkeypatch, capsys
):
    # The fixture project contains no evaluation dataset at all:
    # retrieval inspection must not read one.
    assert not project.evaluation_file.exists()

    wire_tokenizer(monkeypatch)
    code = main(
        ["retrieve", "COMP-T-L3-D-001"], paths=project
    )

    assert code == 0
    assert not project.evaluation_file.exists()


def test_retrieval_inspection_reports_token_measurements(
    project, monkeypatch, capsys
):
    wire_tokenizer(monkeypatch)

    code = main(
        ["retrieve", "COMP-T-L3-D-001"], paths=project
    )

    assert code == 0
    out = capsys.readouterr().out

    def measured(label):
        match = re.search(rf"{label}: (\d+)", out)
        assert match, f"missing measurement {label!r}"
        return int(match.group(1))

    full = measured("Full-context prompt tokens")
    retrieved = measured("Retrieved-context prompt tokens")
    reduction = measured("Absolute token reduction")
    percentage = re.search(
        r"Percentage token reduction: ([\d.]+)%", out
    )
    assert percentage
    assert full > retrieved
    assert reduction == full - retrieved
    assert float(percentage.group(1)) == pytest.approx(
        round(100.0 * reduction / full, 2)
    )
    assert "same chat formatting as the assessment pipeline" in out


def test_retrieval_inspection_tokens_unavailable_without_model(
    tmp_path, monkeypatch, capsys
):
    project = make_project(tmp_path, with_model_dir=False)

    def refuse(model_dir):
        raise AssertionError(
            "tokenizer loading must not be attempted without a "
            "local model directory"
        )

    monkeypatch.setattr(
        "careerlens.cli._load_tokenizer", refuse
    )
    forbid_model_loading(monkeypatch)

    code = main(
        ["retrieve", "COMP-T-L3-D-001"], paths=project
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Unavailable" in out
    assert "no download is attempted" in out


def test_retrieval_inspection_tokens_unavailable_on_tokenizer_failure(
    project, monkeypatch, capsys
):
    def refuse(model_dir):
        raise OSError("tokenizer files missing locally")

    monkeypatch.setattr(
        "careerlens.cli._load_tokenizer", refuse
    )
    forbid_model_loading(monkeypatch)

    code = main(
        ["retrieve", "COMP-T-L3-D-001"], paths=project
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Unavailable" in out
    assert "no download is attempted" in out


def test_retrieval_inspection_reports_explicit_empty_result(
    project, monkeypatch, capsys
):
    wire_tokenizer(monkeypatch)

    code = main(
        ["retrieve", "COMP-T-L4-P-002"], paths=project
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "Selected records: 0" in out
    assert "No evidence matched the query" in out
    assert "never used as a fallback" in out


def test_retrieval_inspection_writes_no_persistent_artifacts(
    project, monkeypatch, capsys
):
    wire_tokenizer(monkeypatch)
    before = tree_snapshot(project.root)

    code = main(
        ["retrieve", "COMP-T-L3-D-001"], paths=project
    )

    assert code == 0
    assert tree_snapshot(project.root) == before


def test_retrieve_unknown_competency_is_usage_error(
    project, capsys
):
    code = main(["retrieve", "COMP-UNKNOWN"], paths=project)

    assert code == 2
    assert (
        "Unknown competency ID" in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "option,value",
    [
        ("--top-k", "0"),
        ("--top-k", "-1"),
        ("--k1", "nan"),
        ("--k1", "0"),
        ("--b", "2"),
        ("--b", "inf"),
    ],
)
def test_retrieve_invalid_configuration_is_usage_error(
    project, option, value, capsys
):
    code = main(
        ["retrieve", "COMP-T-L3-D-001", option, value],
        paths=project,
    )

    assert code == 2
    assert "Invalid retrieval configuration" in (
        capsys.readouterr().err
    )


def test_retrieve_non_integer_top_k_is_usage_error(
    project, capsys
):
    code = main(
        ["retrieve", "COMP-T-L3-D-001", "--top-k", "True"],
        paths=project,
    )

    assert code == 2


def test_retrieve_refuses_ambiguous_context(tmp_path, capsys):
    project = make_project(tmp_path, ambiguous=True)

    code = main(
        ["retrieve", "COMP-T-L3-D-001"], paths=project
    )

    assert code == 3
    assert "Refusing retrieval inspection" in (
        capsys.readouterr().err
    )


def test_existing_cli_commands_still_behave(
    project, monkeypatch, capsys
):
    wire_tokenizer(monkeypatch)
    assert main(["list"], paths=project) == 0
    capsys.readouterr()
    assert main(["scope"], paths=project) == 0
    capsys.readouterr()
    assert (
        main(
            ["assess", "COMP-T-L3-D-001", "--dry-run"],
            paths=project,
        )
        == 0
    )
