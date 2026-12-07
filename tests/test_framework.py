import json

import pytest
from pydantic import ValidationError

from careerlens.framework import load_competencies, load_framework_context


@pytest.fixture
def context_record():
    return {
        "id": "CONTEXT-001",
        "category": "assessment_guidance",
        "section": "Synthetic section",
        "requirement": "Synthetic text — unchanged.",
        "source_page": 1,
        "level": None,
        "pillar": None,
        "review_reason": "Synthetic review information",
        "status": "manual_review",
    }


@pytest.fixture
def competency_record():
    return {
        "id": "COMP-001",
        "track": "ALL",
        "level": "L6",
        "pillar": "People",
        "requirement": "Synthetic shared requirement",
        "source_page": 1,
    }


def write_records(tmp_path, records):
    path = tmp_path / "records.json"
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_context(tmp_path, context_record):
    path = write_records(tmp_path, [context_record])
    context, = load_framework_context(path)
    assert context.model_dump(exclude={"track"}) == context_record
    assert context.track is None


def test_load_shared_competency(tmp_path, competency_record):
    path = write_records(tmp_path, [competency_record])
    competency, = load_competencies(path)
    assert competency.model_dump() == competency_record
    assert competency.track == "ALL"


@pytest.mark.parametrize("loader,fixture_name", [
    (load_framework_context, "context_record"),
    (load_competencies, "competency_record"),
])
def test_duplicate_ids(tmp_path, request, loader, fixture_name):
    record = request.getfixturevalue(fixture_name)
    path = write_records(tmp_path, [record, record])
    with pytest.raises(ValueError, match="Duplicate framework ID"):
        loader(path)


@pytest.mark.parametrize("changes", [
    {"id": ""},
    {"requirement": ""},
    {"source_page": 0},
    {"source_page": "1"},
    {"category": "invented"},
    {"level": "L9"},
    {"pillar": "Unknown"},
    {"track": "Unknown"},
    {"status": "approved"},
    {"review_reason": ""},
    {"section": ""},
    {"unexpected": True},
])
def test_invalid_context_records(tmp_path, context_record, changes):
    path = write_records(tmp_path, [context_record | changes])
    with pytest.raises(ValidationError):
        load_framework_context(path)


@pytest.mark.parametrize("missing", [
    "id", "category", "section", "requirement", "source_page", "review_reason", "status",
])
def test_context_required_fields(tmp_path, context_record, missing):
    del context_record[missing]
    with pytest.raises(ValidationError):
        load_framework_context(write_records(tmp_path, [context_record]))


@pytest.mark.parametrize("payload", [{}, {"records": []}, [None], "text"])
@pytest.mark.parametrize("loader", [load_framework_context, load_competencies])
def test_invalid_dataset_structure(tmp_path, payload, loader):
    with pytest.raises(ValidationError):
        loader(write_records(tmp_path, payload))


@pytest.mark.parametrize("loader", [load_framework_context, load_competencies])
def test_invalid_json(tmp_path, loader):
    path = tmp_path / "invalid.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        loader(path)
