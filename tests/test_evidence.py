
import json

import pytest
from pydantic import ValidationError

from careerlens.evidence import load_evidence


@pytest.fixture
def evidence():
    return {
        "id": "EXP-TEST-001",
        "title": "Synthetic project",
        "organisation": "Example organisation",
        "situation": "Example situation",
        "action": "Implemented a solution",
        "outcome": None,
        "source": "Synthetic test fixture",
        "limitations": ["Outcome not measured"],
    }


def test_load_valid_evidence(tmp_path, evidence):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps([evidence]))

    result = load_evidence(path)

    assert len(result) == 1
    assert result[0].id == "EXP-TEST-001"


def test_reject_duplicate_ids(tmp_path, evidence):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps([evidence, evidence]))

    with pytest.raises(ValueError, match="Duplicate"):
        load_evidence(path)


def test_reject_empty_dataset(tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text("[]")

    with pytest.raises(ValueError, match="empty"):
        load_evidence(path)


def test_reject_missing_action(tmp_path, evidence):
    del evidence["action"]

    path = tmp_path / "evidence.json"
    path.write_text(json.dumps([evidence]))

    with pytest.raises(ValidationError):
        load_evidence(path)


def test_preserve_unknown_outcome(tmp_path, evidence):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps([evidence]))

    result = load_evidence(path)

    assert result[0].outcome is None
    assert result[0].limitations == [
        "Outcome not measured"
    ]
