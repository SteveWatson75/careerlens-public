
import json
from pathlib import Path

from pydantic import TypeAdapter

from careerlens.schemas import CareerEvidence


def load_evidence(path: Path) -> list[CareerEvidence]:
    data = json.loads(path.read_text(encoding="utf-8"))

    evidence = TypeAdapter(
        list[CareerEvidence]
    ).validate_python(data)

    if not evidence:
        raise ValueError("Evidence dataset is empty")

    ids = [item.id for item in evidence]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evidence IDs")

    return evidence
