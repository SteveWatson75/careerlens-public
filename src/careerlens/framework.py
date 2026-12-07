import json
from pathlib import Path
from typing import TypeVar

from pydantic import TypeAdapter

from careerlens.schemas import Competency, FrameworkContext


T = TypeVar("T", Competency, FrameworkContext)


def _load_records(path: str | Path, model: type[T]) -> list[T]:
    records = TypeAdapter(list[model]).validate_python(
        json.loads(Path(path).read_text(encoding="utf-8")), strict=True
    )
    seen = set()
    for record in records:
        if record.id in seen:
            raise ValueError(f"Duplicate framework ID: {record.id}")
        seen.add(record.id)
    return records


def load_competencies(path: str | Path) -> list[Competency]:
    return _load_records(path, Competency)


def load_framework_context(path: str | Path) -> list[FrameworkContext]:
    return _load_records(path, FrameworkContext)
