"""Shared project layout and dataset loading for CareerLens.

This module holds the pieces used by both the assessment CLI and the
evaluation runner: the local project layout, the sanitising dataset
loading glue, and the honest local model metadata readers. Nothing
here changes existing loading behaviour; the CLI re-exports these
names unchanged.
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from careerlens.evidence import load_evidence
from careerlens.framework import (
    load_competencies,
    load_framework_context,
)
from careerlens.scope import load_context_scope, prepare_technology_scope


CONTEXT_CONFIGURATION = "technology-full"
MODEL_DIR_NAME = "qwen3-4b-4bit"


@dataclass(frozen=True)
class ProjectPaths:
    """Local project layout used by the CLI and evaluation runner.

    Resolved from the package location, not the caller's working
    directory. Tests inject a synthetic project root.
    """

    root: Path

    @property
    def framework_dir(self) -> Path:
        return self.root / "data" / "framework"

    @property
    def competencies_file(self) -> Path:
        return self.framework_dir / "competencies.json"

    @property
    def context_files(self) -> tuple[Path, ...]:
        return (
            self.framework_dir / "competencies_review.json",
            self.framework_dir / "framework_guidance.json",
        )

    @property
    def context_scope_file(self) -> Path:
        return self.framework_dir / "context_scope.json"

    @property
    def evidence_file(self) -> Path:
        return self.root / "data" / "evidence" / "career.json"

    @property
    def evaluation_file(self) -> Path:
        return self.root / "data" / "evaluation" / "cases.json"

    @property
    def model_dir(self) -> Path:
        return self.root / "models" / MODEL_DIR_NAME

    @property
    def assessments_dir(self) -> Path:
        return self.root / "results" / "assessments"

    @property
    def evaluations_dir(self) -> Path:
        return self.root / "results" / "evaluations"


def default_project_paths() -> ProjectPaths:
    return ProjectPaths(
        root=Path(__file__).resolve().parents[2]
    )


def format_validation_errors(exc: ValidationError) -> str:
    """Describe a Pydantic failure without embedding input values.

    Pydantic error messages embed input values; dataset content is
    confidential and must never be printed, so only field locations
    and messages are propagated.
    """

    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or '<root>'}"
        f": {error['msg']}"
        for error in exc.errors()
    )


def load_records(loader, path: Path):
    """Run a dataset loader and sanitise Pydantic failures."""

    try:
        return loader(path)
    except ValidationError as exc:
        raise ValueError(
            f"Invalid dataset record in {path.name}: "
            f"{format_validation_errors(exc)}"
        ) from None


def load_technology_scope(
    paths: ProjectPaths,
) -> tuple[object, dict[str, int]]:
    competencies = load_records(
        load_competencies, paths.competencies_file
    )

    context = []
    seen_context_ids: set[str] = set()
    for context_file in paths.context_files:
        records = load_records(
            load_framework_context, context_file
        )
        for record in records:
            if record.id in seen_context_ids:
                raise ValueError(
                    "Duplicate framework context ID across context "
                    f"files: {record.id}"
                )
            seen_context_ids.add(record.id)
        context.extend(records)

    evidence = load_records(load_evidence, paths.evidence_file)
    context_scope = load_context_scope(paths.context_scope_file)

    technology_scope = prepare_technology_scope(
        competencies, context, evidence, context_scope
    )
    scope_counts = dict(Counter(context_scope.values()))

    return technology_scope, scope_counts


def read_local_revision(model_dir: Path) -> str | None:
    """Read revision info from local Hugging Face download metadata.

    Returns None when the metadata is absent or inconsistent; revision
    information is never invented.
    """

    metadata_dir = (
        model_dir / ".cache" / "huggingface" / "download"
    )
    if not metadata_dir.is_dir():
        return None

    revisions: set[str] = set()
    for metadata_file in metadata_dir.glob("*.metadata"):
        try:
            lines = metadata_file.read_text(
                encoding="utf-8"
            ).splitlines()
        except OSError:
            continue
        if lines and lines[0].strip():
            revisions.add(lines[0].strip())

    if len(revisions) == 1:
        return revisions.pop()
    return None


def model_info(paths: ProjectPaths) -> dict:
    revision = read_local_revision(paths.model_dir)
    return {
        "directory": str(
            paths.model_dir.relative_to(paths.root)
        ),
        "identifier": paths.model_dir.name,
        "revision": revision,
        "revision_source": (
            "local huggingface download metadata"
            if revision
            else "unavailable"
        ),
    }
