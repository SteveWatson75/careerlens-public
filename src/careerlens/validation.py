
import json
import re
from collections.abc import Sequence
from typing import NoReturn

from pydantic import ValidationError

from careerlens.schemas import Assessment, CareerEvidence, Competency


VALIDATION_ERROR_CODES = frozenset(
    {
        "malformed_json",
        "markdown_wrapper",
        "trailing_commentary",
        "duplicate_json_keys",
        "nonstandard_json_constant",
        "not_json_object",
        "schema_violation",
        "competency_id_mismatch",
        "unknown_evidence_reference",
        "duplicate_evidence_reference",
        "empty_reasoning",
        "evidence_reference_required",
        "empty_missing_evidence_entry",
        "id_only_missing_evidence_entry",
    }
)


class AssessmentValidationError(Exception):
    """Raised when a raw assessment response fails deterministic validation.

    The original raw response is preserved unchanged on the exception for
    investigation, but is never included in the default exception message.
    """

    def __init__(
        self,
        code: str,
        message: str,
        raw_response: str,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.raw_response = raw_response


class _DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(f"Duplicate JSON key: {key}")
        self.key = key


class _NonStandardConstantError(ValueError):
    def __init__(self, name: str) -> None:
        super().__init__(f"Non-standard JSON constant: {name}")
        self.name = name


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    seen: set[str] = set()
    for key, _ in pairs:
        if key in seen:
            raise _DuplicateKeyError(key)
        seen.add(key)
    return dict(pairs)


def _reject_constant(name: str) -> NoReturn:
    raise _NonStandardConstantError(name)


# The project evidence ID format: the EXP-<digits> convention used by the
# career evidence records. Used only to detect missing_evidence entries that
# consist solely of evidence record IDs.
_EVIDENCE_ID_TOKEN = re.compile(r"EXP-\d+")
_ID_GAP_CONNECTORS = frozenset({"and", "or"})


def _is_id_only_gap_entry(entry: str) -> bool:
    if not _EVIDENCE_ID_TOKEN.search(entry):
        return False
    remainder = _EVIDENCE_ID_TOKEN.sub(" ", entry)
    words = re.findall(r"[A-Za-z]+", remainder)
    return all(
        word.lower() in _ID_GAP_CONNECTORS
        for word in words
    )


def _fail(code: str, message: str, raw_response: str) -> NoReturn:
    raise AssessmentValidationError(
        code=code,
        message=message,
        raw_response=raw_response,
    )


def _parse_response_object(
    raw_response: str,
) -> dict:
    """Parse exactly one bare JSON object from the raw response."""

    text = raw_response.strip()

    if text.startswith("```"):
        _fail(
            "markdown_wrapper",
            "Response is wrapped in a Markdown code block",
            raw_response,
        )

    decoder = json.JSONDecoder(
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )

    try:
        payload, end = decoder.raw_decode(text)
    except _DuplicateKeyError as exc:
        _fail(
            "duplicate_json_keys",
            f"Response JSON object contains {exc}",
            raw_response,
        )
    except _NonStandardConstantError as exc:
        _fail(
            "nonstandard_json_constant",
            f"Response JSON contains {exc}",
            raw_response,
        )
    except json.JSONDecodeError:
        _fail(
            "malformed_json",
            "Response is not valid JSON",
            raw_response,
        )

    if not isinstance(payload, dict):
        _fail(
            "not_json_object",
            "Response must be exactly one JSON object",
            raw_response,
        )

    if text[end:].strip():
        _fail(
            "trailing_commentary",
            "Response contains trailing content after the JSON object",
            raw_response,
        )

    return payload


def validate_assessment(
    raw_response: str,
    competency: Competency,
    evidence: Sequence[CareerEvidence],
) -> Assessment:
    """Deterministically validate one raw assessment response.

    The ``evidence`` argument must contain exactly the evidence records
    supplied in the corresponding prompt request, not all available
    records: referential integrity is enforced against the supplied set.

    Validation is pure and fail-fast. Invalid responses are never
    repaired or retried; the raw response is preserved unchanged on the
    raised :class:`AssessmentValidationError` for investigation.

    Returns the validated :class:`Assessment` on success.
    """

    payload = _parse_response_object(raw_response)

    try:
        assessment = Assessment.model_validate(payload, strict=True)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc']) or '<root>'}"
            f": {error['msg']}"
            for error in exc.errors()
        )
        _fail(
            "schema_violation",
            f"Response does not match the Assessment schema ({details})",
            raw_response,
        )

    if assessment.competency_id != competency.id:
        _fail(
            "competency_id_mismatch",
            f"Response competency_id {assessment.competency_id!r} does not "
            f"match the target competency {competency.id!r}",
            raw_response,
        )

    supplied_evidence_ids = {record.id for record in evidence}

    for evidence_id in assessment.evidence_ids:
        if evidence_id not in supplied_evidence_ids:
            _fail(
                "unknown_evidence_reference",
                f"evidence_ids references {evidence_id!r}, which was not "
                "supplied in this request",
                raw_response,
            )

    seen_evidence_ids: set[str] = set()
    for evidence_id in assessment.evidence_ids:
        if evidence_id in seen_evidence_ids:
            _fail(
                "duplicate_evidence_reference",
                f"evidence_ids references {evidence_id!r} more than once",
                raw_response,
            )
        seen_evidence_ids.add(evidence_id)

    if not assessment.reasoning.strip():
        _fail(
            "empty_reasoning",
            "reasoning must not be empty or whitespace-only",
            raw_response,
        )

    if (
        assessment.status in ("supported", "partially_supported")
        and not assessment.evidence_ids
    ):
        _fail(
            "evidence_reference_required",
            f"status {assessment.status!r} requires at least one evidence "
            "reference",
            raw_response,
        )

    for entry in assessment.missing_evidence:
        if not entry.strip():
            _fail(
                "empty_missing_evidence_entry",
                "missing_evidence entries must not be empty or "
                "whitespace-only",
                raw_response,
            )

        if _is_id_only_gap_entry(entry):
            _fail(
                "id_only_missing_evidence_entry",
                "missing_evidence entries must describe specific evidence "
                "gaps, not list evidence record IDs",
                raw_response,
            )

    return assessment
