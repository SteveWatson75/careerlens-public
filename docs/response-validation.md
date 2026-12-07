# CareerLens — Deterministic Response Validation

## Purpose

Local SLM assessment responses are untrusted output. Before any response is
recorded or analysed, it must be checked against the Assessment output
contract and against the exact inputs that were supplied to the model.

`validate_assessment` in `src/careerlens/validation.py` performs this check
deterministically: a pure, fail-fast function with no model inference, no I/O,
no retries and no repair. Invalid responses are never rewritten. They are
rejected with a stable machine-readable error code, and the original raw
response is preserved unchanged on the raised `AssessmentValidationError` for
local investigation.

Validation distinguishes two questions:

- **Structure and referential integrity** — does the response conform to the
  output contract and only reference material that was actually supplied?
  This is what the validator answers, mechanically.
- **Semantic quality** — is the status justified by the evidence, is the
  reasoning sound, is the evidence relevant to the requirement? This is
  *not* validated; it requires human review.

## Validation pipeline

`validate_assessment(raw_response, competency, evidence) -> Assessment`

The `evidence` argument must contain exactly the evidence records supplied in
the corresponding prompt request, not all available records. Referential
integrity is enforced against this supplied set. The `competency` argument is
the target competency of the request.

Steps run in a fixed, fail-fast order; the first failure raises:

1. **Parse exactly one bare JSON object.** The response must be a single JSON
   object and nothing else. Markdown code fences, commentary before or after
   the object, duplicate JSON keys and non-standard JSON constants (`NaN`,
   `Infinity`, `-Infinity`) are rejected — nothing is stripped, unwrapped or
   repaired.
2. **Schema validation.** The parsed object is validated against the existing
   `Assessment` Pydantic model with strict type validation and
   `extra="forbid"`: missing required fields, unexpected fields, incorrect
   field types and invalid assessment statuses are rejected.
3. **Competency identity.** `competency_id` must exactly match the target
   competency.
4. **Evidence references.** Every referenced evidence ID must exist in the
   supplied evidence set, and no evidence ID may be referenced more than once.
5. **Reasoning.** `reasoning` must not be empty or whitespace-only. (A truly
   empty string is already rejected at the schema step by the field length
   rule; the whitespace-only case is caught here.)
6. **Evidence requirement.** `supported` and `partially_supported` statuses
   require at least one evidence reference. `insufficient_evidence` may carry
   no references, or may reference relevant but inadequate evidence.
7. **Gap descriptions.** Every `missing_evidence` entry must be a description
   of a specific evidence gap: empty or whitespace-only entries are rejected,
   as are entries consisting solely of evidence record IDs.

On success, the validated `Assessment` instance is returned. On failure,
`AssessmentValidationError` is raised.

## AssessmentValidationError

The exception carries three values:

- `code` — a stable machine-readable error code (below).
- `message` — a human-readable explanation.
- `raw_response` — the original raw response, preserved byte-for-byte.

The default exception message (`str(exc)`) contains only the code and the
message. The raw response is never included in the default message, so it
cannot leak into general logs.

## Error codes

| Code | Meaning |
| --- | --- |
| `malformed_json` | The response is not valid JSON (includes text before the JSON object). |
| `markdown_wrapper` | The response is wrapped in a Markdown code block. |
| `trailing_commentary` | Content follows the JSON object. |
| `duplicate_json_keys` | The JSON object contains a duplicate key at some level. |
| `nonstandard_json_constant` | The JSON uses `NaN`, `Infinity` or `-Infinity`. |
| `not_json_object` | The JSON root value is not an object. |
| `schema_violation` | The object does not match the `Assessment` schema (missing required fields, unexpected fields, wrong types, invalid `status`). |
| `competency_id_mismatch` | `competency_id` does not exactly match the target competency. |
| `unknown_evidence_reference` | `evidence_ids` references an ID that was not supplied in this request. |
| `duplicate_evidence_reference` | `evidence_ids` references the same ID more than once. |
| `empty_reasoning` | `reasoning` is whitespace-only. |
| `evidence_reference_required` | `supported` or `partially_supported` with no evidence references. |
| `empty_missing_evidence_entry` | A `missing_evidence` entry is empty or whitespace-only. |
| `id_only_missing_evidence_entry` | A `missing_evidence` entry consists solely of evidence record IDs instead of describing a gap. |

Codes are enumerated in `VALIDATION_ERROR_CODES` and are pinned by unit tests;
they are part of the interface and must remain stable.

## Referential integrity rules

- Evidence references are checked against the **supplied** evidence set of the
  request. An ID that exists in the wider evidence dataset but was not
  supplied in the current prompt is rejected exactly like an invented ID: the
  model may only cite what it was shown.
- Duplicate references are rejected so a single record cannot be counted
  twice as independent support.
- ID-only `missing_evidence` entries are detected using the project evidence
  ID format (the `EXP-<digits>` convention of the career evidence records).
  An entry is rejected only when it consists solely of such IDs (optionally
  joined by "and"/"or"). Legitimate gap descriptions are accepted even when
  they mention an evidence ID in passing.

## Structural validation versus semantic quality

The validator enforces shape and references only. A response can pass while
being semantically wrong: a `supported` status contradicted by its own
reasoning, evidence that is loosely related to the requirement, or an
unsupported inference. Detecting these through keyword heuristics would be
unreliable and is deliberately out of scope. Assessment accuracy, reasoning
quality and status discipline remain human-review concerns; the validator
guarantees only that what is recorded is well-formed and grounded in the
supplied inputs.

## Replay of the three exploratory responses

Aggregate results of replaying the three raw responses recorded by the
exploratory commit 06 runs (guidance-only framework context — not the revised
Technology-scoped full context, and not a formal evaluation) through the
validator, without any model inference. Each response was replayed with its
original target competency and the exact evidence set supplied in commit 06
(all career evidence records):

- 3 responses replayed: **1 accepted, 2 rejected**.
- Both rejections used `id_only_missing_evidence_entry`: the `missing_evidence`
  fields listed evidence record IDs instead of describing evidence gaps — the
  contract violation previously observed manually in those runs.
- All three raw responses were preserved unchanged.

Detailed per-response outcomes (including competency IDs and error
explanations) are stored in the Git-ignored `results/validation_replay.json`.
The exploratory results file was not modified.

## Known limitations

- Semantic validity is not checked (by design, see above); a passing response
  can still be a wrong assessment.
- The `insufficient_evidence` versus `partially_supported` distinction is not
  enforced against the reasoning text.
- ID-only gap detection follows the current evidence ID format; entries that
  spell out IDs in another notation are treated as descriptions.
- Whitespace-padded JSON with leading commentary is reported as
  `malformed_json` rather than a dedicated commentary code.
- The validator sees only what the caller passes as the supplied evidence
  set; it cannot detect a caller that passes the wrong set.
- Validation of the three historical responses is a replay of commit 06
  behaviour only; responses produced under other context configurations have
  not been validated.

## Why no automatic repair and no retries

Automatic JSON repair (unwrapping Markdown, stripping commentary, filling
missing fields, rewriting gap entries) would silently change model output and
destroy the evidence needed to measure how the model actually behaves. Retries
at temperature 0 against the same prompt mostly reproduce the same failure and
hide failure rates behind extra inference cost. For an experiment whose
purpose is to observe local SLM reliability, invalid responses are data:
preserve them unchanged, record a stable error code, and defer repair and
retry policy to a later decision backed by measured failure rates.

## Product-path exception — unambiguous ID transcription

The product worker (not the pure validator and not the research runner) applies
one narrow exception, added 7 December 2026 after a real 31-statement CV
produced a single one-character insertion in a supplied evidence ID and lost an
otherwise valid judgement. When validation fails with
`unknown_evidence_reference`, and exactly one supplied ID is one edit away from
the cited ID, the worker replaces only that ID and re-validates. The change is
recorded in the assessment result under `repairs`; status, reasoning,
missing-evidence entries and evidence content are never changed, and ambiguous
or larger edits remain failures. This is a referential transcription repair, not
JSON or semantic repair.

## Intended use by the CLI and evaluation runner

The CLI (commit 08, `docs/cli.md`) and the evaluation runner (commit 10,
`docs/evaluation-runner.md`) share this interface:

- The evaluation runner passes each raw response, its target competency
  and the exact evidence list used to build that prompt to
  `validate_assessment`. Accepted responses are recorded as validated
  assessments; rejected responses are recorded with their error code and the
  preserved raw response in the Git-ignored results area.
- The CLI uses the same function to check model output before display or
  storage, reporting the error code to the operator and pointing at the
  preserved raw response for investigation.
- Neither repairs output or retries inference automatically; any such
  policy is a separate, explicitly measured decision.

This document contains no confidential competency wording, personal career
evidence, actual evidence IDs or raw assessment responses.
