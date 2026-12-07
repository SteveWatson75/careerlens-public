# Code tour

A suggested reading order for reviewers. The interesting design work is in the
boundary between model judgement and deterministic application logic.

## 1. Start with the contracts

- `src/careerlens/schemas.py` — `CareerEvidence`, `Competency`, `Assessment`,
  framework context and status types.
- `src/careerlens/validation.py` — strict JSON, schema, citation and
  missing-evidence validation. Invalid output is rejected, not repaired.

## 2. Ingestion and evidence

- `src/careerlens/ingestion.py` — bounded upload handling, format checks and a
  subprocess parser boundary.
- `src/careerlens/ingest_worker.py` — PDF/DOCX parsing, including Word tracked
  changes and guarded two-column PDF reading order.
- `src/careerlens/evidence_review.py` — verbatim statement extraction, source
  spans, stable IDs, review versions and correction provenance.

## 3. Assessment

- `src/careerlens/product_assessment.py` — prompt construction, focused evidence
  selection and generation bounds.
- `src/careerlens/product_worker.py` — the short-lived local model worker. One
  request per requirement; validation happens here.
- `src/careerlens/product_jobs.py` — job lifecycle, persistence, cache keys,
  staleness and incremental reassessment.
- `src/careerlens/inference.py` — the MLX local model wrapper.

## 4. Framework rules

- `src/careerlens/product_framework.py` — framework loading, fingerprints and
  the cumulative recommendation policy. The model does not decide the level;
  explicit rules do, and every result still requires human calibration.

## 5. Interface and workflow

- `src/careerlens/web_app.py` — FastAPI endpoints, local request guard, upload
  limits and static frontend.
- `src/careerlens/followup.py` — gap-derived questions and user-provided
  evidence.
- `src/careerlens/human_review.py` — per-competency and overall human review.
- `web/src/` — React evidence review, assessment, follow-up and calibration UI.

## 6. Tests worth reading

- `tests/test_product_assessment.py` — prompt bounds, evidence selection and
  configuration guardrails.
- `tests/test_product_worker.py` — the only permitted repair: an unambiguous
  one-character evidence-ID transcription.
- `tests/test_evidence_review_web.py` — ingestion, spans, tracked Word changes
  and the review API.
- `tests/test_product_jobs.py` — job lifecycle, cache invalidation, staleness
  and reassessment.
- `tests/test_product_framework.py` — cumulative gates and framework policy.

## 7. What not to look for

There is no retrieval index, no cloud inference and no autonomous agent in the
product path. The model receives a bounded evidence subset and one requirement;
the rest is ordinary application logic. The local 4B model is the main quality
limitation, documented in the README.
