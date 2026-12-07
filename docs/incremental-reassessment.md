# Incremental reassessment

When the user runs an assessment again, the browser sends the previous assessment ID. CareerLens reuses a prior judgement only when the complete inputs to that judgement are unchanged. It never reuses a judgement merely because the model cited different evidence.

## What counts as an input

Each product prompt contains:

- The competency definition, framework guidance and sufficiency example.
- The full confirmed review in compact form: ID, action, optional situation/outcome, and genuine provenance notes. Boilerplate review limitations are omitted from the model input.
- A deterministic focused subset (at most eight statements) per requirement when the review is larger.
- The prompt configuration, input/output token bounds and local model fingerprint.

The framework fingerprint covers the competency, guidance and examples. The model fingerprint covers weights, configuration and tokenizer. Evidence order is part of the input. Title, organisation and source filename are excluded from the prompt and therefore do not invalidate a judgement.

Because every prompt is derived from the full compact review and its per-requirement subset, a change to any compact evidence row can affect every judgement. The product therefore invalidates all judgements when compact evidence changes. This is deliberately conservative; it does not attempt to invalidate only cited IDs.

## Reuse rules

- A prior validated judgement is reused only if its recorded per-competency input fingerprint matches the current fingerprint exactly.
- Prior failures and unassessed requirements are always recomputed. A failure is not treated as a reusable judgement.
- Assessments created before framework or input fingerprints were recorded have no safe dependency information, so all requirements are recomputed and the reason is shown.
- If the selected framework content differs from the previous assessment, no judgement is reused and no direct level comparison is presented.
- If every fingerprint matches, the reassessment completes without loading the model. It still creates a new assessment record for the current confirmed review version.
- If some fingerprints differ, the worker receives only the affected competencies. Reused judgements are carried into the new record and the recommendation is recalculated over the combined coverage.
- The previous assessment's judgements are never edited. An interrupted previous run may have its status and a derived recommendation/summary updated so its saved record is not self-contradictory. The new record stores `previous_assessment_id`, reused and recomputed competency IDs, a reuse reason and a change summary.

## Change summary

The previous summary is derived from the previous record's stored judgements and failures, not trusted from a possibly stale saved recommendation. The new record compares that snapshot with the current recommendation: indicative level, pillar levels, coverage and per-competency status transitions. The explanation distinguishes a changed level, an unchanged level and the case where no level is established before or after. The browser also shows changed pillar and coverage values.

A partial reassessment does not publish a change summary while it is running, because only reused judgements exist at that point. The summary is written when the run completes, is cancelled, times out, fails or is marked interrupted. An incomplete run reports the judgements that were actually reused or finished, but sets `complete` to false, does not claim a level change and does not present a level comparison. Cancelled and interrupted runs preserve valid results and report unassessed requirements rather than inventing coverage.

## Cache keys

The completed-result cache key hashes the actual prompt evidence rather than the full evidence model, so it reflects exactly what the model was given. A cache hit still requires the same review version, framework, model, prompt configuration and token bounds. The cache short-circuit is used only when no previous assessment ID is supplied; an explicit reassessment always creates a new record and uses the per-competency fingerprints. Fields that never enter the prompt, such as title, organisation and source filename, do not change a fingerprint.

## Limitations

- Dependency granularity is the full compact review plus the per-requirement subset. There is no semantic retrieval in this product path, so an evidence change normally recomputes all competencies.
- If the prompt template changes, `CONFIGURATION` must be bumped so old judgements are not reused.
- Deterministic fingerprints establish input identity, not semantic correctness. Human review remains required.
- No live model run is claimed for an all-reused reassessment; the UI states that no inference was needed.

## Verification

Synthetic tests cover unchanged title/organisation reuse, action-change invalidation, prior-failure recomputation, legacy records without fingerprints, cross-review rejection, the worker receiving only affected competencies, an all-reused API reassessment, previous-record staleness and preservation of the prior result. They also cover deriving the prior summary from stored judgements, bypassing the cache when a previous ID is supplied, deferring a partial summary until finalisation, recomputing a partial summary through the real worker finalisation path, persisting a summary when a run is marked interrupted, and API rejection of missing or cross-review previous IDs. The frontend build and full offline suite are run before delivery.
