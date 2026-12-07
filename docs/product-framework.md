# Product framework and recommendation rules

The bundled `src/careerlens/demo/` framework is independently authored synthetic demonstration material. It contains five Technology levels and 15 competencies: one requirement per level in each of Delivery, People and Value. Each requirement has an evidence sufficiency example. This compact framework is illustrative, not a reconstruction of any employer framework and not a validated promotion policy.

The five levels describe a contributing practitioner, independent practitioner, team technical lead, cross-team technical leader and organisation technical steward. Requirements explicitly distinguish task scope, personal responsibility, outcomes and consistency. The framework guidance excludes job title, tenure, employer reputation and personal characteristics as evidence of competence.

## Explicit policy: cumulative_all_pillars_v1

A level clears only when **every** competency at that and each lower declared level is `supported` and has no unresolved `missing_evidence` entries. Every level contains all three pillars. The highest consecutively cleared level is the indicative overall level; each pillar also reports its highest consecutively cleared level. No averaging or numeric confidence is used.

A partial, insufficient, failed or unassessed requirement cannot clear a level. Higher-level supported requirements are reported as emerging capabilities; they cannot replace unresolved prerequisites. When no level clears, the result says that a level cannot be established. This is an evidence limitation, not a judgement of ability. Every recommendation requires human calibration and is intended for development conversations.

Coverage reports total, selected, successfully assessed, failed and unassessed competencies, and the three assessment statuses. Failed IDs remain explicit. A `supported` judgement that also lists unresolved gaps appears in the supported status count, but does not clear a recommendation gate. Full selected and unassessed IDs, unresolved requirements and supporting evidence IDs accompany the result.

## Local framework registration

`GET /api/frameworks` lists only frameworks registered at server startup. No API accepts a filesystem path. The default is the synthetic framework. You may additionally launch with `--framework-dir /absolute/local/directory`; this directory must contain `framework.json` and `competencies.json` using the documented Pydantic metadata and existing `Competency` schema. The existing `load_competencies` loader enforces schema validation and unique IDs. Product bundles require Technology/ALL track, declared ordered levels and a sufficiency example for each competency.

For an existing private framework, prepare a separate product bundle locally without altering its research files. Use `policy: human_calibration`, `synthetic: false`, a unique framework ID and explicit level names, guidance and examples. No automatic import, copying, external transmission or distribution of private frameworks occurs. Private frameworks cannot opt into the synthetic aggregation policy. Without a registered employer-specific policy, the product returns coverage and requirement findings with no overall or pillar level recommendation.

Every bundle has an identity, version and SHA-256 fingerprint over its complete validated metadata and competency content. Product assessment snapshots must record this fingerprint. Changing framework content must invalidate a cached assessment, even if its display version was not changed.

## Verification

Synthetic tests check loader compatibility, all pillar/level boundaries, missing prerequisites despite strong higher-level evidence, ambiguous supported results, complete coverage arithmetic, duplicate/unknown result rejection, private-framework calibration and registry API paths. This milestone provides the framework and pure recommendation component; actual assessment generation is a separate milestone. No model judgement is simulated as a product result.
