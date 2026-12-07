# CareerLens — Architecture

This document describes the implemented CareerLens MVP architecture. Every
module, function and behaviour referenced here exists in the codebase; future
work (fine-tuning) is deliberately absent and is planned in
the research roadmap (not included in this public export). Deterministic evidence retrieval
(Configuration B infrastructure) is implemented in
`src/careerlens/retrieval.py` and documented separately in
the retrieval research notes (not included in this public export).

## Deterministic vs probabilistic components

The system has exactly one probabilistic component: `LocalModel.respond()` in
`src/careerlens/inference.py`, which generates text with the local
Qwen3-4B 4-bit model. Everything else — data loading, schema validation,
scope preparation, prompt construction, token measurement, response
validation, metrics, persistence and reporting — is deterministic and
reproducible without any model. This boundary is enforced architecturally:
`metrics.py` and `evaluation.py` never import model code, the evaluation
runner drives inference through a prompt-only `PredictionSession` seam, and
dry-run modes exercise the entire pipeline without loading model weights.

## Project directory structure

```text
careerlens/
├── pyproject.toml            # package metadata, CLI entry point, deps
├── uv.lock                   # exact dependency lock (fingerprinted per run)
├── .python-version           # Python 3.11
├── src/careerlens/
│   ├── __init__.py           # package docstring
│   ├── schemas.py            # Pydantic models and literal aliases
│   ├── framework.py          # competency / framework-context loaders
│   ├── evidence.py           # career evidence loader
│   ├── project.py            # ProjectPaths, shared loading glue
│   ├── scope.py              # Technology-scope partitioning
│   ├── assessment.py         # prompt instructions + prompt builder
│   ├── inference.py          # tokenizer helpers + LocalModel (MLX)
│   ├── validation.py         # deterministic response validation
│   ├── evaluation.py         # evaluation dataset model + readiness
│   ├── metrics.py            # pure metric functions
│   ├── retrieval.py          # deterministic BM25 evidence retrieval
│   ├── eval_runner.py        # experiment lifecycle + reports
│   └── cli.py                # argparse CLI orchestration
├── tests/                    # 270 synthetic-data tests, one file per module
├── docs/                     # tracked documentation (this file included)
├── data/                     # GITIGNORED private datasets
│   ├── framework/            #   competencies.json, competencies_review.json,
│   │                         #   framework_guidance.json, context_scope.json
│   ├── evidence/             #   career.json
│   └── evaluation/           #   cases.json (+ private annotation artefacts)
├── models/                   # GITIGNORED local model snapshot
│   └── qwen3-4b-4bit/
└── results/                  # GITIGNORED outputs
    ├── assessments/          #   single-assessment result records
    ├── evaluations/          #   one evaluation-<run_id>/ directory per run
    └── protocol/             #   frozen protocol copy + private records
```

Paths are resolved from the package location, not the caller's working
directory (`project.default_project_paths()`). `ProjectPaths` exposes typed
properties for every dataset and output location (`framework_dir`,
`competencies_file`, `context_files`, `context_scope_file`, `evidence_file`,
`evaluation_file`, `model_dir`, `assessments_dir`, `evaluations_dir`); tests
inject temporary roots.

## 1. Data loading and schema validation

`src/careerlens/schemas.py` defines the data contracts as strict Pydantic
models (`extra="forbid"` everywhere):

- `CareerEvidence` — one evidence record (id, title, organisation, situation,
  action, outcome, source, limitations).
- `Competency` — one framework competency (id, track, level, pillar,
  requirement, source_page).
- `FrameworkContext` — one supplementary framework record (id, category,
  section, requirement, source_page, optional level/pillar/track, review
  metadata).
- `Assessment` — the model output contract (competency_id, evidence_ids,
  status, reasoning, missing_evidence).

Loaders are fail-fast and reject duplicate IDs:
`framework.load_competencies`, `framework.load_framework_context` (both via
the shared `_load_records` helper) and `evidence.load_evidence` (also rejects
an empty dataset). `project.load_technology_scope` loads both framework
context files with cross-file duplicate-ID rejection and `project.load_records`
sanitises Pydantic errors so dataset content never leaks through error output
(`format_validation_errors` reports field locations only).

## 2. Technology scope preparation

`src/careerlens/scope.py` performs the deterministic `technology-full`
scoping. `load_context_scope(path)` reads the explicit ID → scope-class
mapping file (`TECH`/`SHARED`/`PPM`/`PD`/`AMBIGUOUS`);
`prepare_technology_scope(...)` partitions competencies, framework context
and evidence into a frozen `TechnologyScope` dataclass
(`competencies/context/evidence`, `excluded_competencies/excluded_context`,
`ambiguous_context`).

Selection is deterministic and all-or-nothing: competencies are retained by
explicit `track` metadata, framework context is retained by scope class
(`TECH` and `SHARED`), evidence is never filtered, unmapped or stale mapping
records are rejected, and unresolved (`AMBIGUOUS`) records abort `scope` and
`assess` with exit 3 rather than being silently dropped. There is no
ranking, retrieval or per-request selection — every assessment receives the
complete retained context and all evidence.

## 3. Prompt construction

`src/careerlens/assessment.py` contains the fixed `ASSESSMENT_INSTRUCTIONS`
constant (grounding rules and status definitions) and the pure function
`build_assessment_prompt(competency, evidence, context) -> str`, which
assembles instructions, the output schema and the serialised input records
into one prompt. The builder is deterministic, performs no model access and
is unchanged between development and evaluation paths. Design history and
grounding rules are documented in
the assessment prompt design notes (not included in this public export).

## 4. Model loading and local inference

`src/careerlens/inference.py` wraps MLX-LM:

- `load_tokenizer(model_path)` — tokenizer files only (via
  `mlx_lm.utils.load_tokenizer`); loads no weights.
- `format_chat_prompt(tokenizer, prompt)` — chat-template formatting with
  `tokenize=False`, `add_generation_prompt=True`, `enable_thinking=False`.
- `count_tokens(tokenizer, text)` — deterministic token measurement.
- `read_context_limit(model_path)` — `max_position_embeddings` from the
  model's `config.json` (40,960 for the current snapshot).
- `LocalModel` — loads weights once via `mlx_lm.load`;
  `respond(prompt, max_tokens=512, temperature=0.0)` performs exactly one
  generation call. There is no retry, no repair loop and no second sampling.

Generation settings are frozen constants (`DEFAULT_MAX_OUTPUT_TOKENS = 512`,
`DEFAULT_TEMPERATURE = 0.0`). The model directory, identifier and revision
are read from local metadata only (`project.read_local_revision`,
`project.model_info`) and are never invented.

## 5. Deterministic response validation

`src/careerlens/validation.py` validates raw model output before anything
accepts it: `validate_assessment(raw_response, competency, evidence)` parses
a bare JSON object (duplicate keys and non-standard constants rejected),
enforces the strict `Assessment` schema, checks the competency ID matches the
request, checks every evidence reference is within the supplied set with no
duplicates, requires non-empty reasoning, requires at least one evidence
reference for `supported`/`partially_supported`, and requires
`missing_evidence` entries to be non-empty gap descriptions (the helper
`_is_id_only_gap_entry` rejects bare evidence-ID entries). Failures raise
`AssessmentValidationError` with one of 14 stable error codes
(`VALIDATION_ERROR_CODES`); the raw response is preserved on the exception
but never printed. Full contract: [response-validation.md](response-validation.md).

## 6. CLI orchestration

`src/careerlens/cli.py` exposes `main(argv=None, *, paths=None) -> int` with
five subcommands (`_build_parser`): `list`, `scope`, `assess`, `evaluate`,
`eval-report`. `_cmd_assess` runs a preflight (`Preflight` dataclass) before
touching model weights: build prompt, format with the generation chat
template, count input tokens with the tokenizer only, read the context
limit, and require `input tokens + 512 reserved output tokens ≤ context
limit` (`_build_preflight`, `_print_preflight`). Overflow fails with exit 4;
input is never truncated. `_run_assessment` then loads weights through the
`_load_model` seam, calls `LocalModel.respond` once, validates and persists
via `_persist_attempt`. Exit codes: 0 success, 1 unexpected/inference or
persistence failure, 2 usage errors, 3 data/scope/configuration errors,
4 context budget exceeded, 5 validation failure, 130 interrupted.

## 7. Result persistence

All result writes are atomic and never overwrite: content is written to a
temporary file and linked into place (`os.link`); a name collision is a
persistence failure (`cli._write_result`, `eval_runner._write_json_exclusive`,
`eval_runner._write_case_result`). Assessment attempts (valid, invalid or
failed) are each preserved as
`results/assessments/assessment-<UTC>-<id>.json` with the exact prompt,
prompt hash, model identity, generation settings, token counts, timings,
validation outcome and raw response. Evaluation case outcomes are persisted
immediately after each case — completed cases are never re-executed, and an
invalid or failed outcome is stored as-is.

## 8. Evaluation runner

`src/careerlens/eval_runner.py` implements the experiment lifecycle for
configuration `base-full` (`EXPERIMENT_CONFIGURATION`):

- `prepare_experiment(paths, split, count_input_tokens=..., context_limit=...)`
  validates the approved dataset (`evaluation.load_evaluation_dataset` +
  `check_evaluation_readiness`), selects and orders the split cases, builds
  prompts and checks per-case context budgets — no weights, no disk writes.
  `PreparedCase` deliberately carries no reference fields: the prediction
  seam cannot see gold labels.
- `run_experiment(...)` creates the run directory
  `results/evaluations/evaluation-<UTC>-<id>/` with an exclusive
  `manifest.json`, then executes each case exactly once through
  `PredictionSession.predict(prompt) -> str` (prompt-only seam; one
  `session_factory()` call per execution session). Outcomes are `valid`,
  `invalid_response` or `inference_failure` and are persisted per case as
  they complete.
- `resume_experiment(paths, run_id, ...)` restores the original manifest
  configuration and refuses any drift (`generation_settings_mismatch`,
  `case_selection_mismatch`, `input_fingerprint_mismatch`,
  `prompt_fingerprint_mismatch`), integrity-checks persisted case records,
  and executes only cases without an outcome. A `.lock` file prevents
  concurrent runs (`concurrent_execution`).
- `write_reports(paths, run_id)` recomputes all metrics from persisted case
  outcomes and rewrites `summary.json`, `report.md` and `review_template.md`
  deterministically (refusing a changed reference dataset:
  `dataset_fingerprint_mismatch`).
- `estimate_runtime_seconds` derives runtime estimates from prior runs'
  measured latencies.

The manifest fingerprints every material input (dataset, evidence, framework
files, scope mapping, prompt instructions and builder source, model config
and tokenizer files, model revision, Git commit and working-tree state,
Python/dependency versions, generation settings) plus execution session
bookkeeping. Manifest states: `in_progress`, `completed`, `interrupted`;
reports are marked `complete` or `provisional`. Details:
the evaluation runner.

## 9. Metrics computation

`src/careerlens/metrics.py` is pure and I/O-free. `CaseInput` combines one
completed outcome with its reference annotation and validates consistency in
`__post_init__`. Metric families:

- `execution_metrics` — completion, validity and pass-rate counts with
  explicit denominators.
- `classification_metrics` — valid-only and end-to-end accuracy, per-class
  precision/recall/F1 computed from counts (`2TP/(2TP+FP+FN)`), macro/micro
  F1 with explicit included/excluded class lists, confusion matrix.
- `directional_error_metrics` — ordinal over-/under-assessment counts,
  including severe variants.
- `case_evidence_metrics` / `evidence_metrics` — relevance precision,
  essential recall, strict precision/recall/F1 and exact-set flags, macro
  and micro aggregated.
- `performance_metrics` — latency statistics (mean, median, nearest-rank
  p95, min, max) and token totals with explicit measurement bases.

Null/zero conventions are fixed and documented (e.g. precision is `None`
when a class is never predicted, recall `None` when reference support is
zero, F1 `None` when either component is `None`, strict evidence F1 is 1.0
when both sets are empty). Exact formulas:
the evaluation runner.

## 10. Manual semantic review

Automatic metrics cannot judge reasoning quality, so each run's
`review_template.md` (generated by `eval_runner._render_review_template`)
lists every valid case for a reviewer to score along fixed dimensions
(reasoning quality, evidence grounding, missing-evidence quality), with
invalid responses excluded from semantic scoring. Review outcomes are kept
privately in the run directory and summarised in aggregate in
the baseline results. The model is never involved in
review, and review scores never feed back into validation or metrics.

## Diagrams

### Research CLI architecture

This diagram covers the research CLI and its local inputs. The framework,
evidence and evaluation files under `data/` are supplied by the researcher.
The public web demo uses the bundled fictional samples and synthetic framework.

```mermaid
flowchart LR
  subgraph inputs["Private inputs (gitignored)"]
    FW["data/framework/*.json"]
    EV["data/evidence/career.json"]
    EVL["data/evaluation/cases.json"]
    MOD["models/qwen3-4b-4bit"]
  end

  subgraph deterministic["Deterministic pipeline"]
    LOAD["schemas / framework / evidence / project<br/>strict loading + validation"]
    SCOPE["scope.prepare_technology_scope"]
    PROMPT["assessment.build_assessment_prompt"]
    VAL["validation.validate_assessment"]
    MET["metrics.* pure functions"]
    REP["eval_runner.write_reports"]
  end

  subgraph probabilistic["Probabilistic component"]
    INF["inference.LocalModel.respond<br/>MLX-LM, one generation"]
  end

  subgraph cli["CLI (cli.py)"]
    CMD["list / scope / assess / evaluate / eval-report"]
  end

  subgraph outputs["Private outputs (gitignored)"]
    RES["results/assessments/*.json"]
    RUN["results/evaluations/&lt;run_id&gt;/<br/>manifest, cases, summary, reports"]
  end

  FW --> LOAD
  EV --> LOAD
  EVL --> LOAD
  LOAD --> SCOPE --> PROMPT --> CMD
  MOD --> INF
  PROMPT --> CMD
  CMD -->|"assess / evaluate"| INF
  INF --> VAL
  VAL --> RES
  VAL --> MET
  CMD -->|"evaluate / eval-report"| REP
  MET --> REP --> RUN
```

### Sequence for a single assessment request

```mermaid
sequenceDiagram
  actor U as User
  participant CLI as cli.py
  participant P as project / scope
  participant A as assessment.py
  participant I as inference.py
  participant V as validation.py

  U->>CLI: careerlens assess COMP-EXAMPLE-001
  CLI->>P: load competencies, context, evidence
  P-->>CLI: TechnologyScope (deterministic)
  CLI->>A: build_assessment_prompt(competency, evidence, context)
  A-->>CLI: prompt string
  CLI->>I: load_tokenizer + count_tokens + read_context_limit
  Note over CLI,I: Preflight — no weights loaded
  alt input + 512 > context limit
    CLI-->>U: exit 4 (context budget exceeded)
  end
  CLI->>I: LocalModel (loads weights once)
  I->>I: respond(prompt) — exactly one generation
  I-->>CLI: raw response text
  CLI->>V: validate_assessment(raw, competency, evidence)
  alt structurally valid
    V-->>CLI: Assessment
    CLI->>CLI: persist result record (atomic, no overwrite)
    CLI-->>U: status, reasoning, citations (exit 0)
  else invalid
    V-->>CLI: AssessmentValidationError (stable code)
    CLI->>CLI: preserve raw response in result record
    CLI-->>U: error code only (exit 5)
  end
```

## Architectural decisions and their rationale

**Pydantic validation cannot establish semantic correctness.** Schema
validation proves that a response is well-formed — correct types, required
fields, allowed enum values — not that the status is right, the reasoning is
sound or the cited evidence is actually relevant. That is why the project
separates structural validation (automatic, deterministic) from semantic
review (manual) and reports the two independently.

**Evidence reference validation cannot establish evidence relevance.** The
validator only checks that cited IDs exist in the supplied set without
duplicates. A model can cite real evidence that does not support its
conclusion; only the evidence-selection metrics (precision against reviewer
annotations) and manual review can surface that. The development baseline
shows this failure family explicitly: high essential recall but low
relevance precision, i.e. real but mostly irrelevant citations.

**A model can cite the correct evidence while reaching an incorrect
conclusion.** Reference and conclusion are independent steps for a small
language model. The development baseline includes cases with sound evidence
selection yet misclassified status (under-assessment), which is why
classification and evidence metrics are tracked separately and why
reasoning quality is reviewed manually.

**Evaluation is separated from inference.** The evaluation runner drives
inference through the prompt-only `PredictionSession` seam and persists
outcomes before scoring; `metrics.py` and `write_reports` never load a
model. This keeps scoring deterministic and re-runnable (`eval-report`
reconstructs everything from persisted outcomes), prevents reference
annotations from leaking into prompts (`PreparedCase` carries no reference
fields), and lets future configurations reuse the same lifecycle with a
different prediction session.

**Invalid responses are preserved rather than silently repaired.** Repair
or retry would blur the measurement: the failure rate of the raw model is
itself a dependent variable of the experiment, and a repair loop would add
an unmeasured second model call. Every attempt is persisted with its raw
response and stable error code so failure modes can be analysed offline,
and invalid cases are excluded from semantic scoring but counted in
end-to-end metrics.

**The baseline permits exactly one inference per case.** The frozen
protocol fixes one generation per case (temperature 0, 512 output tokens,
no retry) so that per-case latency, failure behaviour and quality are
attributable to a single model call. Multi-attempt strategies would
constitute a different experimental configuration and are out of scope for
the baseline.

## Scope of this document

Existing decisions are documented as implemented; this MVP intentionally
avoids speculative abstraction. Deterministic evidence retrieval is
implemented as the standalone module above (see
the retrieval research notes (not included in this public export)); fine-tuning will be added as new prediction
paths later without altering the modules above (see
the research roadmap (not included in this public export)).
