import { useEffect, useState } from "react";
import { FollowUpPanel } from "./FollowUpPanel";
import { CompetencyHumanReview, OverallHumanReview, type HumanReview, type Judgement, type ReviewEvidence } from "./HumanReview";
import { StaleResults } from "./StaleResults";
import { deriveStaleExplanations, type StaleReasonInput } from "./staleExplanations";
type Framework = {
  id: string;
  name: string;
  version: string;
  synthetic: boolean;
  total_competencies: number;
  guidance: string;
  competencies: {
    id: string;
    level: string;
    pillar: string;
    requirement: string;
  }[];
};
type ChangeSummary = {
  previous_indicative_level: string | null;
  indicative_level: string | null;
  level_changed: boolean;
  pillars_before: Record<string, string | null>;
  pillars: Record<string, string | null>;
  coverage_before: Record<string, number>;
  coverage: Record<string, number>;
  status_changes: { competency_id: string; from: string; to: string }[];
  complete: boolean;
  explanation: string;
};
type Job = {
  framework_snapshot?: Framework;
  id: string;
  document_id: string;
  document_version: number;
  framework_id: string;
  framework_version: string;
  framework_fingerprint: string;
  status: string;
  total: number;
  completed: number;
  current_competency?: string;
  assessments: Judgement[];
  human_review?: HumanReview;
  failures: Record<string, string>;
  stale: boolean;
  stale_reasons?: StaleReasonInput[];
  cache_hit: boolean;
  error?: string;
  model: { identifier: string; sha256: string };
  timings: Record<string, number>;
  recommendation: {
    indicative_level: string | null;
    level_name: string | null;
    reason: string;
    policy: string;
    coverage: Record<string, number>;
    pillars: Record<
      string,
      { indicative_level: string | null; unresolved: string[] }
    >;
    limitations: string[];
    emerging_higher_level_competencies: string[];
  };
  previous_assessment_id?: string | null;
  reused_competency_ids?: string[];
  recomputed_competency_ids?: string[];
  reuse_reason?: string;
  change_summary?: ChangeSummary | null;
};
async function api(path: string, options: RequestInit = {}) {
  const response = await fetch("/api" + path, options);
  const value = await response.json();
  if (!response.ok)
    throw new Error(value.detail || "The assessment request failed.");
  return value;
}
export function AssessmentPanel({
  documentId,
  version,
  confirmed,
  dirty,
  evidence,
  onEvidenceAdded,
}: {
  documentId: string;
  version: number;
  confirmed: boolean;
  dirty: boolean;
  evidence: ReviewEvidence[];
  onEvidenceAdded: () => void;
}) {
  const [frameworks, setFrameworks] = useState<Framework[]>([]),
    [selected, setSelected] = useState(""),
    [job, setJob] = useState<Job | null>(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const active =
      !!job && ["queued", "running", "finalizing"].includes(job.status),
    stale =
      !!job &&
      (job.stale || job.document_version !== version || dirty || !confirmed),
    staleExplanations = deriveStaleExplanations({
      reasons: job?.stale_reasons,
      stale,
      documentVersion: version,
      jobDocumentVersion: job?.document_version,
      confirmed,
      dirty,
    }),
    change = job?.change_summary;
  const canReview = job?.status === "complete" && !stale;

  async function saveHumanReview(path: string, value: unknown) {
    if (!job) return;
    const id = job.id;
    const saved: HumanReview = await api("/assessments/" + id + "/human-review/" + path, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(value),
    });
    setJob((current) => {
      if (current?.id !== id) return current;
      const humanReview = { ...current.human_review };
      if (path === "overall") {
        humanReview.overall = saved.overall;
      } else {
        const competencyId = decodeURIComponent(path.slice("competencies/".length));
        const entry = saved.competencies?.[competencyId];
        if (entry) humanReview.competencies = { ...humanReview.competencies, [competencyId]: entry };
      }
      return { ...current, human_review: humanReview };
    });
  }
  useEffect(() => {
    let mounted = true;
    api("/frameworks")
      .then((value) => {
        if (mounted) {
          setFrameworks(value);
          setSelected((current) => current || value[0]?.id || "");
        }
      })
      .catch((e) => {
        if (mounted) setError(e.message);
      });
    return () => {
      mounted = false;
    };
  }, []);
  useEffect(() => {
    let mounted = true;
    setJob(null);
    const id = new URLSearchParams(location.search).get("assessment");
    if (id)
      api("/assessments/" + encodeURIComponent(id))
        .then((value) => {
          if (mounted && value.document_id === documentId) {
            setJob(value);
            setSelected(value.framework_id);
          }
        })
        .catch((e) => {
          if (mounted) setError(e.message);
        });
    return () => {
      mounted = false;
    };
  }, [documentId]);
  useEffect(() => {
    if (!job || !active) return;
    let mounted = true;
    const timer = window.setInterval(() => {
      api("/assessments/" + job.id)
        .then((value) => {
          if (mounted) {
            setJob(value);
            setError("");
          }
        })
        .catch((e) => {
          if (mounted) setError(e.message);
        });
    }, 1500);
    return () => {
      mounted = false;
      window.clearInterval(timer);
    };
  }, [job?.id, active]);
  async function start() {
    setBusy(true);
    setError("");
    try {
      const result = await api("/documents/" + documentId + "/assessments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version,
          framework_id: selected,
          previous_assessment_id: job?.id || null,
        }),
      });
      setJob(result);
      const url = new URL(location.href);
      url.searchParams.set("assessment", result.id);
      history.replaceState(null, "", url);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  const framework =
    job?.framework_snapshot || frameworks.find((f) => f.id === selected);
  const snapshotMatches = !job || !!job.framework_snapshot;
  return (
    <section
      className="assessment-section"
      aria-label="Local competency assessment"
    >
      <div className="section-heading">
        <h2>Explore your career evidence</h2>
        <span>Local model assessment</span>
      </div>
      <p className="small">
        A development conversation, with evidence behind every judgement. This
        is an indicative assessment requiring human calibration.
      </p>
      <div className="assessment-controls">
        <label>
          Career framework
          <select
            value={selected}
            disabled={busy || active}
            onChange={(e) => setSelected(e.target.value)}
          >
            {frameworks.map((f) => (
              <option key={f.id} value={f.id}>
                {f.name} · v{f.version}
                {f.synthetic ? " · synthetic" : ""}
              </option>
            ))}
          </select>
        </label>
        <button
          className="primary"
          disabled={busy || active || !confirmed || dirty || !frameworks.length}
          onClick={() => void start()}
        >
          {busy
            ? "Preparing…"
            : job
              ? "Run assessment again"
              : "Assess confirmed evidence →"}
        </button>
      </div>
      {(!confirmed || dirty) && (
        <p className="warning">
          Save and confirm the current evidence before starting an assessment.
        </p>
      )}
      <p className="small">
        Every requirement in the selected framework or level is assessed.
        The job can run for up to ten minutes. Your
        evidence stays on this Mac.
      </p>
      {error && (
        <p role="alert" className="warning">
          {error}
        </p>
      )}
      {job && (
        <>
          <div className="assessment-progress" aria-live="polite">
            <strong>
              {active
                ? "Assessing your evidence…"
                : job.status === "complete"
                  ? "Assessment finished"
                  : `Assessment ${job.status.replaceAll("_", " ")}`}
            </strong>
            <p>
              {job.completed} of {job.total}{" "}
              {job.reused_competency_ids?.length
                ? "accounted for"
                : "attempted"}
              {job.reused_competency_ids?.length
                ? " · " + job.reused_competency_ids.length + " reused"
                : ""}
              {job.current_competency ? " · " + job.current_competency : ""}
              {job.cache_hit ? " · reused an identical completed result" : ""}
            </p>
            <progress value={job.completed} max={job.total} />
            {active && (
              <button
                className="secondary"
                disabled={busy}
                onClick={() => {
                  setBusy(true);
                  api("/assessments/" + job.id + "/cancel", { method: "POST" })
                    .then(setJob)
                    .catch((e) => setError(e.message))
                    .finally(() => setBusy(false));
                }}
              >
                Cancel assessment
              </button>
            )}
          </div>
          {job.error && <p className="warning">{job.error}</p>}
          {stale && <StaleResults explanations={staleExplanations} />}
          {job.previous_assessment_id && (
            <div className="change-summary">
              <strong>
                {change?.complete === false
                  ? "Partial reassessment"
                  : "Reassessment"}
              </strong>
              <p>{job.reuse_reason}</p>
              {change && (
                <>
                  <p>{change.explanation}</p>
                  {change.status_changes.length > 0 && (
                    <ul>
                      {change.status_changes.map((item) => (
                        <li key={item.competency_id}>
                          <b>{item.competency_id}</b>:{" "}
                          {item.from.replaceAll("_", " ")} →{" "}
                          {item.to.replaceAll("_", " ")}
                        </li>
                      ))}
                    </ul>
                  )}
                  {Object.entries(change.pillars).some(
                    ([name, level]) => change.pillars_before[name] !== level,
                  ) && (
                    <p>
                      Pillars:{" "}
                      {Object.entries(change.pillars)
                        .filter(
                          ([name, level]) =>
                            change.pillars_before[name] !== level,
                        )
                        .map(
                          ([name, level]) =>
                            `${name} ${change.pillars_before[name] ?? "not established"} → ${level ?? "not established"}`,
                        )
                        .join("; ")}
                    </p>
                  )}
                  {Object.entries(change.coverage).some(
                    ([key, value]) => change.coverage_before[key] !== value,
                  ) && (
                    <p>
                      Coverage:{" "}
                      {Object.entries(change.coverage)
                        .filter(
                          ([key, value]) =>
                            change.coverage_before[key] !== value,
                        )
                        .map(
                          ([key, value]) =>
                            `${key.replaceAll("_", " ")} ${change.coverage_before[key] ?? 0} → ${value}`,
                        )
                        .join("; ")}
                    </p>
                  )}
                </>
              )}
            </div>
          )}
          {!active && (
            <div className="results">
              <div className="result-hero">
                <div className="eyebrow">
                  {stale
                    ? "Historical assessment · out of date"
                    : "Indicative result · human calibration required"}
                </div>
                <h3>
                  {stale
                    ? "This result is out of date"
                    : job.recommendation.indicative_level
                      ? job.recommendation.indicative_level +
                        " · " +
                        job.recommendation.level_name
                      : job.recommendation.policy === "human_calibration"
                        ? "Review competency findings"
                        : "More evidence is needed"}
                </h3>
                <p>{job.recommendation.reason}</p>
                <p className="small">
                  Insufficient evidence does not establish insufficient ability.
                </p>
              </div>
              <div className="coverage">
                {Object.entries(job.recommendation.coverage).map(
                  ([key, value]) => (
                    <div key={key}>
                      <b>{value}</b>
                      <span>{key.replaceAll("_", " ")}</span>
                    </div>
                  ),
                )}
              </div>
              <div className="pillar-grid">
                {Object.entries(job.recommendation.pillars).map(
                  ([name, pillar]) => (
                    <div key={name}>
                      <h4>{name}</h4>
                      <strong>
                        {stale
                          ? "Superseded"
                          : pillar.indicative_level || "Not established"}
                      </strong>
                      <p>{pillar.unresolved.length} unresolved requirements</p>
                    </div>
                  ),
                )}
              </div>
              {job.recommendation.emerging_higher_level_competencies.length >
                0 && (
                <p className="small">
                  Emerging higher-level evidence:{" "}
                  {job.recommendation.emerging_higher_level_competencies.join(
                    ", ",
                  )}
                  . These findings do not replace unresolved prerequisites.
                </p>
              )}
              <OverallHumanReview key={job.id} review={job.human_review?.overall}
                editable={canReview} save={saveHumanReview} />
              <h3 className="detail-title">Inspect each requirement</h3>
              {snapshotMatches &&
                framework?.competencies.map((c) => {
                  const assessment = job.assessments.find(
                    (a) => a.competency_id === c.id,
                  );
                  const status =
                    assessment?.status ||
                    (job.failures[c.id] ? "failed" : "unassessed");
                  const humanReview = job.human_review?.competencies?.[c.id];
                  return (
                    <details className="competency" key={c.id}>
                      <summary>
                        <span>
                          {c.level} · {c.pillar}
                        </span>
                        <strong>{c.requirement}</strong>
                        <em className={"status " + status}>
                          Model · {status.replaceAll("_", " ")}
                          {humanReview && " · Reviewed"}
                        </em>
                      </summary>
                      <div className="competency-body">
                        <p>
                          {assessment?.reasoning ||
                            (status === "failed"
                              ? "The model response did not pass validation or inference failed. No successful judgement is claimed."
                              : "This competency has not been successfully assessed.")}
                        </p>
                        {job.failures[c.id] && (
                          <p className="small">Failure: {job.failures[c.id]}</p>
                        )}
                        {assessment?.evidence_ids.length ? (
                          <p>
                            Evidence:{" "}
                            {assessment.evidence_ids.map((id) => (
                              <a
                                className="evidence-link"
                                key={id}
                                href={"#evidence-" + id}
                              >
                                {id}
                              </a>
                            ))}
                          </p>
                        ) : null}
                        <CompetencyHumanReview key={job.id + c.id} competencyId={c.id}
                          judgement={assessment} review={humanReview} evidence={evidence}
                          editable={canReview} save={saveHumanReview} />
                        {assessment?.missing_evidence.length ? (
                          <>
                            <strong>Evidence to clarify</strong>
                            <ul>
                              {assessment.missing_evidence.map((gap, i) => (
                                <li key={i}>{gap}</li>
                              ))}
                            </ul>
                          </>
                        ) : null}
                      </div>
                    </details>
                  );
                })}
              <FollowUpPanel
                assessmentId={job.id}
                onEvidenceAdded={onEvidenceAdded}
                dirty={dirty}
              />
              <details className="methodology">
                <summary>Methodology, provenance and limitations</summary>
                <p>{framework?.guidance}</p>
                <ul>
                  {job.recommendation.limitations.map((l) => (
                    <li key={l}>{l}</li>
                  ))}
                </ul>
                <dl>
                  <dt>Framework</dt>
                  <dd>
                    {job.framework_id} · {job.framework_version}
                  </dd>
                  <dt>Framework fingerprint</dt>
                  <dd>{job.framework_fingerprint}</dd>
                  <dt>Model</dt>
                  <dd>{job.model.identifier}</dd>
                  <dt>Model content fingerprint</dt>
                  <dd>{job.model.sha256}</dd>
                  <dt>Recommendation policy</dt>
                  <dd>{job.recommendation.policy}</dd>
                  <dt>Measured runtime</dt>
                  <dd>
                    {job.recomputed_competency_ids?.length === 0
                      ? "No model inference was needed; all judgements were reused."
                      : `${job.timings.total_seconds?.toFixed(1) || "—"} seconds; model load ${job.timings.model_load_seconds?.toFixed(1) || "—"} seconds`}
                  </dd>
                  {job.previous_assessment_id && (
                    <>
                      <dt>Reassessment reuse</dt>
                      <dd>
                        {job.reused_competency_ids?.length || 0} reused ·{" "}
                        {job.recomputed_competency_ids?.length || 0} recomputed
                      </dd>
                    </>
                  )}
                </dl>
                <p>
                  No fine-tuned adapter is used. Deterministic validation checks
                  structure and references; it does not certify the model's
                  reasoning. This product path is separate from the frozen
                  research comparison.
                </p>
              </details>
            </div>
          )}
        </>
      )}
    </section>
  );
}
