import { useState, type FormEvent } from "react";

export type Judgement = {
  competency_id: string;
  evidence_ids: string[];
  status: string;
  reasoning: string;
  missing_evidence: string[];
};

export type ReviewEvidence = { id: string; action: string };
type Decision = "approve" | "correct" | "needs_information";
type CompetencyReview = {
  decision: Decision;
  correction: Judgement | null;
  note: string;
};
type OverallReview = { level: string | null; rationale: string };
export type HumanReview = {
  competencies?: Record<string, CompetencyReview>;
  overall?: OverallReview;
};
type Save = (path: string, value: CompetencyReview | OverallReview) => Promise<void>;
const labels = {
  approve: "Approved",
  correct: "Corrected",
  needs_information: "Needs more information",
};
const statuses = ["supported", "partially_supported", "insufficient_evidence"];

export function CompetencyHumanReview({
  competencyId, judgement, review, evidence, editable, save,
}: {
  competencyId: string;
  judgement?: Judgement;
  review?: CompetencyReview;
  evidence: ReviewEvidence[];
  editable: boolean;
  save: Save;
}) {
  const initial = review?.correction ?? judgement;
  const [decision, setDecision] = useState<Decision>(review?.decision ?? (judgement ? "approve" : "correct"));
  const [status, setStatus] = useState(initial?.status ?? "insufficient_evidence");
  const [reasoning, setReasoning] = useState(initial?.reasoning ?? "");
  const [gaps, setGaps] = useState(initial?.missing_evidence.join("\n") ?? "");
  const [citations, setCitations] = useState(initial?.evidence_ids ?? []);
  const [note, setNote] = useState(review?.note ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await save("competencies/" + encodeURIComponent(competencyId), {
        decision, note,
        correction: decision === "correct" ? {
          competency_id: competencyId, status, reasoning: reasoning.trim(),
          evidence_ids: citations,
          missing_evidence: gaps.split("\n").map((gap) => gap.trim()).filter(Boolean),
        } : null,
      });
    } catch (issue) {
      setError((issue as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="human-review">
      {review && <div>
        <strong>Human review · {labels[review.decision]}</strong>
        {review.correction && <>
          <p>{review.correction.status.replaceAll("_", " ")}. {review.correction.reasoning}</p>
          {review.correction.evidence_ids.length > 0 && <p>Evidence: {review.correction.evidence_ids.map((id) =>
            <a key={id} className="evidence-link" href={"#evidence-" + id}>{id}</a>
          )}</p>}
          {review.correction.missing_evidence.length > 0 && <ul>
            {review.correction.missing_evidence.map((gap, i) => <li key={i}>{gap}</li>)}
          </ul>}
        </>}
        {review.note && <p>{review.note}</p>}
      </div>}
      {editable && <details>
        <summary>{review ? "Edit human review" : "Review this judgement"}</summary>
        <form onSubmit={submit}>
          <fieldset disabled={busy}>
            <label>Decision<select value={decision} onChange={(e) => setDecision(e.target.value as Decision)}>
              {judgement && <option value="approve">Approve model judgement</option>}
              <option value="correct">Enter a corrected judgement</option>
              <option value="needs_information">Needs more information</option>
            </select></label>
            {decision === "correct" && <>
              <label>Status<select value={status} onChange={(e) => setStatus(e.target.value)}>
                {statuses.map((value) => <option key={value} value={value}>{value.replaceAll("_", " ")}</option>)}
              </select></label>
              <label>Reasoning<textarea required value={reasoning} onChange={(e) => setReasoning(e.target.value)} /></label>
              <fieldset><legend>Cited evidence</legend>{evidence.map(({ id, action }) =>
                <label key={id} className="review-citation">
                  <input type="checkbox" checked={citations.includes(id)} onChange={(e) =>
                    setCitations(e.target.checked ? [...citations, id] : citations.filter((value) => value !== id))
                  } />
                  {action}
                </label>
              )}</fieldset>
              <label>Missing evidence, one gap per line<textarea value={gaps} onChange={(e) => setGaps(e.target.value)} /></label>
            </>}
            <label>Reviewer note (optional)<textarea maxLength={4000} value={note} onChange={(e) => setNote(e.target.value)} /></label>
            <button type="submit" className="secondary">{busy ? "Saving…" : "Save review"}</button>
          </fieldset>
        </form>
        {error && <p role="alert" className="warning">{error}</p>}
      </details>}
    </div>
  );
}

export function OverallHumanReview({
  review, editable, save,
}: { review?: OverallReview; editable: boolean; save: Save }) {
  const [level, setLevel] = useState(review?.level ?? "");
  const [rationale, setRationale] = useState(review?.rationale ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await save("overall", { level: level || null, rationale: rationale.trim() });
    } catch (issue) {
      setError((issue as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="human-review">
      {review && <p><strong>Human overall judgement · {review.level ?? "Level deferred"}</strong><br />{review.rationale}</p>}
      {editable && <details>
        <summary>{review ? "Edit overall judgement" : "Record an overall judgement"}</summary>
        <form onSubmit={submit}>
          <fieldset disabled={busy}>
            <label>Reviewer’s level<select value={level} onChange={(e) => setLevel(e.target.value)}>
              <option value="">Defer level</option>
              {["L1", "L2", "L3", "L4", "L5", "L6"].map((value) => <option key={value}>{value}</option>)}
            </select></label>
            <label>Rationale<textarea required maxLength={4000} value={rationale} onChange={(e) => setRationale(e.target.value)} /></label>
            <button type="submit" className="secondary">{busy ? "Saving…" : "Save overall judgement"}</button>
          </fieldset>
        </form>
        {error && <p role="alert" className="warning">{error}</p>}
      </details>}
    </div>
  );
}
