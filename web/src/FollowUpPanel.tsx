import { useEffect, useState } from "react";
type Question = {
  id: string;
  competency_id: string;
  level: string;
  pillar: string;
  requirement: string;
  status: string;
  missing_evidence: string[];
  question: string;
};
type Answer = {
  question_id: string;
  status: "answered" | "skipped" | "unknown";
  answer: string;
};
type FollowUp = {
  assessment_id: string;
  document_id: string;
  document_version: number;
  version: number;
  questions: Question[];
  answers: Record<string, Answer>;
  applied_version: number | null;
  applied_record_version: number | null;
};
type Draft = {
  status: "" | "answered" | "skipped" | "unknown";
  answer: string;
};
async function api(path: string, options: RequestInit = {}) {
  const response = await fetch("/api" + path, options);
  const value = await response.json();
  if (!response.ok)
    throw new Error(value.detail || "The follow-up request failed.");
  return value;
}
export function FollowUpPanel({
  assessmentId,
  onEvidenceAdded,
  dirty: parentDirty,
}: {
  assessmentId: string;
  onEvidenceAdded: () => void;
  dirty: boolean;
}) {
  const [data, setData] = useState<FollowUp | null>(null),
    [draft, setDraft] = useState<Record<string, Draft>>({});
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [message, setMessage] = useState("");
  useEffect(() => {
    let mounted = true;
    setData(null);
    setDraft({});
    setError("");
    setMessage("");
    api("/assessments/" + encodeURIComponent(assessmentId) + "/followups")
      .then((value) => {
        if (!mounted) return;
        setData(value);
        setDraft(
          Object.fromEntries(
            value.questions.map((q: Question) => [
              q.id,
              value.answers[q.id]
                ? {
                    status: value.answers[q.id].status,
                    answer: value.answers[q.id].answer,
                  }
                : { status: "", answer: "" },
            ]),
          ),
        );
      })
      .catch((e) => {
        if (mounted) setError(e.message);
      });
    return () => {
      mounted = false;
    };
  }, [assessmentId]);
  if (!data) return error ? <p className="warning">{error}</p> : null;
  if (!data.questions.length) return null;
  const chosen = data.questions.filter((q) => draft[q.id]?.status);
  const incomplete = chosen.some(
    (q) => draft[q.id].status === "answered" && !draft[q.id].answer.trim(),
  );
  const savedAnswers = Object.values(data.answers).filter(
    (a) => a.status === "answered",
  );
  const savedDraft = JSON.stringify(
    data.questions.map((q) => {
      const a = data.answers[q.id];
      return a
        ? { status: a.status, answer: a.answer }
        : { status: "", answer: "" };
    }),
  );
  const currentDraft = JSON.stringify(
    data.questions.map((q) => ({
      status: draft[q.id]?.status || "",
      answer: draft[q.id]?.answer || "",
    })),
  );
  const dirty = currentDraft !== savedDraft;
  const applied = data.applied_record_version === data.version;
  const version = data.version;
  function update(questionId: string, value: Draft) {
    setDraft((old) => ({ ...old, [questionId]: value }));
    setMessage("");
  }
  async function save() {
    setBusy(true);
    setError("");
    try {
      const value = await api(
        "/assessments/" + encodeURIComponent(assessmentId) + "/followups",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            version,
            answers: chosen.map((q) => ({
              question_id: q.id,
              status: draft[q.id].status,
              answer:
                draft[q.id].status === "answered" ? draft[q.id].answer : "",
            })),
          }),
        },
      );
      setData(value);
      setDraft(
        Object.fromEntries(
          value.questions.map((q: Question) => [
            q.id,
            value.answers[q.id]
              ? {
                  status: value.answers[q.id].status,
                  answer: value.answers[q.id].answer,
                }
              : { status: "", answer: "" },
          ]),
        ),
      );
      setMessage(
        "Answers saved on this Mac. Add them to your evidence when you are ready.",
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function apply() {
    setBusy(true);
    setError("");
    try {
      const value = await api(
        "/assessments/" + encodeURIComponent(assessmentId) + "/followups/apply",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ version }),
        },
      );
      setData(value.followup);
      setMessage(
        "Answered questions were added as user-provided evidence. Review and confirm the updated evidence before reassessment.",
      );
      onEvidenceAdded();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="followup-section" aria-label="Follow-up questions">
      <div className="section-heading">
        <h2>Close the evidence gaps</h2>
        <span>Your own examples</span>
      </div>
      <p className="small">
        These questions come from requirements the local assessment could not
        fully establish. Answer only what you can support. Skipping or saying
        the information is unknown does not add evidence.
      </p>
      {data.questions.map((q, i) => {
        const state = draft[q.id] || { status: "", answer: "" };
        const saved = data.answers[q.id];
        return (
          <article className="followup-card" key={q.id}>
            <div className="card-top">
              <span>
                {String(i + 1).padStart(2, "0")} · {q.level} · {q.pillar}
              </span>
              {saved && (
                <em className={"status " + saved.status}>
                  {saved.status === "answered"
                    ? "saved answer"
                    : "saved · " + saved.status}
                </em>
              )}
            </div>
            <strong>{q.requirement}</strong>
            <p>{q.question}</p>
            {q.missing_evidence.length > 0 && (
              <div className="followup-gaps">
                <b>The assessment could not establish</b>
                <ul>
                  {q.missing_evidence.map((gap, n) => (
                    <li key={n}>{gap}</li>
                  ))}
                </ul>
              </div>
            )}
            <div
              className="followup-actions"
              role="group"
              aria-label={"Response for " + q.competency_id}
            >
              <button
                type="button"
                className={state.status === "answered" ? "selected" : ""}
                aria-pressed={state.status === "answered"}
                onClick={() => update(q.id, { ...state, status: "answered" })}
              >
                Answer
              </button>
              <button
                type="button"
                className={state.status === "skipped" ? "selected" : ""}
                aria-pressed={state.status === "skipped"}
                onClick={() => update(q.id, { status: "skipped", answer: "" })}
              >
                Skip
              </button>
              <button
                type="button"
                className={state.status === "unknown" ? "selected" : ""}
                aria-pressed={state.status === "unknown"}
                onClick={() => update(q.id, { status: "unknown", answer: "" })}
              >
                Information unknown
              </button>
            </div>
            {state.status === "answered" && (
              <label>
                Your example
                <textarea
                  rows={3}
                  maxLength={4000}
                  value={state.answer}
                  onChange={(e) =>
                    update(q.id, { status: "answered", answer: e.target.value })
                  }
                  placeholder="A concrete example in your own words: what you did, the context and the outcome."
                />
              </label>
            )}
          </article>
        );
      })}
      {error && (
        <p role="alert" className="warning">
          {error}
        </p>
      )}
      {message && (
        <p className="success followup-message" role="status">
          {message}
        </p>
      )}
      <div className="followup-footer">
        <p className="small">
          Answers are saved as clearly labelled user-provided evidence with
          stable IDs. They never replace your original CV evidence, and
          reassessment stays blocked until you confirm the updated evidence. If
          you later withdraw an answer, evidence already added from it stays in
          your review until you remove it.
        </p>
        <div className="actions">
          <button
            className="secondary"
            disabled={busy || !chosen.length || incomplete || !dirty}
            onClick={() => void save()}
          >
            {busy ? "Saving…" : "Save answers"}
          </button>
          <button
            className="primary"
            disabled={
              busy || dirty || parentDirty || !savedAnswers.length || applied
            }
            onClick={() => void apply()}
          >
            {applied
              ? "Answers added to evidence"
              : savedAnswers.length
                ? `Add ${savedAnswers.length} answer${savedAnswers.length === 1 ? "" : "s"} to evidence`
                : "No saved answers yet"}
          </button>
        </div>
      </div>
      {parentDirty && (
        <p className="warning">
          Save or discard your evidence edits before adding answers, so no
          unsaved change is lost.
        </p>
      )}
      {data.applied_version && (
        <p className="small">
          Last added at evidence version {data.applied_version}. Earlier
          evidence and the earlier assessment remain saved.
        </p>
      )}
    </section>
  );
}
