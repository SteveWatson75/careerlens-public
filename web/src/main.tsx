import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { AssessmentPanel } from "./AssessmentPanel";
import { EvidenceCard } from "./EvidenceCard";
import { RecordedDemo } from "./RecordedDemo";
import { ReviewWarnings } from "./ReviewWarnings";
import { SourcePanel } from "./SourcePanel";
import type {
  Evidence,
  ReviewRevision,
  Row,
  SourceFocus,
} from "./evidenceReview";
import { extractionCopy, nextSourceFocus } from "./evidenceReview";
import "./style.css";

type Review = ReviewRevision & {
  id: string;
  version: number;
  filename: string;
  source_text: string;
  evidence: Row[];
  confirmed: boolean;
  warnings?: string[];
  extraction_method?: string | null;
  extraction_version?: string | null;
};
const fictionalCV = `Alex Example — fictional demonstration CV\nProject coordinator | Example Studio | 2022–2025\n• Led a weekly planning meeting for a team of six designers.\n• Built a shared project tracker and documented the handover process.\n• Reduced overdue tasks from 18 to 7 over three months.\nEducation: Example University, 2021`;
async function request(path: string, options: RequestInit = {}): Promise<any> {
  const response = await fetch("/api" + path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || "The request could not be completed.");
  }
  return response.status === 204 ? null : response.json();
}
function App() {
  const [recorded, setRecorded] = useState(false);
  const [review, setReview] = useState<Review | null>(null),
    [rows, setRows] = useState<Row[]>([]);
  const [mode, setMode] = useState<"file" | "paste">("file"),
    [text, setText] = useState(""),
    [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [message, setMessage] = useState(""),
    [dirty, setDirty] = useState(false);
  const [sourceFocus, setSourceFocus] = useState<SourceFocus | null>(null);
  function accept(value: Review) {
    setReview(value);
    setRows(value.evidence);
    setDirty(false);
    setSourceFocus(null);
    const url = new URL(location.href);
    url.searchParams.set("document", value.id);
    history.replaceState(null, "", url);
  }
  async function perform(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      await action();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    const id = new URLSearchParams(location.search).get("document");
    if (id)
      void perform(async () =>
        accept(await request("/documents/" + encodeURIComponent(id))),
      );
  }, []);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => {
      if (dirty) {
        e.preventDefault();
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
  function change(index: number, key: keyof Evidence, value: unknown) {
    setRows((old) =>
      old.map((row, i) =>
        i === index
          ? { ...row, evidence: { ...row.evidence, [key]: value } }
          : row,
      ),
    );
    setDirty(true);
    setMessage("");
  }
  async function save(confirmed: boolean) {
    if (!review) return;
    await perform(async () => {
      const saved: Review = await request("/documents/" + review.id, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          version: review.version,
          evidence: rows.map(({ evidence: e }) => ({
            id: e.id,
            title: e.title,
            organisation: e.organisation,
            situation: e.situation,
            action: e.action,
            outcome: e.outcome,
            limitations: e.limitations,
          })),
          confirmed,
        }),
      });
      accept(saved);
      setMessage(
        confirmed
          ? "Evidence confirmed. Your reviewed statements are ready to export."
          : saved.confirmation_reset
            ? "Changes saved. Confirmation was reset because the evidence changed; review it before confirming or running an assessment."
            : "Changes saved on this Mac.",
      );
    });
  }
  function add() {
    setRows([
      ...rows,
      {
        origin: "user",
        source_excerpt: null,
        line_start: null,
        line_end: null,
        evidence: {
          id: null,
          title: "",
          organisation: "",
          situation: "",
          action: "",
          outcome: null,
          source: "Added during evidence review",
          limitations: [],
        },
      },
    ]);
    setDirty(true);
  }
  function startOver() {
    setReview(null);
    setRows([]);
    setDirty(false);
    setSourceFocus(null);
    history.replaceState(null, "", location.pathname);
  }
  const copy = extractionCopy(review?.extraction_method);
  return (
    <>
      <header>
        <a className="brand" href="/">
          Career<span>Lens</span>
          <small>Evidence workspace</small>
        </a>
        <span className="local">
          <i /> Local on your Mac
        </span>
      </header>
      <main>
        {recorded ? (
          <RecordedDemo close={() => setRecorded(false)} />
        ) : !review ? (
          <section className="intro">
            <div className="eyebrow">A clearer picture of your experience</div>
            <h1>
              Good evidence starts
              <br />
              with your own words.
            </h1>
            <p className="lead">
              Bring your CV. Review the work statements it contains, fill in the
              context, and keep a record you can trust.
            </p>
            <div className="upload-panel">
              <div className="tabs" role="tablist" aria-label="CV input">
                <button
                  role="tab"
                  aria-selected={mode === "file"}
                  onClick={() => setMode("file")}
                >
                  Upload a CV
                </button>
                <button
                  role="tab"
                  aria-selected={mode === "paste"}
                  onClick={() => setMode("paste")}
                >
                  Paste text
                </button>
              </div>
              {mode === "file" ? (
                <div className="file-area">
                  <div className="file-symbol">↥</div>
                  <label htmlFor="cv">Choose your CV</label>
                  <p>PDF, DOCX or UTF-8 TXT · up to 5 MB</p>
                  <input
                    id="cv"
                    type="file"
                    accept=".pdf,.docx,.txt"
                    disabled={busy}
                    onChange={(e) => setFile(e.target.files?.[0] || null)}
                  />
                </div>
              ) : (
                <label className="paste-label">
                  CV text
                  <textarea
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    maxLength={100000}
                    rows={10}
                    placeholder="Paste your CV here…"
                  />
                </label>
              )}
              <button
                className="primary wide"
                disabled={busy || (mode === "file" ? !file : !text.trim())}
                onClick={() =>
                  void perform(async () => {
                    if (mode === "file" && file) {
                      const body = new FormData();
                      body.append("file", file);
                      accept(
                        await request("/documents/upload", {
                          method: "POST",
                          body,
                        }),
                      );
                    } else {
                      accept(
                        await request("/documents/text", {
                          method: "POST",
                          headers: { "Content-Type": "application/json" },
                          body: JSON.stringify({ text }),
                        }),
                      );
                    }
                  })
                }
              >
                {busy ? "Reading your CV…" : "Create evidence review →"}
              </button>
              <p className="privacy">
                Processed locally. No CV is sent to an AI service.
              </p>
            </div>
            <button
              className="text-button"
              disabled={busy}
              onClick={() =>
                void perform(async () =>
                  accept(
                    await request("/documents/text", {
                      method: "POST",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({
                        text: fictionalCV,
                        filename: "Fictional example.txt",
                      }),
                    }),
                  ),
                )
              }
            >
              Try a fictional example
            </button>
            <div>
              <button className="text-button" onClick={() => setRecorded(true)}>
                View recorded local assessment →
              </button>
            </div>
            <div className="steps">
              <div>
                <b>01</b>
                <strong>Bring your experience</strong>
                <p>Start with a CV or pasted text.</p>
              </div>
              <div>
                <b>02</b>
                <strong>Check the evidence</strong>
                <p>Edit statements beside their source.</p>
              </div>
              <div>
                <b>03</b>
                <strong>Keep what is accurate</strong>
                <p>Confirm and export your review.</p>
              </div>
            </div>
          </section>
        ) : (
          <>
            <div className="review-heading">
              <div>
                <div className="eyebrow">Your evidence workspace</div>
                <h1>Make the evidence yours.</h1>
                <p>
                  {review.filename} <span className="dot">·</span> {rows.length}{" "}
                  statement{rows.length === 1 ? "" : "s"}{" "}
                  <span className="dot">·</span>{" "}
                  {dirty
                    ? "Unsaved changes"
                    : review.confirmed
                      ? "Confirmed"
                      : "Awaiting your review"}
                </p>
              </div>
              <button
                className="secondary"
                disabled={busy}
                onClick={() => {
                  if (
                    !dirty ||
                    window.confirm("Leave without saving these changes?")
                  )
                    startOver();
                }}
              >
                Another CV
              </button>
            </div>
            <div className="notice">
              <strong>{copy.noticeHeading}</strong>
              <p>
                {copy.noticeBody} Confirm the evidence to run a separate local
                competency assessment below.
              </p>
            </div>
            <ReviewWarnings
              warnings={review.warnings ?? []}
              extractionMethod={review.extraction_method}
              extractionVersion={review.extraction_version}
              empty={rows.length === 0}
            />
            {(dirty && review.confirmed) || review.confirmation_reset ? (
              <div className="confirmation-reset" role="status">
                <strong>
                  {dirty && review.confirmed
                    ? "Editing will reset confirmation."
                    : "Confirmation was reset."}
                </strong>
                <p>
                  {dirty && review.confirmed
                    ? "Save your changes, then confirm the current evidence again. Existing assessments will be marked out of date."
                    : "The evidence changed since it was last confirmed. Review the statements and confirm again before running an assessment."}
                </p>
              </div>
            ) : null}
            <div className="workspace">
              <section aria-label="Editable evidence">
                <fieldset disabled={busy}>
                  <div className="section-heading">
                    <h2>Evidence statements</h2>
                    <button
                      className="text-button"
                      disabled={busy || rows.length >= 100}
                      onClick={add}
                    >
                      + Add statement
                    </button>
                  </div>
                  {rows.map((row, i) => (
                    <EvidenceCard
                      key={row.evidence.id || "new-" + i}
                      row={row}
                      index={i}
                      filename={review.filename}
                      sourceText={review.source_text}
                      busy={busy}
                      extractionMethod={review.extraction_method}
                      onChange={(key, value) => change(i, key, value)}
                      onRemove={() => {
                        setRows(rows.filter((_, n) => n !== i));
                        setDirty(true);
                        if (
                          sourceFocus?.key === (row.evidence.id || "new-" + i)
                        ) {
                          setSourceFocus(null);
                        }
                      }}
                      onFocusSource={(focus) =>
                        setSourceFocus((current) =>
                          nextSourceFocus(current, focus),
                        )
                      }
                    />
                  ))}
                </fieldset>
              </section>
              <aside>
                <SourcePanel
                  text={review.source_text}
                  filename={review.filename}
                  focus={sourceFocus}
                  onClear={() => setSourceFocus(null)}
                />
                <p className="small">{copy.sourceNote}</p>
              </aside>
            </div>
            <div className="save-bar">
              <div>
                <strong>
                  {!dirty && review.confirmed
                    ? "Evidence confirmed"
                    : "Ready to save your review?"}
                </strong>
                <p>
                  {!dirty && review.confirmed
                    ? "Export contains your reviewed evidence statements."
                    : "Confirm only after checking every remaining statement."}
                </p>
              </div>
              <div className="actions">
                <button
                  className="secondary"
                  disabled={busy || !dirty}
                  onClick={() => void save(false)}
                >
                  Save changes
                </button>
                {!dirty && review.confirmed ? (
                  <a
                    className="primary"
                    href={"/api/documents/" + review.id + "/export"}
                    download
                  >
                    Download evidence
                  </a>
                ) : (
                  <button
                    className="primary"
                    disabled={
                      busy ||
                      !rows.length ||
                      rows.some(
                        (r) =>
                          !r.evidence.title.trim() || !r.evidence.action.trim(),
                      )
                    }
                    onClick={() => void save(true)}
                  >
                    {busy ? "Saving…" : "Confirm evidence"}
                  </button>
                )}
              </div>
            </div>
            <AssessmentPanel
              documentId={review.id}
              version={review.version}
              confirmed={review.confirmed}
              dirty={dirty}
              evidence={review.evidence.flatMap(({ evidence: { id, action } }) =>
                id ? [{ id, action }] : []
              )}
              onEvidenceAdded={() =>
                void perform(async () =>
                  accept(await request("/documents/" + review.id)),
                )
              }
            />
            <div className="deletion">
              <p>
                Extracted text and edits are saved on this Mac until you delete
                this review. The original uploaded file is not retained.
              </p>
              <button
                className="text-button remove"
                disabled={busy}
                onClick={() => {
                  if (
                    window.confirm(
                      "Permanently delete this saved review and its extracted CV text from this Mac?",
                    )
                  )
                    void perform(async () => {
                      await request("/documents/" + review.id, {
                        method: "DELETE",
                      });
                      startOver();
                      setMessage("The saved review was deleted.");
                    });
                }}
              >
                Delete this review
              </button>
            </div>
          </>
        )}
        {error && (
          <div className="feedback error" role="alert">
            {error}
          </div>
        )}
        {message && (
          <div className="feedback success" role="status">
            {message}
          </div>
        )}
      </main>
      <footer>
        CareerLens <span>Evidence first. Your judgement always.</span>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
