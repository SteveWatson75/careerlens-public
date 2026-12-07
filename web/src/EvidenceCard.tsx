import type { Evidence, Row, SourceFocus } from "./evidenceReview";
import {
  claimKindMeta,
  extractionCopy,
  nearbySourceLines,
  originMeta,
  roleContextFocus,
  roleContextKindLabel,
  sourceAttribution,
} from "./evidenceReview";

export function EvidenceCard({
  row,
  index,
  filename,
  sourceText,
  busy,
  extractionMethod,
  onChange,
  onRemove,
  onFocusSource,
}: {
  row: Row;
  index: number;
  filename: string;
  sourceText: string;
  busy: boolean;
  extractionMethod?: string | null;
  onChange: (key: keyof Evidence, value: unknown) => void;
  onRemove: () => void;
  onFocusSource: (focus: SourceFocus) => void;
}) {
  const meta = originMeta(row.origin, extractionMethod);
  const copy = extractionCopy(extractionMethod);
  const attribution = sourceAttribution(row, filename);
  const context = nearbySourceLines(sourceText, attribution.lineStart);
  const claim = claimKindMeta(row.claim_kind);
  const roleContext = row.role_context
    ? roleContextFocus(
        sourceText,
        row.role_context,
        (row.evidence.id || "new-" + index) + ":role",
      )
    : null;
  const corrected = row.origin === "user_correction";
  const attributionText = [attribution.document, attribution.location]
    .filter(Boolean)
    .join(" · ");

  return (
    <article
      id={row.evidence.id ? "evidence-" + row.evidence.id : undefined}
      className={"evidence-card" + (corrected ? " corrected" : "")}
    >
      <div className="card-top">
        <span>Statement {String(index + 1).padStart(2, "0")}</span>
        <div className="card-tools">
          {claim && (
            <span
              className="claim-badge"
              aria-label={"Suggested claim type: " + claim.label}
              title={claim.description}
            >
              {claim.label}
            </span>
          )}
          <span className={"origin-badge " + meta.tone}>{meta.label}</span>
          <button
            className="text-button remove"
            disabled={busy}
            aria-label={"Remove statement " + (index + 1)}
            onClick={onRemove}
          >
            Remove
          </button>
        </div>
      </div>
      <p className="origin-note">
        {meta.description}
        {attributionText && (
          <>
            {" "}
            <span className="source-location">{attributionText}</span>
          </>
        )}
      </p>

      {row.source_excerpt && !corrected && (
        <figure className="source-quote">
          <figcaption>
            <span>Original quotation</span>
            <span>{attributionText || "linked source excerpt"}</span>
          </figcaption>
          <blockquote>{row.source_excerpt}</blockquote>
          <div className="source-quote-actions">
            {attribution.lineStart !== null && (
              <button
                className="text-button"
                disabled={busy}
                onClick={() =>
                  onFocusSource({
                    key: row.evidence.id || "new-" + index,
                    lineStart: attribution.lineStart,
                    lineEnd: attribution.lineEnd,
                  })
                }
              >
                Show in original text →
              </button>
            )}
            <span>{copy.quoteNote}</span>
          </div>
        </figure>
      )}

      {corrected && (
        <div className="correction-panel">
          <div className="correction-head">
            <strong>Correction provenance</strong>
            <span>
              The original quotation is retained for comparison. The revised
              statement is your account, not independent verification.
            </span>
          </div>
          <div className="correction-compare">
            <div>
              <span>Original quotation</span>
              <p>{row.source_excerpt || "No linked source excerpt."}</p>
            </div>
            <div>
              <span>Your current wording</span>
              <p>{row.evidence.action.trim() || "Not yet written."}</p>
            </div>
          </div>
          <div className="source-quote-actions">
            {attribution.lineStart !== null && (
              <button
                className="text-button"
                disabled={busy}
                onClick={() =>
                  onFocusSource({
                    key: row.evidence.id || "new-" + index,
                    lineStart: attribution.lineStart,
                    lineEnd: attribution.lineEnd,
                  })
                }
              >
                Show in original text →
              </button>
            )}
            <span>
              {attributionText ? attributionText + " · " : ""}
              {copy.quoteNote}
            </span>
          </div>
        </div>
      )}

      {row.role_context && (
        <section
          className="role-context"
          aria-label="Original role or project context"
        >
          <div className="role-context-head">
            <strong>Original role or project context</strong>
            <span>{copy.contextLabel}</span>
          </div>
          <dl className="role-context-facts">
            <div>
              <dt>Context</dt>
              <dd>{roleContextKindLabel(row.role_context.kind)}</dd>
            </div>
            {row.role_context.title && (
              <div>
                <dt>Title</dt>
                <dd>{row.role_context.title}</dd>
              </div>
            )}
            {row.role_context.organisation && (
              <div>
                <dt>Organisation</dt>
                <dd>{row.role_context.organisation}</dd>
              </div>
            )}
            {row.role_context.dates && (
              <div>
                <dt>Dates</dt>
                <dd>{row.role_context.dates}</dd>
              </div>
            )}
          </dl>
          <blockquote>{row.role_context.source_excerpt}</blockquote>
          <div className="source-quote-actions">
            {roleContext && roleContext.lineStart !== null && (
              <button
                className="text-button"
                disabled={busy}
                onClick={() => onFocusSource(roleContext)}
              >
                Show context in original text →
              </button>
            )}
            <span>{copy.contextNote}</span>
          </div>
        </section>
      )}

      <div className="context-block">
        <div className="context-head">
          <strong>Employment or project context</strong>
          <span>Optional · add only when known</span>
        </div>
        <div className="context-fields">
          <label>
            Organisation <em>optional</em>
            <input
              maxLength={300}
              value={row.evidence.organisation}
              placeholder="Add only if known"
              onChange={(event) =>
                onChange("organisation", event.target.value)
              }
            />
          </label>
          <label>
            Situation <em>optional</em>
            <textarea
              maxLength={4000}
              rows={2}
              value={row.evidence.situation}
              placeholder="What was the context?"
              onChange={(event) => onChange("situation", event.target.value)}
            />
          </label>
        </div>
        {context.length > 0 && (
          <details className="context-source">
            <summary>
              Nearby source lines for role or employer context
            </summary>
            <ol className="context-lines">
              {context.map((line) => (
                <li key={line.number}>
                  <span>{line.number}</span>
                  <p>{line.text}</p>
                </li>
              ))}
            </ol>
            <p className="hint">
              Original text only. Nothing is copied into the evidence unless you
              type it yourself.
            </p>
          </details>
        )}
      </div>

      <label>
        Title
        <input
          maxLength={200}
          required
          value={row.evidence.title}
          onChange={(event) => onChange("title", event.target.value)}
        />
      </label>
      <label>
        What you did
        <textarea
          maxLength={8000}
          required
          rows={3}
          value={row.evidence.action}
          onChange={(event) => onChange("action", event.target.value)}
        />
      </label>
      <label>
        Outcome <em>optional</em>
        <textarea
          maxLength={4000}
          rows={2}
          value={row.evidence.outcome || ""}
          placeholder="Leave blank if the outcome is unknown"
          onChange={(event) => onChange("outcome", event.target.value || null)}
        />
      </label>
      <label>
        Limitations or uncertainties <em>one per line</em>
        <textarea
          rows={2}
          value={row.evidence.limitations.join("\n")}
          onChange={(event) =>
            onChange("limitations", event.target.value.split("\n"))
          }
        />
      </label>
    </article>
  );
}
