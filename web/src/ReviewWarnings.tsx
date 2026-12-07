import { warningGuidance } from "./evidenceReview";

export function ReviewWarnings({
  warnings,
  extractionMethod,
  extractionVersion,
  empty,
}: {
  warnings: string[];
  extractionMethod?: string | null;
  extractionVersion?: string | null;
  empty: boolean;
}) {
  const grounded = extractionMethod === "grounded-profile";
  const method = grounded
    ? "grounded profile extraction"
    : "verbatim line selection";
  if (!warnings.length && !empty && !grounded) return null;
  return (
    <section className="extraction-guidance" aria-label="Extraction notes">
      <div className="extraction-head">
        <strong>About this extraction</strong>
        <span>
          Method: {method}
          {extractionVersion ? " · version " + extractionVersion : ""}
        </span>
      </div>
      {grounded && (
        <div className="guidance-item note">
          <strong>Grounded profile extraction</strong>
          <p>
            Statements and structured context are suggested from the source and
            require your review. Suggested context is not proof of competency.
            Check every quotation before confirming.
          </p>
        </div>
      )}
      {empty && (
        <div className="guidance-item empty">
          <strong>No evidence statements are loaded</strong>
          <p>
            Your original text is preserved in the panel on the right. Add a
            statement manually, or start again with a text-based PDF, DOCX or
            TXT file.
          </p>
        </div>
      )}
      {warnings
        .filter((warning) => !(empty && warningGuidance(warning).kind === "empty"))
        .map((warning) => {
        const guidance = warningGuidance(warning);
        return (
          <div
            className={"guidance-item " + guidance.kind}
            key={warning}
            role={guidance.kind === "empty" ? "status" : undefined}
          >
            <strong>{guidance.title}</strong>
            <p>{guidance.detail}</p>
            <p className="guidance-action">{guidance.action}</p>
          </div>
        );
      })}
    </section>
  );
}
