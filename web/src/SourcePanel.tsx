import { useEffect, useRef } from "react";
import type { SourceFocus } from "./evidenceReview";

export function SourcePanel({
  text,
  filename,
  focus,
  onClear,
}: {
  text: string;
  filename: string;
  focus: SourceFocus | null;
  onClear: () => void;
}) {
  const lines = text.split("\n");
  const firstHighlighted = useRef<HTMLLIElement | null>(null);
  useEffect(() => {
    if (!focus) return;
    firstHighlighted.current?.scrollIntoView({ block: "nearest" });
  }, [focus?.nonce]);
  const focused =
    focus?.lineStart === null || focus?.lineStart === undefined
      ? null
      : focus.lineStart === (focus.lineEnd ?? focus.lineStart)
        ? `Line ${focus.lineStart}`
        : `Lines ${focus.lineStart}–${focus.lineEnd ?? focus.lineStart}`;
  return (
    <div className="source-panel">
      <div className="section-heading">
        <h2>Original text</h2>
        <span>Read only</span>
      </div>
      <p className="source-file">{filename}</p>
      {focus && (
        <div className="source-focus-bar">
          <span>{focused} highlighted</span>
          <button className="text-button" onClick={onClear}>
            Clear highlight
          </button>
        </div>
      )}
      <ol
        className="source-lines"
        aria-label={"Original text from " + filename + " with line numbers"}
      >
        {lines.map((line, index) => {
          const number = index + 1;
          const highlighted =
            focus?.lineStart !== null &&
            focus?.lineStart !== undefined &&
            number >= focus.lineStart &&
            number <= (focus.lineEnd ?? focus.lineStart);
          return (
            <li
              key={number}
              ref={number === focus?.lineStart ? firstHighlighted : undefined}
              className={highlighted ? "highlighted" : undefined}
            >
              <span aria-hidden="true">{number}</span>
              <p>{line || " "}</p>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
