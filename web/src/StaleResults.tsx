import type { StaleExplanation } from "./staleExplanations";
import "./staleExplanationStyles.css";

export function StaleResults({
  explanations,
}: {
  explanations: StaleExplanation[];
}) {
  if (!explanations.length) return null;
  return (
    <section className="stale-results" aria-label="Why this result is out of date">
      <div className="stale-results-head">
        <div>
          <strong>Why this result is out of date</strong>
          <p>
            This saved result is kept for inspection only. It is not current
            guidance.
          </p>
        </div>
        <span className="stale-count">
          {explanations.length === 1
            ? "1 reason"
            : explanations.length + " reasons"}
        </span>
      </div>
      <ul>
        {explanations.map((item) => (
          <li className={"stale-reason " + item.tone} key={item.code}>
            <strong>{item.title}</strong>
            <p>{item.detail}</p>
            <p className="stale-action">
              <span>Next step</span> {item.action}
            </p>
          </li>
        ))}
      </ul>
    </section>
  );
}
