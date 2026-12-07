import { useEffect, useState } from "react";
export function RecordedDemo({ close }: { close: () => void }) {
  const [demo, setDemo] = useState<any>(null),
    [error, setError] = useState("");
  useEffect(() => {
    let mounted = true;
    fetch("/api/demo")
      .then(async (response) => {
        const body = await response.json();
        if (!response.ok) throw new Error(body.detail);
        if (mounted) setDemo(body);
      })
      .catch((e) => {
        if (mounted) setError(e.message);
      });
    return () => {
      mounted = false;
    };
  }, []);
  return (
    <section>
      <button className="text-button" onClick={close}>
        ← Back to CV upload
      </button>
      <div className="eyebrow">Recorded demonstration · fictional profile</div>
      <h1>From experience to evidence.</h1>
      <p className="lead demo-lead">
        Genuine saved local model outputs. No inference runs when you open this
        demonstration.
      </p>
      {error && (
        <p role="alert" className="warning">
          {error}
        </p>
      )}
      {!demo && !error && <p>Loading recorded demonstration…</p>}
      {demo && (
        <>
          <div className="notice">
            <strong>Illustrative example requiring human calibration.</strong>
            <p>{demo.label}</p>
          </div>
          <div className="result-hero">
            <h3>
              {demo.result.recommendation.indicative_level
                ? demo.result.recommendation.indicative_level +
                  " · " +
                  demo.result.recommendation.level_name
                : "A level could not be established"}
            </h3>
            <p>{demo.result.recommendation.reason}</p>
            <p className="small">
              Run status: {demo.result.status} · Actual runtime:{" "}
              {demo.result.timings.total_seconds?.toFixed(1)} seconds ·{" "}
              {demo.result.model.identifier}
            </p>
          </div>
          <div className="coverage">
            {Object.entries(demo.result.recommendation.coverage).map(
              ([name, value]) => (
                <div key={name}>
                  <b>{String(value)}</b>
                  <span>{name.replaceAll("_", " ")}</span>
                </div>
              ),
            )}
          </div>
          <details className="methodology">
            <summary>Fictional source profile</summary>
            <pre className="demo-source">{demo.source_text}</pre>
          </details>
          <h2 className="detail-title">Inspect the actual model judgements</h2>
          {demo.result.assessments.map((a: any) => (
            <details className="competency" key={a.competency_id}>
              <summary>
                <span>{a.competency_id}</span>
                <em className={"status " + a.status}>
                  {a.status.replaceAll("_", " ")}
                </em>
              </summary>
              <div className="competency-body">
                <p>{a.reasoning}</p>
                <ul>
                  {a.missing_evidence.map((gap: string, i: number) => (
                    <li key={i}>{gap}</li>
                  ))}
                </ul>
                {a.evidence_ids.map((id: string) => {
                  const e = demo.evidence.find((e: any) => e.id === id);
                  return (
                    <blockquote key={id}>
                      <strong>{id}</strong>
                      <p>{e?.action || "Evidence record unavailable"}</p>
                    </blockquote>
                  );
                })}
              </div>
            </details>
          ))}
          {Object.entries(demo.result.failures).map(([id, failure]) => (
            <p className="warning" key={id}>
              {id}: {String(failure)}. No successful judgement is claimed.
            </p>
          ))}
          <p className="small">
            No manual edits were made to model outputs. JSON/reference
            validation does not certify their reasoning. Missing evidence does
            not establish missing ability. This is a career development tool
            requiring human judgement.
          </p>
        </>
      )}
    </section>
  );
}
