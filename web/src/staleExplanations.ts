/**
 * Explain why a saved assessment is out of date.
 *
 * The API reports transient `stale_reasons` on every assessment read. The
 * review page also knows about unsaved edits and a newer saved document, so
 * derive explanations from both sources. Explanations are user-facing only:
 * API messages are deliberately not echoed because they may contain details
 * that belong in logs, not on screen.
 */
export type StaleReasonInput = {
  code?: string | null;
  message?: string | null;
};
export type StaleTone =
  | "evidence"
  | "framework"
  | "settings"
  | "model"
  | "unknown";
export type StaleExplanation = {
  code: string;
  title: string;
  detail: string;
  action: string;
  tone: StaleTone;
};
export type StaleContext = {
  reasons?: ReadonlyArray<StaleReasonInput> | null;
  stale: boolean;
  documentVersion?: number;
  jobDocumentVersion?: number;
  confirmed?: boolean;
  dirty?: boolean;
};

const CATALOG: Record<string, Omit<StaleExplanation, "code">> = {
  evidence_changed: {
    tone: "evidence",
    title: "Evidence changed after this assessment",
    detail:
      "The saved evidence is a different version from the one this result used.",
    action:
      "Review and confirm the current evidence, then run a new assessment for current judgements. This result stays available as a historical record.",
  },
  evidence_unconfirmed: {
    tone: "evidence",
    title: "Current evidence is not confirmed",
    detail: "The evidence has not been confirmed since it was last edited.",
    action:
      "Review and confirm the evidence. Confirming does not update this result; run a new assessment when you need current judgements.",
  },
  unsaved_evidence: {
    tone: "evidence",
    title: "Unsaved evidence edits",
    detail:
      "Your latest edits are only on screen and have not been saved yet.",
    action:
      "Save and confirm the evidence if it is correct, then run a new assessment. Saving does not update this result.",
  },
  framework_changed: {
    tone: "framework",
    title: "Framework content changed",
    detail:
      "The selected framework differs from the version this result was assessed against.",
    action:
      "Run a new assessment to assess against the current framework. The earlier result remains available for comparison.",
  },
  configuration_changed: {
    tone: "settings",
    title: "Assessment settings changed",
    detail:
      "The assessment configuration differs from the one used for this result.",
    action:
      "Run a new assessment to apply the current settings. The earlier result remains available for comparison.",
  },
  model_unavailable: {
    tone: "model",
    title: "Local model not available",
    detail:
      "The local model files are missing, so this result cannot be checked against the installed model.",
    action:
      "Restore the local model files, then run a new assessment. Do not treat this result as current guidance.",
  },
  model_changed: {
    tone: "model",
    title: "Local model changed",
    detail:
      "A different local model is installed than the one that produced this result.",
    action:
      "Run a new assessment to use the current model, or keep this result as a record of the earlier model's judgements.",
  },
  unknown: {
    tone: "unknown",
    title: "This result is out of date",
    detail:
      "The assessment is out of date for a reason this review page does not recognise.",
    action:
      "Run a new assessment for current judgements. The saved result remains available to inspect.",
  },
};

const ORDER = [
  "evidence_changed",
  "evidence_unconfirmed",
  "unsaved_evidence",
  "framework_changed",
  "configuration_changed",
  "model_unavailable",
  "model_changed",
  "unknown",
];

function knownCode(code: string): string {
  return Object.hasOwn(CATALOG, code) ? code : "unknown";
}

function explanation(code: string): StaleExplanation {
  return { code, ...CATALOG[code] };
}

export function deriveStaleExplanations(
  context: StaleContext,
): StaleExplanation[] {
  if (!context.stale) return [];
  const codes: string[] = [];
  const add = (code: string) => {
    if (!codes.includes(code)) codes.push(code);
  };
  for (const reason of context.reasons ?? []) {
    const raw = typeof reason?.code === "string" ? reason.code.trim() : "";
    add(raw ? knownCode(raw) : "unknown");
  }
  if (
    context.documentVersion !== undefined &&
    context.jobDocumentVersion !== undefined &&
    context.documentVersion !== context.jobDocumentVersion
  ) {
    add("evidence_changed");
  }
  if (context.confirmed === false) add("evidence_unconfirmed");
  if (context.dirty) add("unsaved_evidence");
  if (!codes.length) add("unknown");
  const rank = (code: string) => {
    const index = ORDER.indexOf(code);
    return index < 0 ? ORDER.length : index;
  };
  return codes.sort((left, right) => rank(left) - rank(right)).map(explanation);
}
