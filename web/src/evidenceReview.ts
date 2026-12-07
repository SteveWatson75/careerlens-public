export type Evidence = {
  id: string | null;
  title: string;
  organisation: string;
  situation: string;
  action: string;
  outcome: string | null;
  source: string;
  limitations: string[];
};
export type Origin = "document" | "user" | "followup" | "user_correction";
export type ClaimKind =
  | "responsibility"
  | "achievement"
  | "project"
  | "qualification"
  | "self_reported_skill";
export type RoleContext = {
  kind: "employment" | "project" | "voluntary" | "education";
  title: string | null;
  organisation: string | null;
  dates: string | null;
  source_excerpt: string;
  source_start: number;
  source_end: number;
};
export type ExtractionMethod = "verbatim" | "grounded-profile";
export type Row = {
  evidence: Evidence;
  origin: Origin;
  source_excerpt: string | null;
  source_start?: number | null;
  source_end?: number | null;
  line_start: number | null;
  line_end: number | null;
  /**
   * Optional extraction-contract metadata. It is original source context, not an
   * editable evidence field and never part of the save payload.
   */
  claim_kind?: ClaimKind | null;
  role_context?: RoleContext | null;
};
export type SourceFocus = {
  key: string;
  lineStart: number | null;
  lineEnd: number | null;
  /** Increments on every navigation request so repeated clicks scroll again. */
  nonce?: number;
};
export type ReviewRevision = {
  previous_version?: number;
  confirmation_reset?: boolean;
  changed_evidence_ids?: string[];
  removed_evidence_ids?: string[];
};

export type OriginMeta = {
  label: string;
  tone: "document" | "corrected" | "manual" | "followup";
  description: string;
};

const ORIGINS: Record<string, OriginMeta> = {
  document: {
    label: "From your document",
    tone: "document",
    description:
      "Copied from the source. The role, organisation and outcome were not inferred.",
  },
  user_correction: {
    label: "Corrected by you",
    tone: "corrected",
    description:
      "Your wording replaces the quotation below, which is kept unchanged for comparison.",
  },
  user: {
    label: "Added by you",
    tone: "manual",
    description: "Added during evidence review; no source excerpt is linked.",
  },
  followup: {
    label: "From a follow-up answer",
    tone: "followup",
    description: "Added from your follow-up answer; no source excerpt is linked.",
  },
};

export function originMeta(
  origin: string,
  extractionMethod?: string | null,
): OriginMeta {
  const base =
    ORIGINS[origin] || {
      label: "Evidence statement",
      tone: "document",
      description: "Review this statement against its source before confirming.",
    };
  if (origin === "document" && extractionMethod === "grounded-profile") {
    return {
      ...base,
      description:
        "Suggested from the source. Check the quotation and structured context before relying on it.",
    };
  }
  return base;
}

export type ExtractionCopy = {
  grounded: boolean;
  noticeHeading: string;
  noticeBody: string;
  sourceNote: string;
  quoteNote: string;
  contextNote: string;
  contextLabel: string;
};

export function extractionCopy(method?: string | null): ExtractionCopy {
  const grounded = method === "grounded-profile";
  return {
    grounded,
    noticeHeading: grounded
      ? "Suggested statements and context, ready for your review."
      : "Verbatim suggestions, ready for your review.",
    noticeBody: grounded
      ? "Statements and structured context are suggested from the source and require your review. Check every suggestion, remove anything irrelevant and fill in missing context. Suggested context is not proof of competency."
      : "Statements are copied from the CV. Check every suggestion, remove anything irrelevant and fill in missing context. Suggestions use no AI inference.",
    sourceNote: grounded
      ? "Statements and structured context are suggested from the source and need your review."
      : "Nothing is inferred from the original text.",
    quoteNote: "Your edits never change the original quotation.",
    contextNote: grounded
      ? "Suggested from the source. Check it against the original before relying on it."
      : "Preserved from the source. Check it before relying on it.",
    contextLabel: grounded
      ? "Suggested from the source · review required · not proof of competency"
      : "From the source · not proof of competency",
  };
}

export function nextSourceFocus(
  current: SourceFocus | null,
  focus: Omit<SourceFocus, "nonce">,
): SourceFocus {
  return { ...focus, nonce: (current?.nonce ?? 0) + 1 };
}

const CLAIM_KINDS: Record<
  ClaimKind,
  { label: string; description: string }
> = {
  responsibility: {
    label: "Responsibility",
    description: "A duty or ongoing part of the role described in the source.",
  },
  achievement: {
    label: "Achievement",
    description: "A result or outcome stated in the source.",
  },
  project: {
    label: "Project",
    description: "Work framed as a project in the source.",
  },
  qualification: {
    label: "Qualification",
    description: "Education, certification or training in the source.",
  },
  self_reported_skill: {
    label: "Self-reported skill",
    description:
      "A skill named by the candidate. Naming a skill does not demonstrate its use.",
  },
};

export function claimKindMeta(
  kind: string | null | undefined,
): { label: string; description: string } | null {
  if (!kind || !(kind in CLAIM_KINDS)) return null;
  return CLAIM_KINDS[kind as ClaimKind];
}

export function roleContextKindLabel(kind: string): string {
  switch (kind) {
    case "employment":
      return "Employment";
    case "project":
      return "Project";
    case "voluntary":
      return "Voluntary work";
    case "education":
      return "Education";
    default:
      return "Original context";
  }
}

/**
 * Python reports string offsets in Unicode code points; JavaScript indexes in
 * UTF-16 code units. Convert before slicing so an emoji cannot shift the line.
 */
export function utf16IndexForCodePointOffset(
  source: string,
  codePointOffset: number,
): number {
  if (!Number.isInteger(codePointOffset) || codePointOffset <= 0) return 0;
  let units = 0;
  let points = 0;
  for (const character of source) {
    if (points >= codePointOffset) break;
    units += character.length;
    points += 1;
  }
  return units;
}

export function lineForCodePointOffset(
  source: string,
  offset: number,
): number | null {
  if (!Number.isInteger(offset) || offset < 0) return null;
  const index = utf16IndexForCodePointOffset(source, offset);
  return source.slice(0, index).split("\n").length;
}

export function roleContextFocus(
  source: string,
  context: RoleContext | null | undefined,
  key: string,
): SourceFocus | null {
  if (!context || !Number.isInteger(context.source_start)) return null;
  const lineStart = lineForCodePointOffset(source, context.source_start);
  if (lineStart === null) return null;
  const finalOffset = Math.max(
    context.source_start,
    (Number.isInteger(context.source_end)
      ? context.source_end
      : context.source_start + 1) - 1,
  );
  const lineEnd =
    lineForCodePointOffset(source, finalOffset) ?? lineStart;
  return { key, lineStart, lineEnd: Math.max(lineStart, lineEnd) };
}

export type SourceAttribution = {
  document: string | null;
  lineStart: number | null;
  lineEnd: number | null;
  location: string | null;
};

const SOURCE_LINES = /^(.*?),\s*lines?\s*(\d+)(?:\s*[–—-]\s*(\d+))?$/i;

export function sourceAttribution(
  row: Row,
  fallbackFilename: string,
): SourceAttribution {
  const raw = row.evidence.source?.trim() || "";
  const match = raw.match(SOURCE_LINES);
  let document = match?.[1]?.trim() || null;
  if (!document && row.source_excerpt) document = fallbackFilename;
  if (document && /^added during evidence review$/i.test(document)) {
    document = null;
  }
  const lineStart = row.line_start ?? (match ? Number(match[2]) : null);
  const lineEnd =
    row.line_end ?? (match?.[3] ? Number(match[3]) : lineStart ?? null);
  const location =
    lineStart === null
      ? null
      : lineStart === lineEnd
        ? `line ${lineStart}`
        : `lines ${lineStart}–${lineEnd ?? lineStart}`;
  return { document, lineStart, lineEnd, location };
}

export type ContextLine = { number: number; text: string };

export function nearbySourceLines(
  source: string,
  lineStart: number | null,
  maximum = 3,
): ContextLine[] {
  if (!lineStart || lineStart <= 1) return [];
  const lines = source.split("\n");
  const first = Math.max(1, lineStart - maximum);
  return lines
    .slice(first - 1, lineStart - 1)
    .map((text, index) => ({ number: first + index, text: text.trim() }))
    .filter((line) => line.text.length > 0);
}

export type WarningGuidance = {
  kind: "empty" | "limit" | "skipped" | "note";
  title: string;
  detail: string;
  action: string;
};

export function warningGuidance(warning: string): WarningGuidance {
  const text = warning.toLowerCase();
  if (text.includes("no clear work statements")) {
    return {
      kind: "empty",
      title: "No work statements were detected",
      detail: warning,
      action:
        "Your original text is preserved. Add a statement manually using the source, or upload a text-based PDF, DOCX or TXT file with complete sentences.",
    };
  }
  if (text.includes("first 100")) {
    return {
      kind: "limit",
      title: "The review limit was reached",
      detail: warning,
      action:
        "Only the first 100 candidate statements were extracted. Remove statements you do not need, then add any remaining evidence manually.",
    };
  }
  if (text.includes("long source statement")) {
    return {
      kind: "skipped",
      title: "One long statement was skipped",
      detail: warning,
      action:
        "Split that part of the source into shorter statements and add the evidence manually. Nothing was inferred or silently shortened.",
    };
  }
  return {
    kind: "note",
    title: "Extraction note",
    detail: warning,
    action: "Check the original text and adjust the evidence below if needed.",
  };
}
