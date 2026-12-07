import test from "node:test";
import assert from "node:assert/strict";

import {
  extractionCopy,
  lineForCodePointOffset,
  nextSourceFocus,
  originMeta,
  roleContextFocus,
} from "../src/evidenceReview.ts";

test("role-context navigation converts Python code-point offsets with an emoji", () => {
  const role = "Technical Lead | River Lantern";
  const source = "😀 Dara\n" + role + "\n• Built a shared tracker.";
  // Python len("😀 Dara\n") is 7; JavaScript length is 8.
  assert.equal("😀 Dara\n".length, 8);
  assert.equal(lineForCodePointOffset(source, 0), 1);
  assert.equal(lineForCodePointOffset(source, 7), 2);

  const focus = roleContextFocus(
    source,
    {
      kind: "employment",
      title: "Technical Lead",
      organisation: "River Lantern",
      dates: null,
      source_excerpt: role,
      source_start: 7,
      source_end: 7 + role.length,
    },
    "role",
  );
  assert.equal(focus?.lineStart, 2);
  assert.equal(focus?.lineEnd, 2);
});

test("repeated source-navigation requests get a fresh nonce", () => {
  const request = { key: "EXP-1", lineStart: 3, lineEnd: 4 };
  const first = nextSourceFocus(null, request);
  const second = nextSourceFocus(first, request);
  assert.equal(first.nonce, 1);
  assert.equal(second.nonce, 2);
  assert.equal(second.key, "EXP-1");
  assert.deepEqual(
    { lineStart: second.lineStart, lineEnd: second.lineEnd },
    { lineStart: 3, lineEnd: 4 },
  );
});

test("grounded-profile copy does not claim verbatim extraction or no inference", () => {
  const grounded = extractionCopy("grounded-profile");
  assert.match(grounded.noticeHeading, /Suggested/);
  assert.doesNotMatch(grounded.noticeHeading, /Verbatim/);
  assert.match(grounded.noticeBody, /require your review/);
  assert.match(grounded.sourceNote, /need your review/);
  assert.doesNotMatch(grounded.sourceNote, /Nothing is inferred/);
  assert.match(grounded.quoteNote, /original quotation/);
  assert.doesNotMatch(grounded.quoteNote, /editable field/);
});

test("verbatim copy keeps its no-inference explanation", () => {
  const verbatim = extractionCopy("verbatim");
  assert.match(verbatim.noticeHeading, /Verbatim/);
  assert.equal(verbatim.sourceNote, "Nothing is inferred from the original text.");
  assert.match(verbatim.noticeBody, /no AI inference/);
});

test("document provenance wording follows the extraction method", () => {
  assert.match(originMeta("document", "verbatim").description, /Copied/);
  const grounded = originMeta("document", "grounded-profile");
  assert.match(grounded.description, /Suggested/);
  assert.doesNotMatch(grounded.description, /Copied/);
  assert.match(grounded.description, /Check/);
});
