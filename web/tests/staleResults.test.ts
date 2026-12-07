import test from "node:test";
import assert from "node:assert/strict";

import { deriveStaleExplanations } from "../src/staleExplanations.ts";

const API_CODES = [
  "evidence_changed",
  "evidence_unconfirmed",
  "framework_changed",
  "configuration_changed",
  "model_unavailable",
  "model_changed",
];

function codes(explanations: { code: string }[]) {
  return explanations.map((item) => item.code);
}

test("explains every API reason code with a distinct, actionable next step", () => {
  const explanations = deriveStaleExplanations({
    stale: true,
    reasons: API_CODES.map((code) => ({ code })),
  });
  assert.deepEqual(codes(explanations), API_CODES);
  assert.equal(new Set(explanations.map((item) => item.title)).size, API_CODES.length);
  for (const item of explanations) {
    assert.ok(item.detail.length > 20, item.code + " needs a concrete explanation");
    assert.match(item.action, /assessment|Restore/);
  }
});

test("distinguishes a missing model from a changed model", () => {
  const [missing] = deriveStaleExplanations({
    stale: true,
    reasons: [{ code: "model_unavailable" }],
  });
  const [changed] = deriveStaleExplanations({
    stale: true,
    reasons: [{ code: "model_changed" }],
  });
  assert.equal(missing.title, "Local model not available");
  assert.match(missing.detail, /missing/);
  assert.match(missing.action, /Restore the local model files/);
  assert.equal(changed.title, "Local model changed");
  assert.match(changed.detail, /different local model/);
  assert.notEqual(missing.title, changed.title);
  assert.notEqual(missing.action, changed.action);
});

test("never implies that confirming evidence refreshes an old result", () => {
  const explanations = deriveStaleExplanations({
    stale: true,
    reasons: API_CODES.map((code) => ({ code })),
  });
  const unconfirmed = explanations.find(
    (item) => item.code === "evidence_unconfirmed",
  );
  assert.ok(unconfirmed);
  assert.match(unconfirmed.action, /Confirming does not update this result/);
  for (const item of explanations) {
    assert.doesNotMatch(item.action, /refresh(?:es)? (?:the |this )?result/i);
    assert.doesNotMatch(item.detail, /will (?:update|refresh) the result/i);
  }
});

test("handles multiple reasons without duplicates and keeps a stable order", () => {
  const explanations = deriveStaleExplanations({
    stale: true,
    reasons: [
      { code: "model_changed" },
      { code: "evidence_changed" },
      { code: "evidence_changed" },
      { code: "framework_changed" },
      { code: "model_changed" },
    ],
  });
  assert.deepEqual(codes(explanations), [
    "evidence_changed",
    "framework_changed",
    "model_changed",
  ]);
});

test("falls back when a result is stale without any reasons", () => {
  assert.deepEqual(codes(deriveStaleExplanations({ stale: true })), ["unknown"]);
  assert.deepEqual(
    codes(deriveStaleExplanations({ stale: true, reasons: [] })),
    ["unknown"],
  );
  assert.deepEqual(
    codes(deriveStaleExplanations({ stale: true, reasons: [{ code: "" }] })),
    ["unknown"],
  );
  assert.deepEqual(
    deriveStaleExplanations({
      stale: false,
      reasons: [{ code: "evidence_changed" }],
    }),
    [],
  );
});

test("collapses unknown codes and never echoes API messages or paths", () => {
  const message = "/opt/example/.cache/models/secret.safetensors is unreadable";
  const explanations = deriveStaleExplanations({
    stale: true,
    reasons: [
      { code: "new_server_reason", message },
      { code: "another_future_reason", message },
    ],
  });
  assert.deepEqual(codes(explanations), ["unknown"]);
  const rendered = JSON.stringify(explanations);
  assert.doesNotMatch(rendered, /\/Users\//);
  assert.doesNotMatch(rendered, /secret\.safetensors/);
  assert.doesNotMatch(rendered, /new_server_reason|another_future_reason/);
  assert.match(explanations[0].detail, /does not recognise/);
});

test("derives client-side reasons when the API payload is missing them", () => {
  const explanations = deriveStaleExplanations({
    stale: true,
    reasons: [],
    documentVersion: 4,
    jobDocumentVersion: 2,
    confirmed: false,
    dirty: true,
  });
  assert.deepEqual(codes(explanations), [
    "evidence_changed",
    "evidence_unconfirmed",
    "unsaved_evidence",
  ]);
});

test("does not duplicate a reason reported by both the API and the page", () => {
  const explanations = deriveStaleExplanations({
    stale: true,
    reasons: [{ code: "evidence_unconfirmed" }],
    documentVersion: 3,
    jobDocumentVersion: 3,
    confirmed: false,
    dirty: false,
  });
  assert.deepEqual(codes(explanations), ["evidence_unconfirmed"]);
});

test("keeps an unsaved-edits explanation separate from confirmation state", () => {
  const [explanation] = deriveStaleExplanations({
    stale: true,
    dirty: true,
    confirmed: true,
    documentVersion: 2,
    jobDocumentVersion: 2,
  });
  assert.equal(explanation.code, "unsaved_evidence");
  assert.match(explanation.action, /Saving does not update this result/);
});
