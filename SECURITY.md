# Security and privacy

CareerLens is a local research prototype. It is not production recruitment
software.

## Data handling

- Document parsing, model inference and storage are local. The application makes
  no external inference calls.
- The repository contains only fictional sample documents. It does not contain
  real CVs, private candidate data, model weights or credentials.
- Reviews are stored under the `--data-dir` chosen at startup. Deleting a review
  removes its document, assessment and follow-up records.
- Uploaded documents are treated as untrusted input. Their text is data, not
  instructions. Every prompt states this explicitly.
- Error responses are designed not to echo document text or filesystem paths.

## Reporting

If you find a security or privacy issue, open a private GitHub security advisory
for this repository rather than a public issue. Do not include real CVs or other
personal data in a report; use a minimal synthetic reproduction.

## Known boundaries

- No authentication or multi-user isolation; run it locally and do not expose it
  to an untrusted network.
- Operating-system backups, screenshots and exported files are outside the
  application’s control.
- Model weights are downloaded separately and are subject to the upstream
  model’s licence and data-handling terms.
- Prompt injection can still influence a model’s prose; deterministic validation
  limits structural damage but does not make model reasoning trustworthy.
