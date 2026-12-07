# Local CV evidence review

This first product slice accepts PDF, DOCX, UTF-8 TXT, or pasted text and creates an editable review. Suggestions copy bullet points and selected work statements directly from the extracted text. No language model runs, no career facts are inferred, and extraction remains separate from competency assessment. Confirmed evidence can now be assessed using the separate local model workflow described in `local-assessment.md`. Users must check the suggestions, remove irrelevant statements and add missing evidence.

## Run

From the repository root:

```sh
uv sync
npm --prefix web ci
npm --prefix web run build
uv run careerlens-web
```

Open http://127.0.0.1:8765. The server binds to this Mac only. To change the port, use `--port 8766`. Development: run the Python server and `npm --prefix web run dev` in separate terminals.

## Review flow

1. Upload a CV, paste its text, or try the explicitly fictional example.
2. Edit the statements alongside the read-only original text. Original excerpts and line references remain attached to suggested statements. Unknown organisation, situation and outcome fields start blank. Manually added statements are marked as user additions without an attached source excerpt.
3. Save a draft, or confirm after checking every remaining statement. Changes after confirmation require saving and confirming again.
4. Download the confirmed JSON. It uses the existing `CareerEvidence` schema and is compatible with `load_evidence`; it does not automatically replace any research evidence.

Keep the review URL to return to a saved review. Concurrent changes from another window are rejected rather than silently overwritten. There is no review library or account system in this slice.

## Local storage and limits

Extracted CV text and reviewed evidence are stored in local JSON files under `data/application/documents/`, ignored by Git. Uploaded originals are held only while reading and are not retained. Delete a review from its page to remove its saved JSON. Downloads, operating-system backups and storage snapshots are separate copies; deleting a review does not erase those. `--data-dir /absolute/path` selects an alternative private local directory. Run only one server process against a storage directory.

Uploads are limited to 5 MB; text to 100,000 characters; PDFs to 40 pages; evidence to 100 statements. PDF/DOCX parsing runs in a separate process with a 12-second timeout, memory monitoring and decompression limits. The process must be allowed to inspect its own child process. If monitoring is unavailable, the parser refuses the file and offers pasted text. Password-protected and scanned PDFs need an unlocked/text version or pasted text. DOCX table text is read; complex layouts may need correction. Suggestions are intentionally incomplete and may include irrelevant bullet points.

The API rejects other browser origins and unexpected hostnames, caps request bodies before multipart parsing, sends no-store responses, and does not log CV contents or run document macros/links. The page has no external assets, analytics or AI requests. This is a local, single-user application; it is not configured for shared hosting.

## Verification

Synthetic fixtures cover real TXT, PDF and DOCX readers, malformed/encrypted/oversized documents, archive expansion/XML limits, exact source spans, stable IDs, edits, optimistic concurrency, confirmation, compatible export, deletion, host/origin restrictions and bounded requests. The browser flow was verified using the fictional example: edit, confirm and reload retained the saved change.

Independent review found three issues (an extra save field, excerpt whitespace stripping and edits during saves); all were repaired before delivery.
