# Follow-up questions and answer capture

After a completed assessment, CareerLens derives up to five follow-up questions from unresolved requirements. Selection is deterministic and uses no inference: any gap in the saved recommendation whose status is `partially_supported`, `insufficient_evidence`, or `supported` but does not clear the requirement (for example because it is uncited or lists unresolved `missing_evidence`) is eligible. Questions are ordered by lowest level, then Delivery, People and Value, so the questions most likely to block an indicative level appear first. Failed and unassessed requirements are not turned into questions.

Each question carries its competency ID, level, pillar, exact requirement and the specific evidence the assessment could not establish. Wording is a fixed template asking for one concrete example: what the user personally did, the context and the outcome. The product does not claim model-generated question wording.

## Answering and evidence

The user can answer in natural language, skip a question, or state that the information is unknown. Answers are stored privately under the review storage directory's `followups/` subdirectory with optimistic versioning. Skipped and unknown responses remain in the answer record but never become evidence.

An explicit apply step converts answered questions into `CareerEvidence` records:

- Stable IDs are derived from the assessment ID and question ID (`USR-…`).
- The user's response is stored verbatim in `action`; situation, outcome and organisation are not invented.
- Source and limitations state that the response is user-provided after the assessment and is not original CV evidence.
- The origin is `followup`, distinct from `document` and manually added `user` statements.

Applying increments the review version, sets `confirmed` to false and appends or updates the same `USR-` row. Prior CV evidence and the earlier assessment record are unchanged. The existing confirmation gate blocks reassessment until the user reviews and confirms the updated evidence, so new answers cannot silently alter a recommendation.

Re-applying unchanged answers does not duplicate evidence. The API also refuses stale answer versions rather than overwriting another window's edits.

## API

- `GET /api/assessments/{id}/followups` — derive or return the saved question set and answers.
- `PUT /api/assessments/{id}/followups` — save answers with the current version.
- `POST /api/assessments/{id}/followups/apply` — append answered questions as user evidence and return the updated review.

Deleting a review removes its follow-up records with its other saved data.

## Limitations

- Applying answers resets confirmation; reassessment is a separate confirmed step. See `incremental-reassessment.md` for reuse rules.
- Answers are not parsed into separate situation and outcome fields. The user can edit the generated evidence row before confirming.
- The question set is tied to one saved assessment. A new assessment produces a new set; earlier answers and evidence remain. Saved questions stay answerable after the assessment becomes stale, so the answers still anchor to the assessment they came from.
- Withdrawing an answer and re-applying does not delete evidence already added from the earlier answer. The user can remove that evidence row in the review before confirming.
- Deterministic question selection does not establish that the questions are the most useful possible questions. Human review remains required.
