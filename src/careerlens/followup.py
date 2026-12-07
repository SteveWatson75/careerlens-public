"""Deterministic follow-up questions from assessment gaps and answer capture.

Questions are derived without inference from the saved assessment's unresolved
requirements. Answers stay private, are versioned, and only become evidence after
an explicit apply step. The user's words are never embellished.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from careerlens.evidence_review import EvidenceDraft, ReviewDocument, ReviewStore
from careerlens.schemas import AssessmentStatus, CareerEvidence

MAX_QUESTIONS = 5
MAX_ANSWER_CHARS = 4000
PILLAR_ORDER = {'Delivery': 0, 'People': 1, 'Value': 2}
STATUS_ORDER = {'partially_supported': 0, 'insufficient_evidence': 1, 'supported': 2}
FINISHED = ('complete', 'cancelled', 'timed_out', 'failed')


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class FollowUpQuestion(StrictModel):
    id: str
    competency_id: str
    level: str
    pillar: str
    requirement: str
    status: AssessmentStatus
    missing_evidence: list[str]
    question: str


class FollowUpAnswer(StrictModel):
    question_id: str
    status: Literal['answered', 'skipped', 'unknown']
    answer: str = Field(default='', max_length=MAX_ANSWER_CHARS)

    @model_validator(mode='after')
    def answer_matches_status(self):
        if self.status == 'answered' and not self.answer.strip():
            raise ValueError('An answered question needs a response.')
        if self.status != 'answered' and self.answer.strip():
            raise ValueError('Only an answered question can include a response.')
        return self


class AnswerUpdate(StrictModel):
    version: int = Field(ge=1)
    answers: list[FollowUpAnswer] = Field(max_length=MAX_QUESTIONS)


class ApplyRequest(StrictModel):
    version: int = Field(ge=1)


class FollowUpRecord(StrictModel):
    assessment_id: str
    document_id: str
    document_version: int
    version: int = 1
    questions: list[FollowUpQuestion]
    answers: dict[str, FollowUpAnswer]
    applied_version: int | None = None
    applied_record_version: int | None = None
    created_at: str
    updated_at: str


class FollowUpConflict(ValueError):
    pass


def _level_order(level: str) -> int:
    match = re.fullmatch(r'L(\d+)', level)
    return int(match.group(1)) if match else 99


def derive_questions(assessment: dict) -> list[FollowUpQuestion]:
    """Pick a few unresolved requirements, lowest level first, without inference."""
    identifier = assessment.get('id', '')
    gaps = assessment.get('recommendation', {}).get('gaps', [])
    eligible = [gap for gap in gaps if gap.get('status') in STATUS_ORDER]
    eligible.sort(key=lambda gap: (_level_order(gap.get('level', '')), PILLAR_ORDER.get(gap.get('pillar', ''), 9),
                                   STATUS_ORDER[gap['status']], gap.get('competency_id', '')))
    questions = []
    for gap in eligible[:MAX_QUESTIONS]:
        missing = [str(item) for item in gap.get('questions', []) if str(item).strip()]
        digest = hashlib.sha256(json.dumps({'assessment': identifier, 'competency': gap['competency_id'],
                                            'missing': missing}, sort_keys=True).encode()).hexdigest()[:16]
        status_text = gap['status'].replace('_', ' ')
        # Name the specific unresolved parts so the question is actionable rather
        # than repeating the requirement alone. These are model-reported gaps
        # from the saved assessment, not new claims about the candidate.
        gap_text = (f' The assessment could not establish: {"; ".join(missing[:2])}.'
                    if missing else '')
        question = (f'Your evidence for the {gap["level"]} {gap["pillar"]} requirement "{gap["requirement"]}" '
                    f'was judged {status_text}.{gap_text} Describe one concrete example from your own work that '
                    f'shows this requirement in full: what you personally did, the context, and what changed as a result.')
        questions.append(FollowUpQuestion(id='FQ-' + digest, competency_id=gap['competency_id'],
            level=gap['level'], pillar=gap['pillar'], requirement=gap['requirement'], status=gap['status'],
            missing_evidence=missing, question=question))
    return questions


def _evidence_draft(record: FollowUpRecord, question: FollowUpQuestion, answer: FollowUpAnswer) -> EvidenceDraft:
    digest = hashlib.sha256(f'{record.assessment_id}:{question.id}'.encode()).hexdigest()[:16]
    evidence = CareerEvidence(id='USR-' + digest,
        title=f'Follow-up answer: {question.level} {question.pillar} {question.competency_id}',
        organisation='', situation='', action=answer.answer.strip(), outcome=None,
        source=f'User answer to follow-up question {question.id} for {question.competency_id} (assessment {record.assessment_id[:8]})',
        limitations=['Provided by the user after the assessment; this is not original CV evidence.'])
    return EvidenceDraft(evidence=evidence, origin='followup', source_excerpt=None, source_start=None,
                         source_end=None, line_start=None, line_end=None)


class FollowUpStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.lock = threading.RLock()

    def _path(self, identifier: str) -> Path:
        if not re.fullmatch(r'[a-f0-9]{32}', identifier):
            raise FileNotFoundError('Assessment not found')
        return self.directory / f'{identifier}.json'

    def _write(self, record: FollowUpRecord):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self._path(record.assessment_id)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                os.chmod(temporary, 0o600)
                stream.write(record.model_dump_json(indent=2))
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def get_or_create(self, assessment: dict) -> FollowUpRecord:
        identifier = assessment.get('id', '')
        with self.lock:
            path = self._path(identifier)
            if path.is_file():
                return FollowUpRecord.model_validate_json(path.read_text(encoding='utf-8'))
            if assessment.get('stale') or assessment.get('status') not in FINISHED:
                raise ValueError('Run a current assessment before adding follow-up answers.')
            now = datetime.now(timezone.utc).isoformat()
            record = FollowUpRecord(assessment_id=identifier, document_id=assessment['document_id'],
                document_version=assessment['document_version'], questions=derive_questions(assessment),
                answers={}, created_at=now, updated_at=now)
            self._write(record)
            return record

    def save(self, identifier: str, update: AnswerUpdate) -> FollowUpRecord:
        with self.lock:
            record = FollowUpRecord.model_validate_json(self._path(identifier).read_text(encoding='utf-8'))
            if update.version != record.version:
                raise FollowUpConflict('The saved answers changed in another window. Reload them before saving.')
            known = {question.id for question in record.questions}
            seen = set()
            merged = dict(record.answers)
            for answer in update.answers:
                if answer.question_id not in known:
                    raise ValueError('An answer does not belong to this assessment.')
                if answer.question_id in seen:
                    raise ValueError('Answer each question at most once.')
                seen.add(answer.question_id)
                merged[answer.question_id] = answer
            record = record.model_copy(update={'answers': merged, 'version': record.version + 1,
                                               'updated_at': datetime.now(timezone.utc).isoformat()})
            self._write(record)
            return record

    def apply(self, identifier: str, update: ApplyRequest, store: ReviewStore) -> tuple[FollowUpRecord, ReviewDocument]:
        with self.lock:
            record = FollowUpRecord.model_validate_json(self._path(identifier).read_text(encoding='utf-8'))
            if update.version != record.version:
                raise FollowUpConflict('The saved answers changed in another window. Reload them before applying.')
            questions = {question.id: question for question in record.questions}
            answered = [answer for answer in record.answers.values() if answer.status == 'answered']
            if not answered:
                raise ValueError('Answer at least one question before adding evidence.')
            drafts = [_evidence_draft(record, questions[answer.question_id], answer) for answer in answered]
            document = store.append_followup_evidence(record.document_id, drafts)
            record = record.model_copy(update={'version': record.version + 1, 'applied_version': document.version,
                                               'applied_record_version': record.version + 1,
                                               'updated_at': datetime.now(timezone.utc).isoformat()})
            self._write(record)
            return record, document

    def delete_review(self, document_id: str):
        with self.lock:
            if not self.directory.is_dir():
                return
            for path in self.directory.glob('*.json'):
                try:
                    record = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    continue
                if record.get('document_id') == document_id:
                    path.unlink(missing_ok=True)
