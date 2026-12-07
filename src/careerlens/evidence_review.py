"""Verbatim CV suggestions and private, versioned review persistence.

This first product slice does not run semantic inference. Every suggested action
is copied from an extractable source span; unknown career facts remain unknown.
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
import uuid

from pydantic import BaseModel, ConfigDict, Field
from careerlens.ingestion import MAX_TEXT_CHARS, clean_text, safe_filename
from careerlens.schemas import CareerEvidence

MAX_RECORDS = 100
COPY_LIMITATION = 'Copied from the CV; role, organisation and outcome have not been inferred. Review against the source.'
INTERPRETATION_LIMITATION = 'Source membership checked; semantic interpretation not independently verified.'
CORRECTION_LIMITATION = 'User-corrected account; the original excerpt does not independently verify the revised statement.'
BULLET = re.compile(r'^\s*(?:[•●▪*–—-]|\d+[.)])\s+')
ACTION = re.compile(r'\b(?:built|developed|implemented|designed|delivered|led|managed|created|improved|reduced|increased|supported|collaborated|mentored|coached|launched|worked|maintained|responsible|utvecklade|ledde|arbetade)\b', re.I)
CONTACT = re.compile(r'@|https?://|www\.|^[+\d\s().-]{7,}$', re.I)
TERMINAL_PUNCTUATION = re.compile(r'[.!?;:]$')
# A wrapped PDF line normally starts in lower case because the break is mid-sentence.
WRAPPED_CONTINUATION = re.compile(r'^[a-z0-9(\[]')
DATE_OR_PAGE_LINE = re.compile(
    r'^(?:'
    r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}'
    r'|\d{1,2}[/-]\d{4}'
    r'|\d{4}[/-]\d{1,2}'
    r'|\d{1,4}'
    r'|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{4}'
    r'|(?:page|p\.?|sida)\s*\d+(?:\s*(?:of|av)\s*\d+|/\d+)?'
    r'|[ivx]{1,5}'
    r')(?:\s*[-–—].*)?$', re.I)
EDUCATION_HEADINGS = {
    'education', 'academic background', 'academic qualifications', 'education and training',
    'utbildning', 'utbildningar', 'utbildning och erfarenhet',
}
OTHER_SECTION_HEADINGS = {
    'experience', 'work experience', 'professional experience', 'employment', 'employment history',
    'work history', 'volunteering', 'volunteer experience', 'projects', 'selected projects',
    'publications', 'presentations', 'summary', 'professional summary', 'profile',
    'professional profile', 'personal profile', 'about', 'about me', 'certifications',
    'certifications and licenses', 'licenses & certifications', 'skills', 'technical skills',
    'core skills', 'key skills', 'skills & tools', 'tools', 'tools & technologies',
    'technologies', 'expertise', 'areas of expertise', 'languages', 'honors & awards',
    'honours & awards', 'awards', 'training', 'courses', 'qualifications', 'interests',
    'hobbies', 'references', 'referees', 'contact', 'contact details', 'personal details',
    'personal information', 'additional information', 'military service',
    'erfarenhet', 'arbetslivserfarenhet', 'volontärarbete', 'projekt', 'sammanfattning',
    'certifieringar', 'kompetenser', 'språk', 'intressen', 'referenser', 'kontakt',
    'personliga uppgifter', 'övrigt', 'tekniska kunskaper', 'examina', 'kurser',
}
# A short indented name followed by a corporate suffix or internal capitalisation is
# an organisation line, not a prose wrap. Joining it would corrupt the excerpt.
ORGANISATION_SUFFIX = re.compile(
    r'(?:^|\s)(?:inc|ltd|llc|corp|corporation|company|co|gmbh|ag|ab|oy|oyj|plc|kb|asa|aps|'
    r'bv|nv|sa|srl|pty|group|holdings)\.?$', re.I)


def _looks_like_organisation(text: str) -> bool:
    """Whether a short line is more likely an employer than a prose continuation."""
    if len(text.split()) > 4 or re.search(r'[,;:]', text):
        return False
    if ORGANISATION_SUFFIX.search(text):
        return True
    # A sentence that wraps after an acronym ends with punctuation ("a new
    # API.", "the CI/CD."). Only an unpunctuated token is treated as a name.
    if text.rstrip().endswith(('.', '!', '?', ';', ':')):
        return False
    token = text.strip()
    # eBay, iPhone, McDonald's, NASA: one token with an internal capital or all caps.
    return bool(token) and ' ' not in token and bool(re.match(r'^[A-Za-z]*[a-z][A-Z]', token)
                                                        or token.isupper())


def _continues(previous: str, candidate: str) -> bool:
    """Whether candidate is a wrapped continuation of the previous source line."""
    text = candidate.strip()
    if not text or BULLET.match(candidate) or CONTACT.search(text):
        return False
    heading = text.casefold().partition(':')[0].strip()
    if heading in EDUCATION_HEADINGS or heading in OTHER_SECTION_HEADINGS:
        return False
    if DATE_OR_PAGE_LINE.match(text):
        return False
    if _looks_like_organisation(text):
        return False
    if candidate[:1].isspace():
        # Indented lines are either a prose wrap inside a bullet or a new
        # role/employer block. Join only when the line reads as prose:
        # sentence-ending punctuation, an action verb, or a lower-case/digit/
        # bracket start. This preserves multi-sentence bullets while refusing
        # title-style role and employer lines.
        return bool(TERMINAL_PUNCTUATION.search(text) or ACTION.search(text)
                    or WRAPPED_CONTINUATION.match(text))
    # A completed sentence ends an unindented claim.
    if TERMINAL_PUNCTUATION.search(previous.rstrip()):
        return False
    return bool(WRAPPED_CONTINUATION.match(text))


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class EvidenceFields(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    organisation: str = Field(default='', max_length=300)
    situation: str = Field(default='', max_length=4000)
    action: str = Field(min_length=1, max_length=8000)
    outcome: str | None = Field(default=None, max_length=4000)
    limitations: list[str] = Field(default_factory=list, max_length=20)


class EvidenceEdit(EvidenceFields):
    id: str | None = Field(default=None, max_length=80)


class ReviewUpdate(StrictModel):
    version: int = Field(ge=1)
    evidence: list[EvidenceEdit] = Field(max_length=MAX_RECORDS)
    confirmed: bool = False


class EvidenceContext(StrictModel):
    """Original role context; never a model-generated competency judgement."""
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=False)
    kind: Literal['employment', 'project', 'voluntary', 'education']
    title: str | None = None
    organisation: str | None = None
    dates: str | None = None
    source_excerpt: str
    source_start: int = Field(ge=0)
    source_end: int = Field(ge=0)


class EvidenceDraft(StrictModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)
    evidence: CareerEvidence
    origin: Literal['document', 'user', 'followup', 'user_correction']
    source_excerpt: str | None
    source_start: int | None
    source_end: int | None
    line_start: int | None
    line_end: int | None
    claim_kind: Literal['responsibility', 'achievement', 'project', 'qualification', 'self_reported_skill'] | None = None
    role_context: EvidenceContext | None = None


class ReviewDocument(StrictModel):
    id: str
    version: int = 1
    filename: str
    created_at: str
    source_text: str = Field(max_length=MAX_TEXT_CHARS)
    evidence: list[EvidenceDraft]
    confirmed: bool = False
    extraction_method: Literal['verbatim', 'grounded-profile'] = 'verbatim'
    extraction_version: str | None = None
    warnings: list[str] = Field(default_factory=list)


def suggest_evidence(text: str, filename: str) -> tuple[list[EvidenceDraft], list[str]]:
    lines = text.splitlines(keepends=True)
    offsets = []
    offset = 0
    for line in lines:
        offsets.append(offset)
        offset += len(line)
    records = []
    warnings = []
    index = 0
    while index < len(lines):
        first = lines[index].strip()
        heading, _, detail = first.casefold().partition(':')
        heading = heading.strip()
        if heading in EDUCATION_HEADINGS:
            index += 1
            continue
        if heading in OTHER_SECTION_HEADINGS and not detail.strip():
            index += 1
            continue
        bullet = bool(BULLET.match(first))
        is_claim = bullet or (len(first) >= 35 and ACTION.search(first))
        if not is_claim or CONTACT.search(first):
            index += 1
            continue
        last = index
        # Keep line wraps attached to the original statement. DOCX list wraps are
        # indented; PDF extraction often breaks prose mid-sentence without any
        # indentation, so also rejoin a lower-case continuation while the current
        # fragment has no terminal punctuation. Cap only unindented joins so a
        # long native DOCX wrap is never truncated.
        while last + 1 < len(lines):
            candidate = lines[last + 1]
            if not _continues(lines[last], candidate):
                break
            if not candidate[:1].isspace() and last - index >= 8:
                break
            last += 1
        start = offsets[index]
        end = offsets[last] + len(lines[last].rstrip('\r\n'))
        excerpt = text[start:end]
        action = ' '.join(BULLET.sub('', excerpt, count=1).split())
        if len(action) < 12:
            index = last + 1
            continue
        if len(action) > 8000:
            warnings.append('A long source statement was left for manual review. You can add a shorter evidence record below.')
            index = last + 1
            continue
        if len(records) == MAX_RECORDS:
            warnings.append('The first 100 candidate statements were extracted. Review the source for additional evidence.')
            break
        identifier = 'EXP-' + hashlib.sha256(f'{start}:{end}:{excerpt}'.encode()).hexdigest()[:16]
        record = CareerEvidence(id=identifier, title=action[:100], organisation='', situation='', action=action,
            outcome=None, source=f'{filename}, lines {index + 1}–{last + 1}',
            limitations=[COPY_LIMITATION,
                          'Qualifications and self-reported skills alone do not establish professional delivery or leadership.'])
        records.append(EvidenceDraft(evidence=record, origin='document', source_excerpt=excerpt,
            source_start=start, source_end=end, line_start=index + 1, line_end=last + 1))
        index = last + 1
    if not records:
        warnings.append('No clear work statements were detected. Your text is preserved; add evidence manually using the source.')
    return records, list(dict.fromkeys(warnings))


class ReviewConflict(ValueError):
    pass


class ReviewStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.lock = threading.RLock()

    def _path(self, identifier):
        if not re.fullmatch(r'[a-f0-9]{32}', identifier):
            raise FileNotFoundError('Review not found')
        return self.directory / f'{identifier}.json'

    def _write(self, document):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self._path(document.id)
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                os.chmod(temporary, 0o600)
                stream.write(document.model_dump_json(indent=2))
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def create(self, filename: str, text: str) -> ReviewDocument:
        filename = safe_filename(filename)
        text = clean_text(text)
        evidence, warnings = suggest_evidence(text, filename)
        document = ReviewDocument(id=uuid.uuid4().hex, filename=filename,
            created_at=datetime.now(timezone.utc).isoformat(), source_text=text, evidence=evidence, warnings=warnings)
        with self.lock:
            self._write(document)
        return document

    def apply_profile(self, identifier: str, version: int, raw: str) -> ReviewDocument:
        """Apply an explicitly requested interpretation; never invoke inference.

        Validation happens against the persisted source, under the version lock.
        A rejected or empty interpretation cannot replace existing user evidence.
        Automatic promotion remains a separate development-evaluation decision.
        """
        from careerlens.career_profile import PROFILE_PROMPT_VERSION, profile_drafts, validate_profile

        with self.lock:
            document = self.get(identifier)
            if document.version != version:
                raise ReviewConflict('This review changed in another window. Reload it before applying extraction.')
            if any(row.origin != 'document' for row in document.evidence):
                raise ReviewConflict('Extraction cannot replace corrected or user-supplied evidence. Create a new review instead.')
            profile = validate_profile(raw, document.source_text)
            drafts = profile_drafts(profile, document.source_text, document.filename)
            if not drafts:
                raise ValueError('No grounded claims were returned; the existing review was preserved.')
            updated = document.model_copy(update={
                'evidence': drafts, 'version': document.version + 1, 'confirmed': False,
                'extraction_method': 'grounded-profile', 'extraction_version': PROFILE_PROMPT_VERSION,
                'warnings': ['Experimental structured extraction: source membership is checked; completeness and semantic interpretation require review.'],
            })
            self._write(updated)
            return updated

    def get(self, identifier: str) -> ReviewDocument:
        with self.lock:
            return ReviewDocument.model_validate_json(self._path(identifier).read_text(encoding='utf-8'))

    def update(self, identifier: str, update: ReviewUpdate) -> ReviewDocument:
        with self.lock:
            document = self.get(identifier)
            if update.version != document.version:
                raise ReviewConflict('This review changed in another window. Reload it before saving.')
            previous = {r.evidence.id: r for r in document.evidence}
            records = []
            seen = set()
            for edit in update.evidence:
                if edit.id is not None and edit.id not in previous:
                    raise ValueError('An evidence identifier does not belong to this review.')
                identifier = edit.id or 'EXP-' + uuid.uuid4().hex[:16]
                if identifier in seen:
                    raise ValueError('Evidence identifiers must be unique.')
                seen.add(identifier)
                fields = edit.model_dump(exclude={'id'})
                fields['outcome'] = fields['outcome'] or None
                if edit.id:
                    original = previous[edit.id]
                    evidence = CareerEvidence(id=identifier, source=original.evidence.source, **fields)
                    changed = evidence != original.evidence
                    content_changed = any(getattr(evidence, key) != getattr(original.evidence, key)
                                          for key in ('action', 'situation', 'outcome'))
                    if content_changed:
                        # Replace the now-inaccurate verbatim disclaimer without
                        # adding an extra editable limitation or changing model
                        # inputs for display-only title/organisation edits.
                        evidence = evidence.model_copy(update={'limitations': [
                            CORRECTION_LIMITATION if value in (COPY_LIMITATION, INTERPRETATION_LIMITATION) else value
                            for value in evidence.limitations]})
                    record = original.model_copy(update={'evidence': evidence,
                        'origin': 'user_correction' if changed and original.origin in ('document', 'followup') else original.origin})
                else:
                    record = EvidenceDraft(evidence=CareerEvidence(id=identifier, source='Added during evidence review', **fields),
                        origin='user', source_excerpt=None, source_start=None, source_end=None, line_start=None, line_end=None)
                records.append(record)
            if update.confirmed and not records:
                raise ValueError('Add at least one evidence statement before confirming.')
            document = document.model_copy(update={'evidence': records, 'confirmed': update.confirmed, 'version': document.version + 1})
            self._write(document)
            return document

    def append_followup_evidence(self, identifier: str, drafts: list[EvidenceDraft]) -> ReviewDocument:
        """Append or update user follow-up evidence without touching prior records."""
        with self.lock:
            document = self.get(identifier)
            positions = {row.evidence.id: index for index, row in enumerate(document.evidence)}
            records = list(document.evidence)
            for draft in drafts:
                if draft.origin != 'followup':
                    raise ValueError('Only follow-up answers can be added this way.')
                if draft.evidence.id in positions:
                    records[positions[draft.evidence.id]] = draft
                else:
                    positions[draft.evidence.id] = len(records)
                    records.append(draft)
            if len(records) > MAX_RECORDS:
                raise ValueError('A review holds up to 100 evidence statements.')
            document = document.model_copy(update={'evidence': records, 'confirmed': False, 'version': document.version + 1})
            self._write(document)
            return document

    def delete(self, identifier: str):
        with self.lock:
            self._path(identifier).unlink()
