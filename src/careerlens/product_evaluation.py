"""Mechanical product ingestion measurements, separate from research holdout.

Only explicitly selected development fixtures run by default. The runner reports
independent dimensions and never blends them:

- source presence: extracted records keep exact source spans (traceability);
- literal retention: the annotated claim appears verbatim (whitespace/case
  normalised substring) in an extracted record. This is mechanical presence.
- attribution: at least one record carrying the claim was extracted from the
  document the claim was annotated in.
- atomicity: no record carrying the claim also carries another annotated claim.
  Scoring uses the whole carrying set, never a first match, so record order cannot
  change a score and a split duplicate cannot hide a leftover compound record.
- role context: the original role/project context supplied by the extractor is
  compared with a source-grounded annotation (role attribution and per-field
  agreement). Role attribution additionally requires the carrier quotation to be
  an exact source slice whose annotated reference occurrence lies inside that
  role passage; displayed fields alone never attribute. Missing metadata is
  scored as missing, never as agreement.
- background preservation: qualifications and skill listings are scored apart
  from claims and never counted as practical competency evidence.
- semantic correctness: NOT measured. A substring match is not entailment,
  ownership, level or assessment accuracy.

Legacy `essential-evidence-v1` and `atomic-claims-v2` datasets stay evaluable for
reproducibility of the frozen Phase 0 reports. `context-attribution-v3` adds
explicit role/project context and background expectations. See
`samples/product-evaluation/ANNOTATIONS.md`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

from careerlens.evidence_review import suggest_evidence
from careerlens.ingestion import extract_document

ESSENTIAL_EVIDENCE_V1 = 'essential-evidence-v1'
ATOMIC_CLAIMS_V2 = 'atomic-claims-v2'
CONTEXT_ATTRIBUTION_V3 = 'context-attribution-v3'
ANNOTATION_VERSIONS = (ESSENTIAL_EVIDENCE_V1, ATOMIC_CLAIMS_V2, CONTEXT_ATTRIBUTION_V3)
CLAIM_KINDS = ('responsibility', 'achievement', 'project', 'qualification', 'self_reported_skill')
DELIVERY_KINDS = ('responsibility', 'achievement', 'project')
ROLE_KINDS = ('employment', 'project', 'voluntary', 'education')
BACKGROUND_KINDS = ('qualification', 'skill_listing')
BACKGROUND_EXPECTED_KIND = {'qualification': 'qualification', 'skill_listing': 'self_reported_skill'}
CONTEXT_FIELDS = ('kind', 'title', 'organisation', 'dates')
CONTEXT_STATUSES = ('stated', 'unknown', 'ambiguous')
ROLE_ATTRIBUTION_OUTCOMES = ('attributed', 'not_attributed', 'conflict', 'missing',
                             'unsupported', 'null_as_expected', 'ambiguous_match',
                             'ambiguous_reference', 'source_unavailable', 'unverifiable_reference')
RESERVED_MESSAGE = 'This runner only accepts development fixtures; reserve release cases for final evaluation.'


def normalized(text):
    return ' '.join(text.split()).casefold()


def fixture_bytes(directory: Path, document):
    if 'fixture' not in document:
        return document['text'].encode()
    relative = Path(document['fixture'])
    path = (directory / relative).resolve()
    if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(directory.resolve()):
        raise ValueError('Fixture files must stay within the product dataset directory.')
    return path.read_bytes()


def _git(*arguments):
    try:
        return subprocess.check_output(['git', *arguments], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _file_sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    """Code and runtime identity for a report; never a model or quality claim."""
    here = Path(__file__).resolve()
    module = here.parent
    return {'git_head': _git('rev-parse', 'HEAD'),
            'working_tree_dirty': bool(_git('status', '--porcelain')),
            'evaluator_sha256': _file_sha256(here),
            'extractor_sha256': _file_sha256(module / 'evidence_review.py'),
            'ingestion_sha256': _file_sha256(module / 'ingestion.py'),
            'python': platform.python_version(), 'platform': platform.platform()}


def document_identity(document):
    """Stable document identity for attribution, independent of binary format."""
    return document.get('source') or document['filename']


def _grounded_context(entry, document_text, profile_id, claim_identifier):
    """Validate one stated/option context; every field must be source text."""
    if not isinstance(entry, dict):
        raise ValueError(f"{profile_id}: claim {claim_identifier} context must be an object.")
    kind = entry.get('kind')
    if kind not in ROLE_KINDS:
        raise ValueError(f"{profile_id}: claim {claim_identifier} context kind is not a known role kind.")
    excerpt = entry.get('source_excerpt')
    if not isinstance(excerpt, str) or not excerpt.strip() or excerpt not in document_text:
        raise ValueError(f"{profile_id}: claim {claim_identifier} context excerpt is not verbatim source text.")
    context = {'kind': kind}
    for field in ('title', 'organisation', 'dates'):
        value = entry.get(field)
        if value is not None:
            if not isinstance(value, str) or not value.strip() or normalized(value) not in normalized(excerpt):
                raise ValueError(f"{profile_id}: claim {claim_identifier} context {field} is not stated in its excerpt.")
        context[field] = value
    context['source_excerpt'] = excerpt
    start, end = entry.get('source_start'), entry.get('source_end')
    if start is not None or end is not None:
        # Optional reference location: it must be the exact slice of this excerpt.
        if (isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, int) or not isinstance(end, int)
                or not 0 <= start < end <= len(document_text)
                or document_text[start:end] != excerpt):
            raise ValueError(f"{profile_id}: claim {claim_identifier} context source location is invalid.")
        context.update(source_start=start, source_end=end)
    return context


def _validated_context(entry, document_text, profile_id, claim_identifier):
    """Validate an explicit stated/unknown/ambiguous claim context annotation."""
    if not isinstance(entry, dict):
        raise ValueError(f"{profile_id}: claim {claim_identifier} needs a context object.")
    status = entry.get('status')
    if status not in CONTEXT_STATUSES:
        raise ValueError(f"{profile_id}: claim {claim_identifier} context status is not stated, unknown or ambiguous.")
    rationale = entry.get('rationale')
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError(f"{profile_id}: claim {claim_identifier} context needs a rationale.")
    if status == 'unknown':
        if any(entry.get(field) is not None for field in CONTEXT_FIELDS) or entry.get('options'):
            raise ValueError(f"{profile_id}: claim {claim_identifier} unknown context must not state fields.")
        return {'status': status, 'rationale': rationale}
    if status == 'stated':
        context = _grounded_context(entry, document_text, profile_id, claim_identifier)
        return {**context, 'status': status, 'rationale': rationale}
    options = entry.get('options')
    if not isinstance(options, list) or len(options) < 2:
        raise ValueError(f"{profile_id}: claim {claim_identifier} ambiguous context needs at least two options.")
    validated = [_grounded_context(option, document_text, profile_id, claim_identifier) for option in options]
    if len({tuple(normalized(option[field]) if option[field] is not None else None
                  for field in CONTEXT_FIELDS) for option in validated}) != len(validated):
        raise ValueError(f"{profile_id}: claim {claim_identifier} ambiguous context options are not distinct.")
    return {'status': status, 'options': validated, 'rationale': rationale}


def annotated_claims(profile, version):
    """Return the profile's annotated claims as validated dictionaries."""
    expected = profile.get('expected')
    if not isinstance(expected, dict):
        raise ValueError(f"{profile.get('id')}: the profile needs an expected object.")
    if version in (ATOMIC_CLAIMS_V2, CONTEXT_ATTRIBUTION_V3):
        claims = expected.get('atomic_claims')
        if not isinstance(claims, list):
            raise ValueError(f"{profile['id']}: atomic_claims must be a list.")
        texts = {document_identity(document): document['text'] for document in profile['documents']}
        validated = []
        for claim in claims:
            if not isinstance(claim, dict):
                raise ValueError(f"{profile['id']}: every atomic claim must be an object.")
            identifier, text, document = claim.get('id'), claim.get('text'), claim.get('document')
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError(f"{profile['id']}: every atomic claim needs a non-empty id.")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{profile['id']}: claim {identifier} needs non-empty text.")
            if document not in texts:
                raise ValueError(f"{profile['id']}: claim {identifier} names an unknown document.")
            if text not in texts[document]:
                raise ValueError(f"{profile['id']}: claim {identifier} is not verbatim source text.")
            kind = claim.get('claim_kind')
            if kind is not None and kind not in CLAIM_KINDS:
                raise ValueError(f"{profile['id']}: claim {identifier} has an unknown claim_kind.")
            context = None
            if version == CONTEXT_ATTRIBUTION_V3:
                if claim.get('context') is None:
                    raise ValueError(f"{profile['id']}: claim {identifier} needs an explicit context annotation.")
                context = _validated_context(claim['context'], texts[document], profile['id'], identifier)
            validated.append({'id': identifier, 'text': text, 'document': document,
                              'claim_kind': kind, 'context': context})
        return validated
    claims = expected.get('essential_evidence')
    if not isinstance(claims, list) or not all(isinstance(text, str) and text.strip() for text in claims):
        raise ValueError(f"{profile['id']}: essential-evidence-v1 needs a list of non-empty strings.")
    return [{'id': f"{profile['id']}-v1-{index}", 'text': text, 'document': None,
             'claim_kind': None, 'context': None}
            for index, text in enumerate(claims, start=1)]


def background_items(profile, version):
    """Return validated background expectations (qualifications and skill listings).

    Background items are scored apart from claims and may never be marked as
    competency evidence; `counts_as_competency_evidence` must be False.
    """
    if version != CONTEXT_ATTRIBUTION_V3:
        return []
    items = profile.get('expected', {}).get('background')
    if not isinstance(items, list):
        raise ValueError(f"{profile['id']}: context-attribution-v3 needs a background list.")
    texts = {document_identity(document): document['text'] for document in profile['documents']}
    validated = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{profile['id']}: every background item must be an object.")
        identifier, text, document = item.get('id'), item.get('text'), item.get('document')
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"{profile['id']}: every background item needs a non-empty id.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{profile['id']}: background item {identifier} needs non-empty text.")
        if document not in texts:
            raise ValueError(f"{profile['id']}: background item {identifier} names an unknown document.")
        if text not in texts[document]:
            raise ValueError(f"{profile['id']}: background item {identifier} is not verbatim source text.")
        kind = item.get('background_kind')
        if kind not in BACKGROUND_KINDS:
            raise ValueError(f"{profile['id']}: background item {identifier} has an unknown background_kind.")
        if item.get('counts_as_competency_evidence') is not False:
            raise ValueError(f"{profile['id']}: background item {identifier} must not count as competency evidence.")
        rationale = item.get('rationale')
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"{profile['id']}: background item {identifier} needs a rationale.")
        validated.append({'id': identifier, 'text': text, 'document': document,
                          'background_kind': kind,
                          'counts_as_competency_evidence': False, 'rationale': rationale})
    return validated


def load_dataset(dataset_path: Path):
    """Load and validate a development dataset; reserved sets are refused."""
    dataset_path = Path(dataset_path)
    if not dataset_path.is_file():
        raise ValueError(f'The product dataset was not found: {dataset_path}')
    dataset_bytes = dataset_path.read_bytes()
    try:
        dataset = json.loads(dataset_bytes)
    except json.JSONDecodeError as error:
        raise ValueError(f'The product dataset is not valid JSON: {error}') from None
    if not isinstance(dataset, dict) or not dataset.get('profiles'):
        raise ValueError('The product dataset must contain a non-empty profiles list.')
    if dataset.get('reserved') or dataset.get('split') not in (None, 'development'):
        raise ValueError(RESERVED_MESSAGE)
    version = dataset.get('annotation_version', ESSENTIAL_EVIDENCE_V1)
    if version not in ANNOTATION_VERSIONS:
        raise ValueError(f'Unknown annotation version {version!r}; expected one of {", ".join(ANNOTATION_VERSIONS)}.')
    identifiers = set()
    for profile in dataset['profiles']:
        if profile.get('split') != 'development':
            raise ValueError(RESERVED_MESSAGE)
        if not isinstance(profile.get('id'), str) or not profile['id'].strip():
            raise ValueError('Every profile needs a non-empty id.')
        if not profile.get('documents') or not all(isinstance(document.get('filename'), str)
                                                   and document.get('filename') for document in profile['documents']):
            raise ValueError(f"{profile['id']}: every document needs a filename.")
        for claim in annotated_claims(profile, version):
            if claim['id'] in identifiers:
                raise ValueError(f"Duplicate claim id across the dataset: {claim['id']}")
            identifiers.add(claim['id'])
        for item in background_items(profile, version):
            if item['id'] in identifiers:
                raise ValueError(f"Duplicate annotation id across the dataset: {item['id']}")
            identifiers.add(item['id'])
    return dataset, dataset_bytes, version


def _record_context(record):
    """Normalise optional role_context metadata from a draft or plain dictionary."""
    context = record.get('role_context')
    if context is None:
        return None
    if hasattr(context, 'model_dump'):
        context = context.model_dump()
    if not isinstance(context, dict):
        return None
    normalised = {field: context.get(field) for field in CONTEXT_FIELDS}
    normalised.update(source_excerpt=context.get('source_excerpt'),
                      source_start=context.get('source_start'),
                      source_end=context.get('source_end'))
    return normalised


def _identity_sort_key(identity):
    # None is not orderable with str, so keep a total order with an explicit marker.
    return tuple((value is not None, value or '') for value in identity)


def _context_identity(context):
    return tuple(normalized(context[field]) if context.get(field) is not None else None
                 for field in CONTEXT_FIELDS)


def _field_outcome(expected, actual, field):
    expected_value, actual_value = expected.get(field), actual.get(field)
    if field == 'kind' or expected_value is not None:
        if actual_value is None:
            return 'missing'
        return 'agree' if normalized(actual_value) == normalized(expected_value) else 'conflict'
    return 'not_stated' if actual_value is None else 'unsupported'


def _valid_location(start, end, source):
    return (isinstance(start, int) and not isinstance(start, bool)
            and isinstance(end, int) and not isinstance(end, bool)
            and 0 <= start < end <= len(source))


def _occurrences(source, excerpt):
    positions, start = [], source.find(excerpt)
    while start != -1:
        positions.append(start)
        start = source.find(excerpt, start + 1)
    return positions


def _quotation_check(actual, reference, source):
    """Verify a carrier's role quotation and its annotated reference occurrence.

    The carrier must quote the source exactly at its stated offsets, and the
    annotated reference must resolve to one occurrence inside that carrier
    passage. A repeated reference excerpt without a usable offset is ambiguous.
    """
    reference = reference or {}
    info = {'actual_excerpt': actual.get('source_excerpt'),
            'actual_location': None, 'actual_status': 'unscored',
            'reference_excerpt': reference.get('source_excerpt'),
            'reference_location': None, 'reference_status': 'unscored',
            'confirms': None, 'blockers': []}
    if source is None:
        info.update(actual_status='source_unavailable', reference_status='source_unavailable')
        return info
    excerpt = actual.get('source_excerpt')
    start, end = actual.get('source_start'), actual.get('source_end')
    if not isinstance(excerpt, str) or not excerpt:
        info.update(actual_status='missing_quotation', blockers=['missing_quotation'])
    elif not _valid_location(start, end, source):
        info.update(actual_status='invalid_location', blockers=['invalid_location'])
    elif source[start:end] != excerpt:
        info.update(actual_location=[start, end], actual_status='fabricated_quotation',
                    blockers=['fabricated_quotation'])
    else:
        info.update(actual_location=[start, end], actual_status='grounded')
    ref_excerpt = reference.get('source_excerpt')
    ref_start, ref_end = reference.get('source_start'), reference.get('source_end')
    if not isinstance(ref_excerpt, str) or not ref_excerpt:
        info['reference_status'] = 'unverifiable'
    elif (_valid_location(ref_start, ref_end, source)
          and source[ref_start:ref_end] == ref_excerpt):
        info.update(reference_location=[ref_start, ref_end], reference_status='located')
    else:
        positions = _occurrences(source, ref_excerpt)
        if len(positions) == 1:
            info.update(reference_location=[positions[0], positions[0] + len(ref_excerpt)],
                        reference_status='located')
        elif positions:
            info['reference_status'] = 'ambiguous'
        else:
            info['reference_status'] = 'unverifiable'
    if info['actual_status'] == 'grounded' and info['reference_status'] == 'located':
        actual_start, actual_end = info['actual_location']
        ref_start, ref_end = info['reference_location']
        info['confirms'] = actual_start <= ref_start and ref_end <= actual_end
    return info


def _attribution_outcome(fields_agree, quotations):
    """Attribution requires field agreement and every carrier quotation to confirm."""
    blockers = []
    for quotation in quotations:
        blockers.extend(blocker for blocker in quotation['blockers'] if blocker not in blockers)
    if not fields_agree:
        return 'not_attributed', blockers
    if any(quotation['actual_status'] == 'source_unavailable' for quotation in quotations):
        return 'source_unavailable', blockers
    if any(quotation['actual_status'] != 'grounded' for quotation in quotations):
        return 'not_attributed', blockers
    if any(quotation['reference_status'] == 'ambiguous' for quotation in quotations):
        return 'ambiguous_reference', blockers
    if any(quotation['reference_status'] != 'located' for quotation in quotations):
        return 'unverifiable_reference', blockers
    if any(quotation['confirms'] is False for quotation in quotations):
        return 'not_attributed', blockers + ['different_role_occurrence']
    return 'attributed', blockers


def score_claim_context(claim, carriers, records, sources=None):
    """Compare one claim's optional role_context carriers with its annotation.

    Order-independent: carrier contexts are reduced to a set of identities and
    every carrier quotation is checked, so reordering records cannot change a
    result. Context is compared only on carriers from the claim's own document;
    carriers elsewhere are attribution noise, never context evidence.

    Role-field agreement and source-grounded attribution are separate. Displayed
    field agreement never earns attribution unless the carrier's quotation is
    grounded at its stated offsets and the annotated reference occurrence lies
    inside that role passage. Without the source text, attribution is unscored.
    """
    context = claim.get('context')
    base = {'status': 'not_annotated', 'role_attribution': 'not_annotated',
            'carriers_in_document': 0, 'carriers_with_context': 0,
            'carriers_without_context': 0, 'contexts': [], 'fields': None,
            'unsupported_fields': [], 'rationale': None, 'options': None,
            'quotations': [], 'reference': None, 'attribution_blockers': []}
    if context is None:
        return base
    base.update(status=context['status'], rationale=context.get('rationale'),
                options=([_context_identity(option) for option in context['options']]
                         if context.get('options') else None))
    document = claim.get('document')
    source = (sources or {}).get(document)
    in_document = [index for index in carriers if records[index]['document'] == document]
    supplied = [(index, _record_context(records[index])) for index in in_document]
    supplied = [(index, value) for index, value in supplied if value is not None]
    base['carriers_in_document'] = len(in_document)
    base['carriers_with_context'] = len(supplied)
    base['carriers_without_context'] = len(in_document) - len(supplied)
    base['contexts'] = sorted({_context_identity(value) for _, value in supplied},
                              key=_identity_sort_key)
    if not in_document:
        base['role_attribution'] = 'missing'
        return base
    if not supplied:
        if base['status'] == 'unknown':
            base['role_attribution'] = 'null_as_expected'
        else:
            base['role_attribution'] = 'missing'
            if base['status'] == 'stated':
                # No context was supplied at all, so every expected field is missing
                # rather than "correctly not stated".
                base['fields'] = {field: 'missing' for field in CONTEXT_FIELDS}
        return base
    distinct = {_context_identity(value) for _, value in supplied}
    if len(distinct) > 1:
        base['role_attribution'] = 'conflict'
        base['quotations'] = [_quotation_check(value, {}, source) for _, value in supplied]
        base['attribution_blockers'] = ['conflicting_contexts']
        return base
    actual = dict(zip(CONTEXT_FIELDS, next(iter(distinct))))
    if base['status'] == 'unknown':
        base['role_attribution'] = 'unsupported'
        base['quotations'] = [_quotation_check(value, {}, source) for _, value in supplied]
        base['attribution_blockers'] = ['unsupported_context']
        return base
    if base['status'] == 'ambiguous':
        matched = [option for option in context['options']
                   if _context_identity(option) == _context_identity(actual)]
        if not matched:
            base['role_attribution'] = 'unsupported'
            base['quotations'] = [_quotation_check(value, {}, source) for _, value in supplied]
            base['attribution_blockers'] = ['unsupported_context']
            return base
        reference = matched[0]
        base['reference'] = {'excerpt': reference.get('source_excerpt'),
                             'location': ([reference['source_start'], reference['source_end']]
                                          if reference.get('source_start') is not None else None),
                             'form': ('annotated' if reference.get('source_start') is not None
                                      else 'inferred')}
        base['quotations'] = [_quotation_check(value, reference, source) for _, value in supplied]
        outcome, blockers = _attribution_outcome(True, base['quotations'])
        base['role_attribution'] = 'ambiguous_match' if outcome == 'attributed' else outcome
        base['attribution_blockers'] = blockers
        return base
    fields = {field: _field_outcome(context, actual, field) for field in CONTEXT_FIELDS}
    base['fields'] = fields
    base['unsupported_fields'] = [field for field, outcome in fields.items() if outcome == 'unsupported']
    stated_fields = [field for field in ('title', 'organisation', 'dates') if context.get(field) is not None]
    fields_agree = fields['kind'] == 'agree' and all(fields[field] == 'agree' for field in stated_fields)
    base['reference'] = {'excerpt': context.get('source_excerpt'),
                         'location': ([context['source_start'], context['source_end']]
                                      if context.get('source_start') is not None else None),
                         'form': ('annotated' if context.get('source_start') is not None
                                  else 'inferred')}
    base['quotations'] = [_quotation_check(value, context, source) for _, value in supplied]
    outcome, blockers = _attribution_outcome(fields_agree, base['quotations'])
    base['role_attribution'] = outcome
    base['attribution_blockers'] = blockers
    return base


def measure_claims(claims, records, sources=None):
    """Score annotated claims against extracted records. Pure; no file or model access.

    Scoring uses the set of records that carry a claim, never list order:

    - retention: at least one record contains the claim;
    - attribution: at least one carrier came from the claim's annotated document;
    - atomicity: every carrier carries this claim and no other annotated claim;
    - claim kind: every carrier's optional claim_kind agrees with the annotation.
      Carriers that disagree with each other leave kind agreement unscored and
      set kind_conflict, because no order-independent label can be chosen.

    Records are dictionaries with a `document` filename and an `action` string,
    and optionally a `claim_kind` and `role_context` produced by grounded profile
    extraction. `sources` maps a document identity to its extracted source text;
    without it, quotation and reference checks are reported as unscored and never
    assumed.
    """
    actions = [normalized(record['action']) for record in records]
    claims_per_record = [sum(normalized(claim['text']) in action for claim in claims) for action in actions]
    results = []
    for claim in claims:
        text = normalized(claim['text'])
        carriers = [index for index, action in enumerate(actions) if text in action]
        document = claim.get('document')
        if document is None:
            attribution = 'not_annotated'
        else:
            in_document = [index for index in carriers if records[index]['document'] == document]
            attribution = ('attributed' if in_document else
                           'misattributed' if carriers else 'missing')
        kind = claim.get('claim_kind')
        carrier_kinds = sorted({normalized(records[index]['claim_kind'])
                                for index in carriers
                                if records[index].get('claim_kind') is not None})
        kind_conflict = len(carrier_kinds) > 1
        kind_agreement = None
        if kind is not None and carrier_kinds and not kind_conflict:
            kind_agreement = carrier_kinds[0] == normalized(kind)
        results.append({'id': claim['id'], 'text': claim['text'], 'document': document,
                        'claim_kind': kind, 'retained': bool(carriers),
                        'matched_records': len(carriers),
                        'records': carriers,
                        'record_documents': sorted({records[index]['document'] for index in carriers}),
                        'attribution': attribution,
                        'atomic': all(claims_per_record[index] == 1 for index in carriers) if carriers else None,
                        'max_record_claims': (max(claims_per_record[index] for index in carriers)
                                              if carriers else None),
                        'kind_agreement': kind_agreement,
                        'kind_conflict': kind_conflict,
                        'context': score_claim_context(claim, carriers, records, sources)})
    retained = [result for result in results if result['retained']]
    scored = [result for result in results if result['attribution'] != 'not_annotated']
    measured_kinds = [result for result in results if result['kind_agreement'] is not None]
    annotated_context = [result for result in results if result['context']['status'] != 'not_annotated']
    stated = [result for result in annotated_context if result['context']['status'] == 'stated']
    status_counts = {status: sum(result['context']['status'] == status for result in annotated_context)
                     for status in CONTEXT_STATUSES}
    role_keys = ROLE_ATTRIBUTION_OUTCOMES
    role_counts = {key: sum(result['context']['role_attribution'] == key for result in annotated_context)
                   for key in role_keys}
    measured_fields = [result['context']['fields'] for result in stated if result['context']['fields']]
    field_counts = {field: {outcome: sum(fields[field] == outcome for fields in measured_fields)
                            for outcome in ('agree', 'conflict', 'missing', 'not_stated', 'unsupported')}
                    for field in CONTEXT_FIELDS}
    field_rates = {}
    for field, counts in field_counts.items():
        denominator = counts['agree'] + counts['conflict'] + counts['missing']
        field_rates[field] = counts['agree'] / denominator if denominator else None
    attribution_denominator = (role_counts['attributed'] + role_counts['not_attributed']
                               + role_counts['conflict'])
    quotations = [quotation for result in annotated_context for quotation in result['context']['quotations']]
    quotation_counts = {
        'carriers': len(quotations),
        'grounded': sum(quotation['actual_status'] == 'grounded' for quotation in quotations),
        'fabricated': sum(quotation['actual_status'] == 'fabricated_quotation' for quotation in quotations),
        'invalid_location': sum(quotation['actual_status'] == 'invalid_location' for quotation in quotations),
        'missing': sum(quotation['actual_status'] == 'missing_quotation' for quotation in quotations),
        'source_unavailable': sum(quotation['actual_status'] == 'source_unavailable' for quotation in quotations),
        'reference_ambiguous': sum(quotation['reference_status'] == 'ambiguous' for quotation in quotations),
        'reference_unverifiable': sum(quotation['reference_status'] == 'unverifiable' for quotation in quotations),
        'wrong_occurrence': sum(quotation['confirms'] is False for quotation in quotations),
    }
    blockers = {result['id']: result['context']['attribution_blockers'] for result in annotated_context}
    return {
        'claims': results,
        'scoring_policy': {
            'carrier_set': ('a claim is scored against every record that contains it; the set is '
                            'order-independent and no first match is chosen'),
            'atomicity': ('atomic only when every carrier contains this claim and no other annotated '
                          'claim, so a leftover compound record is not hidden by a split duplicate'),
            'claim_kind': ('agreement requires every carrier label to agree with the annotation; '
                           'disagreeing carrier labels are reported as kind_conflict and unscored'),
            'duplication': ('identical extracted actions are reported separately; a split duplicate '
                            'does not erase the compound record that still carries the claim'),
        },
        'literal_retention': {
            'method': 'normalized (whitespace-collapsed, casefolded) verbatim substring presence; not semantic recall',
            'claims': len(results),
            'retained': sum(result['retained'] for result in results),
            'rate': (sum(result['retained'] for result in results) / len(results)) if results else None,
            'missing': [result['id'] for result in results if not result['retained']],
        },
        'attribution': {
            'method': ('a retained claim is attributed when at least one record carrying it '
                       'came from the annotated document'),
            'scored_claims': len(scored),
            'attributed': sum(result['attribution'] == 'attributed' for result in results),
            'misattributed': sum(result['attribution'] == 'misattributed' for result in results),
            'missing': sum(result['attribution'] == 'missing' for result in results),
            'rate': ((sum(result['attribution'] == 'attributed' for result in results) / len(scored))
                     if scored else None),
            'misattributed_claims': [result['id'] for result in results
                                     if result['attribution'] == 'misattributed'],
        },
        'atomicity': {
            'method': ('a retained claim is atomic only when every extracted record carrying it '
                       'contains exactly one annotated claim from the same profile'),
            'retained_claims': len(retained),
            'atomic_claims': sum(result['atomic'] for result in retained),
            'claim_atomicity_rate': (sum(result['atomic'] for result in retained) / len(retained)
                                     if retained else None),
            'records_with_annotated_claims': sum(count > 0 for count in claims_per_record),
            'atomic_records': sum(count == 1 for count in claims_per_record),
            'records_with_multiple_claims': sum(count > 1 for count in claims_per_record),
            'max_annotated_claims_per_record': max(claims_per_record, default=0),
            'limitation': ('extraction is byte-verbatim; a source bullet holding several claims is '
                           'one record until extraction splits it. Over-splitting is not detected '
                           'here and would instead appear as literal-retention loss.'),
        },
        'claim_kind': {
            'method': ('agreement between the annotated claim_kind and every non-null carrier '
                       'claim_kind; conflicting carrier labels are unscored'),
            'annotated': sum(result['claim_kind'] is not None for result in results),
            'compared': len(measured_kinds),
            'agree': sum(result['kind_agreement'] for result in measured_kinds),
            'rate': (sum(result['kind_agreement'] for result in measured_kinds) / len(measured_kinds)
                     if measured_kinds else None),
            'conflicts': sum(result['kind_conflict'] for result in results),
            'note': 'label agreement only; not semantic correctness or competency',
        },
        'role_context': {
            'method': ('per-claim role/project context compared with a source-grounded annotation; '
                       'carrier contexts are reduced to a set and every carrier quotation is checked, '
                       'so record order cannot change a result'),
            'policy': {
                'source': ('only explicitly annotated stated/unknown/ambiguous contexts are compared; '
                           'v1/v2 claims are reported as not_annotated'),
                'document': ("context is compared only on carriers from the claim's own document"),
                'attribution': ('role attribution requires display-field agreement AND a carrier '
                                'quotation grounded at its stated offsets whose annotated reference '
                                'occurrence lies inside that role passage; matching fields alone never '
                                'attribute a role'),
                'quotation': ('a fabricated, missing or mislocated quotation blocks attribution even '
                              'when every displayed field matches'),
                'reference': ('a reference excerpt repeated in the source without a usable annotated '
                              'offset is ambiguous and attribution is unscored; a carrier that quotes '
                              'a different occurrence does not attribute'),
                'source_text': ('without the source text, quotation and reference checks are unscored; '
                                'attribution is never assumed from fields alone'),
                'conflict': ('two or more distinct carrier contexts are a conflict and are never '
                             'averaged into agreement'),
                'nulls': ('expected non-null with null actual is missing; expected null with non-null '
                          'actual is unsupported; both null is not_stated and is not agreement'),
                'unsupported': ('extra context fields beyond the annotation are exposed and do not '
                                'block role attribution'),
                'ambiguity': ('ambiguous claims match any documented option; the matching option must '
                              'also pass quotation and reference checks to count as a match'),
                'absent_metadata': ('when a stated context has no supplied role_context, every field '
                                    'is reported missing; an unknown context with no metadata is '
                                    'null_as_expected and unscored'),
                'rates': ('role attribution rate divides attributed by attributed+not_attributed+'
                          'conflict; ambiguous reference, unavailable source and other unscored '
                          'outcomes are excluded and reported; field agreement includes missing '
                          'fields as non-agreement'),
            },
            'annotated_claims': len(annotated_context),
            'status_counts': status_counts,
            'role_attribution': role_counts,
            'role_attribution_denominator': attribution_denominator,
            'role_attribution_rate': (role_counts['attributed'] / attribution_denominator
                                      if attribution_denominator else None),
            'fields': field_counts,
            'field_agreement_rate': field_rates,
            'unsupported_fields': [f"{result['id']}.{field}" for result in stated
                                   for field in result['context']['unsupported_fields']],
            'conflicting_claims': [result['id'] for result in annotated_context
                                   if result['context']['role_attribution'] == 'conflict'],
            'missing_metadata_claims': [result['id'] for result in annotated_context
                                        if result['context']['role_attribution'] == 'missing'],
            'unsupported_context_claims': [result['id'] for result in annotated_context
                                           if result['context']['role_attribution'] == 'unsupported'],
            'null_as_expected_claims': [result['id'] for result in annotated_context
                                        if result['context']['role_attribution'] == 'null_as_expected'],
            'ambiguous_match_claims': [result['id'] for result in annotated_context
                                       if result['context']['role_attribution'] == 'ambiguous_match'],
            'ambiguous_reference_claims': [result['id'] for result in annotated_context
                                           if result['context']['role_attribution'] == 'ambiguous_reference'],
            'source_unavailable_claims': [result['id'] for result in annotated_context
                                          if result['context']['role_attribution'] == 'source_unavailable'],
            'unverifiable_reference_claims': [result['id'] for result in annotated_context
                                              if result['context']['role_attribution'] == 'unverifiable_reference'],
            'fabricated_quotation_claims': [identifier for identifier, entries in blockers.items()
                                            if 'fabricated_quotation' in entries],
            'invalid_location_claims': [identifier for identifier, entries in blockers.items()
                                        if 'invalid_location' in entries],
            'missing_quotation_claims': [identifier for identifier, entries in blockers.items()
                                         if 'missing_quotation' in entries],
            'wrong_occurrence_claims': [identifier for identifier, entries in blockers.items()
                                        if 'different_role_occurrence' in entries],
            'quotations': quotation_counts,
        },
        'records': [{'document': record['document'], 'annotated_claims': count}
                    for record, count in zip(records, claims_per_record)],
    }


def measure_background(items, records):
    """Score qualification and skill-listing preservation separately from claims."""
    actions = [normalized(record['action']) for record in records]
    details = []
    for item in items:
        text = normalized(item['text'])
        carriers = [index for index, action in enumerate(actions) if text in action]
        document_carriers = [index for index in carriers if records[index]['document'] == item['document']]
        labels = sorted({normalized(records[index]['claim_kind'])
                         for index in document_carriers
                         if records[index].get('claim_kind') is not None})
        expected = normalized(BACKGROUND_EXPECTED_KIND[item['background_kind']])
        label = ('unscored' if not labels else 'agree' if labels == [expected] else 'mismatch')
        delivery = [index for index in carriers if records[index].get('claim_kind') in DELIVERY_KINDS]
        details.append({'id': item['id'], 'document': item['document'],
                        'background_kind': item['background_kind'],
                        'retained': bool(carriers), 'in_document': bool(document_carriers),
                        'carriers': len(carriers), 'document_carriers': len(document_carriers),
                        'record_kinds': labels, 'label': label,
                        'delivery_kind_carriers': len(delivery),
                        'counts_as_competency_evidence': False})
    preserved = sum(item['retained'] for item in details)
    return {
        'method': ('verbatim background preservation for qualifications and skill listings; '
                   'scored apart from claims and never as competency evidence'),
        'policy': {
            'separate': ('background preservation is never added to claim retention, atomicity or '
                         'role attribution'),
            'evidence': ('retention of a qualification or skill listing is not practical competency '
                         'evidence, whatever record carries it'),
            'label': ('label agreement compares the annotated background kind with every non-null '
                      'claim_kind on carriers in the same document; no labels is unscored'),
            'exposure': ('delivery_kind_carriers counts carriers labelled responsibility, achievement '
                         'or project; it is a mechanical exposure flag, not a semantic judgement'),
        },
        'items': len(details),
        'preserved': preserved,
        'preserved_in_document': sum(item['in_document'] for item in details),
        'preservation_rate': preserved / len(details) if details else None,
        'label_agree': sum(item['label'] == 'agree' for item in details),
        'label_mismatch': sum(item['label'] == 'mismatch' for item in details),
        'label_unscored': sum(item['label'] == 'unscored' for item in details),
        'delivery_kind_carriers': sum(item['delivery_kind_carriers'] for item in details),
        'details': details,
    }


def evaluate_profile(profile, version, directory):
    documents, records = [], []
    sources = {}
    for document in profile['documents']:
        identity_name = document_identity(document)
        started = time.perf_counter()
        try:
            # Inline text is useful for review; a fixture file exercises actual
            # binary upload parsing when provided. Paths stay in the dataset.
            data = fixture_bytes(directory, document)
            source = extract_document(document['filename'], data)
            sources[identity_name] = source
            parsed = time.perf_counter()
            rows, warnings = suggest_evidence(source, document['filename'])
            documents.append({'filename': document['filename'], 'source': document.get('source'),
                'fixture': document.get('fixture'), 'parsed': True,
                'input_sha256': hashlib.sha256(data).hexdigest(),
                'characters': len(source), 'parse_seconds': parsed - started,
                'extract_seconds': time.perf_counter() - parsed,
                'valid_source_spans': sum(row.source_excerpt == source[row.source_start:row.source_end] for row in rows),
                'records': len(rows), 'warnings': warnings})
            for row in rows:
                records.append({'document': identity_name, 'action': row.evidence.action,
                    'line_start': row.line_start, 'line_end': row.line_end,
                    'valid_source_span': row.source_excerpt == source[row.source_start:row.source_end],
                    'claim_kind': getattr(row, 'claim_kind', None),
                    'role_context': getattr(row, 'role_context', None)})
        except ValueError as error:
            documents.append({'filename': document['filename'], 'source': document.get('source'),
                'fixture': document.get('fixture'), 'parsed': False,
                'error_type': type(error).__name__, 'seconds': time.perf_counter() - started})
    claims = annotated_claims(profile, version)
    measured = measure_claims(claims, records, sources)
    background = background_items(profile, version)
    measured['background'] = measure_background(background, records)
    actions = [normalized(record['action']) for record in records]
    for index, entry in enumerate(measured['records']):
        entry['lines'] = [records[index]['line_start'], records[index]['line_end']]
        entry['valid_source_span'] = records[index]['valid_source_span']
        entry['claim_ids'] = [claim['id'] for claim in measured['claims'] if index in claim['records']]
        entry['background_ids'] = [item['id'] for item in background
                                   if normalized(item['text']) in actions[index]]
    measured['duplication'] = {'records': len(records),
                               'duplicate_actions': len(actions) - len(set(actions)),
                               'method': 'normalized action text compared across the profile'}
    return {'id': profile['id'], 'documents': documents, 'annotation_version': version,
            'essential_claims': len(claims),
            'literal_claims_retained': measured['literal_retention']['retained'],
            'missing_literal_claims': measured['literal_retention']['missing'],
            'records': len(records), 'duplicate_actions': measured['duplication']['duplicate_actions'],
            'actions_with_multiple_expected_claims': measured['atomicity']['records_with_multiple_claims'],
            'max_expected_claims_per_action': measured['atomicity']['max_annotated_claims_per_record'],
            'background_items': measured['background']['items'],
            'background_preserved': measured['background']['preserved'],
            'role_attribution_rate': measured['role_context']['role_attribution_rate'],
            'context_fields_agree': sum(counts['agree'] for counts in measured['role_context']['fields'].values()),
            'context_fields_conflict': sum(counts['conflict'] for counts in measured['role_context']['fields'].values()),
            'context_fields_missing': sum(counts['missing'] for counts in measured['role_context']['fields'].values()),
            'context_fields_unsupported': sum(counts['unsupported'] for counts in measured['role_context']['fields'].values()),
            'measurements': measured}


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(profiles):
    documents = [document for profile in profiles for document in profile['documents']]
    measurements = [profile['measurements'] for profile in profiles]
    claims = sum(item['literal_retention']['claims'] for item in measurements)
    retained = sum(item['literal_retention']['retained'] for item in measurements)
    scored = sum(item['attribution']['scored_claims'] for item in measurements)
    attributed = sum(item['attribution']['attributed'] for item in measurements)
    atomic_retained = sum(item['atomicity']['retained_claims'] for item in measurements)
    atomic = sum(item['atomicity']['atomic_claims'] for item in measurements)
    compared = sum(item['claim_kind']['compared'] for item in measurements)
    agree = sum(item['claim_kind']['agree'] for item in measurements)
    context = [item['role_context'] for item in measurements]
    background = [item['background'] for item in measurements]
    role_counts = {key: sum(item['role_attribution'][key] for item in context)
                   for key in ROLE_ATTRIBUTION_OUTCOMES}
    attributed_roles = role_counts['attributed']
    role_denominator = sum(item['role_attribution_denominator'] for item in context)
    background_items_total = sum(item['items'] for item in background)
    background_preserved = sum(item['preserved'] for item in background)
    context_fields = {field: {outcome: sum(item['fields'][field][outcome] for item in context)
                              for outcome in ('agree', 'conflict', 'missing', 'not_stated', 'unsupported')}
                      for field in CONTEXT_FIELDS}
    records = sum(profile['records'] for profile in profiles)
    summary = {'profiles': len(profiles), 'documents': len(documents),
        'parsed_documents': sum(document['parsed'] for document in documents),
        'essential_claims': claims, 'claims': claims,
        'literal_claims_retained': retained, 'literal_retention_rate': _rate(retained, claims),
        'records': records, 'valid_source_spans': sum(d.get('valid_source_spans', 0) for d in documents),
        'duplicate_actions': sum(profile['duplicate_actions'] for profile in profiles),
        'actions_with_multiple_expected_claims':
            sum(item['atomicity']['records_with_multiple_claims'] for item in measurements),
        'max_expected_claims_per_action':
            max((item['atomicity']['max_annotated_claims_per_record'] for item in measurements), default=0),
        'atomic_claims': atomic, 'atomic_claim_rate': _rate(atomic, atomic_retained),
        'attributed_claims': attributed, 'attribution_rate': _rate(attributed, scored),
        'claim_kind_agreement_rate': _rate(agree, compared),
        'claims_with_context': sum(item['annotated_claims'] for item in context),
        'role_attribution_rate': _rate(attributed_roles, role_denominator),
        'context_fields_agree': sum(counts['agree'] for counts in context_fields.values()),
        'context_fields_conflict': sum(counts['conflict'] for counts in context_fields.values()),
        'context_fields_missing': sum(counts['missing'] for counts in context_fields.values()),
        'context_fields_unsupported': sum(counts['unsupported'] for counts in context_fields.values()),
        'background_items': background_items_total,
        'background_preserved': background_preserved,
        'background_preservation_rate': _rate(background_preserved, background_items_total),
        'atomicity_note': ('a retained claim is atomic when the record carrying it holds no other '
                           'annotated claim; annotations are provisional and not human-verified'),
        'semantic_precision': None, 'semantic_recall': None, 'assessment_accuracy': None}
    return summary, {'claims': claims, 'retained': retained, 'scored': scored, 'attributed': attributed,
                     'atomic_retained': atomic_retained, 'atomic': atomic,
                     'kind_compared': compared, 'kind_agree': agree, 'records': records,
                     'context_fields': context_fields, 'role_counts': role_counts,
                     'attributed_roles': attributed_roles, 'role_denominator': role_denominator,
                     'background_items': background_items_total,
                     'background_preserved': background_preserved}


def evaluate(dataset_path: Path):
    dataset_path = Path(dataset_path)
    dataset, dataset_bytes, version = load_dataset(dataset_path)
    profiles = [evaluate_profile(profile, version, dataset_path.parent)
                for profile in dataset['profiles']]
    summary, totals = summarize(profiles)
    measurements = {
        'literal_retention': {'claims': totals['claims'], 'retained': totals['retained'],
            'rate': summary['literal_retention_rate'],
            'method': 'normalized verbatim substring presence; NOT semantic precision or recall',
            'missing': [claim for profile in profiles
                        for claim in profile['measurements']['literal_retention']['missing']]},
        'attribution': {'scored_claims': totals['scored'], 'attributed': totals['attributed'],
            'rate': summary['attribution_rate'],
            'method': 'record came from the annotated document; v1 claims carry no document',
            'misattributed': [claim for profile in profiles
                              for claim in profile['measurements']['attribution']['misattributed_claims']],
            'missing': sum(profile['measurements']['attribution']['missing'] for profile in profiles)},
        'atomicity': {'retained_claims': totals['atomic_retained'], 'atomic_claims': totals['atomic'],
            'claim_atomicity_rate': summary['atomic_claim_rate'],
            'records_with_multiple_claims': summary['actions_with_multiple_expected_claims'],
            'max_annotated_claims_per_record': summary['max_expected_claims_per_action'],
            'method': 'record-level containment of annotated claims; extraction is unchanged and verbatim',
            'limitation': ('a claim missing because extraction split it is counted as retention loss, '
                           'not as an atomicity success')},
        'claim_kind': {'compared': totals['kind_compared'], 'agree': totals['kind_agree'],
            'rate': summary['claim_kind_agreement_rate'],
            'note': 'label agreement with optional grounded output; NOT semantic correctness'},
        'role_context': {
            'annotated_claims': summary['claims_with_context'],
            'role_attribution': totals['role_counts'],
            'role_attribution_rate': summary['role_attribution_rate'],
            'role_attribution_denominator': totals['role_denominator'],
            'fields': totals['context_fields'],
            'unsupported_fields': [entry for profile in profiles
                                   for entry in profile['measurements']['role_context']['unsupported_fields']],
            'conflicting_claims': [entry for profile in profiles
                                   for entry in profile['measurements']['role_context']['conflicting_claims']],
            'missing_metadata_claims': [entry for profile in profiles
                                        for entry in profile['measurements']['role_context']['missing_metadata_claims']],
            'unsupported_context_claims': [entry for profile in profiles
                                           for entry in profile['measurements']['role_context']['unsupported_context_claims']],
            'null_as_expected_claims': [entry for profile in profiles
                                        for entry in profile['measurements']['role_context']['null_as_expected_claims']],
            'ambiguous_match_claims': [entry for profile in profiles
                                       for entry in profile['measurements']['role_context']['ambiguous_match_claims']],
            'ambiguous_reference_claims': [entry for profile in profiles
                                           for entry in profile['measurements']['role_context']['ambiguous_reference_claims']],
            'source_unavailable_claims': [entry for profile in profiles
                                          for entry in profile['measurements']['role_context']['source_unavailable_claims']],
            'unverifiable_reference_claims': [entry for profile in profiles
                                              for entry in profile['measurements']['role_context']['unverifiable_reference_claims']],
            'fabricated_quotation_claims': [entry for profile in profiles
                                            for entry in profile['measurements']['role_context']['fabricated_quotation_claims']],
            'invalid_location_claims': [entry for profile in profiles
                                        for entry in profile['measurements']['role_context']['invalid_location_claims']],
            'missing_quotation_claims': [entry for profile in profiles
                                         for entry in profile['measurements']['role_context']['missing_quotation_claims']],
            'wrong_occurrence_claims': [entry for profile in profiles
                                        for entry in profile['measurements']['role_context']['wrong_occurrence_claims']],
            'quotations': {key: sum(profile['measurements']['role_context']['quotations'][key]
                                    for profile in profiles)
                           for key in ('carriers', 'grounded', 'fabricated', 'invalid_location',
                                       'missing', 'source_unavailable', 'reference_ambiguous',
                                       'reference_unverifiable', 'wrong_occurrence')},
            'policy': (profiles[0]['measurements']['role_context']['policy'] if profiles else {}),
            'note': ('source-grounded context agreement only; a matching role does not prove ownership '
                     'or competency'),
        },
        'background': {
            'items': summary['background_items'],
            'preserved': summary['background_preserved'],
            'preservation_rate': summary['background_preservation_rate'],
            'label_agree': sum(profile['measurements']['background']['label_agree'] for profile in profiles),
            'label_mismatch': sum(profile['measurements']['background']['label_mismatch'] for profile in profiles),
            'label_unscored': sum(profile['measurements']['background']['label_unscored'] for profile in profiles),
            'delivery_kind_carriers': sum(profile['measurements']['background']['delivery_kind_carriers']
                                          for profile in profiles),
            'details': [item for profile in profiles
                        for item in profile['measurements']['background']['details']],
            'policy': (profiles[0]['measurements']['background']['policy'] if profiles else {}),
            'note': ('background retention is reported separately and is never counted as practical '
                     'competency evidence'),
        },
        'semantic': {'precision': None, 'recall': None, 'entailment': None,
            'note': ('not measured. Substring presence, document attribution, record atomicity, role '
                     'context and background preservation say nothing about whether a claim is true, '
                     'owned or correctly attributed to a person or period')},
    }
    report = {'dataset_id': dataset['dataset_id'],
        'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
        'annotation_version': version, 'annotation_status': dataset.get('annotation_status'),
        'convention': dataset.get('convention'),
        'measured_at': datetime.now(timezone.utc).isoformat(),
        **identity(),
        'method': 'literal normalized substring retention; not semantic recall or precision',
        'summary': summary, 'measurements': measurements, 'profiles': profiles}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path,
                        default=Path('samples/product-evaluation/development-context-v3.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Never overwrite a baseline or a prior result accidentally.
    report = evaluate(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
