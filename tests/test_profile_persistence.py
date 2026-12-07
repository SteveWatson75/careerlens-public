"""Explicit profile application preserves review lifecycle and source provenance."""
import json

import pytest

from careerlens.career_profile import PROFILE_PROMPT_VERSION
from careerlens.evidence_review import CORRECTION_LIMITATION, INTERPRETATION_LIMITATION, ReviewConflict, ReviewDocument, ReviewStore, ReviewUpdate

SOURCE = 'Engineer | Example Studio\nBuilt a shared tracker for six colleagues.'


def raw_profile():
    return json.dumps({'roles': [dict(id='R1', kind='employment', excerpt=SOURCE,
                                     title='Engineer', organisation='Example Studio')],
                       'claims': [dict(role_id='R1', kind='achievement',
                                       excerpt=SOURCE.split('\n')[1], action=SOURCE.split('\n')[1])]})


def test_apply_profile_resets_confirmation_and_keeps_context_after_edit(tmp_path):
    store = ReviewStore(tmp_path)
    original = store.create('cv.txt', SOURCE)
    edits = [row.evidence.model_dump(exclude={'source'}) for row in original.evidence]
    confirmed = store.update(original.id, ReviewUpdate(version=1, evidence=edits, confirmed=True))
    result = store.apply_profile(original.id, confirmed.version, raw_profile())
    assert result.version == confirmed.version + 1
    assert not result.confirmed
    assert result.extraction_method == 'grounded-profile'
    assert result.extraction_version == PROFILE_PROMPT_VERSION
    assert result.source_text == SOURCE
    row = result.evidence[0]
    assert row.claim_kind == 'achievement'
    assert row.role_context.organisation == 'Example Studio'
    edits = [row.evidence.model_dump(exclude={'source'})]
    edits[0]['action'] = 'Corrected personal account of the project.'
    corrected = store.update(result.id, ReviewUpdate(version=result.version, evidence=edits))
    assert corrected.evidence[0].origin == 'user_correction'
    assert CORRECTION_LIMITATION in corrected.evidence[0].evidence.limitations
    assert INTERPRETATION_LIMITATION not in corrected.evidence[0].evidence.limitations
    assert corrected.evidence[0].source_excerpt == row.source_excerpt
    assert corrected.evidence[0].role_context == row.role_context
    assert corrected.evidence[0].claim_kind == row.claim_kind
    assert store.get(result.id) == corrected


@pytest.mark.parametrize('bad_raw', ['{}', '{"roles":[],"claims":[]}',
    '{"roles":[],"claims":[{"kind":"achievement","excerpt":"Invented","action":"Invented"}]}'])
def test_rejected_profile_does_not_change_persisted_review(tmp_path, bad_raw):
    store = ReviewStore(tmp_path)
    original = store.create('cv.txt', SOURCE)
    before = (tmp_path / f'{original.id}.json').read_bytes()
    with pytest.raises(ValueError):
        store.apply_profile(original.id, original.version, bad_raw)
    assert (tmp_path / f'{original.id}.json').read_bytes() == before


def test_stale_profile_and_user_evidence_cannot_be_overwritten(tmp_path):
    store = ReviewStore(tmp_path)
    original = store.create('cv.txt', SOURCE)
    with pytest.raises(ReviewConflict):
        store.apply_profile(original.id, 0, raw_profile())
    edits = [row.evidence.model_dump(exclude={'source'}) for row in original.evidence]
    edits[0]['action'] = 'Corrected contribution.'
    changed = store.update(original.id, ReviewUpdate(version=1, evidence=edits))
    with pytest.raises(ReviewConflict, match='user-supplied'):
        store.apply_profile(changed.id, changed.version, raw_profile())
    assert store.get(changed.id) == changed


def test_legacy_review_loads_without_new_metadata(tmp_path):
    store = ReviewStore(tmp_path)
    document = store.create('cv.txt', SOURCE).model_dump()
    document.pop('extraction_version')
    for row in document['evidence']:
        row.pop('claim_kind')
        row.pop('role_context')
    loaded = ReviewDocument.model_validate(document)
    assert loaded.extraction_method == 'verbatim'
    assert loaded.extraction_version is None
    assert loaded.evidence[0].claim_kind is None
    assert loaded.evidence[0].role_context is None
