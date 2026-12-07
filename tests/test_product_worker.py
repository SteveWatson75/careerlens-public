"""Bounded transcription repair for product assessment citations."""
import json
from types import SimpleNamespace

from careerlens.product_worker import _one_edit_apart, repair_transcription
from careerlens.schemas import CareerEvidence


def evidence(identifier: str) -> CareerEvidence:
    return CareerEvidence(id=identifier, title='x', organisation='', situation='', action='x',
                          outcome=None, source='synthetic')


def raw(ids):
    return json.dumps({'competency_id': 'DEMO-L1-DELIVER', 'evidence_ids': ids,
                       'status': 'partially_supported', 'reasoning': 'Synthetic.',
                       'missing_evidence': []})


def error():
    return SimpleNamespace(code='unknown_evidence_reference')


def test_one_edit_apart_is_strict():
    assert _one_edit_apart('EXP-b89b3e0daa2c787d', 'EXP-b89b3e0daa2c3787d')
    assert _one_edit_apart('abc', 'abcd')
    assert _one_edit_apart('abc', 'axc')
    assert not _one_edit_apart('abc', 'abc')
    assert not _one_edit_apart('abc', 'axcd')


def test_unambiguous_transcription_is_repaired_and_recorded():
    supplied = [evidence('EXP-b89b3e0daa2c787d'), evidence('EXP-11bf59316ae7b9ae')]
    repaired = repair_transcription(raw(['EXP-b89b3e0daa2c3787d', 'EXP-11bf59316ae7b9ae']), error(), supplied)
    assert repaired is not None
    corrected, changes = repaired
    assert json.loads(corrected)['evidence_ids'] == ['EXP-b89b3e0daa2c787d', 'EXP-11bf59316ae7b9ae']
    assert changes == [{'from': 'EXP-b89b3e0daa2c3787d', 'to': 'EXP-b89b3e0daa2c787d'}]


def test_ambiguous_or_large_edits_are_not_repaired():
    ambiguous = [evidence('EXP-abc1'), evidence('EXP-abc2')]
    assert repair_transcription(raw(['EXP-abc3']), error(), ambiguous) is None
    supplied = [evidence('EXP-12345678')]
    assert repair_transcription(raw(['EXP-99999999']), error(), supplied) is None


def test_only_unknown_reference_errors_are_repaired():
    supplied = [evidence('EXP-12345678')]
    other = SimpleNamespace(code='malformed_json')
    assert repair_transcription(raw(['EXP-12345679']), other, supplied) is None
