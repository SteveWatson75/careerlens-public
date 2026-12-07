"""Evidence-review API and lifecycle tests for the review experience.

Synthetic text only. No inference is run: jobs are completed with synthetic
judgements so persistence, confirmation and stale-result behaviour can be
checked deterministically.
"""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from careerlens.product_framework import recommend
from careerlens.product_jobs import atomic_json
from careerlens.schemas import Assessment
from careerlens.web_app import create_app

CV = (
    'Alex Example — fictional demonstration CV\n'
    'Project coordinator | Example Studio | 2022–2025\n'
    '• Built a shared tracker for six colleagues.\n'
    '• Led a weekly planning meeting for the design team.'
)
FRAMEWORK = 'synthetic-technology'


@pytest.fixture
def client(tmp_path):
    model = tmp_path / 'fake-model'
    model.mkdir()
    (model / 'model.safetensors').write_bytes(b'synthetic fake weights; no inference')
    with TestClient(create_app(tmp_path, model_dir=model), base_url='http://127.0.0.1') as client:
        yield client


def edits(document):
    return [
        {key: value for key, value in row['evidence'].items() if key != 'source'}
        for row in document['evidence']
    ]


def confirm(client, document):
    return client.put(
        '/api/documents/' + document['id'],
        json={'version': document['version'], 'evidence': edits(document), 'confirmed': True},
    ).json()


def complete_job(jobs, job, evidence_id):
    framework = jobs.registry.get(FRAMEWORK)
    results = [
        Assessment(
            competency_id=competency.id,
            status='supported',
            evidence_ids=[evidence_id],
            reasoning='Synthetic test judgement.',
            missing_evidence=[],
        )
        for competency in framework.competencies
    ]
    job = {
        **job,
        'status': 'complete',
        'completed': len(results),
        'assessments': [row.model_dump() for row in results],
        'failures': {},
        'recommendation': recommend(framework, results),
    }
    atomic_json(jobs._path(job['id']), job)
    return job


def test_save_reports_confirmation_reset_and_preserves_source_attribution(client):
    document = client.post('/api/documents/text', json={'text': CV}).json()
    path = '/api/documents/' + document['id']
    original = document['evidence'][0]
    assert original['line_start'] is not None
    assert original['source_excerpt'] in document['source_text']

    confirmed = confirm(client, document)
    assert confirmed['confirmed'] is True
    assert confirmed['confirmation_reset'] is False
    assert confirmed['changed_evidence_ids'] == []
    assert confirmed['version'] == document['version'] + 1

    rows = edits(confirmed)
    rows[0]['action'] = 'User supplied a corrected synthetic account of the project.'
    changed = client.put(
        path,
        json={'version': confirmed['version'], 'evidence': rows, 'confirmed': False},
    ).json()
    assert changed['confirmed'] is False
    assert changed['confirmation_reset'] is True
    assert original['evidence']['id'] in changed['changed_evidence_ids']
    assert changed['version'] == confirmed['version'] + 1

    stored = client.get(path).json()
    assert stored['confirmed'] is False
    assert stored['evidence'][0]['origin'] == 'user_correction'
    assert stored['evidence'][0]['source_excerpt'] == original['source_excerpt']
    assert stored['evidence'][0]['line_start'] == original['line_start']
    assert stored['evidence'][0]['line_end'] == original['line_end']


def test_explicit_reconfirmation_after_edits_is_allowed(client):
    document = client.post('/api/documents/text', json={'text': CV}).json()
    confirmed = confirm(client, document)
    rows = edits(confirmed)
    rows[0]['title'] = 'A clearer synthetic title'
    reconfirmed = client.put(
        '/api/documents/' + document['id'],
        json={'version': confirmed['version'], 'evidence': rows, 'confirmed': True},
    ).json()
    assert reconfirmed['confirmed'] is True
    assert reconfirmed['confirmation_reset'] is False
    assert confirmed['evidence'][0]['evidence']['id'] in reconfirmed['changed_evidence_ids']


def test_changed_evidence_invalidates_assessment_and_blocks_reuse(client, monkeypatch):
    document = client.post('/api/documents/text', json={'text': CV}).json()
    confirmed = confirm(client, document)
    jobs = client.app.state.jobs
    monkeypatch.setattr(jobs, '_run', lambda *args: None)
    evidence_id = confirmed['evidence'][0]['evidence']['id']
    job = jobs.start(document['id'], confirmed['version'], FRAMEWORK)
    jobs.thread.join()
    jobs.active = None
    job = complete_job(jobs, job, evidence_id)
    path = '/api/assessments/' + job['id']

    assert client.get(path).json()['stale'] is False
    assert client.get('/api/documents/' + document['id'] + '/export').status_code == 200

    rows = edits(confirmed)
    rows[0]['action'] = 'A different synthetic action that changes every prompt input.'
    changed = client.put(
        '/api/documents/' + document['id'],
        json={'version': confirmed['version'], 'evidence': rows, 'confirmed': False},
    ).json()
    assert changed['confirmation_reset'] is True

    stale = client.get(path).json()
    assert stale['stale'] is True
    assert stale['stale_reasons']
    assert {'evidence_changed', 'evidence_unconfirmed'} <= {
        reason['code'] for reason in stale['stale_reasons']
    }
    assert client.get('/api/documents/' + document['id'] + '/export').status_code == 409
    assert client.put(
        path + '/human-review/overall',
        json={'level': 'L2', 'rationale': 'Synthetic reviewer judgement.'},
    ).status_code == 400
    assert client.post(
        '/api/documents/' + document['id'] + '/assessments',
        json={'version': changed['version'], 'framework_id': FRAMEWORK},
    ).status_code == 400

    reconfirmed = confirm(client, changed)
    restarted = client.post(
        '/api/documents/' + document['id'] + '/assessments',
        json={
            'version': reconfirmed['version'],
            'framework_id': FRAMEWORK,
            'previous_assessment_id': job['id'],
        },
    ).json()
    jobs.thread.join()
    jobs.active = None
    assert restarted['reused_competency_ids'] == []
    assert len(restarted['recomputed_competency_ids']) == len(
        jobs.registry.get(FRAMEWORK).competencies
    )
    assert 'full evidence set' in restarted['reuse_reason']
    assert restarted['previous_assessment_id'] == job['id']


def test_model_change_is_reported_as_stale_reason(client, tmp_path, monkeypatch):
    document = client.post('/api/documents/text', json={'text': CV}).json()
    confirmed = confirm(client, document)
    jobs = client.app.state.jobs
    monkeypatch.setattr(jobs, '_run', lambda *args: None)
    evidence_id = confirmed['evidence'][0]['evidence']['id']
    job = jobs.start(document['id'], confirmed['version'], FRAMEWORK)
    jobs.thread.join()
    jobs.active = None
    job = complete_job(jobs, job, evidence_id)
    assert client.get('/api/assessments/' + job['id']).json()['stale'] is False

    (Path(jobs.model_dir) / 'model.safetensors').write_bytes(b'changed synthetic weights')
    stale = client.get('/api/assessments/' + job['id']).json()
    assert stale['stale'] is True
    assert [reason['code'] for reason in stale['stale_reasons']] == ['model_changed']


def test_legacy_saved_document_loads_with_optional_fields_removed(client, tmp_path):
    document = client.post('/api/documents/text', json={'text': CV}).json()
    path = tmp_path / (document['id'] + '.json')
    saved = json.loads(path.read_text())
    saved.pop('extraction_method')
    saved.pop('warnings')
    path.write_text(json.dumps(saved))

    loaded = client.get('/api/documents/' + document['id'])
    assert loaded.status_code == 200
    body = loaded.json()
    assert body['extraction_method'] == 'verbatim'
    assert body['warnings'] == []
    assert 'confirmation_reset' not in body
    assert len(body['evidence']) == len(document['evidence'])


def test_derived_source_metadata_is_not_accepted_as_editable_evidence(client):
    """Claim kind and role context are source-derived display metadata.

    The save payload must stay limited to the editable evidence fields; derived
    metadata is never written back through the review update endpoint.
    """
    document = client.post('/api/documents/text', json={'text': CV}).json()
    rows = edits(document)
    rows[0]['claim_kind'] = 'achievement'
    rows[0]['role_context'] = {'kind': 'employment', 'title': 'Synthetic role'}
    response = client.put(
        '/api/documents/' + document['id'],
        json={'version': document['version'], 'evidence': rows},
    )
    assert response.status_code == 422
    assert 'claim_kind' not in response.text


def test_fallback_state_is_reported_for_text_without_work_statements(client):
    document = client.post(
        '/api/documents/text',
        json={'text': 'Alex Example\nExample Studio\nExample University'},
    ).json()
    assert document['evidence'] == []
    assert any('No clear work statements' in warning for warning in document['warnings'])
