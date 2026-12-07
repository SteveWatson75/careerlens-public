"""Synthetic follow-up question and answer capture tests; no private data or inference."""
import time

import pytest

from careerlens.evidence_review import ReviewStore, ReviewUpdate
from careerlens.followup import (AnswerUpdate, ApplyRequest, FollowUpAnswer, FollowUpConflict, FollowUpStore,
                                 derive_questions)
from careerlens.product_assessment import CONFIGURATION
from careerlens.product_framework import FrameworkRegistry, recommend
from careerlens.product_jobs import AssessmentJobs, atomic_json
from careerlens.schemas import Assessment


def setup_store(tmp_path):
    store = ReviewStore(tmp_path / 'documents')
    doc = store.create('fictional.txt', '• Built a shared tracker and checked it with a colleague.')
    edits = [row.evidence.model_dump(exclude={'source'}) for row in doc.evidence]
    doc = store.update(doc.id, ReviewUpdate(version=doc.version, evidence=edits, confirmed=True))
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'model.safetensors').write_bytes(b'synthetic fake weights; no inference')
    return store, doc, model


def make_assessment(tmp_path, statuses=None):
    store, doc, model = setup_store(tmp_path)
    jobs = AssessmentJobs(store.directory / 'assessments', store, FrameworkRegistry(), model)
    framework = jobs.registry.get('synthetic-technology')
    statuses = statuses or {}
    results = [Assessment(competency_id=c.id, evidence_ids=[doc.evidence[0].evidence.id],
                          status=statuses.get(c.id, 'supported' if c.level == 'L1' else 'partially_supported'),
                          reasoning='Synthetic test judgement.',
                          missing_evidence=[] if statuses.get(c.id) == 'supported' or c.level == 'L1'
                          else ['A concrete personal outcome is not shown.'])
               for c in framework.competencies]
    result = {'id': 'a' * 32, 'document_id': doc.id, 'document_version': doc.version,
              'framework_id': framework.definition.id, 'framework_version': framework.definition.version,
              'framework_fingerprint': framework.fingerprint, 'framework_snapshot': framework.summary(),
              'configuration': CONFIGURATION, 'model': {'identifier': 'synthetic-model',
              'sha256': jobs.current_model_fingerprint()}, 'cache_key': 'synthetic', 'cache_hit': False,
              'status': 'complete', 'created_at': time.time(), 'total': len(framework.competencies),
              'completed': len(results), 'assessments': [a.model_dump() for a in results], 'failures': {},
              'timings': {}, 'recommendation': recommend(framework, results), 'stale': False}
    atomic_json(jobs._path(result['id']), result)
    return jobs, doc, result


def test_questions_anchor_to_lowest_unresolved_requirements():
    framework = FrameworkRegistry().get('synthetic-technology')
    by_key = {(c.level, c.pillar): c for c in framework.competencies}
    statuses = {c.id: 'supported' for c in framework.competencies if c.level == 'L1'}
    statuses[by_key[('L2', 'Delivery')].id] = 'partially_supported'
    statuses[by_key[('L2', 'People')].id] = 'insufficient_evidence'
    statuses[by_key[('L2', 'Value')].id] = 'partially_supported'
    for c in framework.competencies:
        if c.level not in ('L1', 'L2'):
            statuses[c.id] = 'partially_supported'
    results = [Assessment(competency_id=c.id, status=statuses[c.id],
                          evidence_ids=[] if statuses[c.id] == 'insufficient_evidence' else ['EXP-example'],
                          reasoning='Synthetic test judgement.',
                          missing_evidence=[] if statuses[c.id] == 'supported' else ['Outcome at the required scope is missing.'])
               for c in framework.competencies]
    assessment = {'id': 'b' * 32, 'recommendation': recommend(framework, results)}
    questions = derive_questions(assessment)
    assert len(questions) == 5
    assert [q.level for q in questions[:3]] == ['L2', 'L2', 'L2']
    assert [q.pillar for q in questions[:3]] == ['Delivery', 'People', 'Value']
    assert questions[0].competency_id == by_key[('L2', 'Delivery')].id
    assert questions[0].requirement == by_key[('L2', 'Delivery')].requirement
    assert questions[0].missing_evidence == ['Outcome at the required scope is missing.']
    assert 'Outcome at the required scope is missing.' in questions[0].question
    assert by_key[('L1', 'Delivery')].id not in {q.competency_id for q in questions}
    assert questions == derive_questions(assessment)


def test_failed_unassessed_and_uncited_supported_handling():
    assessment = {'id': 'e' * 32, 'recommendation': {'gaps': [
        {'competency_id': 'A', 'level': 'L1', 'pillar': 'Delivery', 'status': 'failed', 'requirement': 'x', 'questions': ['not assessed']},
        {'competency_id': 'B', 'level': 'L1', 'pillar': 'People', 'status': 'unassessed', 'requirement': 'y', 'questions': ['not assessed']},
        {'competency_id': 'C', 'level': 'L2', 'pillar': 'Value', 'status': 'supported', 'requirement': 'z', 'questions': []}]}}
    questions = derive_questions(assessment)
    assert [q.competency_id for q in questions] == ['C']
    assert questions[0].missing_evidence == []


def test_withdrawn_answer_keeps_prior_evidence_until_removed(tmp_path):
    jobs, doc, assessment = make_assessment(tmp_path)
    followups = FollowUpStore(tmp_path / 'documents' / 'followups')
    record = followups.get_or_create(jobs.get(assessment['id']))
    first, second = record.questions[:2]
    record = followups.save(record.assessment_id, AnswerUpdate(version=record.version, answers=[
        FollowUpAnswer(question_id=first.id, status='answered', answer='A concrete example.'),
        FollowUpAnswer(question_id=second.id, status='answered', answer='Another concrete example.')]))
    record, review = followups.apply(record.assessment_id, ApplyRequest(version=record.version), jobs.store)
    added = [row.evidence.id for row in review.evidence[len(doc.evidence):]]
    assert len(added) == 2
    record = followups.save(record.assessment_id, AnswerUpdate(version=record.version, answers=[
        FollowUpAnswer(question_id=first.id, status='skipped')]))
    record, review = followups.apply(record.assessment_id, ApplyRequest(version=record.version), jobs.store)
    assert len(review.evidence) == len(doc.evidence) + 2
    assert [row.evidence.id for row in review.evidence[len(doc.evidence):]] == added


def test_capture_apply_preserves_prior_evidence_and_requires_confirmation(tmp_path):
    jobs, doc, assessment = make_assessment(tmp_path)
    followups = FollowUpStore(tmp_path / 'documents' / 'followups')
    record = followups.get_or_create(jobs.get(assessment['id']))
    assert len(record.questions) == 5 and record.answers == {}
    original = [(row.evidence.id, row.evidence.source, row.evidence.action) for row in doc.evidence]
    first, second, third = record.questions[:3]
    with pytest.raises(FollowUpConflict):
        followups.save(record.assessment_id, AnswerUpdate(version=99, answers=[]))
    record = followups.save(record.assessment_id, AnswerUpdate(version=record.version, answers=[
        FollowUpAnswer(question_id=first.id, status='answered', answer='I led a migration and cut errors by half.'),
        FollowUpAnswer(question_id=second.id, status='skipped'),
        FollowUpAnswer(question_id=third.id, status='unknown')]))
    assert record.answers[first.id].status == 'answered'
    assert record.answers[second.id].answer == ''
    with pytest.raises(FollowUpConflict):
        followups.apply(record.assessment_id, ApplyRequest(version=1), jobs.store)
    record, review = followups.apply(record.assessment_id, ApplyRequest(version=record.version), jobs.store)
    assert record.applied_record_version == record.version
    assert record.applied_version == review.version
    assert review.version == doc.version + 1 and review.confirmed is False
    assert [(row.evidence.id, row.evidence.source, row.evidence.action) for row in review.evidence[:len(original)]] == original
    added = review.evidence[len(original):]
    assert len(added) == 1 and added[0].origin == 'followup'
    assert added[0].evidence.id.startswith('USR-')
    assert added[0].evidence.action == 'I led a migration and cut errors by half.'
    assert added[0].evidence.outcome is None and added[0].evidence.situation == ''
    assert first.id in added[0].evidence.source and record.assessment_id[:8] in added[0].evidence.source
    assert 'not original CV evidence' in added[0].evidence.limitations[0]
    with pytest.raises(ValueError):
        jobs.start(doc.id, review.version, 'synthetic-technology')
    saved = jobs.get(assessment['id'])
    assert saved['stale'] is True
    assert len(saved['assessments']) == len(assessment['assessments'])
    # Re-applying updates the same stable row instead of duplicating it.
    record = followups.save(record.assessment_id, AnswerUpdate(version=record.version, answers=[
        FollowUpAnswer(question_id=first.id, status='answered', answer='I led a migration, cut errors by half and trained two colleagues.')]))
    assert record.applied_record_version != record.version
    record, review = followups.apply(record.assessment_id, ApplyRequest(version=record.version), jobs.store)
    assert len(review.evidence) == len(original) + 1
    assert review.evidence[-1].evidence.id == added[0].evidence.id
    assert review.evidence[-1].evidence.action.startswith('I led a migration, cut errors by half and trained')


def test_answer_validation(tmp_path):
    jobs, doc, assessment = make_assessment(tmp_path)
    followups = FollowUpStore(tmp_path / 'documents' / 'followups')
    record = followups.get_or_create(jobs.get(assessment['id']))
    with pytest.raises(ValueError):
        followups.save(record.assessment_id, AnswerUpdate(version=record.version, answers=[
            FollowUpAnswer(question_id='FQ-unknown', status='answered', answer='Text')]))
    with pytest.raises(ValueError):
        followups.save(record.assessment_id, AnswerUpdate(version=record.version, answers=[
            FollowUpAnswer(question_id=record.questions[0].id, status='answered', answer='')]))
    with pytest.raises(ValueError):
        FollowUpAnswer(question_id=record.questions[0].id, status='skipped', answer='Not allowed')
    with pytest.raises(ValueError):
        followups.save(record.assessment_id, AnswerUpdate(version=record.version, answers=[
            FollowUpAnswer(question_id=record.questions[0].id, status='answered', answer='One'),
            FollowUpAnswer(question_id=record.questions[0].id, status='skipped')]))


def test_api_followup_flow_and_deletion(tmp_path):
    from fastapi.testclient import TestClient
    from careerlens.web_app import create_app
    store, doc, model = setup_store(tmp_path)
    with TestClient(create_app(tmp_path, model_dir=model), base_url='http://127.0.0.1') as client:
        jobs = client.app.state.jobs
        document = client.post('/api/documents/text', json={'text': '• Built a tracker for the team.'}).json()
        edits = [row['evidence'] for row in document['evidence']]
        for row in edits:
            row.pop('source', None)
        document = client.put('/api/documents/' + document['id'], json={'version': 1, 'evidence': edits, 'confirmed': True}).json()
        framework = jobs.registry.get('synthetic-technology')
        results = [Assessment(competency_id=c.id, status='partially_supported', evidence_ids=[document['evidence'][0]['evidence']['id']],
                              reasoning='Synthetic test judgement.', missing_evidence=['A concrete outcome is missing.'])
                   for c in framework.competencies]
        assessment = {'id': 'c' * 32, 'document_id': document['id'], 'document_version': document['version'],
                      'framework_id': framework.definition.id, 'framework_version': framework.definition.version,
                      'framework_fingerprint': framework.fingerprint, 'framework_snapshot': framework.summary(),
                      'configuration': CONFIGURATION, 'model': {'identifier': 'synthetic-model', 'sha256': jobs.current_model_fingerprint()},
                      'cache_key': 'synthetic', 'cache_hit': False, 'status': 'complete', 'created_at': time.time(),
                      'total': len(framework.competencies), 'completed': len(results),
                      'assessments': [a.model_dump() for a in results], 'failures': {}, 'timings': {},
                      'recommendation': recommend(framework, results), 'stale': False}
        atomic_json(jobs._path(assessment['id']), assessment)
        path = '/api/assessments/' + assessment['id'] + '/followups'
        record = client.get(path).json()
        assert record['assessment_id'] == assessment['id'] and len(record['questions']) == 5
        answer = {'question_id': record['questions'][0]['id'], 'status': 'answered', 'answer': 'I did a concrete example.'}
        saved = client.put(path, json={'version': record['version'], 'answers': [answer]}).json()
        assert saved['version'] == record['version'] + 1
        assert client.put(path, json={'version': record['version'], 'answers': [answer]}).status_code == 409
        applied = client.post(path + '/apply', json={'version': saved['version']})
        assert applied.status_code == 200
        body = applied.json()
        assert body['review']['confirmed'] is False
        assert body['review']['evidence'][-1]['origin'] == 'followup'
        assert client.post(path + '/apply', json={'version': saved['version']}).status_code == 409
        assert client.delete('/api/documents/' + document['id']).status_code == 204
        assert not list((tmp_path / 'followups').glob('*.json'))


def test_no_questions_without_a_current_assessment(tmp_path):
    jobs, doc, assessment = make_assessment(tmp_path)
    assessment['document_version'] = 99
    atomic_json(jobs._path(assessment['id']), assessment)
    followups = FollowUpStore(tmp_path / 'documents' / 'followups')
    with pytest.raises(ValueError):
        followups.get_or_create(jobs.get(assessment['id']))
