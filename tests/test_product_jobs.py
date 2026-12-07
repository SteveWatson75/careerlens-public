import json
from pathlib import Path
import time

import pytest
from careerlens.evidence_review import ReviewStore, ReviewUpdate
from careerlens.product_jobs import AssessmentJobs, atomic_json
from careerlens.product_framework import FrameworkRegistry, recommend
from careerlens.product_assessment import build_product_prompt
from careerlens.schemas import Assessment


def setup_jobs(tmp_path):
    store=ReviewStore(tmp_path/'documents')
    doc=store.create('fictional.txt','• Built a shared tracker and checked it with a colleague.')
    edits=[r.evidence.model_dump(exclude={'source'}) for r in doc.evidence]
    doc=store.update(doc.id,ReviewUpdate(version=doc.version,evidence=edits,confirmed=True))
    model=tmp_path/'model';model.mkdir()
    (model/'model.safetensors').write_bytes(b'synthetic fake weights; no inference')
    return AssessmentJobs(tmp_path/'jobs',store,FrameworkRegistry(),model),doc


def complete_job(jobs, job, framework, evidence_id):
    results=[Assessment(competency_id=c.id,status='supported',evidence_ids=[evidence_id],
                        reasoning='Synthetic test judgement.',missing_evidence=[]) for c in framework.competencies]
    job={**job,'status':'complete','completed':len(results),'assessments':[r.model_dump() for r in results],
         'failures':{},'recommendation':recommend(framework,results)}
    atomic_json(jobs._path(job['id']),job)
    return job


def test_confirmation_limits_and_no_silent_evidence_omission(tmp_path):
    jobs,doc=setup_jobs(tmp_path)
    with pytest.raises(ValueError):jobs.start(doc.id,1,'synthetic-technology')
    f=jobs.registry.get('synthetic-technology')
    e=doc.evidence[0].evidence.model_copy(update={'action':'x'*25000})
    with pytest.raises(ValueError):build_product_prompt(f.competencies[0],[e],f.definition.guidance,'example')


def test_cache_fingerprints_and_staleness(tmp_path, monkeypatch):
    jobs,doc=setup_jobs(tmp_path)
    # No model invoked: test storage/provenance only.
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    first=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    first['status']='complete'
    atomic_json(jobs._path(first['id']),first)
    cached=jobs.start(doc.id,doc.version,'synthetic-technology')
    assert cached['cache_hit'] and cached['id']==first['id']
    (jobs.model_dir/'model.safetensors').write_bytes(b'changed synthetic weights')
    changed=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    assert changed['cache_key']!=first['cache_key']
    assert jobs.get(first['id'])['stale']
    edits=[r.evidence.model_dump(exclude={'source'}) for r in doc.evidence]
    jobs.store.update(doc.id,ReviewUpdate(version=doc.version,evidence=edits))
    assert jobs.get(first['id'])['stale']
    jobs.delete_review(doc.id)
    assert not list(jobs.directory.glob('*.json'))


def test_restart_does_not_claim_running(tmp_path):
    jobs,doc=setup_jobs(tmp_path)
    initial={'id':'a'*32,'document_id':doc.id,'document_version':doc.version,'framework_id':'synthetic-technology','framework_fingerprint':jobs.registry.get('synthetic-technology').fingerprint,'status':'running','assessments':[],'failures':{}}
    atomic_json(jobs._path(initial['id']),initial)
    assert jobs.get(initial['id'])['status']=='interrupted'


def test_api_requires_confirmed_current_evidence(tmp_path):
    from fastapi.testclient import TestClient
    from careerlens.web_app import create_app
    with TestClient(create_app(tmp_path),base_url='http://127.0.0.1') as client:
        doc=client.post('/api/documents/text',json={'text':'• Built a tracker for the team.'}).json()
        assert client.post('/api/documents/'+doc['id']+'/assessments',json={'version':1,'framework_id':'synthetic-technology'}).status_code==400
        assert client.get('/api/assessments/not-an-id').status_code==404


@pytest.mark.parametrize('operation', ['cancel', 'delete', 'timeout'])
def test_real_child_is_stopped_and_deleted_results_stay_deleted(tmp_path, monkeypatch, operation):
    import subprocess
    import sys
    import careerlens.product_jobs as module
    jobs,doc=setup_jobs(tmp_path)
    original_popen=subprocess.Popen
    processes=[]
    def sleeping_child(*args, **kwargs):
        process=original_popen([sys.executable,'-c','import time; time.sleep(30)'],**kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr(module.subprocess,'Popen',sleeping_child)
    if operation=='timeout':monkeypatch.setattr(module,'JOB_TIMEOUT_SECONDS',.1)
    job=jobs.start(doc.id,doc.version,'synthetic-technology')
    deadline=time.monotonic()+3
    while not processes and time.monotonic()<deadline:time.sleep(.01)
    assert processes
    if operation=='cancel':jobs.cancel(job['id'])
    elif operation=='delete':jobs.delete_review(doc.id)
    jobs.thread.join(timeout=4)
    assert not jobs.thread.is_alive()
    assert processes[0].poll() is not None
    if operation=='delete':
        assert not list(jobs.directory.glob('*.json'))
    else:
        saved=jobs.get(job['id'])
        assert saved['status']==('cancelled' if operation=='cancel' else 'timed_out')
        assert saved['recommendation']['coverage']['unassessed']==15
        assert saved['recommendation']['indicative_level'] is None
    assert not list(jobs.directory.glob('*.input.json'))


def test_orphan_temporary_files_removed_with_review(tmp_path, monkeypatch):
    jobs,doc=setup_jobs(tmp_path)
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    job=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    orphan=jobs.directory/(job['id']+'.json.abandoned.tmp')
    orphan.write_text('fictional private text')
    assert job['framework_snapshot']['competencies']
    jobs.delete_review(doc.id)
    assert not list(jobs.directory.iterdir())
    with pytest.raises(FileNotFoundError):jobs.store.get(doc.id)
    with pytest.raises(FileNotFoundError):jobs.start(doc.id,doc.version,'synthetic-technology')


def test_worker_finalizing_does_not_expose_early_completion(tmp_path, monkeypatch):
    import subprocess,sys
    import careerlens.product_jobs as module
    jobs,doc=setup_jobs(tmp_path)
    original_popen=subprocess.Popen
    script="import json,sys,time,os; p=sys.argv[1]; d=json.load(open(p)); d['status']='finalizing'; json.dump(d,open(p+'.worker','w')); os.replace(p+'.worker',p); time.sleep(.15)"
    def finalizing_child(args,**kwargs):
        return original_popen([sys.executable,'-c',script,args[-1]],**kwargs)
    monkeypatch.setattr(module.subprocess,'Popen',finalizing_child)
    job=jobs.start(doc.id,doc.version,'synthetic-technology')
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        state=jobs.get(job['id'])
        if state['status']=='finalizing':break
        time.sleep(.01)
    assert state['status']=='finalizing'
    jobs.thread.join(timeout=3)
    assert jobs.get(job['id'])['status']=='complete'
    assert jobs.start(doc.id,doc.version,'synthetic-technology')['cache_hit']


def test_incremental_reassessment_reuses_only_unchanged_complete_inputs(tmp_path, monkeypatch):
    jobs,doc=setup_jobs(tmp_path)
    framework=jobs.registry.get('synthetic-technology')
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    first=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    first=complete_job(jobs,first,framework,doc.evidence[0].evidence.id)
    edits=[r.evidence.model_dump(exclude={'source'}) for r in doc.evidence]
    edits[0]['title']='Reworded title'
    edits[0]['organisation']='Example Studio'
    doc=jobs.store.update(doc.id,ReviewUpdate(version=doc.version,evidence=edits,confirmed=True))
    reused=jobs.start(doc.id,doc.version,'synthetic-technology',previous_assessment_id=first['id'])
    assert reused['status']=='complete'
    assert reused['recomputed_competency_ids']==[]
    assert len(reused['reused_competency_ids'])==len(framework.competencies)
    assert reused['change_summary']['level_changed'] is False
    assert reused['change_summary']['previous_indicative_level']==reused['change_summary']['indicative_level']
    assert not (jobs.directory/(reused['id']+'.input.json')).exists()
    assert jobs.get(first['id'])['stale'] is True
    assert len(jobs.get(first['id'])['assessments'])==len(framework.competencies)
    edits[0]['action']='Built a different shared tracker and measured the result.'
    doc=jobs.store.update(doc.id,ReviewUpdate(version=doc.version,evidence=edits,confirmed=True))
    changed=jobs.start(doc.id,doc.version,'synthetic-technology',previous_assessment_id=first['id'])
    jobs.thread.join();jobs.active=None
    assert changed['reused_competency_ids']==[]
    assert len(changed['recomputed_competency_ids'])==len(framework.competencies)
    assert 'full evidence set' in changed['reuse_reason']


def test_incremental_reassessment_recomputes_prior_failures_and_legacy_records(tmp_path, monkeypatch):
    jobs,doc=setup_jobs(tmp_path)
    framework=jobs.registry.get('synthetic-technology')
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    first=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    first=complete_job(jobs,first,framework,doc.evidence[0].evidence.id)
    failed=framework.competencies[0].id
    first['assessments']=[row for row in first['assessments'] if row['competency_id']!=failed]
    first['failures']={failed:'malformed_json'}
    first['recommendation']=recommend(framework,[Assessment.model_validate(row) for row in first['assessments']],failures=first['failures'])
    atomic_json(jobs._path(first['id']),first)
    second=jobs.start(doc.id,doc.version,'synthetic-technology',previous_assessment_id=first['id'])
    payload=json.loads((jobs.directory/(second['id']+'.input.json')).read_text())
    assert [competency['id'] for competency in payload['competencies']]==[failed]
    jobs.thread.join();jobs.active=None
    assert second['recomputed_competency_ids']==[failed]
    assert failed not in second['reused_competency_ids']
    assert len(second['reused_competency_ids'])==len(framework.competencies)-1
    first.pop('input_fingerprints')
    atomic_json(jobs._path(first['id']),first)
    edits=[r.evidence.model_dump(exclude={'source'}) for r in doc.evidence]
    edits[0]['title']='Another title'
    doc=jobs.store.update(doc.id,ReviewUpdate(version=doc.version,evidence=edits,confirmed=True))
    legacy=jobs.start(doc.id,doc.version,'synthetic-technology',previous_assessment_id=first['id'])
    jobs.thread.join();jobs.active=None
    assert legacy['reused_competency_ids']==[]
    assert 'no recorded complete input fingerprints' in legacy['reuse_reason']


def test_incremental_reassessment_rejects_another_review(tmp_path, monkeypatch):
    jobs,doc=setup_jobs(tmp_path)
    framework=jobs.registry.get('synthetic-technology')
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    first=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    first=complete_job(jobs,first,framework,doc.evidence[0].evidence.id)
    other=jobs.store.create('other.txt','• Reviewed a different synthetic process.')
    edits=[r.evidence.model_dump(exclude={'source'}) for r in other.evidence]
    other=jobs.store.update(other.id,ReviewUpdate(version=other.version,evidence=edits,confirmed=True))
    with pytest.raises(ValueError):
        jobs.start(other.id,other.version,'synthetic-technology',previous_assessment_id=first['id'])


def test_api_incremental_reassessment_reuses_unchanged_inputs(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from careerlens.web_app import create_app
    model=tmp_path/'fake-model';model.mkdir()
    (model/'model.safetensors').write_bytes(b'synthetic fake weights; no inference')
    with TestClient(create_app(tmp_path,model_dir=model),base_url='http://127.0.0.1') as client:
        jobs=client.app.state.jobs
        doc=client.post('/api/documents/text',json={'text':'• Built a shared tracker for the team.'}).json()
        rows=[row['evidence'] for row in doc['evidence']]
        for row in rows:row.pop('source',None)
        doc=client.put('/api/documents/'+doc['id'],json={'version':1,'evidence':rows,'confirmed':True}).json()
        monkeypatch.setattr(jobs,'_run',lambda *args:None)
        first=jobs.start(doc['id'],doc['version'],'synthetic-technology')
        jobs.thread.join();jobs.active=None
        first=complete_job(jobs,first,jobs.registry.get('synthetic-technology'),doc['evidence'][0]['evidence']['id'])
        rows=[row['evidence'] for row in doc['evidence']]
        for row in rows:row.pop('source',None)
        rows[0]['title']='A clearer title'
        doc=client.put('/api/documents/'+doc['id'],json={'version':doc['version'],'evidence':rows,'confirmed':True}).json()
        response=client.post('/api/documents/'+doc['id']+'/assessments',json={'version':doc['version'],'framework_id':'synthetic-technology','previous_assessment_id':first['id']})
        assert response.status_code==202
        body=response.json()
        assert body['status']=='complete' and len(body['reused_competency_ids'])==15
        assert body['change_summary'] and body['change_summary']['level_changed'] is False
        assert client.get('/api/assessments/'+first['id']).json()['stale'] is True
        assert client.post('/api/documents/'+doc['id']+'/assessments',json={'version':doc['version'],'framework_id':'synthetic-technology','previous_assessment_id':'not-an-id'}).status_code==422
        missing=client.post('/api/documents/'+doc['id']+'/assessments',json={'version':doc['version'],'framework_id':'synthetic-technology','previous_assessment_id':'0'*32})
        assert missing.status_code==400 and 'not found' in missing.json()['detail']
        other=client.post('/api/documents/text',json={'text':'• Reviewed a different synthetic process.'}).json()
        other_rows=[row['evidence'] for row in other['evidence']]
        for row in other_rows:row.pop('source',None)
        other=client.put('/api/documents/'+other['id'],json={'version':1,'evidence':other_rows,'confirmed':True}).json()
        cross=client.post('/api/documents/'+other['id']+'/assessments',json={'version':other['version'],'framework_id':'synthetic-technology','previous_assessment_id':first['id']})
        assert cross.status_code==400 and 'another review' in cross.json()['detail']


def test_incremental_reassessment_does_not_compare_across_frameworks(tmp_path, monkeypatch):
    jobs,doc=setup_jobs(tmp_path)
    bundled=Path(__file__).parents[1]/'src/careerlens/demo'
    alt=tmp_path/'alt-framework';alt.mkdir()
    metadata=json.loads((bundled/'framework.json').read_text())
    metadata.update(id='local-private',synthetic=False,policy='human_calibration')
    (alt/'framework.json').write_text(json.dumps(metadata))
    (alt/'competencies.json').write_text((bundled/'competencies.json').read_text())
    jobs.registry=FrameworkRegistry((alt,))
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    first=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    first=complete_job(jobs,first,jobs.registry.get('synthetic-technology'),doc.evidence[0].evidence.id)
    second=jobs.start(doc.id,doc.version,'local-private',previous_assessment_id=first['id'])
    jobs.thread.join();jobs.active=None
    assert second['previous_assessment_id']==first['id']
    assert second['change_summary'] is None
    assert second['previous_summary'] is None
    assert second['reused_competency_ids']==[]
    assert len(second['recomputed_competency_ids'])==len(jobs.registry.get('local-private').competencies)
    assert 'framework content changed' in second['reuse_reason']


def test_reassessment_derives_prior_summary_and_skips_cache_when_previous_supplied(tmp_path, monkeypatch):
    jobs,doc=setup_jobs(tmp_path)
    framework=jobs.registry.get('synthetic-technology')
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    first=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    first=complete_job(jobs,first,framework,doc.evidence[0].evidence.id)
    first['recommendation']=None
    atomic_json(jobs._path(first['id']),first)
    second=jobs.start(doc.id,doc.version,'synthetic-technology',previous_assessment_id=first['id'])
    assert second['id']!=first['id']
    assert second['cache_hit'] is False
    assert second['status']=='complete'
    assert len(second['reused_competency_ids'])==len(framework.competencies)
    assert second['change_summary']['complete'] is True
    assert second['change_summary']['previous_indicative_level']=='L5'
    assert second['change_summary']['level_changed'] is False
    assert 'unchanged at L5' in second['change_summary']['explanation']


def test_partial_reassessment_defers_summary_until_finalization(tmp_path, monkeypatch):
    import subprocess,sys
    import careerlens.product_jobs as module
    jobs,doc=setup_jobs(tmp_path)
    framework=jobs.registry.get('synthetic-technology')
    original_run=jobs._run
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    first=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    first=complete_job(jobs,first,framework,doc.evidence[0].evidence.id)
    monkeypatch.setattr(jobs,'_run',original_run)
    failed=framework.competencies[0].id
    first['assessments']=[row for row in first['assessments'] if row['competency_id']!=failed]
    first['failures']={failed:'malformed_json'}
    first['recommendation']=recommend(framework,[Assessment.model_validate(row) for row in first['assessments']],failures=first['failures'])
    atomic_json(jobs._path(first['id']),first)
    original_popen=subprocess.Popen
    script=("import json,sys,os; payload=json.load(open(sys.argv[1])); p=sys.argv[2]; d=json.load(open(p)); "
            "c=payload['competencies'][0]; d['assessments'].append({'competency_id':c['id'],'evidence_ids':[payload['evidence'][0]['id']],"
            "'status':'supported','reasoning':'Synthetic test judgement.','missing_evidence':[]}); "
            "d['completed']=d['total']; d['status']='finalizing'; json.dump(d,open(p+'.worker','w')); os.replace(p+'.worker',p)")
    def fake_child(args,**kwargs):
        return original_popen([sys.executable,'-c',script,args[-2],args[-1]],**kwargs)
    monkeypatch.setattr(module.subprocess,'Popen',fake_child)
    second=jobs.start(doc.id,doc.version,'synthetic-technology',previous_assessment_id=first['id'])
    assert second['status']=='queued'
    assert second['change_summary'] is None
    assert second['previous_summary']['indicative_level'] is None
    assert second['reused_competency_ids'] and second['recomputed_competency_ids']==[failed]
    jobs.thread.join(timeout=5)
    result=jobs.get(second['id'])
    assert result['status']=='complete'
    assert len(result['assessments'])==len(framework.competencies)
    assert result['recommendation']['indicative_level']=='L5'
    assert result['change_summary']['complete'] is True
    assert result['change_summary']['level_changed'] is True
    assert result['change_summary']['status_changes']==[{'competency_id':failed,'from':'failed','to':'supported'}]
    assert '14 judgements reused; 1 recomputed' in result['change_summary']['explanation']


def test_interrupted_reassessment_persists_recomputed_summary(tmp_path, monkeypatch):
    jobs,doc=setup_jobs(tmp_path)
    framework=jobs.registry.get('synthetic-technology')
    monkeypatch.setattr(jobs,'_run',lambda *args:None)
    first=jobs.start(doc.id,doc.version,'synthetic-technology')
    jobs.thread.join();jobs.active=None
    first=complete_job(jobs,first,framework,doc.evidence[0].evidence.id)
    edits=[r.evidence.model_dump(exclude={'source'}) for r in doc.evidence]
    edits[0]['action']='A different synthetic action that invalidates every prompt.'
    doc=jobs.store.update(doc.id,ReviewUpdate(version=doc.version,evidence=edits,confirmed=True))
    second=jobs.start(doc.id,doc.version,'synthetic-technology',previous_assessment_id=first['id'])
    jobs.thread.join();jobs.active=None
    second['assessments']=first['assessments']
    second['failures']={}
    second['completed']=len(first['assessments'])
    second['status']='running'
    second['recommendation']=None
    second['change_summary']=None
    atomic_json(jobs._path(second['id']),second)
    result=jobs.get(second['id'])
    assert result['status']=='interrupted'
    assert result['recommendation']['indicative_level']=='L5'
    assert result['change_summary']['complete'] is False
    assert result['change_summary']['indicative_level'] is None
    assert result['change_summary']['previous_indicative_level']=='L5'
    assert result['change_summary']['level_changed'] is False
    persisted=json.loads(jobs._path(second['id']).read_text())
    assert persisted['status']=='interrupted'
    assert persisted['recommendation']['indicative_level']=='L5'
    assert persisted['change_summary']['level_changed'] is False


def test_human_review_preserves_model_result_and_follows_assessment_lifecycle(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from careerlens.web_app import create_app

    jobs, document = setup_jobs(tmp_path)
    app = create_app(jobs.store.directory, model_dir=jobs.model_dir)
    jobs = app.state.jobs
    monkeypatch.setattr(jobs, '_run', lambda *args: None)
    framework = jobs.registry.get('synthetic-technology')
    evidence_id = document.evidence[0].evidence.id
    job = jobs.start(document.id, document.version, framework.definition.id)
    jobs.thread.join()
    jobs.active = None
    original = complete_job(jobs, job, framework, evidence_id)
    path = f'/api/assessments/{job["id"]}'
    assessment = original['assessments'][0]
    review_path = f'{path}/human-review/competencies/{assessment["competency_id"]}'
    correction = {**assessment, 'reasoning': 'The reviewer identified a gap.',
                  'status': 'partially_supported', 'missing_evidence': ['A measurable outcome.']}

    with TestClient(app, base_url='http://127.0.0.1') as client:
        assert client.put(review_path, json={'decision': 'approve'}).status_code == 200
        assert client.put(review_path, json={'decision': 'correct', 'correction': {
            **correction, 'evidence_ids': ['unknown'],
        }}).status_code == 400
        assert client.put(review_path, json={'decision': 'correct', 'correction': correction}).status_code == 200
        assert client.put(path + '/human-review/overall', json={'level': 'L2', 'rationale': 'Reviewer judgement.'}).status_code == 200
        saved = client.get(path).json()
        assert saved['assessments'] == original['assessments']
        assert saved['human_review']['competencies'][assessment['competency_id']]['correction'] == correction
        assert saved['human_review']['overall']['level'] == 'L2'
        assert saved['review_evidence'][0]['id'] == evidence_id
        edits = [row.evidence.model_dump(exclude={'source'}) for row in document.evidence]
        jobs.store.update(document.id, ReviewUpdate(version=document.version, evidence=edits))
        assert client.put(review_path, json={'decision': 'needs_information'}).status_code == 400
        assert client.get(path).json()['stale']
        assert client.delete('/api/documents/' + document.id).status_code == 204
        assert client.get(path).status_code == 404
