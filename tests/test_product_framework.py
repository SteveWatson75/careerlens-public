import json
from pathlib import Path

import pytest
from careerlens.product_framework import FrameworkRegistry, ProductFramework, recommend
from careerlens.schemas import Assessment


def assessment(c, status='supported', missing=None):
    return Assessment(competency_id=c.id, status=status, evidence_ids=['EXP-example'] if status!='insufficient_evidence' else [], reasoning='Synthetic test judgement.', missing_evidence=missing or [])


def test_complete_framework_reuses_existing_loader():
    f = FrameworkRegistry().get('synthetic-technology')
    assert len(f.competencies) == 15
    assert len(f.fingerprint) == 64
    assert f.summary()['synthetic']
    assert len(f.definition.sufficiency_examples) == 15
    with pytest.raises(FileNotFoundError):
        FrameworkRegistry().get('../../data/framework')


def test_cumulative_rules_and_pillar_boundaries():
    f = FrameworkRegistry().get('synthetic-technology')
    results = [assessment(c) for c in f.competencies if c.level <= 'L2']
    r = recommend(f, results)
    assert r['indicative_level'] == 'L2'
    assert r['coverage']['unassessed'] == 9
    assert r['coverage']['assessed'] == 6
    assert r['human_calibration_required']
    results.append(assessment(f.competencies[6]))
    r = recommend(f, results)
    assert r['indicative_level'] == 'L2'
    assert r['pillars']['Delivery']['indicative_level'] == 'L3'
    assert r['emerging_higher_level_competencies'] == [f.competencies[6].id]


def test_no_average_or_missing_prerequisite_substitution():
    f = FrameworkRegistry().get('synthetic-technology')
    results = [assessment(c) for c in f.competencies[1:]]
    r = recommend(f, results, failures={f.competencies[0].id:'malformed_json'})
    assert r['indicative_level'] is None
    assert r['coverage']['failed'] == 1
    assert r['coverage']['unassessed'] == 0
    assert r['gaps'][0]['status'] == 'failed'
    assert r['pillars']['Delivery']['indicative_level'] is None
    assert r['pillars']['People']['indicative_level'] == 'L5'


@pytest.mark.parametrize('status,gaps', [('partially_supported', []), ('insufficient_evidence', []), ('supported', ['Repeated performance is unresolved.'])])
def test_uncertainty_never_clears_a_requirement(status, gaps):
    f = FrameworkRegistry().get('synthetic-technology')
    results = [assessment(c) for c in f.competencies]
    results[0] = assessment(f.competencies[0], status, gaps)
    assert recommend(f, results)['indicative_level'] is None


def test_coverage_validation():
    f = FrameworkRegistry().get('synthetic-technology')
    a = assessment(f.competencies[0])
    for results, kwargs in [([a,a],{}), ([a],{'selected_ids':[]}), ([a],{'failures':{a.competency_id:'error'}}), ([],{'selected_ids':['unknown']})]:
        with pytest.raises(ValueError):
            recommend(f, results, **kwargs)


def test_private_framework_has_no_invented_rules(tmp_path):
    bundled = Path(__file__).parents[1]/'src/careerlens/demo'
    metadata = json.loads((bundled/'framework.json').read_text())
    metadata.update(id='local-private', synthetic=False, policy='human_calibration')
    (tmp_path/'framework.json').write_text(json.dumps(metadata))
    (tmp_path/'competencies.json').write_text((bundled/'competencies.json').read_text())
    f = FrameworkRegistry((tmp_path,)).get('local-private')
    r = recommend(f, [assessment(c) for c in f.competencies])
    assert r['indicative_level'] is None
    assert all(v['indicative_level'] is None for v in r['pillars'].values())
    metadata['policy'] = 'cumulative_all_pillars_v1'
    (tmp_path/'framework.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        ProductFramework(tmp_path)


def test_private_framework_accepts_long_extracted_guidance(tmp_path):
    # A locally supplied framework may carry ~11.6k characters of guidance. The
    # bound must allow a genuine framework without allowing an unbounded file.
    bundled = Path(__file__).parents[1]/'src/careerlens/demo'
    metadata = json.loads((bundled/'framework.json').read_text())
    metadata.update(id='local-private', synthetic=False, policy='human_calibration',
                    guidance='Framework guidance. ' * 700)
    assert len(metadata['guidance']) > 8000
    (tmp_path/'framework.json').write_text(json.dumps(metadata))
    (tmp_path/'competencies.json').write_text((bundled/'competencies.json').read_text())
    framework = ProductFramework(tmp_path)
    assert framework.definition.guidance == metadata['guidance']
    metadata['guidance'] = 'x' * 20_001
    (tmp_path/'framework.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        ProductFramework(tmp_path)


def test_local_framework_api(tmp_path):
    from fastapi.testclient import TestClient
    from careerlens.web_app import create_app
    with TestClient(create_app(tmp_path), base_url='http://127.0.0.1') as client:
        frameworks = client.get('/api/frameworks').json()
        assert frameworks[0]['total_competencies'] == 15
        assert client.get('/api/frameworks/synthetic-technology').json()['fingerprint'] == frameworks[0]['fingerprint']
        assert client.get('/api/frameworks/unknown').status_code == 404


def test_uncited_supported_judgements_never_clear_levels():
    f = FrameworkRegistry().get('synthetic-technology')
    results = [assessment(c).model_copy(update={'evidence_ids': []}) for c in f.competencies]
    result = recommend(f, results)
    assert result['indicative_level'] is None
    assert result['supporting_evidence_ids'] == []
    assert len(result['gaps']) == 15


