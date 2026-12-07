"""One bounded local model job at a time; durable results, no external inference."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from careerlens.product_assessment import (CONFIGURATION, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS,
                                          compact_evidence, select_evidence, MAX_EVIDENCE_CHARACTERS)
from careerlens.product_framework import recommend
from careerlens.human_review import CompetencyReview, OverallReview
from careerlens.schemas import Assessment
from careerlens.validation import AssessmentValidationError, validate_assessment

JOB_TIMEOUT_SECONDS = 600


def input_fingerprints(evidence, framework, model_fingerprint):
    """Fingerprint every complete per-competency prompt input.

    For a large review each competency receives a focused subset of statements.
    The fingerprint therefore covers the full review plus the selected subset,
    the framework, model and configuration. A change to either invalidates the
    cached judgement.
    """
    compact = compact_evidence(evidence)
    base = {'evidence': compact, 'framework': framework.fingerprint, 'model': model_fingerprint,
            'configuration': CONFIGURATION, 'max_input_tokens': MAX_INPUT_TOKENS,
            'max_output_tokens': MAX_OUTPUT_TOKENS}
    return {competency.id: hashlib.sha256(json.dumps(
        {**base, 'competency': competency.id,
         'selected_evidence': compact_evidence(select_evidence(competency, evidence))},
        sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
            for competency in framework.competencies}


def assessment_summary(result, recommendation=None):
    """Small comparison snapshot; never a substitute for the saved assessment."""
    recommendation = recommendation or result.get('recommendation') or {}
    statuses = {assessment['competency_id']: assessment['status'] for assessment in result.get('assessments', [])}
    statuses.update({identifier: 'failed' for identifier in (result.get('failures') or {})})
    return {'indicative_level': recommendation.get('indicative_level'), 'level_name': recommendation.get('level_name'),
            'pillars': {name: value.get('indicative_level') for name, value in (recommendation.get('pillars') or {}).items()},
            'coverage': recommendation.get('coverage'), 'statuses': statuses}


def refresh_result_summary(result, framework):
    """Recompute recommendation and change summary from the judgements stored so far."""
    result['recommendation'] = recommend(framework, [Assessment.model_validate(a) for a in result['assessments']],
                                         failures=result.get('failures') or {})
    if result.get('previous_summary'):
        planned = set(result.get('recomputed_competency_ids', []))
        actual = sum(1 for row in result['assessments'] if row['competency_id'] in planned) \
            + sum(1 for identifier in (result.get('failures') or {}) if identifier in planned)
        result['change_summary'] = change_summary(result['previous_summary'], result, result['recommendation'],
                                                  len(result.get('reused_competency_ids', [])), actual,
                                                  complete=result.get('status') == 'complete')
    return result


def change_summary(previous, result, recommendation, reused, recomputed, complete=True):
    current = assessment_summary(result, recommendation)
    if not complete:
        identifiers = sorted(set(previous.get('statuses', {})) & set(current['statuses']))
        changes = [{'competency_id': identifier, 'from': previous.get('statuses', {}).get(identifier, 'unassessed'),
                    'to': current['statuses'][identifier]} for identifier in identifiers
                   if previous.get('statuses', {}).get(identifier, 'unassessed') != current['statuses'][identifier]]
        return {'previous_indicative_level': previous.get('indicative_level'), 'indicative_level': None,
                'level_changed': False, 'pillars_before': previous.get('pillars', {}), 'pillars': {},
                'coverage_before': previous.get('coverage'), 'coverage': current['coverage'],
                'status_changes': changes, 'complete': False,
                'explanation': (f'This reassessment did not complete. {reused} judgements were reused; '
                                f'{recomputed} recomputations finished. No level comparison is claimed; '
                                'unassessed requirements remain open.')}
    identifiers = sorted(set(previous.get('statuses', {})) | set(current['statuses']))
    changes = [{'competency_id': identifier, 'from': previous.get('statuses', {}).get(identifier, 'unassessed'),
                'to': current['statuses'].get(identifier, 'unassessed')} for identifier in identifiers
               if previous.get('statuses', {}).get(identifier, 'unassessed') != current['statuses'].get(identifier, 'unassessed')]
    before, after = previous.get('indicative_level'), current['indicative_level']
    if before != after:
        explanation = f"Indicative level changed from {before or 'not established'} to {after or 'not established'}."
    elif after:
        explanation = f"The indicative level is unchanged at {after}."
    else:
        explanation = 'No indicative level is established before or after this reassessment.'
    explanation += f' {len(changes)} competency status{"es" if len(changes) != 1 else ""} changed. {reused} judgements reused; {recomputed} recomputed.'
    return {'previous_indicative_level': before, 'indicative_level': after, 'level_changed': before != after,
            'pillars_before': previous.get('pillars', {}), 'pillars': current['pillars'],
            'coverage_before': previous.get('coverage'), 'coverage': current['coverage'],
            'status_changes': changes, 'complete': True, 'explanation': explanation}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            os.chmod(temporary, 0o600)
            json.dump(value, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def model_fingerprint(directory: Path):
    """Hash the actual local model/tokenizer bytes; never claim an unknown revision."""
    digest = hashlib.sha256()
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix in ('.json', '.safetensors', '.model', '.txt', '.jinja'))
    if not any(p.suffix == '.safetensors' for p in files):
        raise ValueError('The installed local model weights are missing.')
    for path in files:
        digest.update(path.name.encode() + b'\0')
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    return digest.hexdigest()


class AssessmentJobs:
    def __init__(self, directory: Path, store, registry, model_dir: Path):
        self.directory, self.store, self.registry, self.model_dir = directory, store, registry, model_dir
        self.lock = threading.RLock()
        self.active = None
        self.process = None
        self.thread = None
        self.deleted = set()
        self.fingerprint = None
        self.model_signature = None

    def _path(self, identifier):
        if not re.fullmatch(r'[a-f0-9]{32}', identifier):
            raise FileNotFoundError('Assessment not found')
        return self.directory / (identifier + '.json')

    def current_model_fingerprint(self):
        if not self.model_dir.is_dir():
            raise ValueError('The installed local model is missing. Restore the model directory before live assessment.')
        signature = tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns)
                          for p in sorted(self.model_dir.iterdir()) if p.is_file() and p.suffix in ('.json', '.safetensors', '.model', '.txt', '.jinja'))
        if signature != self.model_signature:
            self.fingerprint = model_fingerprint(self.model_dir)
            self.model_signature = signature
        return self.fingerprint

    def get(self, identifier):
        with self.lock:
            path = self._path(identifier)
            result = json.loads(path.read_text())
            document = self.store.get(result['document_id'])
            framework = self.registry.get(result['framework_id'])
            if result['status'] in ('queued', 'running', 'finalizing') and self.active != identifier:
                result.update(status='interrupted', error='The server stopped before this assessment finished. Start a new assessment.')
                try:
                    refresh_result_summary(result, framework)
                except Exception:
                    pass
                atomic_json(path, result)
                self._cleanup(identifier)
            try:
                current_model = self.current_model_fingerprint()
            except (OSError, ValueError):
                current_model = None
            reasons = []
            if document.version != result['document_version']:
                reasons.append({'code': 'evidence_changed',
                                'message': 'The saved evidence changed after this assessment ran.'})
            if not document.confirmed:
                reasons.append({'code': 'evidence_unconfirmed',
                                'message': 'The current evidence has not been confirmed.'})
            if framework.fingerprint != result['framework_fingerprint']:
                reasons.append({'code': 'framework_changed',
                                'message': 'The selected framework content changed after this assessment ran.'})
            if result.get('configuration') != CONFIGURATION:
                reasons.append({'code': 'configuration_changed',
                                'message': 'The assessment configuration changed after this result was saved.'})
            if current_model is None:
                reasons.append({'code': 'model_unavailable',
                                'message': 'The installed local model is missing, so this result cannot be revalidated.'})
            elif result.get('model', {}).get('sha256') != current_model:
                reasons.append({'code': 'model_changed',
                                'message': 'The installed local model changed after this assessment ran.'})
            result['stale'] = bool(reasons)
            # Additive, read-only explanation for the review page. It is recomputed
            # on every read and never replaces the saved assessment record.
            result['stale_reasons'] = reasons
            if not result['stale']:
                result['recommendation'] = recommend(framework, [Assessment.model_validate(a) for a in result['assessments']], failures=result['failures'])
            return result

    def save_human_review(self, identifier, review: CompetencyReview | OverallReview, competency_id=None):
        with self.lock, self.store.lock:
            result = self.get(identifier)
            if result['stale'] or result['status'] != 'complete':
                raise ValueError('Review requires a completed assessment of the current confirmed evidence.')
            # Keep review annotations with the saved run so deletion and cache hits
            # follow the same lifecycle as the model judgements they refer to.
            path = self._path(identifier)
            saved = json.loads(path.read_text())
            human = saved.setdefault('human_review', {})
            document = self.store.get(saved['document_id'])
            evidence = [row.evidence for row in document.evidence]
            if 'review_evidence' not in saved:
                saved['review_evidence'] = compact_evidence(evidence)
            entry = {**review.model_dump(mode='json'), 'reviewed_at': time.time()}
            if isinstance(review, OverallReview):
                human['overall'] = entry
            else:
                framework = self.registry.get(saved['framework_id'])
                target = next((c for c in framework.competencies if c.id == competency_id), None)
                if target is None:
                    raise ValueError('This competency is outside the assessment framework.')
                if review.decision == 'approve' and not any(
                    row['competency_id'] == competency_id for row in saved['assessments']
                ):
                    raise ValueError('There is no model judgement to approve.')
                if review.correction:
                    try:
                        validate_assessment(review.correction.model_dump_json(), target, evidence)
                    except AssessmentValidationError as error:
                        raise ValueError(f'Invalid correction: {error.code.replace("_", " ")}.') from None
                human.setdefault('competencies', {})[competency_id] = entry
            atomic_json(path, saved)
            return human

    def start(self, document_id, version, framework_id, previous_assessment_id=None):
        with self.lock:
            if self.active or self.thread and self.thread.is_alive():
                raise RuntimeError('A local assessment is already running. Wait for it or cancel it first.')
            document = self.store.get(document_id)
            if not document.confirmed or document.version != version:
                raise ValueError('Confirm the current evidence before starting an assessment.')
            framework = self.registry.get(framework_id)
            evidence = [row.evidence for row in document.evidence]
            compact = compact_evidence(evidence)
            if len(json.dumps(compact, ensure_ascii=False, separators=(',', ':'))) > MAX_EVIDENCE_CHARACTERS:
                raise ValueError('The live assessment supports up to 24,000 characters of reviewed evidence. Shorten the review; no evidence was silently omitted.')
            self.current_model_fingerprint()
            cache_key = hashlib.sha256(json.dumps({'evidence': compact, 'framework': framework.fingerprint,
                'model': self.fingerprint, 'configuration': CONFIGURATION, 'max_input_tokens': MAX_INPUT_TOKENS,
                'max_output_tokens': MAX_OUTPUT_TOKENS}, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            previous = None
            if previous_assessment_id:
                try:
                    previous = json.loads(self._path(previous_assessment_id).read_text())
                except FileNotFoundError:
                    raise ValueError('The previous assessment was not found.') from None
                except (json.JSONDecodeError, TypeError):
                    raise ValueError('The previous assessment record is invalid.') from None
                if previous.get('document_id') != document_id:
                    raise ValueError('The previous assessment belongs to another review.')
            else:
                for path in self.directory.glob('*.json'):
                    if path.name.endswith('.input.json'):
                        continue
                    cached = json.loads(path.read_text())
                    if cached.get('document_id') == document_id and cached.get('document_version') == version and cached.get('cache_key') == cache_key and cached.get('status') == 'complete' and not cached.get('failures'):
                        return {**cached, 'stale': False, 'stale_reasons': [], 'cache_hit': True}
            fingerprints = input_fingerprints(evidence, framework, self.fingerprint)
            reusable = {}
            previous_summary = None
            reuse_reason = 'No previous assessment was supplied; every requirement was assessed.'
            if previous is not None:
                same_framework = previous.get('framework_fingerprint') == framework.fingerprint
                prior_fingerprints = previous.get('input_fingerprints') or {}
                prior_assessments = {row['competency_id']: row for row in previous.get('assessments', [])}
                prior_failures = previous.get('failures') or {}
                if same_framework:
                    prior_results = [Assessment.model_validate(row) for row in prior_assessments.values()]
                    previous_summary = assessment_summary({'assessments': list(prior_assessments.values()), 'failures': prior_failures},
                                                          recommend(framework, prior_results, failures=prior_failures))
                reusable = {identifier: prior_assessments[identifier] for identifier, fingerprint in fingerprints.items()
                            if prior_fingerprints.get(identifier) == fingerprint and identifier in prior_assessments}
                if not same_framework:
                    reuse_reason = ('All requirements were recomputed because the previous assessment has no recorded framework fingerprint '
                                    'or complete input fingerprints.' if not previous.get('framework_fingerprint')
                                    else 'All requirements were recomputed because the selected framework content changed or differs from the previous assessment.')
                elif not prior_fingerprints:
                    reuse_reason = 'All requirements were recomputed because the previous assessment has no recorded complete input fingerprints.'
                elif not reusable:
                    reuse_reason = ('All requirements were recomputed because the confirmed evidence or framework/model inputs changed. '
                                    'Every prompt contains the full evidence set, so changing uncited evidence can also affect a judgement.')
                elif len(reusable) == len(framework.competencies):
                    reuse_reason = 'Every judgement was reused because its complete prompt inputs are unchanged.'
                else:
                    reuse_reason = (f'{len(reusable)} judgements with unchanged complete inputs were reused; '
                                    f'{len(framework.competencies) - len(reusable)} were recomputed.')
            recomputed = [competency for competency in framework.competencies if competency.id not in reusable]
            assessments = [reusable[competency.id] for competency in framework.competencies if competency.id in reusable]
            recommendation = recommend(framework, [Assessment.model_validate(row) for row in assessments])
            identifier = uuid.uuid4().hex
            initial = {'id': identifier, 'document_id': document_id, 'document_version': version,
                'framework_id': framework.definition.id, 'framework_version': framework.definition.version, 'framework_fingerprint': framework.fingerprint,
                'framework_snapshot': framework.summary(), 'configuration': CONFIGURATION, 'model': {'identifier': self.model_dir.name, 'sha256': self.fingerprint},
                'cache_key': cache_key, 'cache_hit': False, 'status': 'complete' if not recomputed else 'queued', 'created_at': time.time(),
                'total': len(framework.competencies), 'completed': len(assessments), 'current_competency': None,
                'assessments': assessments, 'failures': {}, 'timings': {} if recomputed else {'total_seconds': 0.0},
                'recommendation': recommendation, 'stale': False, 'stale_reasons': [], 'input_fingerprints': fingerprints,
                'previous_assessment_id': previous_assessment_id, 'previous_summary': previous_summary,
                'reused_competency_ids': list(reusable), 'recomputed_competency_ids': [competency.id for competency in recomputed],
                'reuse_reason': reuse_reason, 'change_summary': None}
            if not recomputed:
                refresh_result_summary(initial, framework)
            atomic_json(self._path(identifier), initial)
            if not recomputed:
                return initial
            payload = {'initial': initial, 'model_path': str(self.model_dir.resolve()), 'evidence': [e.model_dump() for e in evidence],
                'competencies': [c.model_dump() for c in recomputed], 'guidance': framework.definition.guidance,
                'examples': framework.definition.sufficiency_examples}
            atomic_json(self.directory / (identifier + '.input.json'), payload)
            self.active = identifier
            self.thread = threading.Thread(target=self._run, args=(identifier, framework), daemon=True)
            self.thread.start()
            return initial

    def _run(self, identifier, framework):
        path = self._path(identifier)
        source = self.directory / (identifier + '.input.json')
        started = time.monotonic()
        try:
            with self.lock:
                if identifier in self.deleted or self.active != identifier:
                    return
                env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1'}
                self.process = subprocess.Popen([sys.executable, '-m', 'careerlens.product_worker', str(source), str(path)],
                                                env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                process = self.process
            timed_out = False
            while process.poll() is None:
                if time.monotonic() - started > JOB_TIMEOUT_SECONDS:
                    timed_out = True
                    process.kill()
                    break
                time.sleep(.1)
            process.wait(timeout=3)
            with self.lock:
                if identifier in self.deleted:
                    return
                result = json.loads(path.read_text())
                if self.active != identifier:
                    result['status'] = 'cancelled'
                elif timed_out:
                    result.update(status='timed_out', error='The ten-minute local assessment limit was reached. Partial coverage is shown.')
                elif process.returncode or result['status'] != 'finalizing':
                    result.update(status='failed', error='The local model could not finish. Partial results are preserved; no result was invented.')
                else:
                    result['status'] = 'complete'
                refresh_result_summary(result, framework)
                result['timings']['total_seconds'] = round(time.monotonic() - started, 3)
                atomic_json(path, result)
        except Exception:
            with self.lock:
                if identifier not in self.deleted and path.exists():
                    result = json.loads(path.read_text())
                    result.update(status='failed', error='The local assessment stopped unexpectedly. No successful result is claimed.')
                    try:
                        refresh_result_summary(result, framework)
                    except Exception:
                        pass
                    atomic_json(path, result)
        finally:
            source.unlink(missing_ok=True)
            self._cleanup(identifier)
            with self.lock:
                if self.active == identifier:
                    self.active = None
                self.process = None

    def cancel(self, identifier):
        with self.lock:
            result = self.get(identifier)
            if self.active != identifier:
                return result
            if self.process and self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=3)
            self.active = None
            result['status'] = 'cancelled'
            try:
                refresh_result_summary(result, self.registry.get(result['framework_id']))
            except Exception:
                pass
            atomic_json(self._path(identifier), result)
            return result

    def _cleanup(self, identifier):
        for path in self.directory.glob(identifier + '.*.tmp'):
            path.unlink(missing_ok=True)
        (self.directory / (identifier + '.input.json')).unlink(missing_ok=True)

    def delete_review(self, document_id):
        with self.lock:
            for path in self.directory.glob('*.json'):
                if path.name.endswith('.input.json'):
                    continue
                result = json.loads(path.read_text())
                if result.get('document_id') == document_id:
                    self.cancel(result['id'])
                    self.deleted.add(result['id'])
                    self._cleanup(result['id'])
                    path.unlink(missing_ok=True)
                    (self.directory / (result['id'] + '.input.json')).unlink(missing_ok=True)
            self.store.delete(document_id)

    def shutdown(self):
        with self.lock:
            if self.active:
                self.cancel(self.active)
        if self.thread:
            self.thread.join(timeout=4)
