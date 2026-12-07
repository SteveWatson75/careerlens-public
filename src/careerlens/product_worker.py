"""Short-lived local model worker. Writes only validated product judgements."""
import json
from pathlib import Path
import sys
import time

from careerlens.product_assessment import build_product_prompt, select_evidence, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
from careerlens.product_jobs import atomic_json
from careerlens.schemas import CareerEvidence, Competency
from careerlens.validation import AssessmentValidationError, validate_assessment


def _one_edit_apart(left: str, right: str) -> bool:
    """True when the strings differ by exactly one insertion/deletion/substitution."""
    if left == right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) == 1
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    i = j = 0
    skipped = False
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
            continue
        if skipped:
            return False
        skipped = True
        j += 1
    return True


def repair_transcription(raw: str, error: AssessmentValidationError, supplied):
    """Repair only an unambiguous one-character evidence-ID transcription error.

    The model sometimes mistypes a supplied identifier (e.g. inserts one digit),
    which otherwise loses an otherwise valid judgement. This is a bounded,
    recorded referential repair: it never changes status, reasoning, gaps, or
    evidence content, and it refuses ambiguous matches. Anything else remains a
    failure.
    """
    if error.code != 'unknown_evidence_reference':
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    ids = payload.get('evidence_ids')
    if not isinstance(ids, list) or not all(isinstance(value, str) for value in ids):
        return None
    allowed = [item.id for item in supplied]
    repaired, changes = [], []
    for identifier in ids:
        if identifier in allowed:
            repaired.append(identifier)
            continue
        matches = [candidate for candidate in allowed if _one_edit_apart(identifier, candidate)]
        if len(matches) != 1:
            return None
        repaired.append(matches[0])
        changes.append({'from': identifier, 'to': matches[0]})
    if not changes or len(changes) > 3:
        return None
    payload['evidence_ids'] = repaired
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':')), changes


def main():
    source, destination = map(Path, sys.argv[1:3])
    payload = json.loads(source.read_text())
    result = payload['initial']
    result['status'] = 'running'
    atomic_json(destination, result)
    # Import lazily; opening the web page never loads MLX or model weights.
    from careerlens.inference import LocalModel, count_tokens, format_chat_prompt
    started = time.monotonic()
    model = LocalModel(Path(payload['model_path']))
    result['timings']['model_load_seconds'] = round(time.monotonic() - started, 3)
    evidence = [CareerEvidence.model_validate(e) for e in payload['evidence']]
    result['measurements'] = []
    for raw_competency in payload['competencies']:
        competency = Competency.model_validate(raw_competency)
        started = time.monotonic()
        prompt = build_product_prompt(competency, evidence, payload['guidance'], payload['examples'][competency.id])
        input_tokens = count_tokens(model.tokenizer, format_chat_prompt(model.tokenizer, prompt))
        result['current_competency'] = competency.id
        atomic_json(destination, result)
        output_tokens = 0
        try:
            if input_tokens > MAX_INPUT_TOKENS:
                result['failures'][competency.id] = 'input_token_limit'
            else:
                raw = model.respond(prompt, max_tokens=MAX_OUTPUT_TOKENS)
                output_tokens = count_tokens(model.tokenizer, raw)
                # Referential integrity is against the statements actually
                # supplied in this prompt, not the full review: an omitted ID
                # must never validate as a cited judgement.
                supplied = select_evidence(competency, evidence)
                try:
                    assessment = validate_assessment(raw, competency, supplied)
                except AssessmentValidationError as error:
                    repaired = repair_transcription(raw, error, supplied)
                    if repaired is None:
                        raise
                    corrected, changes = repaired
                    assessment = validate_assessment(corrected, competency, supplied)
                    result.setdefault('repairs', {})[competency.id] = changes
                result['assessments'].append(assessment.model_dump())
        except AssessmentValidationError as error:
            result['failures'][competency.id] = error.code
        except Exception:
            result['failures'][competency.id] = 'local_inference_error'
        result['completed'] += 1
        result['measurements'].append({'competency_id': competency.id, 'input_tokens': input_tokens, 'output_tokens': output_tokens,
                                       'seconds': round(time.monotonic() - started, 3)})
        atomic_json(destination, result)
    result['status'] = 'finalizing'
    result['current_competency'] = None
    atomic_json(destination, result)


if __name__ == '__main__':
    main()
