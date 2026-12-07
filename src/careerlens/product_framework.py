"""Versioned product frameworks, separate from frozen research configuration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from careerlens.framework import load_competencies
from careerlens.schemas import Assessment, CareerLevel, Competency

PILLARS = ('Delivery', 'People', 'Value')


class FrameworkDefinition(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(pattern=r'^[a-z0-9][a-z0-9-]{0,63}$')
    name: str = Field(min_length=1, max_length=160)
    version: str = Field(min_length=1, max_length=80)
    synthetic: bool
    levels: list[CareerLevel] = Field(min_length=1, max_length=7)
    level_names: dict[CareerLevel, str]
    policy: Literal['cumulative_all_pillars_v1', 'human_calibration']
    # A locally supplied framework may carry substantial guidance (foundation,
    # promotion and level context). The bound still prevents an unbounded
    # framework file from being loaded; the product prompt separately enforces
    # its own 6,000-token input limit.
    guidance: str = Field(min_length=1, max_length=20_000)
    sufficiency_examples: dict[str, str]


class ProductFramework:
    def __init__(self, directory: Path):
        self._initialize(
            FrameworkDefinition.model_validate_json((directory / 'framework.json').read_text()),
            load_competencies(directory / 'competencies.json'),
        )

    def _initialize(self, definition: FrameworkDefinition, competencies: list[Competency]):
        self.definition = definition
        self.competencies = competencies
        levels = definition.levels
        if len(set(levels)) != len(levels) or levels != sorted(levels):
            raise ValueError('Framework levels must be unique and ascending.')
        if set(definition.level_names) != set(levels):
            raise ValueError('Every framework level needs a name.')
        if not self.competencies or len(self.competencies) > 150:
            raise ValueError('A product framework must contain 1–150 competencies.')
        for competency in self.competencies:
            if competency.level not in levels or competency.track not in ('TECH', 'ALL'):
                raise ValueError('Product competencies must use declared levels and the Technology track.')
        ids = {c.id for c in self.competencies}
        if set(definition.sufficiency_examples) != ids:
            raise ValueError('Every competency needs a sufficiency example.')
        if definition.policy == 'cumulative_all_pillars_v1':
            if not definition.synthetic:
                raise ValueError('Demonstration aggregation rules may only be used with a synthetic framework.')
            for level in levels:
                if {c.pillar for c in self.competencies if c.level == level} != set(PILLARS):
                    raise ValueError('Cumulative rules require all three pillars at every declared level.')
        canonical = json.dumps({'definition': definition.model_dump(), 'competencies': [c.model_dump() for c in self.competencies]}, sort_keys=True)
        self.fingerprint = hashlib.sha256(canonical.encode()).hexdigest()

    def summary(self):
        return {**self.definition.model_dump(), 'fingerprint': self.fingerprint,
                'competencies': [c.model_dump() for c in self.competencies], 'total_competencies': len(self.competencies)}


class FrameworkRegistry:
    """Only startup-registered local paths are readable; API callers supply IDs."""
    def __init__(self, extra_directories: tuple[Path, ...] = ()):
        bundled = Path(__file__).parent / 'demo'
        self.frameworks = {}
        for directory in (bundled, *extra_directories):
            framework = ProductFramework(directory)
            if framework.definition.id in self.frameworks:
                raise ValueError('Duplicate registered framework identity.')
            self.frameworks[framework.definition.id] = framework

    def get(self, identifier: str) -> ProductFramework:
        if identifier not in self.frameworks:
            raise FileNotFoundError('Framework not found')
        return self.frameworks[identifier]


def recommend(framework: ProductFramework, assessments: list[Assessment], *, selected_ids: list[str] | None = None,
              failures: dict[str, str] | None = None) -> dict:
    """Apply explicit rules; missing, failed and ambiguous results never pass gates."""
    competencies = framework.competencies
    by_id = {c.id: c for c in competencies}
    selected = list(by_id) if selected_ids is None else selected_ids
    failures = failures or {}
    result = {a.competency_id: a for a in assessments}
    if len(set(selected)) != len(selected) or not set(selected) <= set(by_id):
        raise ValueError('Selected competencies must be unique framework IDs.')
    if len(result) != len(assessments) or not set(result) <= set(selected) or not set(failures) <= set(selected) or set(result) & set(failures):
        raise ValueError('Assessment coverage is inconsistent.')
    states = {c.id: result[c.id].status if c.id in result else 'failed' if c.id in failures else 'unassessed' for c in competencies}
    # Even a supported label cannot clear a requirement with explicit unresolved gaps.
    def clears(c: Competency):
        assessment = result.get(c.id)
        return assessment is not None and assessment.status == 'supported' and bool(assessment.evidence_ids) and not assessment.missing_evidence

    definition = framework.definition
    def highest(pillar=None):
        found = None
        for level in definition.levels:
            required = [c for c in competencies if c.level == level and (pillar is None or c.pillar == pillar)]
            if not required or not all(clears(c) for c in required):
                break
            found = level
        return found

    has_rules = definition.policy == 'cumulative_all_pillars_v1'
    level = highest() if has_rules else None
    gaps = [{'competency_id': c.id, 'level': c.level, 'pillar': c.pillar, 'status': states[c.id],
             'requirement': c.requirement,
             'questions': result[c.id].missing_evidence if c.id in result else ['This requirement has not been successfully assessed.']}
            for c in competencies if not clears(c)]
    supported = [c for c in competencies if clears(c)]
    return {
        'framework_id': definition.id, 'framework_version': definition.version, 'framework_fingerprint': framework.fingerprint,
        'policy': definition.policy, 'indicative_level': level, 'level_name': definition.level_names.get(level) if level else None,
        'human_calibration_required': True,
        'reason': ('All required competencies across Delivery, People and Value are supported through ' + level + '.' if level else
                   'No level can be established under the cumulative rules from the currently assessed evidence.' if has_rules else
                   'This framework has no registered aggregation rules. Human calibration is required.'),
        'coverage': {'total': len(competencies), 'selected': len(selected), 'assessed': len(result), 'failed': len(failures),
                     'unassessed': len(competencies) - len(result) - len(failures),
                     'supported': sum(a.status == 'supported' for a in assessments),
                     'partially_supported': sum(a.status == 'partially_supported' for a in assessments),
                     'insufficient_evidence': sum(a.status == 'insufficient_evidence' for a in assessments)},
        'selected_ids': selected, 'failed_ids': list(failures),
        'unassessed_ids': [c.id for c in competencies if states[c.id] == 'unassessed'],
        'pillars': {pillar: {'indicative_level': highest(pillar) if has_rules else None,
                            'supported': [c.id for c in supported if c.pillar == pillar],
                            'unresolved': [g['competency_id'] for g in gaps if g['pillar'] == pillar]} for pillar in PILLARS},
        'supporting_evidence_ids': sorted({eid for c in supported for eid in result[c.id].evidence_ids}),
        'emerging_higher_level_competencies': [c.id for c in supported if level is None or c.level > level],
        'gaps': gaps,
        'limitations': ['Synthetic demonstration rules are illustrative, not an official employer promotion policy.' if definition.synthetic else 'Private framework; no invented aggregation rules are applied.',
                       'Insufficient or missing evidence does not establish insufficient ability.',
                       'Local model judgements require human review. This tool supports development conversations, not automated employment decisions.'],
    }
