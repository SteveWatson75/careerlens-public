from typing import Literal

from pydantic import Field, model_validator

from careerlens.evidence_review import StrictModel
from careerlens.schemas import Assessment, CareerLevel


class CompetencyReview(StrictModel):
    decision: Literal['approve', 'correct', 'needs_information']
    correction: Assessment | None = None
    note: str = Field(default='', max_length=4000)

    @model_validator(mode='after')
    def check_correction(self):
        if (self.decision == 'correct') != (self.correction is not None):
            raise ValueError('Provide a judgement only when making a correction.')
        return self


class OverallReview(StrictModel):
    level: CareerLevel | None = None
    rationale: str = Field(min_length=1, max_length=4000)

    @model_validator(mode='after')
    def check_rationale(self):
        if not self.rationale.strip():
            raise ValueError('Explain the overall judgement.')
        return self
