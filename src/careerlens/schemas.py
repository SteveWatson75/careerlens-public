
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


Track = Literal["PPM", "PD", "TECH", "ALL"]
CareerLevel = Literal["L0", "L1", "L2", "L3", "L4", "L5", "L6"]
Pillar = Literal["Delivery", "People", "Value"]
AssessmentStatus = Literal[
    "supported",
    "partially_supported",
    "insufficient_evidence",
]


class CareerEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    organisation: str
    situation: str
    action: str = Field(min_length=1)
    outcome: str | None = None
    source: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


class Competency(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    track: Track
    level: CareerLevel
    pillar: Pillar
    requirement: str = Field(min_length=1)
    source_page: int = Field(ge=1)


class FrameworkContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: Literal[
        "foundation",
        "development_and_promotion",
        "dimension_weighting",
        "coaching_responsibilities",
        "development_responsibilities",
        "readiness_and_consistency",
        "capability_description",
        "career_path",
        "level_persona",
        "principal_expectations",
        "principal_other_priorities",
        "assessment_guidance",
    ]
    section: str = Field(min_length=1)
    requirement: str = Field(min_length=1)
    source_page: int = Field(ge=1)
    level: CareerLevel | None = None
    pillar: Literal["Delivery", "People", "Value", "Foundation"] | None = None
    track: Track | None = None
    review_reason: str = Field(min_length=1)
    status: Literal["manual_review"]


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    competency_id: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    status: AssessmentStatus
    reasoning: str = Field(min_length=1)
    missing_evidence: list[str] = Field(default_factory=list)
