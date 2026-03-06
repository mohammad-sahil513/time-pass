"""
Demo Pipeline — Pydantic v2 Models.

All data types for the 6-stage demo ingestion pipeline.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Enums ─────────────────────────────────────────────────────────

class FileFormat(str, Enum):
    JSON = "json"
    DOCX = "docx"
    PDF = "pdf"
    IMAGE = "image"
    UNKNOWN = "unknown"


class ImageType(str, Enum):
    FLOWCHART = "flowchart"
    SCREENSHOT = "screenshot"
    ARCHITECTURE_DIAGRAM = "architecture_diagram"
    SEQUENCE_DIAGRAM = "sequence_diagram"
    TABLE_IMAGE = "table_image"
    LOGO = "logo"
    OTHER = "other"
    UNKNOWN = "unknown"


IMAGES_ALLOWED_FOR_LLM: frozenset[ImageType] = frozenset({
    ImageType.FLOWCHART,
    ImageType.ARCHITECTURE_DIAGRAM,
    ImageType.SEQUENCE_DIAGRAM,
})


def can_send_to_llm(image_type: ImageType) -> bool:
    return image_type in IMAGES_ALLOWED_FOR_LLM


class PIIType(str, Enum):
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    PERSON = "PERSON"
    IP_ADDRESS = "IP_ADDRESS"
    CREDIT_CARD = "CREDIT_CARD"
    SSN = "SSN"
    URL = "URL"
    ADDRESS = "ADDRESS"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    OTHER = "OTHER"


# ── Image Metadata ────────────────────────────────────────────────

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def height(self) -> float:
        return abs(self.y2 - self.y1)


class ImageMeta(BaseModel):
    image_id: str = Field(default_factory=lambda: f"IMG-{uuid.uuid4().hex[:6].upper()}")
    page_number: int
    bbox: Optional[BoundingBox] = None
    caption: Optional[str] = None
    surrounding_text: str = ""
    width_px: Optional[int] = None
    height_px: Optional[int] = None
    mime_type: str = "image/png"
    placeholder: str = ""
    image_type: ImageType = ImageType.UNKNOWN
    image_type_confidence: float = 0.0
    flowchart_description: Optional[str] = None

    def build_placeholder(self) -> str:
        parts = [f"page={self.page_number}"]
        if self.bbox:
            parts.append(
                f"bbox=({self.bbox.x1:.0f},{self.bbox.y1:.0f},"
                f"{self.bbox.x2:.0f},{self.bbox.y2:.0f})"
            )
        if self.caption:
            parts.append(f'caption="{self.caption}"')
        self.placeholder = f"[{self.image_id}: {', '.join(parts)}]"
        return self.placeholder


# ── PII Models ────────────────────────────────────────────────────

class PIIEntity(BaseModel):
    entity_type: PIIType
    original_text: str
    start: int = 0
    end: int = 0
    replacement: str


class PIIMaskingResult(BaseModel):
    masked_markdown: str
    entities_found: list[PIIEntity] = Field(default_factory=list)
    entity_count: int = 0
    entity_type_counts: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def compute_counts(self) -> "PIIMaskingResult":
        self.entity_count = len(self.entities_found)
        counts: dict[str, int] = {}
        for e in self.entities_found:
            counts[e.entity_type.value] = counts.get(e.entity_type.value, 0) + 1
        self.entity_type_counts = counts
        return self


# ── Doc Intelligence Result ───────────────────────────────────────

class DocIntelligenceResult(BaseModel):
    markdown: str
    images: list[ImageMeta] = Field(default_factory=list)
    page_count: int = 0
    tables_found: int = 0
    links_found: int = 0
    headers: list[str] = Field(default_factory=list)
    footers: list[str] = Field(default_factory=list)
    raw_markdown: str = ""


# ── Classification Results ────────────────────────────────────────

class ImageClassificationResult(BaseModel):
    image_id: str
    image_type: ImageType
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    reasoning: str = ""


class FlowchartDescriptionResult(BaseModel):
    image_id: str
    description: str = ""
    actors_found: list[str] = Field(default_factory=list)
    steps_found: list[str] = Field(default_factory=list)
    decisions_found: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


# ── ProcessModel (core output) ────────────────────────────────────

class Step(BaseModel):
    step_id: str
    sequence: int = Field(ge=1)
    name: str
    description: str = ""
    actor_id: str = ""
    is_decision_node: bool = False
    business_rule_ids: list[str] = Field(default_factory=list)
    exception_flow_ids: list[str] = Field(default_factory=list)
    system_involved: Optional[str] = None
    input_data: Optional[str] = None
    output_data: Optional[str] = None


class Actor(BaseModel):
    actor_id: str
    name: str
    role: str = "user"
    step_ids: list[str] = Field(default_factory=list)


class BusinessRule(BaseModel):
    rule_id: str
    name: str
    condition: str
    true_branch_step_id: Optional[str] = None
    false_branch_step_id: Optional[str] = None
    referenced_step_ids: list[str] = Field(default_factory=list)


class ExceptionFlow(BaseModel):
    exception_id: str
    name: str
    trigger_step_id: str
    description: str = ""
    resolution_steps: list[str] = Field(default_factory=list)


class ProcessModel(BaseModel):
    process_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    process_name: str
    description: str = ""
    steps: list[Step] = Field(min_length=1)
    actors: list[Actor] = Field(min_length=1)
    business_rules: list[BusinessRule] = Field(default_factory=list)
    exception_flows: list[ExceptionFlow] = Field(default_factory=list)
    extraction_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    source_file: str = ""
    extracted_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @field_validator("steps")
    @classmethod
    def validate_unique_step_ids(cls, v: list[Step]) -> list[Step]:
        ids = [s.step_id for s in v]
        if len(ids) != len(set(ids)):
            dupes = [x for x in ids if ids.count(x) > 1]
            raise ValueError(f"Duplicate step_id(s): {set(dupes)}")
        return v

    @field_validator("steps")
    @classmethod
    def validate_contiguous_sequences(cls, v: list[Step]) -> list[Step]:
        seqs = sorted(s.sequence for s in v)
        expected = list(range(1, len(v) + 1))
        if seqs != expected:
            raise ValueError(f"Step sequences must be contiguous 1..N, got {seqs}")
        return v

    def get_step(self, step_id: str) -> Optional[Step]:
        return next((s for s in self.steps if s.step_id == step_id), None)

    def get_actor(self, actor_id: str) -> Optional[Actor]:
        return next((a for a in self.actors if a.actor_id == actor_id), None)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def rule_count(self) -> int:
        return len(self.business_rules)

    @property
    def actor_count(self) -> int:
        return len(self.actors)

    @property
    def decision_steps(self) -> list[Step]:
        return [s for s in self.steps if s.is_decision_node]


# ── Pipeline Result ───────────────────────────────────────────────

class PipelineResult(BaseModel):
    process_model: ProcessModel
    source_file: str
    file_format: FileFormat
    is_json_fast_path: bool = False
    pii_entities_detected: int = 0
    images_total: int = 0
    flowcharts_found: int = 0
    screenshots_blocked: int = 0
    total_llm_calls: int = 0
    duration_seconds: float = 0.0
