from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator
from schemas.constants import REACTION_CATEGORIES, ReplyMode


class Persona(BaseModel):
    id: str
    big_five: List[float] = Field(
        default=[0.5, 0.5, 0.5, 0.5, 0.5],
        min_length=5,
        max_length=5,
        description="Normalized [O, C, E, A, N] values in [0, 1]",
    )
    card: str = ""
    voice_ref: Optional[str] = None

    @field_validator("big_five")
    @classmethod
    def check_range(cls, v: List[float]) -> List[float]:
        if not all(0.0 <= x <= 1.0 for x in v):
            raise ValueError("All Big Five values must be floats in [0.0, 1.0].")
        return v


class ReactionCard(BaseModel):
    category: str
    intensity: float = Field(..., ge=0.0, le=1.0)
    secondary: Optional[str] = None

    @field_validator("category")
    @classmethod
    def validate_category(cls, v: str) -> str:
        if v not in REACTION_CATEGORIES:
            raise ValueError(f"Invalid category '{v}'. Must be in {REACTION_CATEGORIES}")
        return v

    @field_validator("secondary")
    @classmethod
    def validate_secondary(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in REACTION_CATEGORIES:
            raise ValueError(f"Invalid secondary category '{v}'.")
        return v


class ReplyPlan(BaseModel):
    mode: ReplyMode = ReplyMode.SILENT
    text: str = ""

    @field_validator("text")
    @classmethod
    def validate_silent_text(cls, v: str, info) -> str:
        if info.data.get("mode") == ReplyMode.SILENT and v.strip() != "":
            raise ValueError("Text must be empty when mode is SILENT.")
        return v


class SpeakerAnalysis(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    transcript: str = ""
    wavlm_features: Any = None  # torch.Tensor of shape [T, 768 or 1024]
    text_emotion: Dict[str, float] = Field(default_factory=dict)
    audio_emotion: Dict[str, float] = Field(default_factory=dict)


class ClipWindow(BaseModel):
    clip_id: str
    speaker_id: str
    listener_id: str
    start_s: float
    end_s: float
    reply_mode: Optional[ReplyMode] = None
    persona: Optional[Persona] = None
    persona_source: Optional[Literal["real", "apparent"]] = None
    split: Optional[Literal["train", "val", "test"]] = None