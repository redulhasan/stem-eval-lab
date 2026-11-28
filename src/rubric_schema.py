"""Strict Pydantic v2 schemas for LLM-as-a-Judge rubric scoring.

Structured outputs are the contract between the judge model and the
calibration pipeline. Schema validation enforces shape and bounds, not scoring correctness or stability.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class FailureType(str, Enum):
    NONE = "none"
    FACTUAL_ERROR = "factual_error"
    REASONING_ERROR = "reasoning_error"
    UNIT_ERROR = "unit_error"
    TRANSLATION_ERROR = "translation_error"
    LOGIC_REVERSAL = "logic_reversal"
    OTHER = "other"


class RubricScore(BaseModel):
    """One validated judge verdict for a single candidate response."""

    factual_accuracy: int = Field(..., strict=True, ge=1, le=5)
    reasoning_validity: int = Field(..., strict=True, ge=1, le=5)
    bilingual_clarity: int = Field(..., strict=True, ge=1, le=5)
    hallucination_detected: bool = Field(..., strict=True)
    failure_type: FailureType = FailureType.NONE
    concise_justification: str = Field(..., min_length=1, max_length=500)

    @property
    def overall_score(self) -> int:
        """Round the three rubric dimensions to a single 1-5 score."""
        return round(
            (self.factual_accuracy + self.reasoning_validity + self.bilingual_clarity) / 3
        )


class EvalConfig(BaseModel):
    """Runtime configuration for a judge run (values come from the environment)."""

    judge_model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_retries: int = Field(default=3, ge=1, le=10)
    timeout_seconds: float = Field(default=60.0, gt=0)
