from pydantic import BaseModel, Field
from typing import Literal, Optional

# ======================
# Structured Output Models
# ======================

class TranslationResult(BaseModel):
    original_text: str = Field(..., description="Original English text")
    translated_text: str = Field(..., description="Translated Marathi text")
    confidence: Optional[str] = Field(None, description="Confidence level of translation")


class MathResult(BaseModel):
    problem: str = Field(..., description="Original math problem")
    steps: list[str] = Field(..., description="Step-by-step solution")
    final_answer: str = Field(..., description="Final answer")
    explanation: Optional[str] = Field(None, description="Short explanation of the approach")


class CoordinatorDecision(BaseModel):
    intent: Literal["translation", "math", "unknown"] = Field(
        ..., description="Detected intent of the user query"
    )
    reasoning: str = Field(..., description="Why this intent was chosen")
    response: Optional[str] = Field(
        None, description="Direct response if intent is unknown"
    )

