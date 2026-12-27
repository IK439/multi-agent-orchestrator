from pydantic import BaseModel, ConfigDict, Field


class EvaluationResult(BaseModel):
    """Represent a structured evaluation of generated output."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    approved: bool

    score: int = Field(ge=0, le=100)

    feedback: str = Field(
        min_length=1,
        max_length=10_000,
    )
