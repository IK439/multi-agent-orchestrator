import pytest
from pydantic import ValidationError

from orchestrator.evaluation import EvaluationResult


@pytest.fixture
def evaluation_data() -> dict[str, object]:
    return {
        "approved": True,
        "score": 90,
        "feedback": "Output satisfies the objective.",
    }


def test_valid_evaluation(
    evaluation_data: dict[str, object],
) -> None:
    result = EvaluationResult.model_validate(evaluation_data)

    assert result.approved is True
    assert result.score == 90
    assert result.feedback == "Output satisfies the objective."


@pytest.mark.parametrize("score", [0, 100])
def test_score_boundaries(score: int) -> None:
    result = EvaluationResult(
        approved=True,
        score=score,
        feedback="Evaluation feedback.",
    )

    assert result.score == score


@pytest.mark.parametrize(
    "overrides",
    [
        {"approved": "true"},
        {"approved": 1},
        {"approved": None},
        {"score": -1},
        {"score": 101},
        {"score": True},
        {"score": "90"},
        {"score": 90.5},
        {"feedback": ""},
        {"feedback": "   "},
        {"feedback": "x" * 10_001},
        {"feedback": 123},
        {"unexpected": True},
    ],
)
def test_invalid_evaluation(
    evaluation_data: dict[str, object],
    overrides: dict[str, object],
) -> None:
    evaluation_data.update(overrides)

    with pytest.raises(ValidationError):
        EvaluationResult.model_validate(evaluation_data)


@pytest.mark.parametrize(
    "field",
    ["approved", "score", "feedback"],
)
def test_missing_required_field(
    evaluation_data: dict[str, object],
    field: str,
) -> None:
    del evaluation_data[field]

    with pytest.raises(ValidationError):
        EvaluationResult.model_validate(evaluation_data)


def test_evaluation_is_immutable(
    evaluation_data: dict[str, object],
) -> None:
    result = EvaluationResult.model_validate(evaluation_data)

    with pytest.raises(ValidationError):
        result.approved = False


def test_feedback_whitespace_removed() -> None:
    result = EvaluationResult(
        approved=False,
        score=50,
        feedback="  Improve accuracy.  ",
    )

    assert result.feedback == "Improve accuracy."
