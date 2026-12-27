import pytest
from pydantic import ValidationError

from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.models import AgentRequest, AgentResponse
from orchestrator.exceptions import OrchestrationError
from orchestrator.models import AgentRole, TaskDefinition
from orchestrator.results import TokenUsage


@pytest.fixture
def task() -> TaskDefinition:
    return TaskDefinition(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        description="Extract relevant facts.",
    )


@pytest.fixture
def definition_data() -> dict[str, object]:
    return {
        "role": AgentRole.RESEARCHER,
        "instructions": "Extract relevant evidence.",
        "provider": "openai",
        "model": "test-model",
        "max_output_tokens": 1024,
    }


@pytest.fixture
def response_data() -> dict[str, object]:
    return {
        "content": "Research findings.",
        "usage": TokenUsage(input_tokens=100, output_tokens=50),
        "provider": "openai",
        "model": "test-model",
    }


def test_agent_request_defaults(task: TaskDefinition) -> None:
    request = AgentRequest(task=task, objective="Research the subject.")

    assert request.task == task
    assert request.evidence == ()
    assert request.dependency_outputs == ()


def test_agent_request_with_context(task: TaskDefinition) -> None:
    request = AgentRequest(
        task=task,
        objective="Research the subject.",
        evidence=("Evidence A", "Evidence B"),
        dependency_outputs=("Previous result",),
    )

    assert request.evidence == ("Evidence A", "Evidence B")
    assert request.dependency_outputs == ("Previous result",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"objective": ""},
        {"objective": "x" * 10_001},
        {"objective": 123},
        {"evidence": ("x",) * 21},
        {"evidence": ["Evidence"]},
        {"evidence": (123,)},
        {"dependency_outputs": ("x",) * 51},
        {"dependency_outputs": ["Result"]},
        {"dependency_outputs": (123,)},
        {"task": None},
        {"unexpected": True},
    ],
)
def test_agent_request_rejects_invalid_data(
    task: TaskDefinition,
    overrides: dict[str, object],
) -> None:
    data: dict[str, object] = {
        "task": task,
        "objective": "Research the subject.",
    }

    data.update(overrides)

    with pytest.raises(ValidationError):
        AgentRequest.model_validate(data)


def test_agent_request_is_immutable(task: TaskDefinition) -> None:
    request = AgentRequest(task=task, objective="Research the subject.")

    with pytest.raises(ValidationError):
        request.objective = "Changed objective"


def test_agent_response_valid(
    response_data: dict[str, object],
) -> None:
    response = AgentResponse.model_validate(response_data)

    assert response.content == "Research findings."
    assert response.usage.total_tokens == 150
    assert response.provider == "openai"
    assert response.model == "test-model"


@pytest.mark.parametrize(
    "overrides",
    [
        {"content": ""},
        {"content": "x" * 100_001},
        {"content": 123},
        {"provider": ""},
        {"provider": "x" * 101},
        {"model": ""},
        {"model": "x" * 201},
        {"usage": None},
        {"unexpected": True},
    ],
)
def test_agent_response_rejects_invalid_data(
    response_data: dict[str, object],
    overrides: dict[str, object],
) -> None:
    response_data.update(overrides)

    with pytest.raises(ValidationError):
        AgentResponse.model_validate(response_data)


def test_agent_response_is_immutable(
    response_data: dict[str, object],
) -> None:
    response = AgentResponse.model_validate(response_data)

    with pytest.raises(ValidationError):
        response.content = "Changed content"


def test_agent_definition_valid(
    definition_data: dict[str, object],
) -> None:
    definition = AgentDefinition.model_validate(definition_data)

    assert definition.role == AgentRole.RESEARCHER
    assert definition.provider == "openai"
    assert definition.model == "test-model"
    assert definition.max_output_tokens == 1024


def test_agent_definition_strips_whitespace(
    definition_data: dict[str, object],
) -> None:
    definition_data["provider"] = " openai "
    definition_data["model"] = " test-model "
    definition_data["instructions"] = " Extract evidence. "

    definition = AgentDefinition.model_validate(definition_data)

    assert definition.provider == "openai"
    assert definition.model == "test-model"
    assert definition.instructions == "Extract evidence."


@pytest.mark.parametrize(
    "overrides",
    [
        {"role": "unknown"},
        {"role": "researcher"},
        {"instructions": ""},
        {"instructions": "   "},
        {"instructions": "x" * 20_001},
        {"provider": ""},
        {"provider": "x" * 101},
        {"model": ""},
        {"model": "x" * 201},
        {"max_output_tokens": 0},
        {"max_output_tokens": 32_769},
        {"max_output_tokens": "1024"},
        {"max_output_tokens": True},
        {"unexpected": True},
    ],
)
def test_agent_definition_rejects_invalid_data(
    definition_data: dict[str, object],
    overrides: dict[str, object],
) -> None:
    definition_data.update(overrides)

    with pytest.raises(ValidationError):
        AgentDefinition.model_validate(definition_data)


@pytest.mark.parametrize("limit", [1, 32_768])
def test_agent_definition_accepts_token_boundaries(
    definition_data: dict[str, object],
    limit: int,
) -> None:
    definition_data["max_output_tokens"] = limit

    definition = AgentDefinition.model_validate(definition_data)

    assert definition.max_output_tokens == limit


def test_agent_definition_is_immutable(
    definition_data: dict[str, object],
) -> None:
    definition = AgentDefinition.model_validate(definition_data)

    with pytest.raises(ValidationError):
        definition.provider = "anthropic"


@pytest.mark.parametrize(
    "context,error_message",
    [
        (
            {"evidence": ("x" * 20_001,)},
            r"Evidence item exceeds the permitted size\.",
        ),
        (
            {"dependency_outputs": ("x" * 100_001,)},
            r"Dependency output exceeds the permitted size\.",
        ),
        (
            {"evidence": ("x" * 20_000,) * 4},
            r"Combined context exceeds the permitted size\.",
        ),
        (
            {"dependency_outputs": ("x" * 80_000,)},
            r"Combined context exceeds the permitted size\.",
        ),
        (
            {
                "evidence": ("x" * 20_000,),
                "dependency_outputs": ("x" * 60_000,),
            },
            r"Combined context exceeds the permitted size\.",
        ),
    ],
)
def test_agent_request_rejects_oversized_context(
    task: TaskDefinition,
    context: dict[str, object],
    error_message: str,
) -> None:
    data: dict[str, object] = {
        "task": task,
        "objective": "Research.",
    }

    data.update(context)

    with pytest.raises(
        OrchestrationError,
        match=error_message,
    ):
        AgentRequest.model_validate(data)


def test_agent_request_accepts_combined_context_boundary(
    task: TaskDefinition,
) -> None:
    objective = "Research."
    remaining = 80_000 - len(objective) - len(task.description)

    request = AgentRequest(
        task=task,
        objective=objective,
        dependency_outputs=("x" * remaining,),
    )

    assert len(request.dependency_outputs[0]) == remaining
