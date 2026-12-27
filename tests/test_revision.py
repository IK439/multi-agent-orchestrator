import json
from unittest.mock import AsyncMock, Mock

import pytest

from orchestrator.config import Settings
from orchestrator.exceptions import PermanentProviderError
from orchestrator.executor import TaskExecutor
from orchestrator.models import AgentRole, TaskStatus
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TaskResult, TokenUsage
from orchestrator.revision import RevisionService


def make_service(
    max_revisions: int = 2,
) -> tuple[RevisionService, AsyncMock]:
    executor = Mock(spec=TaskExecutor)
    execution_mock = AsyncMock()
    executor.execute = execution_mock

    service = RevisionService(
        executor,
        Settings(max_revisions=max_revisions),
    )

    return service, execution_mock


def make_request() -> OrchestrationRequest:
    return OrchestrationRequest(
        objective="Analyse supplied evidence.",
        evidence=("Evidence A",),
    )


def make_result(
    role: AgentRole,
    output: str | None,
    task_id: str = "test-task",
) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        role=role,
        status=TaskStatus.COMPLETED,
        output=output,
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=50,
        ),
        duration_seconds=0.1,
        attempts=1,
    )


def make_evaluation(
    approved: bool,
    feedback: str = "Improve accuracy.",
) -> TaskResult:
    return make_result(
        AgentRole.CRITIC,
        json.dumps(
            {
                "approved": approved,
                "score": 90 if approved else 50,
                "feedback": feedback,
            }
        ),
    )


def make_revision(
    output: str = "Improved answer.",
) -> TaskResult:
    return make_result(AgentRole.WRITER, output)


@pytest.mark.asyncio
async def test_evaluate_valid_output() -> None:
    service, execution = make_service()
    expected = make_evaluation(True)
    execution.return_value = expected

    evaluation, result = await service.evaluate(
        make_request(),
        "Original answer.",
        0,
    )

    assert evaluation is not None
    assert evaluation.approved is True
    assert evaluation.score == 90
    assert result == expected


@pytest.mark.asyncio
async def test_evaluation_request_context() -> None:
    service, execution = make_service()
    execution.return_value = make_evaluation(True)

    request = make_request()

    await service.evaluate(request, "Original answer.", 2)

    supplied = execution.call_args.kwargs

    assert supplied["task"].task_id == "evaluation-2"
    assert supplied["task"].role == AgentRole.CRITIC
    assert supplied["request"] == request
    assert supplied["dependency_outputs"] == ("Original answer.",)


@pytest.mark.asyncio
async def test_missing_evaluation_output() -> None:
    service, execution = make_service()

    expected = make_result(AgentRole.CRITIC, None)
    execution.return_value = expected

    evaluation, result = await service.evaluate(
        make_request(),
        "Original answer.",
        0,
    )

    assert evaluation is None
    assert result == expected


@pytest.mark.parametrize(
    "output",
    [
        "Invalid JSON",
        "{}",
        '{"approved": true, "score": 101, "feedback": "Invalid"}',
        '{"approved": "true", "score": 90, "feedback": "Invalid"}',
    ],
)
@pytest.mark.asyncio
async def test_invalid_evaluation_output(output: str) -> None:
    service, execution = make_service()

    expected = make_result(AgentRole.CRITIC, output)
    execution.return_value = expected

    evaluation, result = await service.evaluate(
        make_request(),
        "Original answer.",
        0,
    )

    assert evaluation is None
    assert result == expected


@pytest.mark.asyncio
async def test_immediate_approval() -> None:
    service, execution = make_service()
    evaluation = make_evaluation(True)
    execution.return_value = evaluation

    output, results, approved = await service.improve(
        make_request(),
        "Original answer.",
    )

    assert output == "Original answer."
    assert results == (evaluation,)
    assert approved is True
    execution.assert_awaited_once()


@pytest.mark.asyncio
async def test_approval_after_revision() -> None:
    service, execution = make_service()

    rejection = make_evaluation(False)
    revision = make_revision()
    approval = make_evaluation(True)

    execution.side_effect = [
        rejection,
        revision,
        approval,
    ]

    output, results, approved = await service.improve(
        make_request(),
        "Original answer.",
    )

    assert output == "Improved answer."
    assert results == (rejection, revision, approval)
    assert approved is True
    assert execution.await_count == 3


@pytest.mark.asyncio
async def test_revision_receives_feedback() -> None:
    service, execution = make_service()

    execution.side_effect = [
        make_evaluation(False, "Correct unsupported claims."),
        make_revision(),
        make_evaluation(True),
    ]

    request = make_request()

    await service.improve(request, "Original answer.")

    supplied = execution.await_args_list[1].kwargs

    assert supplied["task"].task_id == "revision-1"
    assert supplied["task"].role == AgentRole.WRITER
    assert supplied["request"] == request

    assert supplied["dependency_outputs"] == (
        "Original answer.",
        "Correct unsupported claims.",
    )


@pytest.mark.asyncio
async def test_critic_receives_revised_output() -> None:
    service, execution = make_service()

    execution.side_effect = [
        make_evaluation(False),
        make_revision("Revised answer."),
        make_evaluation(True),
    ]

    await service.improve(
        make_request(),
        "Original answer.",
    )

    supplied = execution.await_args_list[2].kwargs

    assert supplied["dependency_outputs"] == ("Revised answer.",)


@pytest.mark.parametrize("limit", [0, 1, 2, 5])
@pytest.mark.asyncio
async def test_revision_limit(limit: int) -> None:
    service, execution = make_service(limit)

    responses: list[TaskResult] = []

    for iteration in range(limit):
        responses.append(make_evaluation(False))
        responses.append(make_revision(f"Revision {iteration + 1}."))

    responses.append(make_evaluation(False))
    execution.side_effect = responses

    output, results, approved = await service.improve(
        make_request(),
        "Original answer.",
    )

    expected = f"Revision {limit}." if limit else "Original answer."

    assert output == expected
    assert approved is False
    assert results == tuple(responses)
    assert execution.await_count == limit * 2 + 1


@pytest.mark.asyncio
async def test_approval_on_final_revision() -> None:
    service, execution = make_service(1)

    execution.side_effect = [
        make_evaluation(False),
        make_revision(),
        make_evaluation(True),
    ]

    output, _, approved = await service.improve(
        make_request(),
        "Original answer.",
    )

    assert output == "Improved answer."
    assert approved is True
    assert execution.await_count == 3


@pytest.mark.asyncio
async def test_missing_revision_output() -> None:
    service, execution = make_service()

    rejection = make_evaluation(False)
    revision = make_result(AgentRole.WRITER, None)

    execution.side_effect = [rejection, revision]

    output, results, approved = await service.improve(
        make_request(),
        "Original answer.",
    )

    assert output == "Original answer."
    assert results == (rejection, revision)
    assert approved is False
    assert execution.await_count == 2


@pytest.mark.asyncio
async def test_invalid_evaluation_prevents_revision() -> None:
    service, execution = make_service()

    invalid = make_result(AgentRole.CRITIC, "Invalid JSON")
    execution.return_value = invalid

    output, results, approved = await service.improve(
        make_request(),
        "Original answer.",
    )

    assert output == "Original answer."
    assert results == (invalid,)
    assert approved is False

    execution.assert_awaited_once()


@pytest.mark.asyncio
async def test_evaluation_provider_failure_propagates() -> None:
    service, execution = make_service()

    execution.side_effect = PermanentProviderError("Provider unavailable.")

    with pytest.raises(PermanentProviderError):
        await service.improve(
            make_request(),
            "Original answer.",
        )

    execution.assert_awaited_once()


@pytest.mark.asyncio
async def test_revision_provider_failure_propagates() -> None:
    service, execution = make_service()

    execution.side_effect = [
        make_evaluation(False),
        PermanentProviderError("Provider unavailable."),
    ]

    with pytest.raises(PermanentProviderError):
        await service.improve(
            make_request(),
            "Original answer.",
        )

    assert execution.await_count == 2


@pytest.mark.asyncio
async def test_failed_critic_preserves_latest_revision() -> None:
    service, execution = make_service()

    rejection = make_evaluation(False)
    revision = make_revision("Latest answer.")

    failure = TaskResult(
        task_id="evaluation-1",
        role=AgentRole.CRITIC,
        status=TaskStatus.FAILED,
        error="Task execution failed.",
        duration_seconds=0.1,
        attempts=1,
    )

    execution.side_effect = [rejection, revision, failure]

    collected: list[TaskResult] = []

    output, results, approved = await service.improve(
        make_request(),
        "Original answer.",
        collected,
    )

    assert output == "Latest answer."
    assert results == (rejection, revision, failure)
    assert collected == list(results)
    assert approved is False


@pytest.mark.asyncio
async def test_failed_writer_preserves_previous_output() -> None:
    service, execution = make_service()

    rejection = make_evaluation(False)

    failure = TaskResult(
        task_id="revision-1",
        role=AgentRole.WRITER,
        status=TaskStatus.FAILED,
        error="Task execution failed.",
        duration_seconds=0.1,
        attempts=1,
    )

    execution.side_effect = [rejection, failure]

    output, results, approved = await service.improve(
        make_request(),
        "Original answer.",
    )

    assert output == "Original answer."
    assert results == (rejection, failure)
    assert approved is False
