from typing import cast

from pydantic import ValidationError

from orchestrator.agents.registry import AgentRegistry
from orchestrator.config import Settings
from orchestrator.exceptions import InvalidAgentOutputError
from orchestrator.executor import TaskExecutor
from orchestrator.graph import DependencyGraph
from orchestrator.models import AgentRole, TaskDefinition, TaskStatus
from orchestrator.plans import ExecutionPlan, PlanProposal
from orchestrator.requests import OrchestrationRequest
from orchestrator.routing import ExecutionStrategy, RoutingDecision
from orchestrator.structured import normalise_json_output

ALLOWED_TASK_ROLES = frozenset(
    {
        AgentRole.RESEARCHER,
        AgentRole.ANALYST,
        AgentRole.WRITER,
    }
)


class PlanningService:
    """Coordinate routing and execution plan construction."""

    def __init__(
        self,
        agents: AgentRegistry,
        settings: Settings,
    ) -> None:
        self._executor = TaskExecutor(agents, settings)
        self._settings = settings

    async def route(
        self,
        request: OrchestrationRequest,
    ) -> RoutingDecision:
        """Determine the appropriate execution strategy."""

        result = await self._executor.execute(
            task=TaskDefinition(
                task_id="routing",
                role=AgentRole.ROUTER,
                description="Determine the execution strategy.",
            ),
            request=request,
        )

        if result.status != TaskStatus.COMPLETED or result.output is None:
            raise InvalidAgentOutputError("Routing task failed.")

        try:
            decision = RoutingDecision.model_validate_json(normalise_json_output(result.output))
        except ValidationError as exc:
            raise InvalidAgentOutputError("Router returned an invalid routing decision.") from exc

        self._validate_routing_decision(decision)

        return decision

    def _validate_routing_decision(
        self,
        decision: RoutingDecision,
    ) -> None:
        """Enforce strategy-specific routing constraints."""
        if decision.strategy == ExecutionStrategy.DIRECT:
            if decision.selected_role not in ALLOWED_TASK_ROLES:
                raise InvalidAgentOutputError(
                    "Direct execution requires an allowed specialist role."
                )
        elif decision.selected_role is not None:
            raise InvalidAgentOutputError("Non-direct execution cannot specify a specialist role.")

    async def create_plan(
        self,
        request: OrchestrationRequest,
        decision: RoutingDecision,
    ) -> ExecutionPlan:
        """Construct an execution plan for the selected strategy."""
        self._validate_routing_decision(decision)

        if decision.strategy == ExecutionStrategy.DIRECT:
            role = cast(AgentRole, decision.selected_role)

            return ExecutionPlan(
                objective=request.objective,
                tasks=(
                    TaskDefinition(
                        task_id="direct",
                        role=role,
                        description=request.objective,
                    ),
                ),
            )

        result = await self._executor.execute(
            task=TaskDefinition(
                task_id="planning",
                role=AgentRole.PLANNER,
                description=(
                    f"Construct an execution plan using the {decision.strategy.value} strategy."
                ),
            ),
            request=request,
        )

        if result.status != TaskStatus.COMPLETED or result.output is None:
            raise InvalidAgentOutputError("Planning task failed.")

        try:
            proposal = PlanProposal.model_validate_json(normalise_json_output(result.output))
        except ValidationError as exc:
            raise InvalidAgentOutputError("Planner returned an invalid plan proposal.") from exc

        if len(proposal.tasks) > self._settings.max_tasks:
            raise InvalidAgentOutputError("Proposed plan exceeds the permitted task count.")

        for task in proposal.tasks:
            if task.role not in ALLOWED_TASK_ROLES:
                raise InvalidAgentOutputError("Proposed plan contains a prohibited agent role.")

            if task.task_id.startswith(("evaluation-", "revision-")):
                raise InvalidAgentOutputError("Proposed plan uses a reserved task identifier.")

        plan = ExecutionPlan(
            objective=request.objective,
            tasks=proposal.tasks,
        )

        graph = DependencyGraph(plan)
        self._validate_strategy(decision.strategy, graph)
        return plan

    def _validate_strategy(
        self,
        strategy: ExecutionStrategy,
        graph: DependencyGraph,
    ) -> None:
        """Validate execution topology against the selected strategy."""

        order = graph.execution_order()

        terminal_tasks = [task_id for task_id in order if not graph.dependents(task_id)]

        # Require one terminal task to consolidate the execution output.
        if len(terminal_tasks) != 1:
            raise InvalidAgentOutputError("Execution plan must contain exactly one terminal task.")

        if strategy == ExecutionStrategy.SEQUENTIAL:
            for index in range(1, len(order)):
                task = graph.get_task(order[index])

                if order[index - 1] not in task.dependencies:
                    raise InvalidAgentOutputError(
                        "Sequential execution requires an ordered dependency chain."
                    )

        if strategy == ExecutionStrategy.PARALLEL:
            has_independent_tasks = any(
                order[index - 1] not in graph.get_task(order[index]).dependencies
                for index in range(1, len(order))
            )

            if not has_independent_tasks:
                raise InvalidAgentOutputError("Parallel execution requires independent tasks.")
