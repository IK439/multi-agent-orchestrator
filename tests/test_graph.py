import pytest

from orchestrator.exceptions import PlanValidationError
from orchestrator.graph import DependencyGraph
from orchestrator.models import AgentRole, TaskDefinition
from orchestrator.plans import ExecutionPlan


def make_task(
    task_id: str,
    dependencies: tuple[str, ...] = (),
) -> TaskDefinition:
    return TaskDefinition(
        task_id=task_id,
        role=AgentRole.RESEARCHER,
        description="Process evidence.",
        dependencies=dependencies,
    )


def make_plan(*tasks: TaskDefinition) -> ExecutionPlan:
    return ExecutionPlan(
        objective="Analyse supplied evidence.",
        tasks=tasks,
    )


def test_single_task() -> None:
    graph = DependencyGraph(make_plan(make_task("a")))

    assert graph.execution_order() == ("a",)


def test_independent_tasks() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b"),
            make_task("c"),
        )
    )

    assert graph.execution_order() == ("a", "b", "c")


def test_sequential_dependencies() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("b",)),
        )
    )

    assert graph.execution_order() == ("a", "b", "c")


def test_tasks_supplied_in_reverse_order() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("c", ("b",)),
            make_task("b", ("a",)),
            make_task("a"),
        )
    )

    assert graph.execution_order() == ("a", "b", "c")


def test_fan_out_dependencies() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("a",)),
        )
    )

    assert graph.execution_order() == ("a", "b", "c")


def test_fan_in_dependencies() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b"),
            make_task("c", ("a", "b")),
        )
    )

    assert graph.execution_order() == ("a", "b", "c")


def test_diamond_dependencies() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("a",)),
            make_task("d", ("b", "c")),
        )
    )

    assert graph.execution_order() == ("a", "b", "c", "d")


def test_disconnected_dependency_groups() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c"),
            make_task("d", ("c",)),
        )
    )

    assert graph.execution_order() == ("a", "c", "b", "d")


def test_duplicate_task_identifiers() -> None:
    with pytest.raises(
        PlanValidationError,
        match=r"Plan contains duplicate task identifiers\.",
    ):
        DependencyGraph(
            make_plan(
                make_task("a"),
                make_task("a"),
            )
        )


def test_unknown_dependency() -> None:
    with pytest.raises(
        PlanValidationError,
        match=r"Task references an unknown dependency\.",
    ):
        DependencyGraph(
            make_plan(
                make_task("a", ("missing",)),
            )
        )


def test_self_dependency() -> None:
    with pytest.raises(
        PlanValidationError,
        match=r"Task cannot depend on itself\.",
    ):
        DependencyGraph(
            make_plan(
                make_task("a", ("a",)),
            )
        )


def test_duplicate_dependencies() -> None:
    with pytest.raises(
        PlanValidationError,
        match=r"Task contains duplicate dependencies\.",
    ):
        DependencyGraph(
            make_plan(
                make_task("a"),
                make_task("b", ("a", "a")),
            )
        )


def test_two_task_cycle() -> None:
    with pytest.raises(
        PlanValidationError,
        match=r"Plan contains circular dependencies\.",
    ):
        DependencyGraph(
            make_plan(
                make_task("a", ("b",)),
                make_task("b", ("a",)),
            )
        )


def test_three_task_cycle() -> None:
    with pytest.raises(
        PlanValidationError,
        match=r"Plan contains circular dependencies\.",
    ):
        DependencyGraph(
            make_plan(
                make_task("a", ("c",)),
                make_task("b", ("a",)),
                make_task("c", ("b",)),
            )
        )


def test_cycle_with_independent_task() -> None:
    with pytest.raises(
        PlanValidationError,
        match=r"Plan contains circular dependencies\.",
    ):
        DependencyGraph(
            make_plan(
                make_task("a"),
                make_task("b", ("c",)),
                make_task("c", ("b",)),
            )
        )


def test_cycle_with_downstream_task() -> None:
    with pytest.raises(
        PlanValidationError,
        match=r"Plan contains circular dependencies\.",
    ):
        DependencyGraph(
            make_plan(
                make_task("a", ("b",)),
                make_task("b", ("a",)),
                make_task("c", ("b",)),
            )
        )


def test_deterministic_execution_order() -> None:
    plan = make_plan(
        make_task("a"),
        make_task("b"),
        make_task("c", ("a", "b")),
    )

    first = DependencyGraph(plan)
    second = DependencyGraph(plan)

    assert first.execution_order() == second.execution_order()


def test_repeated_order_retrieval() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
        )
    )

    assert graph.execution_order() == ("a", "b")
    assert graph.execution_order() == ("a", "b")


def test_execution_order_is_immutable() -> None:
    graph = DependencyGraph(make_plan(make_task("a")))

    assert isinstance(graph.execution_order(), tuple)


def test_original_plan_remains_unchanged() -> None:
    plan = make_plan(
        make_task("b", ("a",)),
        make_task("a"),
    )

    graph = DependencyGraph(plan)

    assert graph.execution_order() == ("a", "b")
    assert plan.tasks[0].task_id == "b"
    assert plan.tasks[0].dependencies == ("a",)
    assert plan.tasks[1].task_id == "a"
    assert plan.tasks[1].dependencies == ()


def test_maximum_task_count() -> None:
    tasks = tuple(
        make_task(
            str(index),
            (str(index - 1),) if index > 0 else (),
        )
        for index in range(100)
    )

    graph = DependencyGraph(make_plan(*tasks))

    assert graph.execution_order() == tuple(str(index) for index in range(100))


def test_maximum_dependencies_per_task() -> None:
    prerequisites = tuple(make_task(str(index)) for index in range(50))

    final_task = make_task(
        "final",
        tuple(str(index) for index in range(50)),
    )

    graph = DependencyGraph(make_plan(*prerequisites, final_task))

    assert graph.execution_order() == (
        *tuple(str(index) for index in range(50)),
        "final",
    )


def test_get_task() -> None:
    task = make_task("a")

    graph = DependencyGraph(make_plan(task))

    assert graph.get_task("a") == task


def test_get_unknown_task() -> None:
    graph = DependencyGraph(make_plan(make_task("a")))

    with pytest.raises(KeyError):
        graph.get_task("missing")


def test_get_dependents() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("a",)),
        )
    )

    assert graph.dependents("a") == ("b", "c")


def test_task_without_dependents() -> None:
    graph = DependencyGraph(make_plan(make_task("a")))

    assert graph.dependents("a") == ()


def test_dependents_of_unknown_task() -> None:
    graph = DependencyGraph(make_plan(make_task("a")))

    with pytest.raises(KeyError):
        graph.dependents("missing")


def test_dependency_counts() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b"),
            make_task("c", ("a", "b")),
        )
    )

    assert graph.dependency_counts() == {
        "a": 0,
        "b": 0,
        "c": 2,
    }


def test_dependency_counts_are_independent() -> None:
    graph = DependencyGraph(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
        )
    )

    counts = graph.dependency_counts()

    counts["a"] = 100
    counts["b"] = 200
    counts["unknown"] = 300

    assert graph.dependency_counts() == {
        "a": 0,
        "b": 1,
    }

    assert graph.execution_order() == ("a", "b")
