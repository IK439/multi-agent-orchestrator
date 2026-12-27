import pytest

from orchestrator.context import (
    MAX_CONTEXT_LENGTH,
    MAX_DEPENDENCY_OUTPUT_LENGTH,
    MAX_EVIDENCE_ITEM_LENGTH,
    validate_context,
)
from orchestrator.exceptions import OrchestrationError


def test_empty_optional_context() -> None:
    validate_context("Objective", "Task", (), ())


def test_valid_combined_context() -> None:
    validate_context(
        "Objective",
        "Task",
        ("Evidence A", "Evidence B"),
        ("Output A", "Output B"),
    )


@pytest.mark.parametrize("excess", [0, 1])
def test_evidence_item_boundary(excess: int) -> None:
    evidence = ("x" * (MAX_EVIDENCE_ITEM_LENGTH + excess),)

    if excess:
        with pytest.raises(
            OrchestrationError,
            match=r"Evidence item exceeds the permitted size\.",
        ):
            validate_context("Objective", "Task", evidence, ())
    else:
        validate_context("Objective", "Task", evidence, ())


def test_dependency_output_exceeds_individual_limit() -> None:
    with pytest.raises(
        OrchestrationError,
        match=r"Dependency output exceeds the permitted size\.",
    ):
        validate_context(
            "Objective",
            "Task",
            (),
            ("x" * (MAX_DEPENDENCY_OUTPUT_LENGTH + 1),),
        )


def test_dependency_output_at_individual_limit() -> None:
    with pytest.raises(
        OrchestrationError,
        match=r"Combined context exceeds the permitted size\.",
    ):
        validate_context(
            "Objective",
            "Task",
            (),
            ("x" * MAX_DEPENDENCY_OUTPUT_LENGTH,),
        )


@pytest.mark.parametrize("excess", [0, 1])
def test_combined_context_boundary(excess: int) -> None:
    objective = "Objective"
    description = "Task"
    evidence = ("x" * MAX_EVIDENCE_ITEM_LENGTH,)

    remaining = MAX_CONTEXT_LENGTH - len(objective) - len(description) - len(evidence[0])

    outputs = ("x" * (remaining + excess),)

    if excess:
        with pytest.raises(
            OrchestrationError,
            match=r"Combined context exceeds the permitted size\.",
        ):
            validate_context(objective, description, evidence, outputs)
    else:
        validate_context(objective, description, evidence, outputs)


def test_multiple_evidence_items_exceed_combined_limit() -> None:
    with pytest.raises(
        OrchestrationError,
        match=r"Combined context exceeds the permitted size\.",
    ):
        validate_context(
            "Objective",
            "Task",
            ("x" * MAX_EVIDENCE_ITEM_LENGTH,) * 4,
            (),
        )


def test_multiple_outputs_exceed_combined_limit() -> None:
    with pytest.raises(
        OrchestrationError,
        match=r"Combined context exceeds the permitted size\.",
    ):
        validate_context(
            "Objective",
            "Task",
            (),
            ("x" * 40_000, "x" * 40_000),
        )


def test_later_evidence_item_exceeds_limit() -> None:
    with pytest.raises(
        OrchestrationError,
        match=r"Evidence item exceeds the permitted size\.",
    ):
        validate_context(
            "Objective",
            "Task",
            ("Valid", "x" * (MAX_EVIDENCE_ITEM_LENGTH + 1)),
            (),
        )


def test_later_dependency_output_exceeds_limit() -> None:
    with pytest.raises(
        OrchestrationError,
        match=r"Dependency output exceeds the permitted size\.",
    ):
        validate_context(
            "Objective",
            "Task",
            (),
            ("Valid", "x" * (MAX_DEPENDENCY_OUTPUT_LENGTH + 1)),
        )


def test_unicode_context() -> None:
    validate_context(
        "Compare £100 and €120.",
        "Analyse evidence.",
        ("Café",),
        ("Résultat",),
    )
