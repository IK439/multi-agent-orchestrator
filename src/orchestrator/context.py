from orchestrator.exceptions import OrchestrationError

MAX_EVIDENCE_ITEM_LENGTH = 20_000
MAX_DEPENDENCY_OUTPUT_LENGTH = 100_000
MAX_CONTEXT_LENGTH = 80_000


def validate_context(
    objective: str,
    description: str,
    evidence: tuple[str, ...],
    dependency_outputs: tuple[str, ...],
) -> None:
    """Enforce individual and combined context size limits."""

    total_length = len(objective) + len(description)

    for item in evidence:
        if len(item) > MAX_EVIDENCE_ITEM_LENGTH:
            raise OrchestrationError("Evidence item exceeds the permitted size.")

        total_length += len(item)

    for output in dependency_outputs:
        if len(output) > MAX_DEPENDENCY_OUTPUT_LENGTH:
            raise OrchestrationError("Dependency output exceeds the permitted size.")

        total_length += len(output)

    # Reject oversized context before serialisation
    # to avoid unnecessary memory allocation.
    if total_length > MAX_CONTEXT_LENGTH:
        raise OrchestrationError("Combined context exceeds the permitted size.")
