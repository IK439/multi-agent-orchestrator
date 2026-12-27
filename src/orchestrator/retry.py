import random


def calculate_retry_delay(attempt: int) -> float:
    """Calculate a capped exponential retry delay with jitter."""

    if attempt < 1:
        raise ValueError("Retry attempt must be positive.")

    # Cap the exponent before calculation to prevent
    # excessive arithmetic for unexpectedly large attempt values.
    exponent = min(attempt - 1, 4)

    delay = 0.5 * (2**exponent)

    # Randomise retry timing to reduce synchronised
    # retries across concurrent executions.
    return random.uniform(delay / 2, delay)  # noqa: S311
