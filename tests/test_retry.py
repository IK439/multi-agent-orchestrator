import pytest

from orchestrator.retry import calculate_retry_delay


@pytest.mark.parametrize(
    ("attempt", "minimum", "maximum"),
    [
        (1, 0.25, 0.5),
        (2, 0.5, 1.0),
        (3, 1.0, 2.0),
        (4, 2.0, 4.0),
        (5, 4.0, 8.0),
        (6, 4.0, 8.0),
        (10_000, 4.0, 8.0),
    ],
)
def test_retry_delay_bounds(
    attempt: int,
    minimum: float,
    maximum: float,
) -> None:
    for _ in range(20):
        assert minimum <= calculate_retry_delay(attempt) <= maximum


@pytest.mark.parametrize("attempt", [0, -1, -100])
def test_invalid_retry_attempt(attempt: int) -> None:
    with pytest.raises(ValueError, match=r"Retry attempt must be positive\."):
        calculate_retry_delay(attempt)
