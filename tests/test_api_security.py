import asyncio

import pytest
from fastapi import HTTPException, Request
from pydantic import SecretStr
from starlette.types import Message

from orchestrator.api.limiter import ExecutionCapacityError, ExecutionLimiter
from orchestrator.api.security import authenticate_request, read_json_body

TEST_KEY = "a" * 32
JSON_HEADERS = [(b"content-type", b"application/json")]


def make_request(
    headers: list[tuple[bytes, bytes]],
    chunks: tuple[bytes, ...] = (),
    disconnect: bool = False,
) -> Request:
    messages: list[Message] = []

    for index, chunk in enumerate(chunks):
        messages.append(
            {
                "type": "http.request",
                "body": chunk,
                "more_body": disconnect or index < len(chunks) - 1,
            }
        )

    if disconnect:
        messages.append({"type": "http.disconnect"})

    elif not messages:
        messages.append(
            {
                "type": "http.request",
                "body": b"",
                "more_body": False,
            }
        )

    async def receive() -> Message:
        return messages.pop(0)

    return Request(
        {"type": "http", "headers": headers},
        receive,
    )


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
def test_valid_authentication(scheme: str) -> None:
    request = make_request([(b"authorization", f"{scheme} {TEST_KEY}".encode())])

    authenticate_request(request, SecretStr(TEST_KEY))


@pytest.mark.parametrize(
    "credentials",
    [
        [],
        [b""],
        [b"Bearer"],
        [b"Bearer wrong-key"],
        [b"Basic " + TEST_KEY.encode()],
        [b"Bearer " + TEST_KEY.encode()] * 2,
    ],
)
def test_invalid_authentication(credentials: list[bytes]) -> None:
    request = make_request([(b"authorization", value) for value in credentials])

    with pytest.raises(HTTPException) as error:
        authenticate_request(request, SecretStr(TEST_KEY))

    assert error.value.status_code == 401
    assert error.value.detail == "Authentication failed."
    assert error.value.headers == {"WWW-Authenticate": "Bearer"}


@pytest.mark.asyncio
async def test_read_json_body() -> None:
    request = make_request(
        JSON_HEADERS,
        (b'{"objective":', b'"Research."}'),
    )

    result = await read_json_body(request, 1024)

    assert result == b'{"objective":"Research."}'


@pytest.mark.asyncio
async def test_empty_body() -> None:
    request = make_request(JSON_HEADERS)

    assert await read_json_body(request, 1024) == b""


@pytest.mark.asyncio
async def test_json_with_charset() -> None:
    request = make_request(
        [(b"content-type", b"application/json; charset=utf-8")],
        (b"{}",),
    )

    assert await read_json_body(request, 1024) == b"{}"


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [(b"content-type", b"text/plain")],
        [(b"content-type", b"application/xml")],
    ],
)
@pytest.mark.asyncio
async def test_unsupported_content_type(
    headers: list[tuple[bytes, bytes]],
) -> None:
    request = make_request(headers)

    with pytest.raises(HTTPException) as error:
        await read_json_body(request, 1024)

    assert error.value.status_code == 415
    assert error.value.detail == "Unsupported content type."


@pytest.mark.parametrize("encoding", [b"gzip", b"br", b"deflate"])
@pytest.mark.asyncio
async def test_unsupported_content_encoding(encoding: bytes) -> None:
    request = make_request([*JSON_HEADERS, (b"content-encoding", encoding)])

    with pytest.raises(HTTPException) as error:
        await read_json_body(request, 1024)

    assert error.value.status_code == 415
    assert error.value.detail == "Unsupported content encoding."


@pytest.mark.asyncio
async def test_duplicate_content_length_rejected() -> None:
    request = make_request(
        [
            *JSON_HEADERS,
            (b"content-length", b"2"),
            (b"content-length", b"2"),
        ]
    )

    with pytest.raises(HTTPException) as error:
        await read_json_body(request, 1024)

    assert error.value.status_code == 400
    assert error.value.detail == "Invalid content length."


@pytest.mark.parametrize(
    "length",
    [b"", b"abc", b"-1", b"12345678901", b"\xb2"],
)
@pytest.mark.asyncio
async def test_invalid_content_length(length: bytes) -> None:
    request = make_request([*JSON_HEADERS, (b"content-length", length)])

    with pytest.raises(HTTPException) as error:
        await read_json_body(request, 1024)

    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_declared_oversized_body_rejected() -> None:
    request = make_request([*JSON_HEADERS, (b"content-length", b"1025")])

    with pytest.raises(HTTPException) as error:
        await read_json_body(request, 1024)

    assert error.value.status_code == 413
    assert error.value.detail == "Request body exceeds the permitted size."


@pytest.mark.asyncio
async def test_body_at_exact_size_limit() -> None:
    request = make_request(
        [*JSON_HEADERS, (b"content-length", b"1024")],
        (b"x" * 512, b"x" * 512),
    )

    result = await read_json_body(request, 1024)

    assert len(result) == 1024


@pytest.mark.asyncio
async def test_streamed_body_exceeds_limit() -> None:
    request = make_request(
        JSON_HEADERS,
        (b"x" * 512, b"x" * 513),
    )

    with pytest.raises(HTTPException) as error:
        await read_json_body(request, 1024)

    assert error.value.status_code == 413
    assert error.value.detail == "Request body exceeds the permitted size."


@pytest.mark.asyncio
async def test_misleading_content_length() -> None:
    request = make_request(
        [*JSON_HEADERS, (b"content-length", b"2")],
        (b"x" * 1025,),
    )

    with pytest.raises(HTTPException) as error:
        await read_json_body(request, 1024)

    assert error.value.status_code == 413


@pytest.mark.asyncio
async def test_disconnected_request() -> None:
    request = make_request(
        JSON_HEADERS,
        (b'{"objective":',),
        disconnect=True,
    )

    with pytest.raises(HTTPException) as error:
        await read_json_body(request, 1024)

    assert error.value.status_code == 400
    assert error.value.detail == "Request disconnected."


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_execution_limit(limit: int) -> None:
    with pytest.raises(
        ValueError,
        match=r"Execution limit must be positive\.",
    ):
        ExecutionLimiter(limit)


def test_execution_slot_released() -> None:
    limiter = ExecutionLimiter(1)

    assert limiter.active == 0

    with limiter.acquire():
        assert limiter.active == 1

    assert limiter.active == 0


def test_multiple_execution_slots() -> None:
    limiter = ExecutionLimiter(2)

    with limiter.acquire():
        assert limiter.active == 1

        with limiter.acquire():
            assert limiter.active == 2

        assert limiter.active == 1

    assert limiter.active == 0


def test_execution_capacity_exhausted() -> None:
    limiter = ExecutionLimiter(1)

    with limiter.acquire():
        with (
            pytest.raises(
                ExecutionCapacityError,
                match=r"Execution capacity exhausted\.",
            ),
            limiter.acquire(),
        ):
            pytest.fail("Execution capacity was exceeded.")

        assert limiter.active == 1

    assert limiter.active == 0


def test_execution_slot_released_after_exception() -> None:
    limiter = ExecutionLimiter(1)

    with (
        pytest.raises(RuntimeError, match=r"Execution failed\."),
        limiter.acquire(),
    ):
        raise RuntimeError("Execution failed.")

    assert limiter.active == 0


@pytest.mark.asyncio
async def test_execution_slot_released_after_cancellation() -> None:
    limiter = ExecutionLimiter(1)
    started = asyncio.Event()

    async def execute() -> None:
        with limiter.acquire():
            started.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(execute())

    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)

        assert limiter.active == 1

    finally:
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    assert limiter.active == 0
