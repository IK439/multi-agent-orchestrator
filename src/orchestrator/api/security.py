from secrets import compare_digest

from fastapi import HTTPException, Request
from pydantic import SecretStr
from starlette.requests import ClientDisconnect


def authenticate_request(
    request: Request,
    api_key: SecretStr,
) -> None:
    """Authenticate a request using its bearer credential."""

    credentials = request.headers.getlist("authorization")

    if len(credentials) == 1:
        scheme, _, supplied = credentials[0].partition(" ")

        # Use constant-time comparison to reduce
        # timing-based credential disclosure.
        if scheme.lower() == "bearer" and compare_digest(
            supplied.encode("utf-8"), api_key.get_secret_value().encode("utf-8")
        ):
            return

    raise HTTPException(
        status_code=401, detail="Authentication failed.", headers={"WWW-Authenticate": "Bearer"}
    )


async def read_json_body(
    request: Request,
    max_bytes: int,
) -> bytes:
    """Read a JSON request without exceeding the permitted size."""

    content_type = request.headers.get("content-type", "")
    media_type = content_type.split(";", 1)[0].strip().lower()

    if media_type != "application/json":
        raise HTTPException(
            status_code=415,
            detail="Unsupported content type.",
        )

    encoding = request.headers.get("content-encoding", "identity")

    if encoding.lower() != "identity":
        raise HTTPException(status_code=415, detail="Unsupported content encoding.")

    lengths = request.headers.getlist("content-length")

    if len(lengths) > 1:
        raise HTTPException(
            status_code=400,
            detail="Invalid content length.",
        )

    if lengths:
        length = lengths[0]

        if not length.isascii() or not length.isdecimal() or len(length) > 10:
            raise HTTPException(status_code=400, detail="Invalid content length.")

        if int(length) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail="Request body exceeds the permitted size.",
            )

    body = bytearray()

    try:
        # Enforce the actual streamed size rather than
        # trusting the client-supplied Content-Length header.
        async for chunk in request.stream():
            if len(body) + len(chunk) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail="Request body exceeds the permitted size.",
                )

            body.extend(chunk)

    except ClientDisconnect:
        raise HTTPException(
            status_code=400,
            detail="Request disconnected.",
        ) from None

    return bytes(body)
