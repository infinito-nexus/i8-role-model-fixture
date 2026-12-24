from __future__ import annotations

from dataclasses import replace
from typing import Any

from model_fixture.answers.reply import Reply, as_json

VERSION = "anthropic-version"
CREATED = "2026-01-01T00:00:00Z"
OVERLOADED = 529
KINDS = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    OVERLOADED: "overloaded_error",
}
NO_KEY = "x-api-key header is required"
WRONG_KEY = "invalid x-api-key"
NOBODY = "0" * 64


def key(headers: dict[str, str]) -> str | None:
    """
    Args:
        headers: the headers of the request in lower case.

    Returns:
        The API key or the bearer token the request carries.
    """
    scheme, _, token = headers.get("authorization", "").partition(" ")
    bearer = token.strip() if scheme.lower() == "bearer" else ""
    return headers.get("x-api-key", "").strip() or bearer or None


def headers(digest: str) -> dict[str, str]:
    return {"request-id": f"req_{digest[:24]}"}


def error(status: int, message: str, code: str | None = None) -> Reply:
    """
    Args:
        status: the HTTP status.
        message: what went wrong.
        code: the machine-readable reason, which this format does not have.
    """
    sent = headers(NOBODY)
    kind = "api_error"
    if status in KINDS:
        kind = KINDS[status]
    elif status < 500:
        kind = KINDS[400]
    data = {
        "type": "error",
        "error": {"type": kind, "message": message},
        "request_id": sent["request-id"],
    }
    return as_json(status, data, sent)


def limited(model: str, seconds: int) -> Reply:
    """
    Args:
        model: the model asked for.
        seconds: when to ask again.
    """
    refused = error(
        429,
        f"This request would exceed the rate limit for {model}. "
        f"Please try again in {seconds} seconds.",
    )
    waits = {
        "retry-after": str(seconds),
        "anthropic-ratelimit-requests-limit": "1",
        "anthropic-ratelimit-requests-remaining": "0",
    }
    return replace(refused, headers={**refused.headers, **waits})


def broken(status: int) -> Reply:
    """
    Args:
        status: 500 to 599.
    """
    overloaded = status == OVERLOADED
    return error(status, "Overloaded" if overloaded else "Internal server error")


def model(name: str) -> dict[str, Any]:
    return {
        "type": "model",
        "id": name,
        "display_name": name,
        "created_at": CREATED,
        "lifecycle": "active",
    }


def models(names: tuple[str, ...]) -> dict[str, Any]:
    return {
        "data": [model(name) for name in names],
        "has_more": False,
        "first_id": names[0],
        "last_id": names[-1],
    }
