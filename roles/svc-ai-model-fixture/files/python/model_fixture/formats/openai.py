from __future__ import annotations

from dataclasses import replace
from typing import Any

from model_fixture.answers.reply import Reply, as_json
from model_fixture.formats import fields

NO_KEY = (
    "You didn't provide an API key. You need to provide your API key in an "
    "Authorization header using Bearer auth (i.e. Authorization: Bearer YOUR_KEY)."
)
WRONG_KEY = "Incorrect API key provided."
BROKEN = "The server had an error while processing your request. Sorry about that!"
CODES = {401: "invalid_api_key", 429: "rate_limit_exceeded"}
NOBODY = "0" * 64


def key(headers: dict[str, str]) -> str | None:
    """
    Args:
        headers: the headers of the request in lower case.

    Returns:
        The API key the request carries.
    """
    scheme, _, value = headers.get("authorization", "").partition(" ")
    return value.strip() or None if scheme.lower() == "bearer" else None


def headers(digest: str) -> dict[str, str]:
    return {
        "x-request-id": f"req_{digest[:32]}",
        "openai-version": "2020-10-01",
        "openai-processing-ms": "1",
    }


def _kind(status: int) -> str:
    if status >= 500:
        return "server_error"
    return "requests" if status == 429 else "invalid_request_error"


def error(status: int, message: str, code: str | None = None) -> Reply:
    """
    Args:
        status: the HTTP status.
        message: what went wrong.
        code: the machine-readable reason; without one the status decides.
    """
    data = {
        "message": message,
        "type": _kind(status),
        "param": None,
        "code": code or CODES.get(status),
    }
    return as_json(status, {"error": data}, headers(NOBODY))


def limited(model: str, seconds: int) -> Reply:
    """
    Args:
        model: the model asked for.
        seconds: when to ask again.
    """
    refused = error(
        429,
        f"Rate limit reached for {model} on requests per min (RPM): Limit 1, "
        f"Used 1, Requested 1. Please try again in {seconds}s.",
    )
    waits = {
        "retry-after": str(seconds),
        "retry-after-ms": str(seconds * 1000),
        "x-ratelimit-limit-requests": "1",
        "x-ratelimit-remaining-requests": "0",
        "x-ratelimit-reset-requests": f"{seconds}s",
    }
    return replace(refused, headers={**refused.headers, **waits})


def broken(status: int) -> Reply:
    """
    Args:
        status: 500 to 599.
    """
    return error(status, BROKEN)


def model(name: str) -> dict[str, Any]:
    return {
        "id": name,
        "object": "model",
        "created": fields.CREATED,
        "owned_by": "model-fixture",
    }


def models(names: tuple[str, ...]) -> dict[str, Any]:
    return {"object": "list", "data": [model(name) for name in names]}
