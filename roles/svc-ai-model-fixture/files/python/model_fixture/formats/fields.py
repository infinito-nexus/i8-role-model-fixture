from __future__ import annotations

from typing import Any

from model_fixture.asked.conversation import RequestError

CREATED = 1_767_225_600


def text(body: dict[str, Any], name: str) -> str:
    value = body.get(name)
    if not isinstance(value, str) or not value:
        raise RequestError(f"{name}: a text is required")
    return value


def items(body: dict[str, Any], name: str) -> list[Any]:
    """
    Args:
        body: the request.
        name: a list the request may leave out.
    """
    value = body.get(name)
    if value is None:
        return []
    if not isinstance(value, list):
        raise RequestError(f"{name}: must be a list")
    return value


def table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RequestError(f"{where}: must be an object")
    return value


def flag(body: dict[str, Any], name: str) -> bool:
    value = body.get(name)
    if value is not None and not isinstance(value, bool):
        raise RequestError(f"{name}: must be true or false")
    return bool(value)


def limit(body: dict[str, Any], least: int, *names: str) -> int | None:
    """
    Args:
        body: the request.
        least: the smallest number the format allows.
        names: the fields that may hold the longest answer, first one wins.
    """
    for name in names:
        value = body.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise RequestError(f"{name}: must be a whole number from {least} on")
        return value
    return None


def refuse(body: dict[str, Any], *names: str) -> None:
    """
    Args:
        body: the request.
        names: fields a real provider acts on and the fixture does not.

    Raises:
        RequestError: the request uses one of them, so the answer of the fixture
            would not be the answer of a provider.
    """
    for name in names:
        if body.get(name) not in (None, False):
            raise RequestError(f"{name}: the model fixture does not pretend this")


def content(value: Any, where: str, *kinds: str) -> str:
    """
    Args:
        value: a content, as one text or as a list of parts.
        where: its place in the request.
        kinds: the part types that hold a text.

    Returns:
        Its texts, one line each; images and files count as nothing.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise RequestError(f"{where}: must be a text or a list of parts")
    parts = [table(part, f"{where}[{at}]") for at, part in enumerate(value)]
    texts = [
        part.get("refusal" if part["type"] == "refusal" else "text")
        for part in parts
        if part.get("type") in kinds
    ]
    if not all(isinstance(item, str) for item in texts):
        raise RequestError(f"{where}: a text part without text")
    return "\n".join(texts)
