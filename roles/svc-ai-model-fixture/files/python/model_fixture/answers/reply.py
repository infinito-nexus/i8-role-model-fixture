from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

JSON_TYPE = "application/json"
STREAM_TYPE = "text/event-stream; charset=utf-8"

STOP = "stop"
TOOLS = "tools"
LENGTH = "length"


@dataclass(frozen=True)
class Call:
    """
    Args:
        name: the tool the pretended model calls.
        arguments: the arguments as text, which a broken tool call cuts in half.
        whole: whether *arguments* is still JSON.
    """

    name: str
    arguments: str
    whole: bool


@dataclass(frozen=True)
class Spoken:
    """
    Args:
        text: the text, empty when it only calls tools.
        calls: the tools it calls.
        finish: ``stop``, ``tools`` or ``length``.
        input_tokens: the counted request.
        output_tokens: the counted answer.
    """

    text: str
    calls: tuple[Call, ...]
    finish: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Reply:
    """
    Args:
        status: the HTTP status.
        content_type: the type of the body.
        parts: the body; a stream sends it part by part.
        headers: headers beside type and length.
        wait: seconds before anything is sent.
        cut: whether the connection ends after half of the body.
    """

    status: int
    content_type: str
    parts: Iterable[bytes]
    headers: dict[str, str] = field(default_factory=dict)
    wait: float = 0
    cut: bool = False

    @property
    def streamed(self) -> bool:
        return self.content_type == STREAM_TYPE


def packed(data: Any) -> bytes:
    """
    Args:
        data: what goes out or is kept as JSON.

    Returns:
        *data* in UTF-8; one with half an emoji, which UTF-8 cannot hold, in
        ASCII with escapes.
    """
    try:
        return json.dumps(data, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        return json.dumps(data).encode()


def as_json(status: int, data: Any, headers: dict[str, str] | None = None) -> Reply:
    """
    Args:
        status: the HTTP status.
        data: the body.
        headers: headers beside type and length.
    """
    return Reply(status, JSON_TYPE, (packed(data),), headers or {})


def event(data: dict[str, Any], name: str | None = None) -> bytes:
    """
    Args:
        data: the payload of one server-sent event.
        name: its ``event:`` line, which OpenAI's chat format leaves out.
    """
    head = "" if name is None else f"event: {name}\n"
    return b"%sdata: %s\n\n" % (head.encode(), packed(data))


def as_stream(events: Iterable[bytes], headers: dict[str, str]) -> Reply:
    """
    Args:
        events: the encoded events in order, made while they are sent.
        headers: headers beside the type.
    """
    return Reply(200, STREAM_TYPE, events, {**headers, "Cache-Control": "no-cache"})
