from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from model_fixture.answers import tokens
from model_fixture.answers.reply import (
    LENGTH,
    STOP,
    TOOLS,
    Call,
    Spoken,
    event,
)
from model_fixture.asked.conversation import (
    ASSISTANT,
    TOOL,
    USER,
    Ask,
    RequestError,
    Turn,
)
from model_fixture.formats import anthropic, fields

if TYPE_CHECKING:
    from collections.abc import Iterator

NAME = "messages"
PATH = "/v1/messages"
COUNT_PATH = "/v1/messages/count_tokens"
FINISH = {STOP: "end_turn", TOOLS: "tool_use", LENGTH: "max_tokens"}
HOUSE = anthropic
SYSTEM = "system"


def _blocks(value: Any, where: str) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"type": "text", "text": value}]
    if not isinstance(value, list) or not value:
        raise RequestError(f"{where}: a text or a list of blocks is required")
    return [fields.table(block, f"{where}.{at}") for at, block in enumerate(value)]


def _said(blocks: list[dict[str, Any]], where: str) -> Turn:
    calls = [block for block in blocks if block.get("type") != "text"]
    text = fields.content(blocks, f"{where}.content", "text")
    text += json.dumps(calls, sort_keys=True) if calls else ""
    used = [block for block in calls if block.get("type") == "tool_use"]
    return Turn(ASSISTANT, text, tuple(fields.text(call, "id") for call in used))


def _turns(message: dict[str, Any], where: str) -> list[Turn]:
    role = message.get("role")
    if role not in (USER, ASSISTANT):
        raise RequestError(f"{where}.role: must be user or assistant, not {role!r}")
    blocks = _blocks(message.get("content"), f"{where}.content")
    if role == ASSISTANT:
        return [_said(blocks, where)]
    results = [
        Turn(
            TOOL,
            fields.content(block.get("content"), f"{where}.content", "text"),
            (fields.text(block, "tool_use_id"),),
        )
        for block in blocks
        if block.get("type") == "tool_result"
    ]
    if any(block.get("type") != "tool_result" for block in blocks):
        results.append(Turn(USER, fields.content(blocks, f"{where}.content", "text")))
    return results


def _tool_name(tool: Any, at: int) -> str:
    data = fields.table(tool, f"tools.{at}")
    return fields.text(data, "name" if "name" in data else "type")


def _system(body: dict[str, Any], listed: list[dict[str, Any]]) -> tuple[str, ...]:
    contents = [("system", body.get("system"))]
    contents += [
        (f"messages.{at}.content", message.get("content"))
        for at, message in enumerate(listed)
        if message.get("role") == SYSTEM
    ]
    texts = [fields.content(value, where, "text") for where, value in contents]
    return tuple(text for text in texts if text)


def _conversation(body: dict[str, Any], headers: dict[str, str]) -> Ask:
    if anthropic.VERSION not in headers:
        raise RequestError(f"{anthropic.VERSION}: header is required")
    model = fields.text(body, "model")
    messages = fields.items(body, "messages")
    if not messages:
        raise RequestError("messages: at least one message is required")
    listed = [fields.table(item, f"messages.{at}") for at, item in enumerate(messages)]
    tools = fields.items(body, "tools")
    return Ask(
        model=model,
        turns=tuple(
            turn
            for at, message in enumerate(listed)
            if message.get("role") != SYSTEM
            for turn in _turns(message, f"messages.{at}")
        ),
        system=_system(body, listed),
        tools=tuple(tools),
        tool_names=tuple(_tool_name(tool, at) for at, tool in enumerate(tools)),
        stream=fields.flag(body, "stream"),
        max_tokens=fields.limit(body, 0, "max_tokens"),
        body=body,
    )


def parse(body: dict[str, Any], headers: dict[str, str]) -> Ask:
    """
    Args:
        body: the request, which must say the longest answer it allows.
        headers: its headers in lower case.

    Raises:
        RequestError: the request breaks the format.
    """
    ask = _conversation(body, headers)
    if ask.max_tokens is None:
        raise RequestError("max_tokens: Field required")
    return ask


def count(body: dict[str, Any], headers: dict[str, str]) -> dict[str, int]:
    """
    Args:
        body: a request without the longest answer.
        headers: its headers in lower case.

    Returns:
        The count of the request, the one an answer reports as well.
    """
    return {"input_tokens": tokens.count(*_conversation(body, headers).texts())}


def _input(call: Call) -> dict[str, Any]:
    return json.loads(call.arguments) if call.whole else {}


def _content(ask: Ask, spoken: Spoken) -> list[dict[str, Any]]:
    said: list[dict[str, Any]] = []
    if spoken.text:
        said.append({"type": "text", "text": spoken.text, "citations": None})
    return said + [
        {
            "type": "tool_use",
            "id": f"toolu_01{ask.digest(NAME, at)[:22]}",
            "name": call.name,
            "input": _input(call),
        }
        for at, call in enumerate(spoken.calls)
    ]


def _usage(spoken: Spoken, output: int) -> dict[str, Any]:
    return {
        "input_tokens": spoken.input_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": output,
        "service_tier": "standard",
    }


def whole(ask: Ask, spoken: Spoken) -> dict[str, Any]:
    return {
        "id": f"msg_01{ask.digest(NAME)[:22]}",
        "type": "message",
        "role": "assistant",
        "model": ask.model,
        "content": _content(ask, spoken),
        "stop_reason": FINISH[spoken.finish],
        "stop_sequence": None,
        "usage": _usage(spoken, spoken.output_tokens),
    }


def _block_events(
    at: int, block: dict[str, Any], text: str, kind: str, name: str
) -> Iterator[dict[str, Any]]:
    """
    Args:
        at: the index of the block.
        block: the block as it opens, still empty.
        text: what arrives piece by piece.
        kind: the type of its deltas.
        name: the field of a delta that holds the piece.
    """
    yield {"type": "content_block_start", "index": at, "content_block": block}
    for piece in tokens.pieces(text):
        delta = {"type": kind, name: piece}
        yield {"type": "content_block_delta", "index": at, "delta": delta}
    yield {"type": "content_block_stop", "index": at}


def _steps(said: dict[str, Any], spoken: Spoken) -> Iterator[dict[str, Any]]:
    fresh = {"content": [], "stop_reason": None, "usage": _usage(spoken, 1)}
    yield {"type": "message_start", "message": {**said, **fresh}}
    yield {"type": "ping"}
    blocks = said["content"]
    if spoken.text:
        empty = {**blocks[0], "text": ""}
        yield from _block_events(0, empty, spoken.text, "text_delta", "text")
    first = len(blocks) - len(spoken.calls)
    for at, call in enumerate(spoken.calls, start=first):
        empty = {**blocks[at], "input": {}}
        yield from _block_events(
            at, empty, call.arguments, "input_json_delta", "partial_json"
        )
    yield {
        "type": "message_delta",
        "delta": {"stop_reason": said["stop_reason"], "stop_sequence": None},
        "usage": {"output_tokens": spoken.output_tokens},
    }
    yield {"type": "message_stop"}


def events(ask: Ask, spoken: Spoken) -> Iterator[bytes]:
    steps = _steps(whole(ask, spoken), spoken)
    return (event(step, step["type"]) for step in steps)
