from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from model_fixture.answers import tokens
from model_fixture.answers.reply import LENGTH, Call, Spoken, event
from model_fixture.asked.conversation import (
    ASSISTANT,
    TOOL,
    USER,
    Ask,
    RequestError,
    Turn,
)
from model_fixture.formats import fields, openai

if TYPE_CHECKING:
    from collections.abc import Iterator

NAME = "responses"
PATH = "/v1/responses"
ROLES = {"user": USER, "assistant": ASSISTANT}
SYSTEM = ("system", "developer")
TEXTS = ("input_text", "output_text", "text", "refusal")

HOUSE = openai


def _ids(item: dict[str, Any]) -> tuple[str, ...]:
    if item.get("call_id") is None and item["type"] != "function_call_output":
        return ()
    return (fields.text(item, "call_id"),)


def _item(item: dict[str, Any], where: str) -> tuple[str, str, tuple[str, ...]]:
    """
    Args:
        item: one input item.
        where: its place in the request.

    Returns:
        Its role, ``system`` included, its text and the id of its tool call.
    """
    kind = item.get("type")
    if kind in (None, "message"):
        role = item.get("role")
        if role in SYSTEM:
            return "system", fields.content(item.get("content"), where, *TEXTS), ()
        if role not in tuple(ROLES):
            raise RequestError(f"{where}.role: unknown role {role!r}")
        return ROLES[role], fields.content(item.get("content"), where, *TEXTS), ()
    if not isinstance(kind, str):
        raise RequestError(f"{where}.type: must be a text")
    if kind.endswith("_output"):
        output = item.get("output")
        parts = [output] if isinstance(output, dict) else output
        return TOOL, fields.content(parts, f"{where}.output", *TEXTS), _ids(item)
    if kind == "item_reference":
        raise RequestError(f"{where}: the model fixture keeps no single items")
    return ASSISTANT, json.dumps(item, sort_keys=True), _ids(item)


def _input(body: dict[str, Any]) -> list[tuple[str, str, tuple[str, ...]]]:
    value = body.get("input")
    if isinstance(value, str) and value:
        return [(USER, value, ())]
    if not isinstance(value, list) or not value:
        raise RequestError("input: a text or a list of items is required")
    return [
        _item(fields.table(item, f"input[{at}]"), f"input[{at}]")
        for at, item in enumerate(value)
    ]


def _functions(tools: list[Any]) -> tuple[str, ...]:
    checked = [fields.table(tool, f"tools[{at}]") for at, tool in enumerate(tools)]
    return tuple(
        fields.text(tool, "name")
        for tool in checked
        if fields.text(tool, "type") == "function"
    )


def parse(body: dict[str, Any], headers: dict[str, str]) -> Ask:
    """
    Args:
        body: the request; its earlier conversation, if it names one, is not
            in the result.
        headers: its headers in lower case.

    Raises:
        RequestError: the request breaks the format.
    """
    model = fields.text(body, "model")
    fields.refuse(body, "background", "conversation", "prompt")
    if body.get("instructions") is not None:
        fields.text(body, "instructions")
    given = _input(body)
    system = [body["instructions"]] if body.get("instructions") else []
    system.extend(text for role, text, _ in given if role == "system")
    tools = fields.items(body, "tools")
    return Ask(
        model=model,
        turns=tuple(Turn(*said) for said in given if said[0] != "system"),
        system=tuple(system),
        tools=tuple(tools),
        tool_names=_functions(tools),
        stream=fields.flag(body, "stream"),
        max_tokens=fields.limit(body, 1, "max_output_tokens"),
        body=body,
    )


def response_id(ask: Ask) -> str:
    return f"resp_{ask.digest(NAME)[:48]}"


def _message(ask: Ask, text: str, status: str) -> dict[str, Any]:
    part = {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
    return {
        "id": f"msg_{ask.digest(NAME, 'message')[:48]}",
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [part] if text else [],
    }


def _call_id(ask: Ask, at: int) -> str:
    return f"call_{ask.digest(NAME, at)[:24]}"


def _call(ask: Ask, at: int, call: Call, arguments: str, status: str) -> dict[str, Any]:
    return {
        "id": f"fc_{ask.digest(NAME, 'item', at)[:48]}",
        "type": "function_call",
        "status": status,
        "arguments": arguments,
        "call_id": _call_id(ask, at),
        "name": call.name,
    }


def _output(ask: Ask, spoken: Spoken) -> list[dict[str, Any]]:
    status = "incomplete" if spoken.finish == LENGTH else "completed"
    said = [_message(ask, spoken.text, status)] if spoken.text else []
    calls = [
        _call(ask, at, call, call.arguments, "completed")
        for at, call in enumerate(spoken.calls)
    ]
    return said + calls


def _usage(spoken: Spoken) -> dict[str, Any]:
    return {
        "input_tokens": spoken.input_tokens,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": spoken.output_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": spoken.input_tokens + spoken.output_tokens,
    }


def _echo(body: dict[str, Any], name: str, unset: Any) -> Any:
    return unset if body.get(name) is None else body[name]


def _response(ask: Ask, status: str) -> dict[str, Any]:
    body = ask.body
    return {
        "id": response_id(ask),
        "object": "response",
        "created_at": fields.CREATED,
        "status": status,
        "background": False,
        "error": None,
        "incomplete_details": None,
        "instructions": body.get("instructions"),
        "max_output_tokens": ask.max_tokens,
        "metadata": _echo(body, "metadata", {}),
        "model": ask.model,
        "output": [],
        "parallel_tool_calls": _echo(body, "parallel_tool_calls", True),
        "previous_response_id": body.get("previous_response_id"),
        "reasoning": {"effort": None, "summary": None},
        "service_tier": "default",
        "store": _echo(body, "store", True),
        "temperature": _echo(body, "temperature", 1.0),
        "text": _echo(body, "text", {"format": {"type": "text"}}),
        "tool_choice": _echo(body, "tool_choice", "auto"),
        "tools": list(ask.tools),
        "top_p": _echo(body, "top_p", 1.0),
        "truncation": "disabled",
        "usage": None,
    }


def whole(ask: Ask, spoken: Spoken) -> dict[str, Any]:
    cut = spoken.finish == LENGTH
    out = _response(ask, "incomplete" if cut else "completed")
    if cut:
        out["incomplete_details"] = {"reason": "max_output_tokens"}
    return {**out, "output": _output(ask, spoken), "usage": _usage(spoken)}


def _text_events(item: dict[str, Any], at: int) -> Iterator[dict[str, Any]]:
    part = item["content"][0]
    place = {"item_id": item["id"], "output_index": at, "content_index": 0}
    empty = {**part, "text": ""}
    text = part["text"]
    opened = {**item, "content": [], "status": "in_progress"}
    yield {"type": "response.output_item.added", "output_index": at, "item": opened}
    yield {"type": "response.content_part.added", **place, "part": empty}
    delta = {"type": "response.output_text.delta", **place, "logprobs": []}
    for piece in tokens.pieces(text):
        yield {**delta, "delta": piece}
    done = {"type": "response.output_text.done", **place, "logprobs": []}
    yield {**done, "text": text}
    yield {"type": "response.content_part.done", **place, "part": part}
    yield {"type": "response.output_item.done", "output_index": at, "item": item}


def _call_events(item: dict[str, Any], at: int) -> Iterator[dict[str, Any]]:
    kind = "response.function_call_arguments"
    place = {"item_id": item["id"], "output_index": at}
    opened = {**item, "arguments": "", "status": "in_progress"}
    arguments = item["arguments"]
    yield {"type": "response.output_item.added", "output_index": at, "item": opened}
    for piece in tokens.pieces(arguments):
        yield {"type": f"{kind}.delta", **place, "delta": piece}
    done = {"type": f"{kind}.done", **place, "name": item["name"]}
    yield {**done, "arguments": arguments}
    yield {"type": "response.output_item.done", "output_index": at, "item": item}


def _steps(opened: dict[str, Any], said: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield {"type": "response.created", "response": opened}
    yield {"type": "response.in_progress", "response": opened}
    for at, item in enumerate(said["output"]):
        steps = _text_events if item["type"] == "message" else _call_events
        yield from steps(item, at)
    yield {"type": f"response.{said['status']}", "response": said}


def events(ask: Ask, spoken: Spoken) -> Iterator[bytes]:
    steps = _steps(_response(ask, "in_progress"), whole(ask, spoken))
    return (
        event({**step, "sequence_number": number}, step["type"])
        for number, step in enumerate(steps)
    )


def turn(ask: Ask, spoken: Spoken) -> Turn:
    """
    Args:
        ask: the request.
        spoken: what the pretended model says.

    Returns:
        The turn a later request continues with ``previous_response_id``.
    """
    calls = [[call.name, call.arguments] for call in spoken.calls]
    ids = tuple(_call_id(ask, at) for at in range(len(calls)))
    return Turn(ASSISTANT, spoken.text + (json.dumps(calls) if calls else ""), ids)
