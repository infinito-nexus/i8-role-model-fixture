from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from model_fixture.answers import tokens
from model_fixture.answers.reply import LENGTH, STOP, TOOLS, Spoken, event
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

NAME = "chat"
PATH = "/v1/chat/completions"
FINISH = {STOP: "stop", TOOLS: "tool_calls", LENGTH: "length"}
KINDS = {"user": USER, "assistant": ASSISTANT, "tool": TOOL, "function": TOOL}
SYSTEM = ("system", "developer")
HOUSE = openai


def _turn(message: dict[str, Any], where: str) -> tuple[str, str, tuple[str, ...]]:
    role = message.get("role")
    if role not in (*KINDS, *SYSTEM):
        raise RequestError(f"{where}.role: unknown role {role!r}")
    text = fields.content(message.get("content"), f"{where}.content", "text", "refusal")
    if role == "tool":
        return role, text, (fields.text(message, "tool_call_id"),)
    calls = fields.items(message, "tool_calls")
    ids = tuple(
        fields.text(fields.table(call, f"{where}.tool_calls[{at}]"), "id")
        for at, call in enumerate(calls)
    )
    return role, text + (json.dumps(calls, sort_keys=True) if calls else ""), ids


def _functions(tools: list[Any]) -> tuple[str, ...]:
    names = []
    for at, tool in enumerate(tools):
        data = fields.table(tool, f"tools[{at}]")
        kind = fields.text(data, "type")
        name = fields.text(fields.table(data.get(kind), f"tools[{at}].{kind}"), "name")
        if kind == "function":
            names.append(name)
    return tuple(names)


def parse(body: dict[str, Any], headers: dict[str, str]) -> Ask:
    """
    Args:
        body: the request.
        headers: its headers in lower case.

    Raises:
        RequestError: the request breaks the format.
    """
    model = fields.text(body, "model")
    messages = fields.items(body, "messages")
    if not messages:
        raise RequestError("messages: at least one message is required")
    fields.refuse(body, "audio", "web_search_options")
    if "audio" in fields.items(body, "modalities"):
        raise RequestError("modalities: the model fixture has no voice")
    if body.get("n") not in (None, 1):
        raise RequestError("n: the model fixture gives one answer")
    turns = [
        _turn(fields.table(message, f"messages[{at}]"), f"messages[{at}]")
        for at, message in enumerate(messages)
    ]
    tools = fields.items(body, "tools")
    return Ask(
        model=model,
        turns=tuple(
            Turn(KINDS[role], text, ids) for role, text, ids in turns if role in KINDS
        ),
        system=tuple(text for role, text, _ in turns if role in SYSTEM),
        tools=tuple(tools),
        tool_names=_functions(tools),
        stream=fields.flag(body, "stream"),
        max_tokens=fields.limit(body, 1, "max_completion_tokens", "max_tokens"),
        body=body,
    )


def _usage(spoken: Spoken) -> dict[str, Any]:
    return {
        "prompt_tokens": spoken.input_tokens,
        "completion_tokens": spoken.output_tokens,
        "total_tokens": spoken.input_tokens + spoken.output_tokens,
        "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
        "completion_tokens_details": {
            "reasoning_tokens": 0,
            "audio_tokens": 0,
            "accepted_prediction_tokens": 0,
            "rejected_prediction_tokens": 0,
        },
    }


def _calls(ask: Ask, spoken: Spoken) -> list[dict[str, Any]]:
    return [
        {
            "id": f"call_{ask.digest(NAME, at)[:24]}",
            "type": "function",
            "function": {"name": call.name, "arguments": call.arguments},
        }
        for at, call in enumerate(spoken.calls)
    ]


def _head(ask: Ask, kind: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{ask.digest(NAME)[:29]}",
        "object": kind,
        "created": fields.CREATED,
        "model": ask.model,
        "service_tier": "default",
        "system_fingerprint": "fp_model_fixture",
    }


def whole(ask: Ask, spoken: Spoken) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": spoken.text or None,
        "refusal": None,
        "annotations": [],
    }
    if spoken.calls:
        message["tool_calls"] = _calls(ask, spoken)
    choice = {
        "index": 0,
        "message": message,
        "logprobs": None,
        "finish_reason": FINISH[spoken.finish],
    }
    head = _head(ask, "chat.completion")
    return {**head, "choices": [choice], "usage": _usage(spoken)}


def _deltas(spoken: Spoken, calls: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    yield {"role": "assistant", "content": "" if spoken.text else None}
    for piece in tokens.pieces(spoken.text):
        yield {"content": piece}
    for at, call in enumerate(calls):
        function = call["function"]
        opened = {**call, "function": {"name": function["name"], "arguments": ""}}
        yield {"tool_calls": [{"index": at, **opened}]}
        for piece in tokens.pieces(function["arguments"]):
            yield {"tool_calls": [{"index": at, "function": {"arguments": piece}}]}


def _chunk(head: dict[str, Any], delta: dict[str, Any], finish: str | None) -> bytes:
    choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
    return event({**head, "choices": [choice]})


def _sent(
    head: dict[str, Any], spoken: Spoken, calls: list[dict[str, Any]]
) -> Iterator[bytes]:
    for delta in _deltas(spoken, calls):
        yield _chunk(head, delta, None)
    yield _chunk(head, {}, FINISH[spoken.finish])
    if "usage" in head:
        yield event({**head, "choices": [], "usage": _usage(spoken)})
    yield b"data: [DONE]\n\n"


def events(ask: Ask, spoken: Spoken) -> Iterator[bytes]:
    options = fields.table(ask.body.get("stream_options") or {}, "stream_options")
    head = _head(ask, "chat.completion.chunk")
    if fields.flag(options, "include_usage"):
        head["usage"] = None
    return _sent(head, spoken, _calls(ask, spoken))
