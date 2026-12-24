from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

HELLO = "Hello"
LAMPS = "Turn on both lamps."
NAME = "lamp_set"
SCHEMA = {
    "type": "object",
    "properties": {"lamp": {"type": "string"}, "state": {"type": "string"}},
    "required": ["lamp", "state"],
}
CHAT_TOOL: Any = {"type": "function", "function": {"name": NAME, "parameters": SCHEMA}}
RESPONSES_TOOL: Any = {
    "type": "function",
    "name": NAME,
    "parameters": SCHEMA,
    "strict": False,
}
MESSAGES_TOOL: Any = {"name": NAME, "input_schema": SCHEMA}


@dataclass(frozen=True)
class Heard:
    """
    Args:
        text: the text.
        calls: name and parsed arguments of every tool call.
        counts: tokens of the request and of the answer.
        reason: why the answer ended, in the words of its format.
    """

    text: str | None
    calls: tuple[tuple[str, dict[str, str]], ...]
    counts: tuple[int, int]
    reason: str | None


def _called(calls: Any) -> tuple[tuple[str, dict[str, str]], ...]:
    return tuple((name, json.loads(arguments)) for name, arguments in calls)


def _chat_heard(completion: Any) -> Heard:
    choice = completion.choices[0]
    calls = [
        (call.function.name, call.function.arguments)
        for call in choice.message.tool_calls or ()
    ]
    usage = completion.usage
    return Heard(
        choice.message.content,
        _called(calls),
        (usage.prompt_tokens, usage.completion_tokens),
        choice.finish_reason,
    )


def _chat_streamed(chunks: Any) -> Heard:
    text, reason, counts = "", None, (0, 0)
    calls: dict[int, list[str]] = {}
    for chunk in chunks:
        if chunk.usage is not None:
            counts = (chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
        for choice in chunk.choices:
            text += choice.delta.content or ""
            reason = choice.finish_reason or reason
            for part in choice.delta.tool_calls or ():
                call = calls.setdefault(part.index, ["", ""])
                call[0] += part.function.name or ""
                call[1] += part.function.arguments or ""
    return Heard(text, _called(calls.values()), counts, reason)


def chat(client: Any, model: str, *, stream: bool) -> list[Heard]:
    """
    Args:
        client: an OpenAI client.
        model: the model to ask.
        stream: whether the answers come piece by piece.

    Returns:
        The greeting, the tool calls and the answer to their results.
    """

    def ask(messages: list[Any]) -> tuple[Heard, Any]:
        asked = {"model": model, "messages": messages, "tools": [CHAT_TOOL]}
        whole = client.chat.completions.create(**asked)
        if not stream:
            return _chat_heard(whole), whole
        options = {"include_usage": True}
        pieces = client.chat.completions.create(
            **asked, stream=True, stream_options=options
        )
        return _chat_streamed(pieces), whole

    question = {"role": "user", "content": LAMPS}
    greeting, _ = ask([{"role": "user", "content": HELLO}])
    called, whole = ask([question])
    said = whole.choices[0].message
    results = [
        {"role": "tool", "tool_call_id": call.id, "content": "ok"}
        for call in said.tool_calls
    ]
    done, _ = ask([question, said.model_dump(exclude_none=True), *results])
    return [greeting, called, done]


def _responses_heard(response: Any) -> Heard:
    calls = [
        (item.name, item.arguments)
        for item in response.output
        if item.type == "function_call"
    ]
    usage = response.usage
    return Heard(
        response.output_text,
        _called(calls),
        (usage.input_tokens, usage.output_tokens),
        response.status,
    )


def _responses_streamed(events: Any) -> Heard:
    text, reason, counts = "", None, (0, 0)
    calls: dict[int, list[str]] = {}
    for event in events:
        if event.type == "response.output_text.delta":
            text += event.delta
        added = event.type == "response.output_item.added"
        if added and event.item.type == "function_call":
            calls[event.output_index] = [event.item.name, ""]
        if event.type == "response.function_call_arguments.delta":
            calls[event.output_index][1] += event.delta
        if event.type == "response.completed":
            usage = event.response.usage
            counts = (usage.input_tokens, usage.output_tokens)
            reason = event.response.status
    return Heard(text, _called(calls.values()), counts, reason)


def responses(client: Any, model: str, *, stream: bool) -> list[Heard]:
    def ask(given: Any) -> tuple[Heard, Any]:
        asked = {"model": model, "input": given, "tools": [RESPONSES_TOOL]}
        whole = client.responses.create(**asked)
        if not stream:
            return _responses_heard(whole), whole
        return _responses_streamed(client.responses.create(**asked, stream=True)), whole

    question = {"role": "user", "content": LAMPS}
    greeting, _ = ask(HELLO)
    called, whole = ask([question])
    results = [
        {"type": "function_call_output", "call_id": item.call_id, "output": "ok"}
        for item in whole.output
        if item.type == "function_call"
    ]
    said = [item.model_dump(exclude_none=True) for item in whole.output]
    done, _ = ask([question, *said, *results])
    return [greeting, called, done]


def _messages_heard(message: Any) -> Heard:
    text = "".join(block.text for block in message.content if block.type == "text")
    calls = tuple(
        (block.name, block.input)
        for block in message.content
        if block.type == "tool_use"
    )
    usage = message.usage
    return Heard(
        text, calls, (usage.input_tokens, usage.output_tokens), message.stop_reason
    )


def messages(client: Any, model: str, *, stream: bool) -> list[Heard]:
    def ask(given: list[Any]) -> Any:
        asked = {
            "model": model,
            "max_tokens": 100,
            "messages": given,
            "tools": [MESSAGES_TOOL],
        }
        if not stream:
            return client.messages.create(**asked)
        with client.messages.stream(**asked) as pieces:
            return pieces.get_final_message()

    question = {"role": "user", "content": LAMPS}
    called = ask([question])
    results = [
        {"type": "tool_result", "tool_use_id": block.id, "content": "ok"}
        for block in called.content
        if block.type == "tool_use"
    ]
    said = [block.model_dump(exclude_none=True) for block in called.content]
    done = ask(
        [
            question,
            {"role": "assistant", "content": said},
            {"role": "user", "content": results},
        ]
    )
    greeting = ask([{"role": "user", "content": HELLO}])
    return [_messages_heard(item) for item in (greeting, called, done)]
