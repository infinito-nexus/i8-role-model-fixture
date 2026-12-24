from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

USER = "user"
ASSISTANT = "assistant"
TOOL = "tool"


class RequestError(Exception):
    """
    Args:
        message: what the provider's format does not allow.
        code: the machine-readable reason in the OpenAI formats.
    """

    status = 400

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class WebPageError(RequestError):
    status = 403


class NotFoundError(RequestError):
    status = 404


class NoLengthError(RequestError):
    status = 411


class TooBigError(RequestError):
    status = 413


class BrokenError(RequestError):
    status = 500


class NoJsonError(RequestError):
    status = 415


@dataclass(frozen=True)
class Turn:
    """
    Args:
        kind: ``user``, ``assistant`` or ``tool`` (the result of a tool).
        text: the text of the turn; a tool call is its JSON.
        ids: the ids of the tool calls an ``assistant`` turn makes, or the id
            of the call a ``tool`` turn answers.
    """

    kind: str
    text: str
    ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Ask:
    """
    Args:
        model: the model name as asked for.
        turns: the conversation, oldest first, without system texts.
        system: the system texts.
        tools: the tools the asker offers, as sent.
        tool_names: their names.
        stream: whether the answer goes out piece by piece.
        max_tokens: the longest answer the asker allows, if it says one.
        body: the request as sent.
    """

    model: str
    turns: tuple[Turn, ...]
    system: tuple[str, ...]
    tools: tuple[Any, ...]
    tool_names: tuple[str, ...]
    stream: bool
    max_tokens: int | None
    body: dict[str, Any] = field(repr=False)

    @property
    def last_message(self) -> str | None:
        spoken = [turn.text for turn in self.turns if turn.kind == USER]
        return spoken[-1] if spoken else None

    @property
    def tool_results(self) -> tuple[str, ...]:
        """
        Returns:
            The tool results nobody has answered yet: those after the last
            turn of the model.
        """
        open_results: list[str] = []
        for turn in reversed(self.turns):
            if turn.kind == ASSISTANT:
                break
            if turn.kind == TOOL:
                open_results.append(turn.text)
        return tuple(reversed(open_results))

    def texts(self) -> tuple[str, ...]:
        """
        Returns:
            Everything the token count of the request covers.
        """
        tools = tuple(json.dumps(tool, sort_keys=True) for tool in self.tools)
        return (*self.system, *(turn.text for turn in self.turns), *tools)

    def digest(self, *parts: object) -> str:
        """
        Args:
            parts: what tells several ids of one answer apart.

        Returns:
            64 hex characters that depend on the conversation and *parts* only.
        """
        turns = [[turn.kind, turn.text] for turn in self.turns]
        seed = json.dumps([self.model, self.system, turns, *map(str, parts)])
        return hashlib.sha256(seed.encode()).hexdigest()
