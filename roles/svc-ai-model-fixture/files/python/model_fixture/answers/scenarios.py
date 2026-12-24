from __future__ import annotations

import json
import re
import threading
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from model_fixture.answers import accidents, tokens

if TYPE_CHECKING:
    from collections.abc import Container
    from pathlib import Path

    from model_fixture.answers.accidents import Accident
    from model_fixture.asked.conversation import Ask

PATTERN = "*.toml"
FIELDS = ("last_message", "tool_result", "model")
WAYS = ("equals", "contains", "regex")
TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class ScenarioError(ValueError):
    pass


@dataclass(frozen=True)
class Matcher:
    """
    Args:
        way: ``equals``, ``contains`` or ``regex``.
        text: what is compared.
    """

    way: str
    text: str

    def matches(self, value: str) -> bool:
        if self.way == "equals":
            return value.strip() == self.text.strip()
        if self.way == "contains":
            return self.text in value
        return re.search(self.text, value) is not None


@dataclass(frozen=True)
class ToolCall:
    """
    Args:
        name: the tool the pretended model calls.
        arguments: its arguments as compact JSON.
    """

    name: str
    arguments: str


@dataclass(frozen=True)
class Answer:
    """
    Args:
        text: what the pretended model says; empty when it only calls tools.
        tool_calls: the tools it calls.
        input_tokens: the count to report instead of the counted one.
        output_tokens: the same for the answer.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    input_tokens: int | None
    output_tokens: int | None

    def counted(self) -> int:
        calls = (
            part for call in self.tool_calls for part in (call.name, call.arguments)
        )
        return tokens.count(self.text, *calls)


@dataclass(frozen=True)
class Scenario:
    """
    Args:
        name: unique over the whole folder.
        match: field to matcher; all of them have to match.
        answer: ``None`` when the accident refuses every request.
        accident: what goes wrong, if anything.
    """

    name: str
    match: dict[str, Matcher]
    answer: Answer | None
    accident: Accident | None

    def matches(self, ask: Ask) -> bool:
        """
        Args:
            ask: the request.

        Returns:
            Whether every matcher fits. A request that hands in tool results
            only meets scenarios with a ``tool_result``, and the other way
            round, so one conversation walks from scenario to scenario.
        """
        results = ask.tool_results
        if ("tool_result" in self.match) != bool(results):
            return False
        seen = {
            "last_message": () if ask.last_message is None else (ask.last_message,),
            "tool_result": results,
            "model": (ask.model,),
        }
        return all(
            any(matcher.matches(value) for value in seen[field])
            for field, matcher in self.match.items()
        )


@dataclass(frozen=True)
class Book:
    """
    Args:
        models: every model name the fixture offers, sorted.
        scenarios: in the order they are tried.
        errors: one line per mistake in the folder; a book with errors
            answers nothing.
    """

    models: tuple[str, ...]
    scenarios: tuple[Scenario, ...]
    errors: tuple[str, ...]

    def find(self, ask: Ask) -> Scenario | None:
        return next((item for item in self.scenarios if item.matches(ask)), None)


def _table(data: Any, known: tuple[str, ...], where: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ScenarioError(f"{where} must be a table")
    if unknown := sorted(set(data) - set(known)):
        raise ScenarioError(f"{where} does not know {', '.join(unknown)}")
    return data


def _text(data: dict[str, Any], key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ScenarioError(f"{where}{key} must be a text")
    return value


def _matcher(data: Any, field: str) -> Matcher:
    if isinstance(data, str):
        return Matcher("equals", data)
    where = f"match.{field}"
    table = _table(data, WAYS, where)
    if len(table) != 1:
        raise ScenarioError(f"{where} needs exactly one of {', '.join(WAYS)}")
    (way,) = table
    text = _text(table, way, f"{where}.")
    if way == "regex":
        try:
            re.compile(text)
        except re.error as exc:
            raise ScenarioError(f"{where}.regex is no pattern: {exc}") from exc
    return Matcher(way, text)


def _arguments(data: Any, where: str) -> str:
    try:
        value = json.loads(data) if isinstance(data, str) else data
        text = json.dumps(value, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ScenarioError(f"{where} is no JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ScenarioError(f"{where} must be a table or the text of a JSON object")
    return text


def _tool_call(data: Any, where: str) -> ToolCall:
    table = _table(data, ("name", "arguments"), where)
    name = _text(table, "name", f"{where}.")
    if not TOOL_NAME.fullmatch(name):
        raise ScenarioError(f"{where}.name must match {TOOL_NAME.pattern}")
    if "arguments" not in table:
        raise ScenarioError(f"{where}.arguments is missing")
    return ToolCall(name, _arguments(table["arguments"], f"{where}.arguments"))


def _tool_calls(table: dict[str, Any]) -> tuple[ToolCall, ...]:
    if "tool_calls" not in table:
        return ()
    calls = table["tool_calls"]
    if not isinstance(calls, list) or not calls:
        raise ScenarioError("answer.tool_calls must list at least one call")
    return tuple(
        _tool_call(call, f"answer.tool_calls[{at}]") for at, call in enumerate(calls)
    )


def _usage(table: dict[str, Any]) -> tuple[int | None, int | None]:
    if "usage" not in table:
        return None, None
    names = ("input_tokens", "output_tokens")
    usage = _table(table["usage"], names, "answer.usage")
    for name, value in usage.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ScenarioError(f"answer.usage.{name} must be a whole number")
    return usage.get(names[0]), usage.get(names[1])


def _answer(data: Any) -> Answer:
    table = _table(data, ("text", "tool_calls", "usage"), "answer")
    text = _text(table, "text", "answer.") if "text" in table else ""
    calls = _tool_calls(table)
    if not text and not calls:
        raise ScenarioError("answer needs a text or tool_calls")
    return Answer(text, calls, *_usage(table))


def _accident(table: dict[str, Any], answer: Answer | None) -> Accident | None:
    if "accident" not in table:
        if answer is None:
            raise ScenarioError("answer is missing")
        return None
    try:
        accident = accidents.parse(table["accident"])
    except ValueError as exc:
        raise ScenarioError(f"accident: {exc}") from exc
    if answer is None:
        if accident.refuses and accident.times is None:
            return accident
        raise ScenarioError(f"answer is missing; {accident.kind} does not replace it")
    if not accident.fits(text=bool(answer.text), tools=bool(answer.tool_calls)):
        needed = "tool_calls" if accident.kind == accidents.BROKEN_TOOL_CALL else "text"
        raise ScenarioError(f"accident: {accident.kind} needs an answer with {needed}")
    return accident


def _scenario(data: Any, models: set[str], taken: Container[str]) -> Scenario:
    known = ("name", "match", "answer", "accident")
    table = _table(data, known, "scenario")
    name = _text(table, "name", "")
    if name in taken:
        raise ScenarioError(f"the name {name!r} is taken")
    match = _table(table.get("match"), FIELDS, "match")
    if not match:
        raise ScenarioError(f"match needs at least one of {', '.join(FIELDS)}")
    matchers = {field: _matcher(value, field) for field, value in match.items()}
    wanted = matchers.get("model")
    if wanted is not None and not any(map(wanted.matches, models)):
        raise ScenarioError("match.model fits none of the models the folder lists")
    answer = _answer(table["answer"]) if "answer" in table else None
    return Scenario(name, matchers, answer, _accident(table, answer))


def _models(data: dict[str, Any]) -> set[str]:
    if "models" not in data:
        return set()
    models = data["models"]
    if not isinstance(models, list) or not all(
        isinstance(name, str) and name.strip() for name in models
    ):
        raise ScenarioError("models must be a list of names")
    return set(models)


def _listed(data: dict[str, Any]) -> list[Any]:
    if "scenario" not in data:
        return []
    if not isinstance(data["scenario"], list):
        raise ScenarioError("write [[scenario]] with two brackets")
    return data["scenario"]


def _file(path: Path, errors: list[str]) -> dict[str, Any]:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        table = _table(data, ("models", "scenario"), "the file")
        return {"models": _models(table), "scenario": _listed(table)}
    except (OSError, ValueError) as exc:
        errors.append(f"{path.name}: {exc}")
        return {"models": set(), "scenario": []}


def read(folder: Path) -> Book:
    """
    Args:
        folder: the scenario folder.

    Returns:
        The scenarios of every ``*.toml`` file directly in *folder*, file by
        file in the order of their names, and every mistake found on the way.
    """
    errors: list[str] = []
    files = {path.name: _file(path, errors) for path in sorted(folder.glob(PATTERN))}
    models = {name for table in files.values() for name in table["models"]}
    if not models and not errors:
        errors.append(f"no {PATTERN} file in the scenario folder lists any models")
    scenarios: dict[str, Scenario] = {}
    for file, table in files.items():
        for at, data in enumerate(table["scenario"], start=1):
            try:
                scenario = _scenario(data, models, scenarios)
            except ScenarioError as exc:
                errors.append(f"{file}: scenario {at}: {exc}")
                continue
            scenarios[scenario.name] = scenario
    return Book(tuple(sorted(models)), tuple(scenarios.values()), tuple(errors))


class Shelf:
    """
    Args:
        folder: the scenario folder, read again whenever a file in it changes.
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._lock = threading.Lock()
        self._seen: tuple[Any, ...] | None = None
        self._book = Book((), (), ())

    def book(self) -> Book:
        with self._lock:
            seen = self._state()
            if seen != self._seen:
                self._book = read(self._folder)
                self._seen = seen
            return self._book

    def _state(self) -> tuple[Any, ...]:
        state = []
        for path in sorted(self._folder.glob(PATTERN)):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            state.append(
                (
                    path.name,
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                )
            )
        return tuple(state)
