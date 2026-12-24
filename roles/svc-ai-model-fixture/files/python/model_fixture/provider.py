from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from model_fixture.answers import accidents, tokens
from model_fixture.answers.reply import (
    LENGTH,
    STOP,
    TOOLS,
    Call,
    Reply,
    Spoken,
    as_json,
    as_stream,
    packed,
)
from model_fixture.asked import scrub
from model_fixture.asked.body import decode
from model_fixture.asked.conversation import (
    ASSISTANT,
    Ask,
    NotFoundError,
    RequestError,
    TooBigError,
    Turn,
)
from model_fixture.formats import anthropic, chat, messages, openai, responses

if TYPE_CHECKING:
    from types import ModuleType

    from model_fixture.answers.accidents import Accident, Switchboard
    from model_fixture.answers.scenarios import Answer, Book, Scenario, Shelf
    from model_fixture.memory import Bounded, Journal

FORMATS: dict[str, ModuleType] = {
    chat.PATH: chat,
    responses.PATH: responses,
    messages.PATH: messages,
}
KEY_HEADERS = ("authorization", "x-api-key", "api-key")
SHOWN_HEADERS = ("anthropic-beta", "anthropic-version", "user-agent")
PREVIOUS = "previous_response_id"
LONGEST_SHOWN = 2000
SPACES = re.compile(r"[\s,]+")
SCHEMES = ("", "basic", "bearer", "token")


@dataclass(frozen=True)
class Sent:
    """
    Args:
        raw: the body.
        headers: the headers in lower case.
    """

    raw: bytes
    headers: dict[str, str]

    @property
    def keys(self) -> tuple[str, ...]:
        """
        Returns:
            Everything in the headers that may be a key, whole and word by word.
        """
        values = [self.headers[name] for name in KEY_HEADERS if name in self.headers]
        words = [word for value in values for word in SPACES.split(value)]
        found = {*(value.strip() for value in values), *words}
        return tuple(sorted(word for word in found if word.lower() not in SCHEMES))

    def shown(self) -> dict[str, str]:
        """
        Returns:
            The headers a test may see.
        """
        return {
            name: scrub.text(self.headers[name], self.keys)
            for name in SHOWN_HEADERS
            if name in self.headers
        }


def _too_long(answer: Answer, size: int) -> str:
    repeated = f"{answer.text} "
    length = size * tokens.CHARACTERS
    return (repeated * (length // len(repeated) + 1))[:length]


def speak(ask: Ask, answer: Answer, accident: Accident | None) -> Spoken:
    """
    Args:
        ask: the request.
        answer: the answer of the scenario.
        accident: what goes wrong with it, if anything.
    """
    asked = answer.input_tokens
    if asked is None:
        asked = tokens.count(*ask.texts())
    if ask.max_tokens == 0:
        return Spoken("", (), LENGTH, asked, 0)
    kind = None if accident is None else accident.kind
    if kind == accidents.TOO_LONG:
        size = int(accident.value)
        if ask.max_tokens is not None:
            size = min(size, ask.max_tokens)
        return Spoken(_too_long(answer, size), (), LENGTH, asked, size)
    counted = answer.output_tokens
    if counted is None:
        counted = answer.counted()
    whole = kind != accidents.BROKEN_TOOL_CALL
    calls = tuple(
        Call(
            call.name,
            call.arguments if whole else call.arguments[: len(call.arguments) // 2],
            whole,
        )
        for call in answer.tool_calls
    )
    return Spoken(answer.text, calls, TOOLS if calls else STOP, asked, counted)


def _refused(form: ModuleType, ask: Ask, accident: Accident) -> Reply:
    if accident.kind == accidents.LIMIT:
        return form.HOUSE.limited(ask.model, int(accident.value))
    if accident.kind == accidents.WRONG_KEY:
        return form.HOUSE.error(401, form.HOUSE.WRONG_KEY)
    return form.HOUSE.broken(int(accident.value))


def _known(book: Book, model: str) -> None:
    if model not in book.models:
        raise NotFoundError(
            f"The model `{model}` does not exist or you do not have access to "
            f"it. The model fixture offers: {', '.join(book.models)}",
            "model_not_found",
        )


def _kept(turns: tuple[Turn, ...]) -> list[list[Any]]:
    return [[turn.kind, turn.text, turn.ids] for turn in turns]


def _answered(turns: tuple[Turn, ...]) -> None:
    """
    Args:
        turns: a whole conversation.

    Raises:
        RequestError: a tool result answers a call nobody made before it.
    """
    called: set[str] = set()
    for turn in turns:
        if turn.kind == ASSISTANT:
            called.update(turn.ids)
        elif not called.issuperset(turn.ids):
            raise RequestError(
                f"No tool call found for the tool result with id {turn.ids[0]!r}."
            )


class Provider:
    """
    Args:
        shelf: the scenarios.
        switchboard: the accidents.
        journal: what was asked.
        history: the conversations ``previous_response_id`` continues.
        longest: bytes such a conversation may have with the new request.
    """

    def __init__(
        self,
        shelf: Shelf,
        switchboard: Switchboard,
        journal: Journal,
        history: Bounded,
        longest: int,
    ) -> None:
        self._shelf = shelf
        self._switchboard = switchboard
        self._journal = journal
        self._history = history
        self._longest = longest

    def answer(self, path: str, sent: Sent) -> Reply:
        """
        Args:
            path: a path of :data:`FORMATS`.
            sent: the request.

        Returns:
            The reply; the request is in the journal by then.
        """
        form = FORMATS[path]
        entry: dict[str, Any] = {
            "format": form.NAME,
            "key_sent": form.HOUSE.key(sent.headers) is not None,
            "headers": sent.shown(),
            "body": None,
            "scenario": None,
            "accident": None,
        }
        try:
            reply = self._answer(form, sent, entry)
        except RequestError as exc:
            reply = self._error(form.HOUSE, sent, exc)
        self._journal.add({**entry, "status": reply.status})
        return reply

    def _error(self, house: ModuleType, sent: Sent, exc: RequestError) -> Reply:
        return house.error(exc.status, scrub.text(exc.message, sent.keys), exc.code)

    def _answer(self, form: ModuleType, sent: Sent, entry: dict[str, Any]) -> Reply:
        body = decode(sent.raw)
        entry["body"] = scrub.clean(body, sent.keys)
        if not entry["key_sent"]:
            return form.HOUSE.error(401, form.HOUSE.NO_KEY)
        ask = self._joined(form.parse(body, sent.headers))
        asked = {
            "model": ask.model,
            "last_message": ask.last_message,
            "tool_results": list(ask.tool_results),
        }
        entry.update(scrub.clean(asked, sent.keys), stream=ask.stream)
        _answered(ask.turns)
        accident = self._switchboard.refusal()
        scenario = None if accident is not None else self._scenario(ask, entry)
        if scenario is not None:
            entry["scenario"] = scenario.name
            accident = self._accident(scenario)
        entry["accident"] = None if accident is None else accident.kind
        if scenario is None or (accident is not None and accident.refuses):
            return _refused(form, ask, accident)
        return self._spoken(form, ask, scenario.answer, accident, sent.keys)

    def _joined(self, ask: Ask) -> Ask:
        previous = ask.body.get(PREVIOUS)
        if previous is None:
            return ask
        earlier = self._history.get(previous) if isinstance(previous, str) else None
        if earlier is None:
            raise RequestError(
                f"Previous response with id {previous!r} not found.",
                "previous_response_not_found",
            )
        before = (Turn(kind, text, tuple(ids)) for kind, text, ids in earlier)
        turns = (*before, *ask.turns)
        if len(packed(_kept(turns))) > self._longest:
            raise TooBigError(
                f"the whole conversation is longer than {self._longest} bytes"
            )
        return replace(ask, turns=turns)

    def _ready(self) -> Book:
        book = self._shelf.book()
        if book.errors:
            raise RequestError(
                f"model-fixture: broken scenarios: {'; '.join(book.errors)}"
            )
        return book

    def _scenario(self, ask: Ask, entry: dict[str, Any]) -> Scenario:
        book = self._ready()
        _known(book, ask.model)
        scenario = book.find(ask)
        if scenario is None:
            names = ("format", "model", "last_message", "tool_results")
            asked = json.dumps(
                {name: entry[name] for name in names}, ensure_ascii=False
            )
            if len(asked) > LONGEST_SHOWN:
                asked = f"{asked[:LONGEST_SHOWN]} [...]"
            known = ", ".join(repr(item.name) for item in book.scenarios)
            raise RequestError(
                f"model-fixture: no scenario matches. Asked: {asked} Known: {known}",
                "no_scenario",
            )
        calls = scenario.answer.tool_calls if scenario.answer else ()
        forbidden = ask.body.get("tool_choice") in ("none", {"type": "none"})
        offered = () if forbidden else ask.tool_names
        missing = [call.name for call in calls if call.name not in offered]
        if missing:
            raise RequestError(
                f"model-fixture: scenario {scenario.name!r} calls {missing}, "
                f"but the functions the request lets it call are {list(offered)}",
                "tool_not_offered",
            )
        return scenario

    def _accident(self, scenario: Scenario) -> Accident | None:
        answer = scenario.answer
        if answer is not None:
            switched = self._switchboard.answer(
                text=bool(answer.text), tools=bool(answer.tool_calls)
            )
            if switched is not None:
                return switched
        if scenario.accident is None:
            return None
        return self._switchboard.scenario(scenario.name, scenario.accident)

    def _spoken(
        self,
        form: ModuleType,
        ask: Ask,
        answer: Answer,
        accident: Accident | None,
        keys: tuple[str, ...],
    ) -> Reply:
        spoken = speak(ask, answer, accident)
        headers = form.HOUSE.headers(ask.digest(form.NAME))
        if ask.stream:
            reply = as_stream(form.events(ask, spoken), headers)
        else:
            reply = as_json(200, form.whole(ask, spoken), headers)
        kind = None if accident is None else accident.kind
        if kind == accidents.CUT:
            return replace(reply, cut=True)
        if form is responses and ask.body.get("store") is not False:
            turns = tuple(
                replace(turn, text=scrub.clean(turn.text, keys))
                for turn in (*ask.turns, form.turn(ask, spoken))
            )
            self._history.put(form.response_id(ask), _kept(turns))
        if kind == accidents.SLOW:
            return replace(reply, wait=accident.value)
        return reply

    def count(self, sent: Sent) -> Reply:
        """
        Args:
            sent: a request in Anthropic's format without the longest answer.
        """
        return self._looked_up(anthropic, sent, self._count)

    def _count(self, sent: Sent) -> dict[str, int]:
        body = decode(sent.raw)
        counted = messages.count(body, sent.headers)
        _known(self._ready(), body["model"])
        return counted

    def models(self, sent: Sent) -> Reply:
        """
        Args:
            sent: the request; ``anthropic-version`` picks the format, as
                nothing else tells the two apart.
        """
        house = anthropic if anthropic.VERSION in sent.headers else openai
        return self._looked_up(
            house, sent, lambda _: house.models(self._ready().models)
        )

    def model(self, name: str, sent: Sent) -> Reply:
        """
        Args:
            name: the model.
            sent: the request, in the format :meth:`models` tells.
        """
        house = anthropic if anthropic.VERSION in sent.headers else openai

        def look_up(_: Sent) -> dict[str, Any]:
            _known(self._ready(), name)
            return house.model(name)

        return self._looked_up(house, sent, look_up)

    def _looked_up(self, house: ModuleType, sent: Sent, look_up: Any) -> Reply:
        if house.key(sent.headers) is None:
            return house.error(401, house.NO_KEY)
        try:
            return as_json(200, look_up(sent), house.headers(house.NOBODY))
        except RequestError as exc:
            return self._error(house, sent, exc)
