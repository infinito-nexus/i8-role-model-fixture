from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Any

SLOW = "slow"
LIMIT = "limit"
CUT = "cut"
BROKEN_TOOL_CALL = "broken_tool_call"
TOO_LONG = "too_long"
SERVER_ERROR = "server_error"
WRONG_KEY = "wrong_key"

VALUES: dict[str, tuple[str, float, float] | None] = {
    SLOW: ("seconds", 0.001, 600),
    LIMIT: ("retry_after", 1, 86400),
    CUT: None,
    BROKEN_TOOL_CALL: None,
    TOO_LONG: ("tokens", 1, 20_000),
    SERVER_ERROR: ("status", 500, 599),
    WRONG_KEY: None,
}
REFUSALS = frozenset({LIMIT, SERVER_ERROR, WRONG_KEY})
WHOLE = frozenset({LIMIT, TOO_LONG, SERVER_ERROR})
MOST_TIMES = 1_000_000
MOST_WAITING = 100


@dataclass(frozen=True)
class Accident:
    """
    Args:
        kind: one of :data:`VALUES`.
        value: what the kind needs: seconds, a retry time, tokens or a status.
        times: how many requests it hits; ``None`` hits every one until it is
            switched off.
    """

    kind: str
    value: float | None
    times: int | None

    @property
    def refuses(self) -> bool:
        return self.kind in REFUSALS

    def fits(self, *, text: bool, tools: bool) -> bool:
        """
        Args:
            text: whether the answer it would hit has a text.
            tools: whether that answer calls a tool.
        """
        if self.kind == BROKEN_TOOL_CALL:
            return tools
        return text if self.kind == TOO_LONG else True

    def shown(self) -> dict[str, Any]:
        """
        Returns:
            The accident in the words that switch it on.
        """
        out: dict[str, Any] = {"kind": self.kind}
        spec = VALUES[self.kind]
        if spec is not None:
            out[spec[0]] = self.value
        if self.times is not None:
            out["times"] = self.times
        return out


def _is_number(value: Any, *, whole: bool) -> bool:
    if isinstance(value, bool):
        return False
    return isinstance(value, int if whole else (int, float))


def _value(data: dict[str, Any]) -> float | None:
    kind = data["kind"]
    if VALUES[kind] is None:
        return None
    name, least, most = VALUES[kind]
    value = data.get(name)
    if not _is_number(value, whole=kind in WHOLE) or not least <= value <= most:
        raise ValueError(f"{kind} needs {name} from {least:g} to {most:g}")
    return value


def _times(data: dict[str, Any]) -> int | None:
    if "times" not in data:
        return None
    times = data["times"]
    if not _is_number(times, whole=True) or not 1 <= times <= MOST_TIMES:
        raise ValueError(f"times must be a whole number from 1 to {MOST_TIMES}")
    return times


def parse(data: Any) -> Accident:
    """
    Args:
        data: the ``accident`` table of a scenario or the body of a call.

    Raises:
        ValueError: *data* names no accident, lacks its value or holds more.
    """
    if not isinstance(data, dict) or data.get("kind") not in tuple(VALUES):
        raise ValueError(f"kind must be one of {', '.join(VALUES)}")
    kind = data["kind"]
    known = {"kind", "times", *(VALUES[kind] or ())[:1]}
    if unknown := sorted(set(data) - known):
        raise ValueError(f"{kind} does not know {', '.join(unknown)}")
    return Accident(kind, _value(data), _times(data))


class Switchboard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._armed: list[Accident] = []
        self._hits: dict[str, int] = {}

    def arm(self, accident: Accident) -> None:
        """
        Args:
            accident: what to switch on, after the ones already waiting.

        Raises:
            ValueError: :data:`MOST_WAITING` accidents wait already.
        """
        with self._lock:
            if len(self._armed) >= MOST_WAITING:
                raise ValueError(f"{MOST_WAITING} accidents are switched on already")
            self._armed.append(accident)

    def armed(self) -> list[Accident]:
        with self._lock:
            return list(self._armed)

    def disarm(self) -> None:
        with self._lock:
            self._armed.clear()

    def reset(self) -> None:
        with self._lock:
            self._armed.clear()
            self._hits.clear()

    def refusal(self) -> Accident | None:
        """
        Returns:
            The oldest switched-on accident, used up by one hit, when it
            refuses a request whatever it asks.
        """
        with self._lock:
            if self._armed and self._armed[0].refuses:
                return self._use(0)
        return None

    def answer(self, *, text: bool, tools: bool) -> Accident | None:
        """
        Args:
            text: whether the answer has a text.
            tools: whether the answer calls a tool.

        Returns:
            The oldest switched-on accident that can hit such an answer, used
            up by one hit.
        """
        with self._lock:
            for at, accident in enumerate(self._armed):
                if accident.fits(text=text, tools=tools):
                    return self._use(at)
        return None

    def scenario(self, name: str, accident: Accident) -> Accident | None:
        """
        Args:
            name: the scenario the request matched.
            accident: its accident.

        Returns:
            The accident while it still hits, else ``None``.
        """
        if accident.times is None:
            return accident
        with self._lock:
            hits = self._hits[name] = self._hits.setdefault(name, 0) + 1
        return accident if hits <= accident.times else None

    def _use(self, at: int) -> Accident:
        accident = self._armed[at]
        if accident.times is not None:
            if accident.times == 1:
                del self._armed[at]
            else:
                self._armed[at] = replace(accident, times=accident.times - 1)
        return accident
