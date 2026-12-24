from __future__ import annotations

from typing import TYPE_CHECKING, Any

from model_fixture.answers import accidents
from model_fixture.answers.reply import JSON_TYPE, Reply, as_json
from model_fixture.asked.body import decode
from model_fixture.asked.conversation import RequestError

if TYPE_CHECKING:
    from model_fixture.answers.accidents import Switchboard
    from model_fixture.answers.scenarios import Shelf
    from model_fixture.memory import Bounded, Journal

ROOT = "/fixture"
REQUESTS = f"{ROOT}/requests"
ACCIDENTS = f"{ROOT}/accidents"
RESET = f"{ROOT}/reset"


class Door:
    """
    Args:
        shelf: the scenarios.
        switchboard: the accidents.
        journal: what was asked.
        history: the kept conversations of the responses format.
    """

    def __init__(
        self,
        shelf: Shelf,
        switchboard: Switchboard,
        journal: Journal,
        history: Bounded,
    ) -> None:
        self._shelf = shelf
        self._switchboard = switchboard
        self._journal = journal
        self._history = history
        self.routes = {
            ("GET", ROOT): self._state,
            ("GET", REQUESTS): self._requests,
            ("GET", ACCIDENTS): self._armed,
            ("POST", ACCIDENTS): self._arm,
            ("DELETE", ACCIDENTS): self._disarm,
            ("POST", RESET): self._reset,
        }
        self.paths = {path for _, path in self.routes}

    def answer(self, method: str, path: str, raw: bytes) -> Reply:
        """
        Args:
            method: the HTTP method.
            path: a path below ``/fixture``.
            raw: the body.
        """
        route = self.routes.get((method, path))
        if route is None:
            known = ", ".join(f"{verb} {place}" for verb, place in self.routes)
            return as_json(404, {"error": f"no such door; there are {known}"})
        return route(raw)

    def _state(self, _raw: bytes) -> Reply:
        book = self._shelf.book()
        state = {
            "ready": not book.errors,
            "errors": list(book.errors),
            "models": list(book.models),
            "scenarios": [scenario.name for scenario in book.scenarios],
            "accidents": self._shown(),
            "requests": len(self._journal),
        }
        return as_json(503 if book.errors else 200, state)

    def _shown(self) -> list[dict[str, Any]]:
        return [accident.shown() for accident in self._switchboard.armed()]

    def _requests(self, _raw: bytes) -> Reply:
        return Reply(200, JSON_TYPE, self._journal.shown())

    def _armed(self, _raw: bytes) -> Reply:
        return as_json(200, {"accidents": self._shown()})

    def _arm(self, raw: bytes) -> Reply:
        try:
            self._switchboard.arm(accidents.parse(decode(raw)))
        except RequestError as exc:
            return as_json(exc.status, {"error": exc.message})
        except ValueError as exc:
            return as_json(400, {"error": str(exc)})
        return self._armed(raw)

    def _disarm(self, raw: bytes) -> Reply:
        self._switchboard.disarm()
        return self._armed(raw)

    def _reset(self, raw: bytes) -> Reply:
        self._switchboard.reset()
        self._journal.clear()
        self._history.clear()
        return self._state(raw)
