from __future__ import annotations

import unittest

from model_fixture.answers import accidents
from model_fixture.answers.accidents import Switchboard, parse

LIMIT = {"kind": "limit", "retry_after": 7}


class ParseTest(unittest.TestCase):
    def test_every_kind_is_understood_and_shown_as_it_came(self) -> None:
        for data in (
            {"kind": "slow", "seconds": 1.5},
            LIMIT,
            {"kind": "cut"},
            {"kind": "broken_tool_call", "times": 3},
            {"kind": "too_long", "tokens": 5000},
            {"kind": "server_error", "status": 529},
            {"kind": "wrong_key"},
        ):
            with self.subTest(data):
                self.assertEqual(parse(data).shown(), data)

    def test_what_names_no_accident_is_refused(self) -> None:
        for data in (
            None,
            {},
            {"kind": "flood"},
            {"kind": "slow"},
            {"kind": "slow", "seconds": 0},
            {"kind": "slow", "seconds": True},
            {"kind": "limit", "retry_after": 1.5},
            {"kind": "server_error", "status": 404},
            {"kind": "cut", "seconds": 1},
            {"kind": "cut", "times": 0},
            {"kind": "cut", "times": None},
        ):
            with self.subTest(data), self.assertRaises(ValueError):
                parse(data)


class SwitchboardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.board = Switchboard()

    def _next(self, *, tools: bool) -> str | None:
        hit = self.board.refusal() or self.board.answer(text=True, tools=tools)
        return None if hit is None else hit.kind

    def test_accidents_hit_in_the_order_they_were_switched_on(self) -> None:
        self.board.arm(parse({"kind": "cut", "times": 1}))
        self.board.arm(parse({**LIMIT, "times": 2}))

        seen = [self._next(tools=False) for _ in range(4)]

        self.assertEqual(seen, [accidents.CUT, accidents.LIMIT, accidents.LIMIT, None])

    def test_without_times_an_accident_hits_until_it_is_switched_off(self) -> None:
        self.board.arm(parse(LIMIT))
        seen = [self._next(tools=False) for _ in range(2)]

        self.board.disarm()

        self.assertEqual(seen, [accidents.LIMIT] * 2)
        self.assertIsNone(self._next(tools=False))

    def test_an_accident_waits_for_an_answer_it_fits(self) -> None:
        self.board.arm(parse({"kind": "broken_tool_call", "times": 1}))

        self.assertIsNone(self._next(tools=False))
        self.assertEqual(self._next(tools=True), accidents.BROKEN_TOOL_CALL)
        self.assertEqual(self.board.armed(), [])
