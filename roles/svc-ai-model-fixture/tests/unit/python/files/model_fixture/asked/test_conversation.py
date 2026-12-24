from __future__ import annotations

import unittest
from dataclasses import replace

from model_fixture.asked.conversation import ASSISTANT, TOOL, USER, Ask, Turn


def _ask(*turns: tuple[str, str]) -> Ask:
    return Ask(
        "fixture", tuple(Turn(*turn) for turn in turns), (), (), (), False, None, {}
    )


class AskTest(unittest.TestCase):
    def test_the_last_message_is_the_one_of_the_user(self) -> None:
        ask = _ask((USER, "one"), (ASSISTANT, "two"), (USER, "three"), (TOOL, "four"))

        self.assertEqual(ask.last_message, "three")
        self.assertIsNone(_ask((TOOL, "four")).last_message)

    def test_only_results_nobody_answered_are_open(self) -> None:
        ask = _ask(
            (USER, "one"),
            (TOOL, "old"),
            (ASSISTANT, "two"),
            (TOOL, "first"),
            (TOOL, "second"),
        )

        self.assertEqual(ask.tool_results, ("first", "second"))

    def test_an_id_depends_on_the_conversation_alone(self) -> None:
        same = _ask((USER, "one")).digest("id")

        self.assertEqual(_ask((USER, "one")).digest("id"), same)
        for other in (
            _ask((USER, "two")).digest("id"),
            replace(_ask((USER, "one")), model="other").digest("id"),
            _ask((USER, "one")).digest("other"),
        ):
            self.assertNotEqual(other, same)
