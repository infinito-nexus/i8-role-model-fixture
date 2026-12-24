from __future__ import annotations

import unittest

from _running_fixture import KEY
from model_fixture.answers import accidents
from model_fixture.answers.reply import LENGTH, STOP, TOOLS
from model_fixture.answers.scenarios import Answer, ToolCall
from model_fixture.asked.conversation import USER, Ask, Turn
from model_fixture.provider import Sent, speak


def _ask(max_tokens: int | None = None) -> Ask:
    return Ask("m", (Turn(USER, "12345678"),), (), (), (), False, max_tokens, {})


class SpeakTest(unittest.TestCase):
    def test_the_counts_are_the_counted_ones_unless_the_scenario_says_some(
        self,
    ) -> None:
        counted = speak(_ask(), Answer("123456789", (), None, None), None)
        said = speak(_ask(), Answer("123456789", (), 70, 9), None)

        self.assertEqual((counted.input_tokens, counted.output_tokens), (2, 3))
        self.assertEqual((said.input_tokens, said.output_tokens), (70, 9))
        self.assertEqual(counted.finish, STOP)

    def test_a_broken_tool_call_loses_half_of_its_arguments(self) -> None:
        answer = Answer("", (ToolCall("lamp_set", '{"state":"on"}'),), None, None)
        broken = accidents.parse({"kind": "broken_tool_call"})

        whole, half = speak(_ask(), answer, None), speak(_ask(), answer, broken)

        self.assertEqual(whole.finish, TOOLS)
        self.assertEqual(whole.calls[0].arguments, '{"state":"on"}')
        self.assertEqual(half.calls[0].arguments, '{"state')
        self.assertFalse(half.calls[0].whole)

    def test_a_text_that_is_too_long_respects_what_the_asker_allows(self) -> None:
        answer = Answer("Hello", (), None, None)
        long = accidents.parse({"kind": "too_long", "tokens": 1000})

        free, bounded = speak(_ask(), answer, long), speak(_ask(10), answer, long)

        self.assertEqual((len(free.text), free.output_tokens), (4000, 1000))
        self.assertEqual((len(bounded.text), bounded.output_tokens), (40, 10))
        self.assertEqual(bounded.finish, LENGTH)


class SentTest(unittest.TestCase):
    def test_a_key_is_known_with_and_without_the_word_before_it(self) -> None:
        for value in (
            f"Bearer {KEY}",
            f"Bearer  {KEY} ",
            f"Bearer other, Bearer {KEY}",
        ):
            with self.subTest(value):
                keys = Sent(b"", {"authorization": value}).keys

                self.assertIn(KEY, keys)
                self.assertNotIn("Bearer", keys)

    def test_a_key_in_a_shown_header_is_struck(self) -> None:
        sent = Sent(b"", {"x-api-key": KEY, "user-agent": f"test {KEY}", "cookie": "a"})

        self.assertEqual(list(sent.shown()), ["user-agent"])
        self.assertNotIn(KEY, sent.shown()["user-agent"])
