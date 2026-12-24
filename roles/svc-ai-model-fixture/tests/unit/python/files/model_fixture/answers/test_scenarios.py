from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from _running_fixture import RunningFixture
from model_fixture.answers import scenarios

HEAD = 'models = ["fixture"]\n[[scenario]]\nname = "one"\n'
MATCH = 'match = { last_message = "Hello" }\n'
TEXT = 'answer = { text = "Hello." }\n'


class ReadTest(unittest.TestCase):
    def _read(self, **files: str) -> scenarios.Book:
        with tempfile.TemporaryDirectory() as folder:
            for name, text in files.items():
                Path(folder, f"{name}.toml").write_text(text, encoding="utf-8")
            return scenarios.read(Path(folder))

    def test_a_folder_without_models_is_a_mistake(self) -> None:
        self.assertTrue(self._read().errors)
        self.assertTrue(self._read(empty="").errors)
        self.assertEqual(self._read(one=HEAD + MATCH + TEXT).errors, ())

    def test_every_mistake_is_found_and_the_file_named(self) -> None:
        for mistake in (
            "models = 5",
            "scenario = 5",
            "no toml",
            HEAD + TEXT,
            HEAD + "match = {}\n" + TEXT,
            HEAD + 'match = { question = "Hello" }\n' + TEXT,
            HEAD + 'match = { last_message = "" }\n' + TEXT,
            HEAD + 'match = { last_message = { regex = "(" } }\n' + TEXT,
            HEAD
            + 'match = { last_message = { equals = "a", contains = "b" } }\n'
            + TEXT,
            HEAD + 'match = { model = "other" }\n' + TEXT,
            HEAD + MATCH,
            HEAD + MATCH + "answer = {}",
            HEAD + MATCH + "answer = { tool_calls = [] }",
            HEAD + MATCH + 'answer = { tool_calls = [{ name = "a" }] }',
            HEAD
            + MATCH
            + 'answer = { tool_calls = [{ name = "a", arguments = "[" }] }',
            HEAD + MATCH + 'answer = { text = "a", usage = { input_tokens = -1 } }',
            HEAD + MATCH + 'accident = { kind = "cut" }',
            HEAD + MATCH + TEXT + 'accident = { kind = "broken_tool_call" }',
            HEAD + MATCH + TEXT + 'accident = { kind = "flood" }',
        ):
            with self.subTest(mistake):
                errors = self._read(good=HEAD + MATCH + TEXT, wrong=mistake).errors

                self.assertEqual([error[:11] for error in errors], ["wrong.toml:"])

    def test_a_name_is_taken_once_in_the_whole_folder(self) -> None:
        text = HEAD + MATCH + TEXT

        self.assertEqual(len(self._read(a=text, b=text).errors), 1)

    def test_a_refusal_needs_no_answer(self) -> None:
        book = self._read(a=HEAD + MATCH + 'accident = { kind = "wrong_key" }')

        self.assertEqual(book.errors, ())
        self.assertIsNone(book.scenarios[0].answer)


class ScenarioDoorTest(RunningFixture, unittest.TestCase):
    def _ask(self, text: str, model: str) -> Any:
        body = {"model": model, "messages": [{"role": "user", "content": text}]}
        return self.call("POST", "/v1/chat/completions", body)

    def _said(self, text: str, model: str) -> str:
        return self._ask(text, model).data["choices"][0]["message"]["content"]

    def test_a_new_file_answers_without_a_restart(self) -> None:
        self.assertEqual(self._ask("Good night", "fixture-small").status, 400)

        self.write(
            "night.toml",
            """
            [[scenario]]
            name = "night"
            match = { last_message = { contains = "night" } }
            answer = { text = "Sleep well." }
            """,
        )

        self.assertEqual(self._said("Good night", "fixture-small"), "Sleep well.")

    def test_a_removed_file_answers_no_longer(self) -> None:
        self.write("scenarios.toml", 'models = ["fixture-small"]')

        self.assertEqual(self._ask("Hello", "fixture-small").status, 400)

    def test_the_first_match_in_the_order_of_the_file_names_wins(self) -> None:
        for name in ("b", "a"):
            self.write(
                f"{name}.toml",
                f"""
                [[scenario]]
                name = "{name}"
                match = {{ last_message = {{ regex = "^Who" }} }}
                answer = {{ text = "{name}" }}
                """,
            )

        self.assertEqual(self._said("Who is there?", "fixture-small"), "a")

    def test_the_model_name_picks_the_scenario(self) -> None:
        self.write(
            "size.toml",
            """
            [[scenario]]
            name = "large"
            match = { last_message = "Size?", model = "fixture-large" }
            answer = { text = "Large." }

            [[scenario]]
            name = "small"
            match = { last_message = "Size?" }
            answer = { text = "Small." }
            """,
        )

        self.assertEqual(self._said("Size?", "fixture-large"), "Large.")
        self.assertEqual(self._said("Size?", "fixture-small"), "Small.")

    def test_a_scenario_can_name_its_own_counts(self) -> None:
        self.write(
            "counts.toml",
            """
            [[scenario]]
            name = "counts"
            match = { last_message = "Count" }
            answer = { text = "Done.", usage = { input_tokens = 7000, output_tokens = 9 } }
            """,
        )

        usage = self._ask("Count", "fixture-small").data["usage"]

        self.assertEqual(
            (usage["prompt_tokens"], usage["completion_tokens"]), (7000, 9)
        )

    def test_a_broken_file_stops_every_answer_and_is_named(self) -> None:
        self.write("broken.toml", "[[scenario]]\nname = 'no match'")

        heard = self._ask("Hello", "fixture-small")
        state = self.call("GET", "/fixture")

        self.assertEqual(heard.status, 400)
        self.assertIn("broken.toml", heard.data["error"]["message"])
        self.assertEqual(state.status, 503)
        self.assertFalse(state.data["ready"])
        self.assertIn("broken.toml", state.data["errors"][0])
