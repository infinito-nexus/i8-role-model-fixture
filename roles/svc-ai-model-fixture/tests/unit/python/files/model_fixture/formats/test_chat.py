from __future__ import annotations

import json
import unittest
from typing import Any

from _running_fixture import RunningFixture

PATH = "/v1/chat/completions"
TOOL = {"type": "function", "function": {"name": "lamp_set", "parameters": {}}}


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


class ChatDoorTest(RunningFixture, unittest.TestCase):
    def _ask(self, *messages: dict[str, Any], **more: Any) -> Any:
        body = {"model": "fixture-small", "messages": list(messages), **more}
        return self.call("POST", PATH, body)

    def test_an_answer_has_text_reason_and_counts(self) -> None:
        heard = self._ask(_user("Hello"))

        choice = heard.data["choices"][0]
        usage = heard.data["usage"]
        self.assertEqual(heard.status, 200)
        self.assertEqual(choice["message"]["content"], "Hello, I only pretend.")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (2, 6))
        self.assertEqual(usage["total_tokens"], 8)

    def test_the_same_question_gets_the_same_answer(self) -> None:
        self.assertEqual(self._ask(_user("Hello")), self._ask(_user("Hello")))

    def test_a_tool_is_called_and_its_result_answered(self) -> None:
        question = _user("Turn on the lamp.")

        called = self._ask(question, tools=[TOOL]).data["choices"][0]
        call = called["message"]["tool_calls"][0]
        result = {"role": "tool", "tool_call_id": call["id"], "content": "ok"}
        done = self._ask(question, called["message"], result, tools=[TOOL])

        self.assertEqual(called["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"state": "on"})
        self.assertEqual(
            done.data["choices"][0]["message"]["content"], "The lamp is on."
        )

    def test_a_stream_carries_the_same_answer_in_pieces(self) -> None:
        question = _user("Turn on the lamp.")
        whole = self._ask(question, tools=[TOOL]).data

        heard = self._ask(
            question, tools=[TOOL], stream=True, stream_options={"include_usage": True}
        )

        *chunks, counts, done = heard.events
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
        text = "".join(delta.get("content") or "" for delta in deltas)
        calls = [call for delta in deltas for call in delta.get("tool_calls", ())]
        said = whole["choices"][0]["message"]
        self.assertEqual(done, "[DONE]")
        self.assertGreater(len(calls), 2)
        self.assertEqual(text, said["content"])
        self.assertEqual(calls[0]["id"], said["tool_calls"][0]["id"])
        self.assertEqual(
            "".join(call["function"]["arguments"] for call in calls),
            said["tool_calls"][0]["function"]["arguments"],
        )
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(counts["usage"], whole["usage"])

    def test_a_question_without_a_scenario_is_shown_not_answered(self) -> None:
        heard = self._ask(_user("Sing a song."))

        self.assertEqual(heard.status, 400)
        self.assertEqual(heard.data["error"]["code"], "no_scenario")
        self.assertIn("Sing a song.", heard.data["error"]["message"])

    def test_a_tool_the_request_does_not_offer_is_never_called(self) -> None:
        heard = self._ask(_user("Turn on the lamp."))

        self.assertEqual(heard.status, 400)
        self.assertEqual(heard.data["error"]["code"], "tool_not_offered")

    def test_a_tool_the_request_forbids_is_never_called(self) -> None:
        heard = self._ask(_user("Turn on the lamp."), tools=[TOOL], tool_choice="none")
        text = self._ask(_user("Hello"), tools=[TOOL], tool_choice="none")

        self.assertEqual(heard.status, 400)
        self.assertEqual(heard.data["error"]["code"], "tool_not_offered")
        self.assertEqual(text.status, 200)

    def test_a_result_of_a_call_nobody_made_is_refused(self) -> None:
        question = _user("Turn on the lamp.")
        said = self._ask(question, tools=[TOOL]).data["choices"][0]["message"]
        result = {"role": "tool", "content": "ok"}
        for wrong in ({"tool_call_id": "call_other"}, {}):
            with self.subTest(wrong):
                heard = self._ask(question, said, {**result, **wrong})

                self.assertEqual(heard.status, 400)

    def test_an_earlier_refusal_is_read(self) -> None:
        part = {"type": "refusal", "refusal": "No."}

        heard = self._ask(
            _user("Hi"), {"role": "assistant", "content": [part]}, _user("Hello")
        )

        self.assertEqual(heard.status, 200)

    def test_an_error_shows_only_the_start_of_a_long_question(self) -> None:
        heard = self._ask(_user("x" * 50_000))

        self.assertEqual(heard.status, 400)
        self.assertIn("xxx [...]", heard.data["error"]["message"])
        self.assertLess(len(heard.text), 3000)

    def test_a_custom_tool_is_not_called_as_a_function(self) -> None:
        tool = {"type": "custom", "custom": {"name": "lamp_set"}}

        self.assertEqual(
            self._ask(_user("Turn on the lamp."), tools=[tool]).status, 400
        )

    def test_an_unknown_model_does_not_exist(self) -> None:
        heard = self._ask(_user("Hello"), model="other")

        self.assertEqual(heard.status, 404)
        self.assertEqual(heard.data["error"]["code"], "model_not_found")

    def test_a_request_without_a_key_is_refused(self) -> None:
        heard = self.call(
            "POST", PATH, {"model": "fixture-small", "messages": [_user("Hello")]}, {}
        )

        self.assertEqual(heard.status, 401)
        self.assertEqual(heard.data["error"]["code"], "invalid_api_key")

    def test_what_a_provider_would_refuse_is_refused(self) -> None:
        for broken in (
            {"messages": []},
            {"messages": "Hello"},
            {"messages": [{"role": "nobody", "content": "Hello"}]},
            {"tools": [{"type": "function"}]},
            {"max_tokens": 0},
            {"stream": "yes"},
            {"n": 2},
            {"web_search_options": {}},
            {"modalities": ["text", "audio"]},
        ):
            with self.subTest(broken):
                self.assertEqual(self._ask(_user("Hello"), **broken).status, 400)
