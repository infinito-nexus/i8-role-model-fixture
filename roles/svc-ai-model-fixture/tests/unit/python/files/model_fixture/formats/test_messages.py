from __future__ import annotations

import json
import unittest
from typing import Any

from _running_fixture import KEY, RunningFixture

PATH = "/v1/messages"
HEADERS = {"x-api-key": KEY, "anthropic-version": "2023-06-01"}
TOOL = {"name": "lamp_set", "input_schema": {"type": "object"}}


def _user(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


class MessagesDoorTest(RunningFixture, unittest.TestCase):
    def _ask(self, *messages: dict[str, Any], **more: Any) -> Any:
        body = {
            "model": "fixture-large",
            "max_tokens": 100,
            "messages": list(messages),
            **more,
        }
        return self.call("POST", PATH, body, HEADERS)

    def test_an_answer_has_text_reason_and_counts(self) -> None:
        heard = self._ask(_user("Hello"))

        usage = heard.data["usage"]
        self.assertEqual(heard.status, 200)
        self.assertEqual(heard.data["content"][0]["text"], "Hello, I only pretend.")
        self.assertEqual(heard.data["stop_reason"], "end_turn")
        self.assertEqual((usage["input_tokens"], usage["output_tokens"]), (2, 6))

    def test_a_tool_is_called_and_its_result_answered(self) -> None:
        question = _user("Turn on the lamp.")

        called = self._ask(question, tools=[TOOL]).data
        call = called["content"][-1]
        result = {"type": "tool_result", "tool_use_id": call["id"], "content": "ok"}
        done = self._ask(
            question,
            {"role": "assistant", "content": called["content"]},
            _user([result]),
            tools=[TOOL],
        )

        self.assertEqual(called["stop_reason"], "tool_use")
        self.assertEqual(call["input"], {"state": "on"})
        self.assertEqual(done.data["content"][0]["text"], "The lamp is on.")

    def test_a_tool_the_request_forbids_is_never_called(self) -> None:
        heard = self._ask(
            _user("Turn on the lamp."), tools=[TOOL], tool_choice={"type": "none"}
        )

        self.assertEqual(heard.status, 400)

    def test_a_result_of_a_call_nobody_made_is_refused(self) -> None:
        question = _user("Turn on the lamp.")
        said = self._ask(question, tools=[TOOL]).data["content"]
        result = {"type": "tool_result", "content": "ok"}
        for wrong in ({"tool_use_id": "toolu_other"}, {}):
            with self.subTest(wrong):
                heard = self._ask(
                    question,
                    {"role": "assistant", "content": said},
                    _user([{**result, **wrong}]),
                )

                self.assertEqual(heard.status, 400)

    def test_a_stream_carries_the_same_answer_in_pieces(self) -> None:
        question = _user("Turn on the lamp.")
        whole = self._ask(question, tools=[TOOL]).data

        events = self._ask(question, tools=[TOOL], stream=True).events

        deltas = [
            event["delta"] for event in events if event["type"] == "content_block_delta"
        ]
        text = "".join(delta.get("text", "") for delta in deltas)
        arguments = "".join(delta.get("partial_json", "") for delta in deltas)
        ended = events[-2]
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[0]["message"]["id"], whole["id"])
        self.assertEqual(events[1], {"type": "ping"})
        self.assertEqual(events[-1]["type"], "message_stop")
        self.assertEqual(text, whole["content"][0]["text"])
        self.assertEqual(json.loads(arguments), whole["content"][1]["input"])
        self.assertEqual(ended["delta"]["stop_reason"], "tool_use")
        self.assertEqual(
            ended["usage"]["output_tokens"], whole["usage"]["output_tokens"]
        )

    def test_the_tokens_of_a_request_are_counted_before_it_is_asked(self) -> None:
        body = {"model": "fixture-large", "messages": [_user("Hello")]}

        counted = self.call("POST", f"{PATH}/count_tokens", body, HEADERS)

        self.assertEqual(counted.data, {"input_tokens": 2})

    def test_a_question_without_a_scenario_is_shown_not_answered(self) -> None:
        heard = self._ask(_user("Sing a song."))

        self.assertEqual(heard.status, 400)
        self.assertEqual(heard.data["error"]["type"], "invalid_request_error")
        self.assertIn("Sing a song.", heard.data["error"]["message"])

    def test_a_system_text_may_stand_between_the_messages(self) -> None:
        system = {"role": "system", "content": "Be short."}

        heard = self._ask(system, _user("Hello"))

        self.assertEqual(heard.status, 200)
        self.assertGreater(heard.data["usage"]["input_tokens"], 2)

    def test_a_request_that_only_fills_the_cache_gets_no_text(self) -> None:
        heard = self._ask(_user("Hello"), max_tokens=0)

        self.assertEqual(heard.data["content"], [])
        self.assertEqual(heard.data["stop_reason"], "max_tokens")

    def test_a_tool_of_the_provider_needs_no_name(self) -> None:
        heard = self._ask(_user("Hello"), tools=[{"type": "mcp_toolset"}])

        self.assertEqual(heard.status, 200)

    def test_what_a_provider_would_refuse_is_refused(self) -> None:
        for broken in (
            {"messages": []},
            {"messages": [{"role": "tool", "content": "Hello"}]},
            {"max_tokens": None},
            {"max_tokens": -1},
            {"tools": ["lamp_set"]},
        ):
            with self.subTest(broken):
                self.assertEqual(self._ask(_user("Hello"), **broken).status, 400)
        without_version = self.call(
            "POST",
            PATH,
            {"model": "fixture-large", "max_tokens": 1, "messages": [_user("Hello")]},
            {"x-api-key": KEY},
        )
        self.assertEqual(without_version.status, 400)
