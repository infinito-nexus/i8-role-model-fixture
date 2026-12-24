from __future__ import annotations

import json
import unittest
from typing import Any

from _running_fixture import RunningFixture
from model_fixture.asked import scrub

PATH = "/v1/responses"
TOOL = {"type": "function", "name": "lamp_set", "parameters": {}}


class ResponsesDoorTest(RunningFixture, unittest.TestCase):
    def _ask(self, question: Any, **more: Any) -> Any:
        body = {"model": "fixture-small", "input": question, **more}
        return self.call("POST", PATH, body)

    def test_an_answer_has_text_state_and_counts(self) -> None:
        heard = self._ask("Hello")

        usage = heard.data["usage"]
        self.assertEqual(heard.status, 200)
        self.assertEqual(heard.data["status"], "completed")
        self.assertEqual(
            heard.data["output"][0]["content"][0]["text"], "Hello, I only pretend."
        )
        self.assertEqual((usage["input_tokens"], usage["output_tokens"]), (2, 6))

    def test_a_tool_is_called_and_its_result_answered(self) -> None:
        question = {"role": "user", "content": "Turn on the lamp."}

        said = self._ask([question], tools=[TOOL]).data["output"]
        call = said[-1]
        result = {
            "type": "function_call_output",
            "call_id": call["call_id"],
            "output": "ok",
        }
        done = self._ask([question, *said, result], tools=[TOOL])

        self.assertEqual(call["type"], "function_call")
        self.assertEqual(json.loads(call["arguments"]), {"state": "on"})
        self.assertEqual(
            done.data["output"][0]["content"][0]["text"], "The lamp is on."
        )

    def test_a_custom_tool_is_not_called_as_a_function(self) -> None:
        tool = {"type": "custom", "name": "lamp_set"}

        self.assertEqual(self._ask("Turn on the lamp.", tools=[tool]).status, 400)

    def test_a_tool_the_request_forbids_is_never_called(self) -> None:
        heard = self._ask("Turn on the lamp.", tools=[TOOL], tool_choice="none")

        self.assertEqual(heard.status, 400)
        self.assertEqual(heard.data["error"]["code"], "tool_not_offered")

    def test_a_result_of_a_call_nobody_made_is_refused(self) -> None:
        first = self._ask("Turn on the lamp.", tools=[TOOL]).data
        call = first["output"][-1]
        result = {"type": "function_call_output", "output": "ok"}
        for wrong in ({"call_id": "call_other"}, {"call_id": call["id"]}, {}):
            for more in (
                {
                    "question": [{**result, **wrong}],
                    "previous_response_id": first["id"],
                },
                {"question": [call, {**result, **wrong}]},
            ):
                with self.subTest(wrong, continued=len(more) > 1):
                    self.assertEqual(self._ask(**more).status, 400)

    def test_the_picture_of_a_computer_is_a_tool_result(self) -> None:
        shot = {"type": "computer_screenshot", "image_url": "data:image/png;base64,"}
        call = {"type": "computer_call", "call_id": "c"}
        result = {"type": "computer_call_output", "call_id": "c", "output": shot}
        question = {"role": "user", "content": "Turn on the lamp."}

        self._ask([question, call, result])

        self.assertEqual(self.asked()[-1]["tool_results"], [""])

    def test_a_kept_answer_is_continued_by_its_id(self) -> None:
        first = self._ask("Turn on the lamp.", tools=[TOOL]).data
        result = {
            "type": "function_call_output",
            "call_id": first["output"][-1]["call_id"],
            "output": "ok",
        }

        done = self._ask([result], previous_response_id=first["id"])

        self.assertEqual(
            done.data["output"][0]["content"][0]["text"], "The lamp is on."
        )
        self.assertEqual(self.asked()[-1]["last_message"], "Turn on the lamp.")

    def test_a_kept_conversation_holds_no_key_of_an_earlier_request(self) -> None:
        body = {"model": "fixture-small", "input": "Turn on the lamp.", "tools": [TOOL]}
        first = self.call("POST", PATH, body, {"Authorization": "Bearer lamp"}).data
        result = {
            "type": "function_call_output",
            "call_id": first["output"][-1]["call_id"],
            "output": "ok",
        }

        self._ask([result], previous_response_id=first["id"])

        self.assertEqual(
            self.asked()[-1]["last_message"], f"Turn on the {scrub.HIDDEN}."
        )

    def test_a_conversation_does_not_outgrow_the_longest_body(self) -> None:
        long = {"role": "user", "content": "x" * (self.body_bytes * 2 // 3)}
        question = [long, {"role": "user", "content": "Hello"}]
        first = self._ask(question)

        heard = self._ask(question, previous_response_id=first.data["id"])
        short = self._ask("Hello", previous_response_id=first.data["id"])

        self.assertEqual(first.status, 200)
        self.assertEqual(heard.status, 413)
        self.assertEqual(short.status, 200)

    def test_an_answer_nobody_kept_is_not_continued(self) -> None:
        first = self._ask("Hello", store=False).data

        heard = self._ask("Hello", previous_response_id=first["id"])

        self.assertEqual(heard.status, 400)
        self.assertEqual(heard.data["error"]["code"], "previous_response_not_found")

    def test_a_stream_carries_the_same_answer_in_pieces(self) -> None:
        whole = self._ask("Turn on the lamp.", tools=[TOOL]).data

        events = self._ask("Turn on the lamp.", tools=[TOOL], stream=True).events

        text = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.output_text.delta"
        )
        arguments = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.function_call_arguments.delta"
        )
        self.assertEqual(events[0]["type"], "response.created")
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(events[-1]["response"], whole)
        self.assertEqual(text, whole["output"][0]["content"][0]["text"])
        self.assertEqual(arguments, whole["output"][1]["arguments"])
        self.assertEqual(
            [event["sequence_number"] for event in events], list(range(len(events)))
        )

    def test_a_question_without_a_scenario_is_shown_not_answered(self) -> None:
        heard = self._ask("Sing a song.")

        self.assertEqual(heard.status, 400)
        self.assertEqual(heard.data["error"]["code"], "no_scenario")
        self.assertIn("Sing a song.", heard.data["error"]["message"])

    def test_what_a_provider_would_refuse_is_refused(self) -> None:
        for broken in (
            {"input": []},
            {"input": 5},
            {"input": [{"role": "nobody", "content": "Hello"}]},
            {"input": [{"type": "item_reference", "id": "msg_1"}]},
            {"max_output_tokens": -1},
            {"background": True},
        ):
            with self.subTest(broken):
                self.assertEqual(
                    self._ask(**{"question": "Hello", **broken}).status, 400
                )
