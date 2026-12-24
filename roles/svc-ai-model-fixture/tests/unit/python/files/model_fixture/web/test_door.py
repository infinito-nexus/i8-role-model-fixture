from __future__ import annotations

import http.client
import json
import time
import unittest
from typing import Any

from _running_fixture import KEY, RunningFixture

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
ACCIDENTS = "/fixture/accidents"
ANTHROPIC = {"x-api-key": KEY, "anthropic-version": "2023-06-01"}


class FixtureDoorTest(RunningFixture, unittest.TestCase):
    def _ask(self, path: str, text: str, **more: Any) -> Any:
        body: dict[str, Any] = {"model": "fixture-small", **more}
        if path == RESPONSES:
            return self.call("POST", path, {**body, "input": text})
        body["messages"] = [{"role": "user", "content": text}]
        if path == MESSAGES:
            return self.call("POST", path, {"max_tokens": 9000, **body}, ANTHROPIC)
        return self.call("POST", path, body)

    def _arm(self, **accident: Any) -> None:
        self.assertEqual(self.call("POST", ACCIDENTS, accident).status, 200)

    def test_the_state_names_models_scenarios_and_requests(self) -> None:
        self._ask(CHAT, "Hello")

        state = self.call("GET", "/fixture").data

        self.assertTrue(state["ready"])
        self.assertEqual(state["models"], ["fixture-large", "fixture-small"])
        self.assertEqual(state["scenarios"], ["greeting", "lamp asked", "lamp done"])
        self.assertEqual(state["requests"], 1)

    def test_a_limit_says_when_to_ask_again(self) -> None:
        for path in (CHAT, RESPONSES, MESSAGES):
            with self.subTest(path):
                self._arm(kind="limit", retry_after=7, times=1)

                hit, after = self._ask(path, "Hello"), self._ask(path, "Hello")

                self.assertEqual(hit.status, 429)
                self.assertEqual(hit.headers["retry-after"], "7")
                self.assertEqual(after.status, 200)

    def test_a_server_error_has_the_status_it_was_given(self) -> None:
        for path in (CHAT, RESPONSES, MESSAGES):
            with self.subTest(path):
                self._arm(kind="server_error", status=503, times=1)

                self.assertEqual(self._ask(path, "Hello").status, 503)

    def test_a_wrong_key_is_refused_though_the_key_is_right(self) -> None:
        for path in (CHAT, RESPONSES, MESSAGES):
            with self.subTest(path):
                self._arm(kind="wrong_key", times=1)

                self.assertEqual(self._ask(path, "Hello").status, 401)

    def test_a_slow_answer_comes_late_and_whole(self) -> None:
        self._arm(kind="slow", seconds=0.3, times=1)
        started = time.monotonic()

        heard = self._ask(CHAT, "Hello")

        self.assertGreaterEqual(time.monotonic() - started, 0.3)
        self.assertEqual(heard.status, 200)

    def test_a_client_that_hangs_up_frees_its_place(self) -> None:
        self._arm(kind="slow", seconds=20)
        body = json.dumps(
            {
                "model": "fixture-small",
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
        for _ in range(self.connections):
            waiting = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            headers = {"Authorization": f"Bearer {KEY}"}
            waiting.request(
                "POST", CHAT, body, {"Content-Type": "application/json", **headers}
            )
            waiting.close()
        started = time.monotonic()

        self.assertEqual(self.call("DELETE", ACCIDENTS).status, 200)

        self.assertLess(time.monotonic() - started, 5)

    def test_half_an_emoji_breaks_neither_answer_nor_requests(self) -> None:
        for path in (CHAT, RESPONSES, MESSAGES):
            with self.subTest(path):
                self.assertEqual(self._ask(path, "Hi \ud83d").status, 400)
                self.assertEqual(self.asked()[-1]["last_message"], "Hi \ud83d")

    def test_values_of_a_wrong_type_are_refused(self) -> None:
        for path, body in (
            (CHAT, {"model": "fixture-small", "messages": [{"role": []}]}),
            (RESPONSES, {"model": "fixture-small", "input": [{"role": []}]}),
            (ACCIDENTS, {"kind": ["slow"]}),
        ):
            with self.subTest(path):
                self.assertEqual(self.call("POST", path, body).status, 400)
        self.assertEqual(self._ask(CHAT, "[" * 50_000).status, 400)

    def test_a_cut_ends_the_connection_after_half_of_the_answer(self) -> None:
        for path in (CHAT, RESPONSES, MESSAGES):
            for stream in (False, True):
                with self.subTest(path, stream=stream):
                    self._arm(kind="cut", times=1)

                    with self.assertRaises(http.client.IncompleteRead) as caught:
                        self._ask(path, "Hello", stream=stream)

                    partial = caught.exception.partial
                    self.assertIn(b"{", partial)
                    self.assertNotIn(b"[DONE]", partial)
                    self.assertNotIn(b"_stop", partial)
                    self.assertNotIn(b"response.completed", partial)

    def test_a_broken_tool_call_has_arguments_that_are_no_json(self) -> None:
        tool = {"type": "function", "function": {"name": "lamp_set"}}
        self._arm(kind="broken_tool_call", times=1)

        plain = self._ask(CHAT, "Hello")
        broken = self._ask(CHAT, "Turn on the lamp.", tools=[tool])

        call = broken.data["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(plain.status, 200)
        with self.assertRaises(ValueError):
            json.loads(call["function"]["arguments"])

    def test_an_answer_that_is_too_long_stops_at_its_length(self) -> None:
        self._arm(kind="too_long", tokens=5000)

        chat = self._ask(CHAT, "Hello").data
        response = self._ask(RESPONSES, "Hello").data
        message = self._ask(MESSAGES, "Hello").data
        bounded = self._ask(MESSAGES, "Hello", max_tokens=50).data

        self.assertEqual(chat["choices"][0]["finish_reason"], "length")
        self.assertEqual(len(chat["choices"][0]["message"]["content"]), 20_000)
        self.assertEqual(response["status"], "incomplete")
        self.assertEqual(message["stop_reason"], "max_tokens")
        self.assertEqual(message["usage"]["output_tokens"], 5000)
        self.assertEqual(bounded["usage"]["output_tokens"], 50)

    def test_an_accident_of_a_scenario_hits_as_often_as_it_says(self) -> None:
        self.write(
            "flaky.toml",
            """
            [[scenario]]
            name = "flaky"
            match = { last_message = "Again" }
            answer = { text = "Finally." }
            accident = { kind = "server_error", status = 500, times = 2 }
            """,
        )

        seen = [self._ask(CHAT, "Again").status for _ in range(3)]
        self.call("POST", "/fixture/reset")

        self.assertEqual(seen, [500, 500, 200])
        self.assertEqual(self._ask(CHAT, "Again").status, 500)

    def test_accidents_are_listed_switched_off_and_checked(self) -> None:
        self._arm(kind="slow", seconds=9)
        listed = self.call("GET", ACCIDENTS).data

        self.assertEqual(listed, {"accidents": [{"kind": "slow", "seconds": 9}]})
        self.assertEqual(self.call("DELETE", ACCIDENTS).data, {"accidents": []})
        for wrong in ({}, {"kind": "flood"}, {"kind": "slow"}, {"kind": "cut", "x": 1}):
            with self.subTest(wrong):
                self.assertEqual(self.call("POST", ACCIDENTS, wrong).status, 400)
        self.assertEqual(self.call("GET", ACCIDENTS).data, {"accidents": []})

    def test_more_than_a_hundred_waiting_accidents_are_refused(self) -> None:
        for _ in range(100):
            self._arm(kind="cut", times=1)

        self.assertEqual(self.call("POST", ACCIDENTS, {"kind": "cut"}).status, 400)
        self.assertEqual(len(self.call("GET", ACCIDENTS).data["accidents"]), 100)
        self.call("DELETE", ACCIDENTS)
        self._arm(kind="cut")

    def test_what_was_asked_is_given_back(self) -> None:
        self._ask(CHAT, "Hello", temperature=0.5)
        self._ask(MESSAGES, "Sing a song.")

        first, second = self.asked()

        self.assertEqual(first["format"], "chat")
        self.assertEqual(first["body"]["temperature"], 0.5)
        self.assertEqual(first["scenario"], "greeting")
        self.assertEqual((second["format"], second["status"]), ("messages", 400))
        self.assertEqual(second["last_message"], "Sing a song.")
        self.assertIsNone(second["scenario"])

    def test_a_key_is_never_given_back_wherever_it_was(self) -> None:
        other = "hunter2-hunter2"
        self._ask(CHAT, f"My key is {KEY}")
        self._ask(CHAT, "Hello", metadata={"api_key": other}, model=KEY)
        self._ask(MESSAGES, "Hello", mcp_servers=[{"authorization_token": other}])
        self.call("POST", CHAT, {"model": "x"}, {"Authorization": KEY})
        self.call("POST", f"{CHAT}?key={KEY}", {"model": "x"})

        kept = self.call("GET", "/fixture/requests").text

        self.assertEqual(len(self.asked()), 5)
        self.assertNotIn(KEY, kept)
        self.assertNotIn(other, kept)

    def test_no_error_repeats_a_key(self) -> None:
        self.assertNotIn(KEY, self._ask(CHAT, f"My key is {KEY}").text)
        self.assertNotIn(KEY, self._ask(CHAT, "Hello", model=KEY).text)
        self.assertNotIn(KEY, self.call("GET", f"/v1/models/{KEY}").text)

    def test_a_reset_forgets_everything(self) -> None:
        kept = self._ask(RESPONSES, "Hello").data["id"]
        self._arm(kind="wrong_key")

        self.assertEqual(self.call("POST", "/fixture/reset").status, 200)

        self.assertEqual(self.asked(), [])
        self.assertEqual(self._ask(CHAT, "Hello").status, 200)
        self.assertEqual(
            self._ask(RESPONSES, "Hello", previous_response_id=kept).status, 400
        )

    def test_an_unknown_door_is_named_as_such(self) -> None:
        self.assertEqual(self.call("GET", "/fixture/nothing").status, 404)
        self.assertEqual(self.call("GET", "/v2/models").status, 404)
