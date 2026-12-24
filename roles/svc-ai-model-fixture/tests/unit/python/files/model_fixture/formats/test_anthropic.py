from __future__ import annotations

import unittest

from _running_fixture import KEY, RunningFixture

VERSION = {"anthropic-version": "2023-06-01"}
OPENED = {"x-api-key": KEY, **VERSION}
ASKED = {
    "model": "fixture-large",
    "max_tokens": 1,
    "messages": [{"role": "user", "content": "Hello"}],
}


class AnthropicHouseTest(RunningFixture, unittest.TestCase):
    def test_the_models_come_as_anthropic_lists_them(self) -> None:
        listed = self.call("GET", "/v1/models", headers=OPENED).data
        one = self.call("GET", "/v1/models/fixture-small", headers=OPENED).data

        self.assertEqual(
            (listed["first_id"], listed["last_id"], listed["has_more"]),
            ("fixture-large", "fixture-small", False),
        )
        self.assertEqual(listed["data"][-1], one)
        self.assertEqual(one["type"], "model")

    def test_both_headers_carry_a_key(self) -> None:
        bearer = {"authorization": f"Bearer {KEY}", **VERSION}
        for headers, status in ((OPENED, 200), (bearer, 200), (VERSION, 401)):
            with self.subTest(sorted(headers)):
                heard = self.call("POST", "/v1/messages", ASKED, headers)

                self.assertEqual(heard.status, status)

    def test_an_error_has_the_type_its_status_stands_for(self) -> None:
        kinds = {
            429: "rate_limit_error",
            500: "api_error",
            529: "overloaded_error",
        }
        for status, kind in kinds.items():
            with self.subTest(status):
                accident = {"kind": "limit", "retry_after": 1, "times": 1}
                if status >= 500:
                    accident = {"kind": "server_error", "status": status, "times": 1}
                self.call("POST", "/fixture/accidents", accident)

                heard = self.call("POST", "/v1/messages", ASKED, OPENED)

                self.assertEqual(heard.status, status)
                self.assertEqual(heard.data["error"]["type"], kind)
                self.assertEqual(heard.data["request_id"], heard.headers["request-id"])
