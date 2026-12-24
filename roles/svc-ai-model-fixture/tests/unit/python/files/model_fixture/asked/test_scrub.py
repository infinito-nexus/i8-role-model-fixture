from __future__ import annotations

import json
import time
import unittest

from model_fixture.asked import scrub

SENT = ("hunter2-hunter2",)


class ScrubTest(unittest.TestCase):
    def test_a_sent_key_is_hidden_in_every_text(self) -> None:
        cleaned = scrub.clean({"input": [{"text": f"it is {SENT[0]}!"}]}, SENT)

        self.assertEqual(cleaned, {"input": [{"text": f"it is {scrub.HIDDEN}!"}]})

    def test_what_is_shaped_like_a_key_is_hidden(self) -> None:
        for key in (
            "sk-proj-0123456789abcdef",
            "ghp_0123456789abcdef0123",
            "xoxb-0123456789-abcdef",
            "AKIA0123456789ABCDEF",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl",
        ):
            with self.subTest(key):
                self.assertNotIn(key, scrub.text(f"use {key} now", ()))

    def test_what_a_name_calls_a_key_is_hidden(self) -> None:
        for name in (
            "api_key",
            "X-Api-Key",
            "password",
            "client_secret",
            "access_token",
            "masterKey",
            "sshKey",
            "tokens",
        ):
            with self.subTest(name):
                cleaned = scrub.clean({name: "short", "list": [{name: ["short"]}]}, ())

                self.assertNotIn("short", json.dumps(cleaned))

    def test_the_headers_of_a_remote_tool_are_hidden(self) -> None:
        cleaned = scrub.clean({"tools": [{"headers": {"X-Custom": "short"}}]}, ())

        self.assertEqual(cleaned, {"tools": [{"headers": {"X-Custom": scrub.HIDDEN}}]})

    def test_a_key_inside_the_arguments_of_a_call_is_hidden(self) -> None:
        cleaned = scrub.clean({"arguments": '{"password": "short", "a": 1}'}, ())

        self.assertEqual(
            json.loads(cleaned["arguments"]), {"password": scrub.HIDDEN, "a": 1}
        )

    def test_everything_below_the_name_of_a_key_is_hidden(self) -> None:
        for value in (
            [{"name": "a", "value": "short"}],
            {"value": "short", "more": {"deep": ["short"]}},
        ):
            for name in ("key", "ssh_keys", "secrets", "cookies", "http_headers"):
                with self.subTest(name, value=value):
                    for body in (
                        {name: value},
                        {"arguments": json.dumps({name: value})},
                    ):
                        cleaned = scrub.clean(body, ())

                        self.assertNotIn("short", json.dumps(cleaned))

    def test_a_key_used_as_a_name_is_hidden(self) -> None:
        key = f"sk-{'a1' * 10}"

        cleaned = scrub.clean({f"Bearer {key}": 1, key: {key: "a"}}, ())

        self.assertNotIn(key, json.dumps(cleaned))

    def test_what_follows_the_name_of_a_key_in_a_text_is_hidden(self) -> None:
        for told in (
            "API_KEY=hunter2 and more",
            ".env: OPENAI_API_KEY='hunter2'",
            "PASSWORD: hunter2",
            "curl -H 'X-Api-Key: hunter2' here",
            "curl -H 'Authorization: Token hunter2' here",
            "Cookie: a=1; session=hunter2",
            'the config is {"password": "hunter2"}',
            'the config is "{\\"password\\": \\"hunter2\\"}"',
            "https://me:hunter2@example.org/",
            "https://example.org/?key=hunter2",
            "https://example.org/?a=1&access_token=hunter2&b=2",
            "-----BEGIN PRIVATE KEY-----\nhunter2\n-----END PRIVATE KEY-----",
            '{"password": "hunter2", "password": null}',
            "MASTER_KEY: hunter2",
            "masterKey: hunter2",
            "ssh-key=hunter2",
            "curl --key=hunter2",
            'the config is {"key": "hunter2"}',
            "access_tokens: hunter2",
            "PASSWORD='correct horse hunter2' and more",
            "PASSWORD='it\\'s hunter2'",
            'PASSWORD="it\'s hunter2"',
            'password = """correct hunter2"""',
            'PASSWORD="never closed hunter2',
            'the config is "{\\"password\\": \\"correct hunter2\\"}"',
            "DB_PASSWORD=ab,cd;ef&hunter2",
            "DB_PASSWORD=ab'hunter2",
        ):
            with self.subTest(told):
                self.assertNotIn("hunter2", scrub.clean({"text": told}, ())["text"])

    def test_what_stands_after_a_hidden_value_stays(self) -> None:
        for told, shown in (
            ("PASSWORD='a b' and more", f"PASSWORD='{scrub.HIDDEN}' and more"),
            ("PASSWORD=a,b and more", f"PASSWORD={scrub.HIDDEN} and more"),
        ):
            with self.subTest(told):
                self.assertEqual(scrub.text(told, ()), shown)

    def test_a_short_sent_key_is_hidden_as_a_word_of_its_own(self) -> None:
        cleaned = scrub.text("any key of a company, (any)", ("any",))

        self.assertEqual(cleaned, f"{scrub.HIDDEN} key of a company, ({scrub.HIDDEN})")

    def test_a_long_text_takes_no_longer_than_reading_it(self) -> None:
        for piece in (
            "eyJ-",
            "sk-",
            "token ",
            "secret:",
            "://",
            "[",
            "-----BEGIN ",
            "a_",
            "secret:'",
            "secret:'a ",
            "a_key",
            "secret: \\",
        ):
            with self.subTest(piece):
                started = time.monotonic()

                scrub.clean({"text": piece * (1_000_000 // len(piece))}, ("any",))

                self.assertLess(time.monotonic() - started, 3)

    def test_everything_else_stays_as_it_was(self) -> None:
        body = {
            "max_tokens": 5,
            "input_tokens": 7,
            "text": '{"a":  1}',
            "maxTokens": 5,
            "monkey": "a",
            "question": "How many max_tokens: 5? With input_tokens=7? The author asks: is any lamp on? The monkey has one key: a banana.",
            "tools": [{"properties": {"token_count": {"type": "integer"}}}],
            "stream": None,
        }

        self.assertEqual(scrub.clean(body, SENT), body)
