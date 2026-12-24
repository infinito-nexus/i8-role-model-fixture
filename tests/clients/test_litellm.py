from __future__ import annotations

import json
from typing import Any

import anthropic
import openai

from . import FIXTURE, KEY, MASTER_KEY, ClientTestCase, conversations, gateway
from .test_sdks import CHAT, MESSAGES, RESPONSES

LITELLM = gateway(FIXTURE)


class LiteLlmTest(ClientTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.openai = openai.OpenAI(
            base_url=f"{LITELLM}/v1", api_key=MASTER_KEY, max_retries=0
        )
        self.anthropic = anthropic.Anthropic(
            base_url=LITELLM, api_key=MASTER_KEY, max_retries=0
        )
        self.addCleanup(self.openai.close)
        self.addCleanup(self.anthropic.close)
        self.talks = (
            (conversations.chat, self.openai, "over-openai", "chat", CHAT),
            (conversations.chat, self.openai, "over-anthropic", "messages", CHAT),
            (
                conversations.responses,
                self.openai,
                "over-openai",
                "responses",
                RESPONSES,
            ),
            (
                conversations.responses,
                self.openai,
                "over-anthropic",
                "messages",
                RESPONSES,
            ),
            (
                conversations.messages,
                self.anthropic,
                "over-anthropic",
                "messages",
                MESSAGES,
            ),
            (
                conversations.messages,
                self.anthropic,
                "over-openai",
                "responses",
                MESSAGES,
            ),
        )

    def test_a_conversation_is_the_same_through_litellm(self) -> None:
        for talk, client, model, form, expected in self.talks:
            for stream in (False, True):
                with self.subTest(talk.__name__, model=model, stream=stream):
                    self.door("POST", "/fixture/reset")

                    self.assertEqual(talk(client, model, stream=stream), expected)

                    asked = self.asked()
                    self.assertEqual({entry["format"] for entry in asked}, {form})
                    self.assertEqual({entry["status"] for entry in asked}, {200})

    def test_litellm_knows_every_refusal(self) -> None:
        kinds: Any = (
            ({"kind": "limit", "retry_after": 3}, "RateLimitError"),
            ({"kind": "server_error", "status": 500}, "InternalServerError"),
            ({"kind": "wrong_key"}, "AuthenticationError"),
        )
        for talk, client, model, form, _ in self.talks:
            module = anthropic if client is self.anthropic else openai
            for accident, error in kinds:
                with self.subTest(talk.__name__, model=model, error=error):
                    self.door("POST", "/fixture/reset")
                    self.arm(**accident)

                    with self.assertRaises(getattr(module, error)):
                        talk(client, model, stream=False)

                    self.assertEqual(self.asked()[0]["format"], form)

    def _chat(self, model: str, text: str, **more: Any) -> Any:
        return self.openai.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": text}],
            tools=[conversations.CHAT_TOOL],
            **more,
        )

    def test_litellm_passes_every_broken_answer_on(self) -> None:
        for model in ("over-openai", "over-anthropic"):
            with self.subTest("too long", model=model):
                self.arm(kind="too_long", tokens=300, times=1)
                long = self._chat(model, conversations.HELLO, max_tokens=200)
                self.assertEqual(long.choices[0].finish_reason, "length")
                self.assertEqual(long.usage.completion_tokens, 200)
            with self.subTest("broken tool call", model=model):
                self.arm(kind="broken_tool_call", times=1)
                pieces = self._chat(model, conversations.LAMPS, stream=True)
                arguments = "".join(
                    part.function.arguments or ""
                    for chunk in pieces
                    for choice in chunk.choices
                    for part in choice.delta.tool_calls or ()
                    if part.index == 0
                )
                with self.assertRaises(ValueError):
                    json.loads(arguments)
            with self.subTest("cut", model=model):
                self.arm(kind="cut", times=1)
                with self.assertRaises(openai.APIError):
                    list(self._chat(model, conversations.HELLO, stream=True))
            with self.subTest("slow", model=model):
                self.arm(kind="slow", seconds=8, times=1)
                with self.assertRaises(openai.APIStatusError):
                    self._chat(model, conversations.HELLO)

    def test_no_key_of_litellm_is_given_back(self) -> None:
        with self.assertRaises(openai.BadRequestError):
            self._chat("over-openai", f"The keys are {KEY} and {MASTER_KEY}")

        (entry,) = self.asked()

        self.assertTrue(entry["key_sent"])
        self.assertIn("The keys are", entry["last_message"])
        self.assertNotIn(KEY, str(entry))
        self.assertNotIn(MASTER_KEY, str(entry))
