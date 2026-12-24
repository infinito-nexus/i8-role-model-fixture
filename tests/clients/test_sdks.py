from __future__ import annotations

import anthropic
import openai

from . import FIXTURE, KEY, ClientTestCase, conversations
from .conversations import NAME, Heard

CALLS = (
    (NAME, {"lamp": "left", "state": "on"}),
    (NAME, {"lamp": "right", "state": "on"}),
)
TEXTS = ("Hello, I only pretend.", "One moment.", "Both are on.")
COUNTS = ((11, 7), (31, 17), (53, 5))


def expected(*reasons: str) -> list[Heard]:
    """
    Args:
        reasons: why the three answers of a conversation end.
    """
    calls = ((), CALLS, ())
    return [Heard(*said) for said in zip(TEXTS, calls, COUNTS, reasons, strict=True)]


CHAT = expected("stop", "tool_calls", "stop")
RESPONSES = expected("completed", "completed", "completed")
MESSAGES = expected("end_turn", "tool_use", "end_turn")


class SdkTest(ClientTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.openai = openai.OpenAI(
            base_url=f"{FIXTURE}/v1",
            api_key=KEY,
            max_retries=0,
            _strict_response_validation=True,
        )
        self.anthropic = anthropic.Anthropic(
            base_url=FIXTURE,
            api_key=KEY,
            max_retries=0,
            _strict_response_validation=True,
        )
        self.addCleanup(self.openai.close)
        self.addCleanup(self.anthropic.close)

    def test_a_conversation_in_each_format(self) -> None:
        for stream in (False, True):
            with self.subTest("chat", stream=stream):
                heard = conversations.chat(self.openai, "fixture-small", stream=stream)
                self.assertEqual(heard, CHAT)
            with self.subTest("responses", stream=stream):
                heard = conversations.responses(
                    self.openai, "fixture-small", stream=stream
                )
                self.assertEqual(heard, RESPONSES)
            with self.subTest("messages", stream=stream):
                heard = conversations.messages(
                    self.anthropic, "fixture-large", stream=stream
                )
                self.assertEqual(heard, MESSAGES)

    def test_the_models_in_both_formats(self) -> None:
        names = ["fixture-large", "fixture-small"]

        self.assertEqual([model.id for model in self.openai.models.list()], names)
        self.assertEqual([model.id for model in self.anthropic.models.list()], names)
        self.assertEqual(
            self.anthropic.models.retrieve("fixture-large").id, "fixture-large"
        )

    def test_the_clients_know_every_refusal(self) -> None:
        for client, ask in (
            (
                openai,
                lambda: conversations.chat(self.openai, "fixture-small", stream=False),
            ),
            (
                anthropic,
                lambda: conversations.messages(
                    self.anthropic, "fixture-large", stream=False
                ),
            ),
        ):
            with self.subTest(client.__name__):
                self.arm(kind="limit", retry_after=3, times=1)
                with self.assertRaises(client.RateLimitError) as limited:
                    ask()
                self.assertEqual(limited.exception.response.headers["retry-after"], "3")
                self.arm(kind="server_error", status=500, times=1)
                with self.assertRaises(client.InternalServerError):
                    ask()
                self.arm(kind="wrong_key", times=1)
                with self.assertRaises(client.AuthenticationError):
                    ask()

    def test_a_client_that_retries_gets_its_answer(self) -> None:
        self.arm(kind="limit", retry_after=1, times=1)

        heard = conversations.chat(
            self.openai.with_options(max_retries=1), "fixture-small", stream=False
        )

        self.assertEqual(heard, CHAT)
        self.assertEqual([entry["status"] for entry in self.asked()][:2], [429, 200])
