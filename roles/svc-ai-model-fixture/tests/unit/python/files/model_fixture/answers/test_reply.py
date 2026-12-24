from __future__ import annotations

import json
import unittest

from model_fixture.answers.reply import as_json, as_stream, event


class ReplyTest(unittest.TestCase):
    def test_json_keeps_every_letter(self) -> None:
        reply = as_json(200, {"text": "Größe 🙂"})

        self.assertEqual(json.loads(b"".join(reply.parts)), {"text": "Größe 🙂"})
        self.assertFalse(reply.streamed)

    def test_an_event_is_one_line_whatever_its_text_holds(self) -> None:
        sent = event({"text": "one\n\ntwo"}, "piece").decode()

        name, data, *rest = sent.split("\n")
        self.assertEqual(name, "event: piece")
        self.assertEqual(
            json.loads(data.removeprefix("data: ")), {"text": "one\n\ntwo"}
        )
        self.assertEqual(rest, ["", ""])
        self.assertTrue(as_stream([sent.encode()], {}).streamed)
