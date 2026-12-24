from __future__ import annotations

import unittest

from model_fixture.asked.body import decode
from model_fixture.asked.conversation import RequestError


class DecodeTest(unittest.TestCase):
    def test_only_a_shallow_object_is_a_request(self) -> None:
        self.assertEqual(decode(b'{"a": [1]}'), {"a": [1]})
        for raw in (
            b"",
            b"{",
            b"[]",
            b"[" * 100_000,
            b'{"a":' * 101 + b"1" + b"}" * 101,
        ):
            with self.subTest(raw[:6]), self.assertRaises(RequestError):
                decode(raw)

    def test_a_flood_of_values_is_refused(self) -> None:
        with self.assertRaises(RequestError) as flood:
            decode(b'{"a":[' + b"{}," * 600_000 + b"{}]}")

        self.assertEqual(flood.exception.status, 413)
