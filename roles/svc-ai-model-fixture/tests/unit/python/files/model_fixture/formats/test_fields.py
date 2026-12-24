from __future__ import annotations

import unittest

from model_fixture.asked.conversation import RequestError
from model_fixture.formats import fields


class FieldsTest(unittest.TestCase):
    def test_a_content_is_its_texts_whatever_else_it_holds(self) -> None:
        parts = [
            {"type": "text", "text": "one"},
            {"type": "image_url", "image_url": {"url": "data:"}},
            {"type": "text", "text": "two"},
        ]

        self.assertEqual(fields.content(parts, "content", "text"), "one\ntwo")
        self.assertEqual(fields.content("one", "content", "text"), "one")
        self.assertEqual(fields.content(None, "content", "text"), "")

    def test_a_refusal_is_read_from_its_own_field(self) -> None:
        parts = [{"type": "text", "text": "a"}, {"type": "refusal", "refusal": "No."}]

        self.assertEqual(fields.content(parts, "content", "text", "refusal"), "a\nNo.")

    def test_a_content_of_another_shape_is_refused(self) -> None:
        for value in (5, {"text": "one"}, ["one"], [{"type": "text"}]):
            with self.subTest(value), self.assertRaises(RequestError):
                fields.content(value, "content", "text")

    def test_the_first_limit_that_is_set_counts(self) -> None:
        body = {"old": 5, "new": None}

        self.assertEqual(fields.limit(body, 1, "new", "old"), 5)
        self.assertIsNone(fields.limit({}, 1, "new", "old"))

    def test_a_field_the_fixture_does_not_act_on_is_refused(self) -> None:
        fields.refuse({"audio": None}, "audio")
        with self.assertRaises(RequestError):
            fields.refuse({"audio": {}}, "audio")
