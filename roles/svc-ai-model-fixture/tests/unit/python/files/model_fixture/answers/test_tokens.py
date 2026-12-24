from __future__ import annotations

import unittest

from model_fixture.answers import tokens


class TokensTest(unittest.TestCase):
    def test_the_pieces_are_the_text_and_as_many_as_counted(self) -> None:
        for text in ("", "a", "four", "five5", "Größe 🙂 " * 9):
            with self.subTest(text):
                pieces = list(tokens.pieces(text))

                self.assertEqual("".join(pieces), text)
                self.assertEqual(len(pieces), tokens.count(text))

    def test_several_texts_are_counted_one_by_one(self) -> None:
        self.assertEqual(tokens.count("a", "b", ""), 2)
