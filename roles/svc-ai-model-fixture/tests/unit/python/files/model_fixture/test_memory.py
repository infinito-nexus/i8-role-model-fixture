from __future__ import annotations

import json
import unittest
from typing import Any

from model_fixture.memory import Bounded, Journal


class BoundedTest(unittest.TestCase):
    def test_the_oldest_entry_goes_once_the_space_is_used_up(self) -> None:
        kept = Bounded(30)
        for name in ("a", "b", "c"):
            kept.put(name, "x" * 10)

        self.assertIsNone(kept.get("a"))
        self.assertEqual(kept.values(), [b'"xxxxxxxxxx"'] * 2)
        self.assertEqual(kept.dropped, 1)

    def test_the_newest_entry_stays_however_big_it_is(self) -> None:
        kept = Bounded(30)
        kept.put("a", "x" * 10)
        kept.put("b", "x" * 100)

        self.assertIsNone(kept.get("a"))
        self.assertEqual(kept.get("b"), "x" * 100)

    def test_an_entry_put_twice_counts_once(self) -> None:
        kept = Bounded(30)
        for _ in range(10):
            kept.put("a", "x" * 10)
        kept.put("b", "x" * 10)

        self.assertEqual(len(kept.values()), 2)


def shown(journal: Journal) -> Any:
    return json.loads(b"".join(journal.shown()))


class JournalTest(unittest.TestCase):
    def test_entries_are_numbered_from_one_after_a_clear_too(self) -> None:
        journal = Journal(1000)
        journal.add({"model": "a"})
        journal.add({"model": "b"})
        numbers = [entry["number"] for entry in shown(journal)["requests"]]

        journal.clear()
        journal.add({"model": "c"})

        self.assertEqual(numbers, [1, 2])
        self.assertEqual(shown(journal)["requests"][0]["number"], 1)

    def test_what_had_to_go_is_counted(self) -> None:
        journal = Journal(100)
        for _ in range(9):
            journal.add({"text": "x" * 40})

        seen = shown(journal)

        self.assertEqual(len(journal), 9)
        self.assertEqual(len(seen["requests"]) + seen["dropped"], 9)
        self.assertGreater(seen["dropped"], 0)
