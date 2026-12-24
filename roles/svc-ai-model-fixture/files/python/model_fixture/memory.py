from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any

from model_fixture.answers.reply import packed


class Bounded:
    """
    Args:
        size: bytes all entries may hold as JSON; the oldest go first, and the
            newest always stays.
    """

    def __init__(self, size: int) -> None:
        self._size = size
        self._held = 0
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, bytes] = OrderedDict()
        self.dropped = 0

    def put(self, name: str, value: Any) -> None:
        data = packed(value)
        with self._lock:
            self._held += len(data) - len(self._entries.pop(name, b""))
            self._entries[name] = data
            while self._held > self._size and len(self._entries) > 1:
                _, old = self._entries.popitem(last=False)
                self._held -= len(old)
                self.dropped += 1

    def get(self, name: str) -> Any:
        """
        Args:
            name: the entry.

        Returns:
            A fresh copy, or ``None`` when it is gone or never was.
        """
        with self._lock:
            data = self._entries.get(name)
        return None if data is None else json.loads(data)

    def values(self) -> list[bytes]:
        """
        Returns:
            Every entry as JSON, oldest first.
        """
        with self._lock:
            return list(self._entries.values())

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._held = 0
            self.dropped = 0


class Journal:
    """
    Args:
        size: bytes the kept requests may hold.
    """

    def __init__(self, size: int) -> None:
        self._kept = Bounded(size)
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._number = 0

    def add(self, entry: dict[str, Any]) -> None:
        """
        Args:
            entry: one request without any key.
        """
        with self._lock:
            self._number += 1
            at = round(time.monotonic() - self._started, 3)
            self._kept.put(
                str(self._number), {"number": self._number, "at": at, **entry}
            )

    def shown(self) -> tuple[bytes, ...]:
        """
        Returns:
            The parts of a JSON object: the kept requests, and how many older
            ones had to go.
        """
        listed = [part for entry in self._kept.values() for part in (b", ", entry)]
        end = b'], "dropped": %d}' % self._kept.dropped
        return (b'{"requests": [', *listed[1:], end)

    def __len__(self) -> int:
        return self._number

    def clear(self) -> None:
        with self._lock:
            self._kept.clear()
            self._number = 0
            self._started = time.monotonic()
