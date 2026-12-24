from __future__ import annotations

import json
from typing import Any

from model_fixture.asked.conversation import RequestError, TooBigError

DEEPEST = 100
MOST_VALUES = 500_000


def _depth(value: Any) -> int:
    level, depth = [value], 0
    while level:
        depth += 1
        nested = [item for item in level if isinstance(item, (dict, list))]
        level = [
            inner
            for item in nested
            for inner in (item.values() if isinstance(item, dict) else item)
        ]
    return depth


def decode(raw: bytes) -> dict[str, Any]:
    """
    Args:
        raw: the body of a request.

    Raises:
        TooBigError: *raw* holds more values than the memory of the container has
            room for.
        RequestError: *raw* is no JSON object or nested too deeply.
    """
    if raw.count(b",") + raw.count(b"[") + raw.count(b"{") > MOST_VALUES:
        raise TooBigError(f"the body holds more than {MOST_VALUES} values")
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise RequestError("the body is no JSON") from exc
    if not isinstance(body, dict) or _depth(body) > DEEPEST:
        raise RequestError(f"the body must be an object, at most {DEEPEST} levels deep")
    return body
