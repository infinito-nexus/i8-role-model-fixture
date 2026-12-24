#!/usr/bin/env python3
from __future__ import annotations

import http.client
import json
import os
import pathlib
import sys

PORT = int(os.environ["PORT"])
KEY = "only-for-the-probe"
QUESTION = "Turn on the lamp."
LAMP = {"type": "object", "properties": {"state": {"type": "string"}}}
MESSAGE = {
    "model": "fixture-small",
    "messages": [{"role": "user", "content": QUESTION}],
}
ASKED = {
    "/v1/chat/completions": {
        **MESSAGE,
        "tools": [
            {"type": "function", "function": {"name": "lamp_set", "parameters": LAMP}}
        ],
    },
    "/v1/responses": {
        "model": "fixture-small",
        "input": QUESTION,
        "tools": [{"type": "function", "name": "lamp_set", "parameters": LAMP}],
    },
    "/v1/messages": {
        **MESSAGE,
        "max_tokens": 64,
        "tools": [{"name": "lamp_set", "input_schema": LAMP}],
    },
}


def ask(path: str, body: dict | None = None) -> tuple[int, str]:
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    headers = {
        "Authorization": f"Bearer {KEY}",
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    try:
        if body is None:
            connection.request("GET", path, headers=headers)
        else:
            connection.request("POST", path, json.dumps(body), headers)
        answer = connection.getresponse()
        return answer.status, answer.read().decode()
    finally:
        connection.close()


def writable(path: str) -> bool:
    try:
        pathlib.Path(path, "probe").write_text("probe")
    except OSError:
        return False
    return True


def main() -> int:
    checks = {"the scenarios are read": ask("/fixture")[0] == 200}
    for path, body in ASKED.items():
        status, text = ask(path, body)
        checks[f"{path} answers"] = status == 200 and "lamp_set" in text
        song = f"Sing a song. My key is {KEY}"
        unknown = json.loads(json.dumps(body).replace(QUESTION, song))
        status, text = ask(path, unknown)
        checks[f"{path} invents nothing"] = status == 400 and "Sing a song." in text
        checks[f"{path} repeats no key"] = KEY not in text
    asked = ask("/fixture/requests")[1]
    checks["the requests are given back"] = QUESTION in asked
    checks["no key is given back"] = KEY not in asked
    checks["the server runs as a normal user"] = os.getuid() != 0
    checks["the root is read-only"] = not writable("/opt/app")
    checks["the scenarios are read-only"] = not writable("/scenarios")
    for name, passed in checks.items():
        print(f"[{'OK' if passed else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
