from __future__ import annotations

import atexit
import contextlib
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROLE = HERE.parents[1] / "roles/svc-ai-model-fixture"
SCENARIOS = (HERE / "scenarios.toml", ROLE / "files/scenarios/example.toml")
KEY = "only-for-tests"
MASTER_KEY = "sk-only-for-tests"
READY_SECONDS = 120


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Heard(NamedTuple):
    status: int
    text: str


def ask(method: str, address: str, body: Any = None) -> Heard:
    """
    Args:
        method: the HTTP method.
        address: the whole address.
        body: what goes out as JSON.
    """
    parts = urlsplit(address)
    connection = http.client.HTTPConnection(parts.netloc, timeout=10)
    data = None if body is None else json.dumps(body)
    try:
        connection.request(
            method, parts.path, data, {"Content-Type": "application/json"}
        )
        answer = connection.getresponse()
        return Heard(answer.status, answer.read().decode())
    finally:
        connection.close()


def _start(command: list[str], ready: str, **environ: str) -> None:
    """
    Args:
        command: the server to start; it ends with this process.
        ready: the address that answers 200 once the server is up.
        environ: its environment beside the own one.
    """
    folder = tempfile.TemporaryDirectory()
    atexit.register(folder.cleanup)
    log = Path(folder.name, "log")
    with log.open("w", encoding="utf-8") as sink:
        server = subprocess.Popen(
            command, env={**os.environ, **environ}, stdout=sink, stderr=sink
        )
    atexit.register(server.wait)
    atexit.register(server.terminate)
    until = time.monotonic() + READY_SECONDS
    while server.poll() is None and time.monotonic() < until:
        with contextlib.suppress(OSError):
            if ask("GET", ready).status == 200:
                return
        time.sleep(0.2)
    said = log.read_text(encoding="utf-8")
    raise RuntimeError(f"{command[0]} never answered at {ready}:\n{said}")


def fixture() -> str:
    """
    Returns:
        The address of a running fixture: the one ``MODEL_FIXTURE_URL`` names,
        such as a container, or else one of this checkout.
    """
    if url := os.environ.get("MODEL_FIXTURE_URL"):
        return url
    port = _free_port()
    folder = tempfile.TemporaryDirectory()
    atexit.register(folder.cleanup)
    for scenarios in SCENARIOS:
        Path(folder.name, scenarios.name).write_bytes(scenarios.read_bytes())
    url = f"http://127.0.0.1:{port}"
    _start(
        [sys.executable, "-m", "model_fixture"],
        f"{url}/fixture",
        PYTHONPATH=str(ROLE / "files/python"),
        MODEL_FIXTURE_HOST="127.0.0.1",
        MODEL_FIXTURE_PORT=str(port),
        MODEL_FIXTURE_SCENARIOS=folder.name,
        MODEL_FIXTURE_CONNECTIONS="16",
        MODEL_FIXTURE_BODY_BYTES="4194304",
        MODEL_FIXTURE_MEMORY_BYTES="4194304",
    )
    return url


def gateway(upstream: str) -> str:
    """
    Args:
        upstream: the address of the fixture.

    Returns:
        The address of a real LiteLLM in front of it.
    """
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    program = str(Path(sys.executable).with_name("litellm"))
    config = str(HERE / "litellm.yaml")
    _start(
        [program, "--config", config, "--host", "127.0.0.1", "--port", str(port)],
        f"{url}/health/liveliness",
        FIXTURE_OPENAI=f"{upstream}/v1",
        FIXTURE_ANTHROPIC=upstream,
        FIXTURE_KEY=KEY,
        LITELLM_MASTER_KEY=MASTER_KEY,
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    return url


FIXTURE = fixture()


class ClientTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.door("POST", "/fixture/reset")

    def door(self, method: str, path: str, body: Any = None) -> Any:
        """
        Args:
            method: the HTTP method.
            path: a path below ``/fixture``.
            body: what goes out as JSON.
        """
        heard = ask(method, FIXTURE + path, body)
        self.assertEqual(heard.status, 200, heard.text)
        return json.loads(heard.text)

    def arm(self, **accident: Any) -> None:
        self.door("POST", "/fixture/accidents", accident)

    def asked(self) -> list[dict[str, Any]]:
        """
        Returns:
            The requests the fixture kept.
        """
        return self.door("GET", "/fixture/requests")["requests"]


__all__ = ["FIXTURE", "KEY", "MASTER_KEY", "ROLE", "ClientTestCase", "gateway"]
