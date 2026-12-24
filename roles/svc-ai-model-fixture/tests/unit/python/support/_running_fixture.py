from __future__ import annotations

import http.client
import json
import tempfile
import threading
from pathlib import Path
from typing import Any, NamedTuple

from model_fixture.settings import Settings
from model_fixture.web.server import FixtureServer

KEY = "only-for-tests"
SCENARIOS = """
models = ["fixture-large", "fixture-small"]

[[scenario]]
name = "greeting"
match = { last_message = "Hello" }
answer = { text = "Hello, I only pretend." }

[[scenario]]
name = "lamp asked"
match = { last_message = "Turn on the lamp." }
answer = { text = "One moment.", tool_calls = [{ name = "lamp_set", arguments = { state = "on" } }] }

[[scenario]]
name = "lamp done"
match = { tool_result = { contains = "ok" } }
answer = { text = "The lamp is on." }
"""


class Heard(NamedTuple):
    """
    Args:
        status: the HTTP status.
        headers: the headers in lower case.
        text: the body.
    """

    status: int
    headers: dict[str, str]
    text: str

    @property
    def data(self) -> Any:
        return json.loads(self.text)

    @property
    def events(self) -> list[Any]:
        """
        Returns:
            The payloads of a stream; the closing ``[DONE]`` stays a text.
        """
        lines = [line[6:] for line in self.text.splitlines() if line[:6] == "data: "]
        return [line if line == "[DONE]" else json.loads(line) for line in lines]


class RunningFixture:
    connections = 8
    body_bytes = 100_000

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.write("scenarios.toml", SCENARIOS)
        self.server = FixtureServer(
            ("127.0.0.1", 0),
            Settings(
                host="127.0.0.1",
                port=0,
                scenarios=self.folder,
                connections=self.connections,
                body_bytes=self.body_bytes,
                memory_bytes=100_000,
            ),
        )
        self.server.RequestHandlerClass.log_message = lambda *_: None
        self.port = self.server.server_address[1]
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def write(self, name: str, text: str) -> None:
        (self.folder / name).write_text(text, encoding="utf-8")

    def call(
        self,
        method: str,
        path: str,
        body: Any = None,
        headers: dict[str, str] | None = None,
    ) -> Heard:
        """
        Args:
            method: the HTTP method.
            path: the path.
            body: what goes out as JSON.
            headers: the headers beside the content type; ``None`` sends a
                key.
        """
        sent = {"Authorization": f"Bearer {KEY}"} if headers is None else headers
        data = None if body is None else json.dumps(body)
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request(
                method, path, data, {"Content-Type": "application/json", **sent}
            )
            answer = connection.getresponse()
            named = {name.lower(): value for name, value in answer.getheaders()}
            return Heard(answer.status, named, answer.read().decode())
        finally:
            connection.close()

    def asked(self) -> list[dict[str, Any]]:
        """
        Returns:
            The requests the fixture kept.
        """
        return self.call("GET", "/fixture/requests").data["requests"]
