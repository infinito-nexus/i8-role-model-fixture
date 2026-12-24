from __future__ import annotations

import contextlib
import select
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

from model_fixture.answers.accidents import Switchboard
from model_fixture.answers.reply import JSON_TYPE, Reply, as_json
from model_fixture.answers.scenarios import Shelf
from model_fixture.asked import scrub
from model_fixture.asked.conversation import (
    BrokenError,
    NoJsonError,
    NoLengthError,
    NotFoundError,
    RequestError,
    TooBigError,
    WebPageError,
)
from model_fixture.formats import anthropic, messages, openai
from model_fixture.memory import Bounded, Journal
from model_fixture.provider import FORMATS, Provider, Sent
from model_fixture.web import door
from model_fixture.web.door import Door
from model_fixture.web.host import is_local

if TYPE_CHECKING:
    from model_fixture.settings import Settings

MODELS = "/v1/models"
KNOWN = (*FORMATS, messages.COUNT_PATH, MODELS)
SILENCE_SECONDS = 10
HANG_UP_SECONDS = 0.2
SWALLOW_SECONDS = 2
SWALLOW_BYTES = 64 * 1024 * 1024
CHUNK_BYTES = 64 * 1024


class FixtureServer(ThreadingHTTPServer):
    """
    Args:
        address: the host and port to listen on.
        settings: the bounds and the scenario folder.
    """

    daemon_threads = True
    request_queue_size = 128

    def __init__(self, address: tuple[str, int], settings: Settings) -> None:
        shelf = Shelf(settings.scenarios)
        shared = (
            shelf,
            Switchboard(),
            Journal(settings.memory_bytes),
            Bounded(settings.memory_bytes),
        )
        self.provider = Provider(*shared, settings.body_bytes)
        self.door = Door(*shared)
        self.body_bytes = settings.body_bytes
        self.turn = threading.Lock()
        self._slots = threading.BoundedSemaphore(settings.connections)
        super().__init__(address, Handler)

    def process_request(self, request, client_address) -> None:
        self._slots.acquire()
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address) -> None:
        error = sys.exception()
        if not isinstance(error, (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "model-fixture"
    sys_version = ""
    timeout = SILENCE_SECONDS
    command = ""
    path = ""
    server: FixtureServer

    def do_GET(self) -> None:
        self._serve()

    def do_POST(self) -> None:
        self._serve()

    def do_DELETE(self) -> None:
        self._serve()

    def _serve(self) -> None:
        self.close_connection = True
        path = urlsplit(self.path).path
        names = {name.lower() for name in self.headers}
        headers = {name: ", ".join(self.headers.get_all(name)) for name in names}
        try:
            raw = self._body(headers)
        except RequestError as exc:
            self._send(self._refusal(path, exc))
            self._swallow()
            return
        try:
            with self.server.turn:
                reply = self._reply(path, Sent(raw, headers))
        except RequestError as exc:
            reply = self._refusal(path, exc)
        except Exception as exc:
            place = "".join(traceback.format_tb(exc.__traceback__))
            self.log_message("%s\n%s", type(exc).__name__, place)
            reply = self._refusal(path, BrokenError("the model fixture has a mistake"))
        self._send(reply)

    def _refusal(self, path: str, exc: RequestError) -> Reply:
        if path.startswith(messages.PATH):
            return anthropic.error(exc.status, exc.message)
        if path.startswith(door.ROOT):
            return as_json(exc.status, {"error": exc.message})
        return openai.error(exc.status, exc.message)

    def _body(self, headers: dict[str, str]) -> bytes:
        if "origin" in headers or not is_local(headers.get("host", "")):
            raise WebPageError("the model fixture answers programs, not web pages")
        if self.command != "POST":
            return b""
        length = headers.get("content-length", "")
        if "transfer-encoding" in headers or not length.isdecimal():
            raise NoLengthError("the request must carry its Content-Length")
        if int(length) > self.server.body_bytes:
            limit = self.server.body_bytes
            raise TooBigError(f"the body is longer than {limit} bytes")
        raw = self.rfile.read(int(length))
        kind = headers.get("content-type", "").partition(";")[0].strip().lower()
        if raw and kind != JSON_TYPE:
            raise NoJsonError(f"the body must be {JSON_TYPE}")
        return raw

    def _reply(self, path: str, sent: Sent) -> Reply:
        if path == door.ROOT or path.startswith(f"{door.ROOT}/"):
            return self.server.door.answer(self.command, path, sent.raw)
        provider = self.server.provider
        look_ups = {
            f"POST {messages.COUNT_PATH}": provider.count,
            f"GET {MODELS}": provider.models,
        }
        asked = f"{self.command} {path}"
        if asked in look_ups:
            return look_ups[asked](sent)
        if self.command == "POST" and path in FORMATS:
            return provider.answer(path, sent)
        if self.command == "GET" and path.startswith(f"{MODELS}/"):
            return provider.model(unquote(path[len(MODELS) + 1 :]), sent)
        raise NotFoundError(f"Unknown request URL: {scrub.text(asked, sent.keys)}")

    def _send(self, reply: Reply) -> None:
        if self._gone_within(reply.wait):
            return
        self.send_response(reply.status)
        for name, value in reply.headers.items():
            self.send_header(name, value)
        self.send_header("Content-Type", reply.content_type)
        self.send_header("Connection", "close")
        if reply.streamed:
            self._send_stream(reply)
        else:
            self._send_whole(reply)

    def _send_stream(self, reply: Reply) -> None:
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        parts = reply.parts
        if reply.cut:
            every = list(parts)
            parts = every[: len(every) // 2]
        for part in parts:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
        if not reply.cut:
            self.wfile.write(b"0\r\n\r\n")

    def _send_whole(self, reply: Reply) -> None:
        parts = reply.parts
        self.send_header("Content-Length", str(sum(map(len, parts))))
        self.end_headers()
        if reply.cut:
            body = b"".join(parts)
            parts = (body[: len(body) // 2],)
        for part in parts:
            self.wfile.write(part)

    def _gone_within(self, seconds: float) -> bool:
        """
        Args:
            seconds: how long to wait.

        Returns:
            Whether the client hung up meanwhile, which ends the wait.
        """
        until = time.monotonic() + seconds
        while (left := until - time.monotonic()) > 0:
            pause = min(left, HANG_UP_SECONDS)
            if not select.select([self.connection], [], [], pause)[0]:
                continue
            if not self.connection.recv(1, socket.MSG_PEEK):
                return True
            time.sleep(pause)
        return False

    def _swallow(self) -> None:
        left = SWALLOW_BYTES
        with contextlib.suppress(OSError):
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(SWALLOW_SECONDS)
            while left > 0 and (data := self.connection.recv(CHUNK_BYTES)):
                left -= len(data)

    def log_request(self, *told: object) -> None:
        path = urlsplit(self.path).path
        shown = path if path in KNOWN or path in self.server.door.paths else "elsewhere"
        self.log_message("%s %s %s", self.command, shown, told[0])

    def log_error(self, _form: str, *told: object) -> None:
        self.log_message("refused: %s", told[0])


def serve(settings: Settings) -> None:
    """
    Args:
        settings: the settings of the process.
    """
    with FixtureServer((settings.host, settings.port), settings) as server:
        server.serve_forever()
