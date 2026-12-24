from __future__ import annotations

import http.client
import socket
import threading
import time
import unittest
import unittest.mock

from _running_fixture import KEY, RunningFixture
from model_fixture.answers.reply import Reply, as_json
from model_fixture.provider import FORMATS

CHAT = "/v1/chat/completions"
ACCIDENTS = "/fixture/accidents"


class BoundsTest(RunningFixture, unittest.TestCase):
    connections = 2

    def _status(self, head: str, body: bytes = b"") -> int:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.putrequest("POST", CHAT)
            for line in head.splitlines():
                connection.putheader(*line.split(": "))
            connection.endheaders()
            connection.send(body)
            return connection.getresponse().status
        finally:
            connection.close()

    def test_a_body_is_refused_before_it_is_read(self) -> None:
        json_type = "Content-Type: application/json"
        self.assertEqual(self._status(json_type), 411)
        self.assertEqual(self._status(f"{json_type}\nContent-Length: 100001"), 413)
        self.assertEqual(
            self._status("Content-Type: text/plain\nContent-Length: 2", b"{}"), 415
        )

    def test_a_web_page_can_neither_read_nor_change_anything(self) -> None:
        self.call("POST", ACCIDENTS, {"kind": "wrong_key"})
        for sender in (
            {"Origin": "http://evil.example"},
            {"Host": f"evil.example:{self.port}"},
        ):
            for method, path in (
                ("POST", "/fixture/reset"),
                ("GET", "/fixture/requests"),
                ("POST", "/v1/messages"),
            ):
                with self.subTest(path, **sender):
                    self.assertEqual(self.call(method, path, None, sender).status, 403)

        hello = [{"role": "user", "content": "Hello"}]
        asked = self.call("POST", CHAT, {"model": "fixture-small", "messages": hello})
        self.assertEqual(asked.status, 401)

    def test_a_client_that_sends_too_much_still_reads_the_refusal(self) -> None:
        self.assertEqual(self.call("POST", CHAT, {"a": "x" * 20_000_000}).status, 413)

    def test_a_body_that_is_no_request_is_refused(self) -> None:
        head = (
            "Authorization: Bearer x\nContent-Type: application/json\nContent-Length: "
        )
        for body in (
            b"{",
            b"[]",
            b"\xff\xfe",
            b"[" * 5000,
            b'{"a":' * 200 + b"1" + b"}" * 200,
        ):
            with self.subTest(body[:8]):
                self.assertEqual(self._status(f"{head}{len(body)}", body), 400)

    def test_a_mistake_of_the_server_is_answered_and_told_without_the_request(
        self,
    ) -> None:
        told: list[str] = []
        self.server.RequestHandlerClass.log_message = lambda _, form, *values: (
            told.append(form % values)
        )
        with unittest.mock.patch.object(
            FORMATS[CHAT], "parse", side_effect=KeyError(KEY)
        ):
            heard = self.call("POST", CHAT, {"model": "m"})

        self.assertEqual(heard.status, 500)
        self.assertIn("KeyError", "".join(told))
        self.assertNotIn(KEY, "".join(told))

    def test_a_key_in_the_address_or_a_wrong_line_is_not_logged(self) -> None:
        told: list[str] = []
        self.server.RequestHandlerClass.log_message = lambda _, form, *values: (
            told.append(form % values)
        )
        self.call("GET", f"/v1/models/{KEY}")
        self.call("GET", f"/{KEY}?key={KEY}")
        for line in (f"GET /?key={KEY} wrong HTTP/1.1", f"Authorization: Bearer {KEY}"):
            with socket.create_connection(("127.0.0.1", self.port), 5) as connection:
                connection.sendall(f"{line}\r\n\r\n".encode())
                while connection.recv(4096):
                    pass

        self.assertGreaterEqual(len(told), 4)
        self.assertNotIn(KEY, "".join(told))

    def test_a_silent_connection_frees_its_place(self) -> None:
        with unittest.mock.patch.object(
            self.server.RequestHandlerClass, "timeout", 0.2
        ):
            silent = [
                socket.create_connection(("127.0.0.1", self.port), 5)
                for _ in range(self.connections)
            ]
            started = time.monotonic()

            self.assertEqual(self.call("GET", ACCIDENTS).status, 200)

        self.assertLess(time.monotonic() - started, 5)
        for connection in silent:
            connection.close()

    def test_one_request_is_worked_on_at_a_time(self) -> None:
        inside: list[int] = []
        most: list[int] = []

        def answer(_path: str, _sent: object) -> Reply:
            inside.append(1)
            most.append(len(inside))
            time.sleep(0.05)
            inside.pop()
            return as_json(200, {})

        with unittest.mock.patch.object(self.server.provider, "answer", answer):
            threads = [
                threading.Thread(target=self.call, args=("POST", CHAT, {}))
                for _ in range(4)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        self.assertEqual(most, [1] * 4)

    def test_more_requests_than_connections_wait_for_their_turn(self) -> None:
        body = {
            "model": "fixture-small",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        self.call("POST", ACCIDENTS, {"kind": "slow", "seconds": 0.2})
        seen: list[int] = []
        threads = [
            threading.Thread(
                target=lambda: seen.append(self.call("POST", CHAT, body).status)
            )
            for _ in range(6)
        ]
        started = time.monotonic()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(seen, [200] * 6)
        self.assertGreaterEqual(time.monotonic() - started, 0.6)
