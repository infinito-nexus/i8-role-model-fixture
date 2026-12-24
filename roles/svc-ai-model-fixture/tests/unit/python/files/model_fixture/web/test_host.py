from __future__ import annotations

import unittest

from model_fixture.web.host import is_local


class HostTest(unittest.TestCase):
    def test_an_address_and_a_name_without_a_dot_are_local(self) -> None:
        for host in ("127.0.0.1:8401", "[::1]:8401", "model-fixture:8080", "localhost"):
            with self.subTest(host):
                self.assertTrue(is_local(host))

    def test_everything_else_is_not(self) -> None:
        for host in ("evil.example", "127.0.0.1.evil.example:8401", "", "[::1"):
            with self.subTest(host):
                self.assertFalse(is_local(host))


if __name__ == "__main__":
    unittest.main()
