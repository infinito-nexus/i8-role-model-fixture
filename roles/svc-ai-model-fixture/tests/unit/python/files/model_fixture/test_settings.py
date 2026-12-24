from __future__ import annotations

import unittest
from pathlib import Path

from model_fixture import settings

ENVIRON = {
    "MODEL_FIXTURE_HOST": "127.0.0.1",
    "MODEL_FIXTURE_PORT": "8080",
    "MODEL_FIXTURE_SCENARIOS": "/scenarios",
    "MODEL_FIXTURE_CONNECTIONS": "4",
    "MODEL_FIXTURE_BODY_BYTES": "1000",
    "MODEL_FIXTURE_MEMORY_BYTES": "2000",
}


class SettingsTest(unittest.TestCase):
    def test_every_setting_comes_from_the_environment(self) -> None:
        self.assertEqual(
            settings.read(ENVIRON),
            settings.Settings("127.0.0.1", 8080, Path("/scenarios"), 4, 1000, 2000),
        )

    def test_a_setting_that_is_missing_or_wrong_is_named(self) -> None:
        for name in ENVIRON:
            for value in ("", " ", None):
                with self.subTest(name, value=value):
                    environ = {**ENVIRON, name: value}
                    if value is None:
                        del environ[name]
                    with self.assertRaisesRegex(ValueError, name):
                        settings.read(environ)
        for value in ("0", "-1", "many"):
            with self.subTest(value), self.assertRaises(ValueError):
                settings.read({**ENVIRON, "MODEL_FIXTURE_CONNECTIONS": value})
