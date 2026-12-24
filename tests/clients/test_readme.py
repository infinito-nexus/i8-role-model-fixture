from __future__ import annotations

import importlib.util
import re
import tempfile
import tomllib
from pathlib import Path

from . import FIXTURE, ROLE, ClientTestCase

SHOWN_ADDRESS = "http://127.0.0.1:8401"


def shown(language: str) -> str:
    """
    Args:
        language: the language of the one block of code to read.
    """
    readme = (ROLE / "README.md").read_text(encoding="utf-8")
    pattern = rf"^```{language}\n(.*?)^```$"
    (block,) = re.findall(pattern, readme, re.DOTALL | re.MULTILINE)
    return block


class ReadmeTest(ClientTestCase):
    def test_the_shown_scenarios_are_the_ones_the_role_hands_out(self) -> None:
        example = (ROLE / "files/scenarios/example.toml").read_text(encoding="utf-8")

        self.assertEqual(tomllib.loads(shown("toml")), tomllib.loads(example))

    def test_the_shown_test_passes_and_can_fail(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        file = Path(folder.name, "shown.py")
        file.write_text(
            shown("python").replace(SHOWN_ADDRESS, FIXTURE), encoding="utf-8"
        )
        spec = importlib.util.spec_from_file_location("shown", file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        module.test_the_model_asks_for_the_lamp()

        self.assertEqual(self.asked()[0]["scenario"], "the lamp is asked for")
        self.arm(kind="broken_tool_call")
        with self.assertRaises(AssertionError):
            module.test_the_model_asks_for_the_lamp()
