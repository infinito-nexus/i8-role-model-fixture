from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from . import PROJECT_ROOT

ROLE = PROJECT_ROOT / "roles/svc-ai-model-fixture"
NODE_HOSTS = """
from ansible.plugins.lookup import LookupBase


class LookupModule(LookupBase):
    def run(self, terms, variables=None, **kwargs):
        return ["localhost"]
"""


class GuardTest(unittest.TestCase):
    def _deploys(self, **variables: Any) -> bool:
        """
        Args:
            variables: what the inventory sets.

        Returns:
            Whether a play gets past the guard of the role.
        """
        play = {
            "hosts": "localhost",
            "connection": "local",
            "gather_facts": False,
            "vars": {"application_id": ROLE.name, **variables},
            "tasks": [
                {"ansible.builtin.include_tasks": str(ROLE / "tasks/utils/guard.yml")}
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            done = self._run_play(Path(folder), play)
        return done.returncode == 0

    def _run_play(
        self, folder: Path, play: dict[str, Any]
    ) -> subprocess.CompletedProcess[str]:
        book = folder / "play.yml"
        book.write_text(json.dumps([play]), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-m", "ansible", "playbook", "-i", "localhost,", book],
            cwd=folder,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertIn("PLAY RECAP", done.stdout, done.stderr)
        return done

    def _writes(self, **variables: Any) -> bool:
        """
        Args:
            variables: what the inventory sets.

        Returns:
            Whether the whole role, with stand-ins for what core brings, gets as
            far as its first file task.
        """
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            flag = folder / "utils/once/flag.yml"
            flag.parent.mkdir(parents=True)
            flag.write_text("[]", encoding="utf-8")
            lookup = folder / "lookup_plugins/node_hosts.py"
            lookup.parent.mkdir()
            lookup.write_text(NODE_HOSTS, encoding="utf-8")
            scenarios = folder / "scenarios"
            play = {
                "hosts": "localhost",
                "connection": "local",
                "gather_facts": False,
                "vars": {"run_once_sys_svc_compose": True, **variables},
                "roles": [
                    {
                        "role": str(ROLE),
                        "MODEL_FIXTURE_SCENARIOS_DIR": str(scenarios),
                        "IS_STACK_HOST": False,
                    }
                ],
            }
            self._run_play(folder, play)
            return scenarios.exists()

    def test_the_role_asks_its_guard_before_it_writes_a_file(self) -> None:
        self.assertTrue(self._writes(SVC_AI_MODEL_FIXTURE=True))
        self.assertFalse(self._writes(SVC_AI_MODEL_FIXTURE=False))
        self.assertFalse(self._writes())

    def test_only_an_inventory_that_asks_for_the_fixture_gets_it(self) -> None:
        self.assertTrue(self._deploys(SVC_AI_MODEL_FIXTURE=True))
        self.assertFalse(self._deploys(SVC_AI_MODEL_FIXTURE=False))
        self.assertFalse(self._deploys())
