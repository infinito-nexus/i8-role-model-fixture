from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from . import PROJECT_ROOT

SERVER = PROJECT_ROOT / "roles/svc-ai-model-fixture/files/python"


class ProcessTest(unittest.TestCase):
    def _start(self, **environ: str) -> subprocess.Popen[str]:
        process = subprocess.Popen(
            [sys.executable, "-m", "model_fixture"],
            env={**os.environ, "PYTHONPATH": str(SERVER), **environ},
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(process.communicate)
        self.addCleanup(process.kill)
        return process

    def test_a_missing_setting_stops_the_start_and_is_named(self) -> None:
        process = self._start()

        _, said = process.communicate(timeout=20)

        self.assertEqual(process.returncode, 2)
        self.assertIn("MODEL_FIXTURE_HOST", said)

    def test_it_listens_until_it_is_asked_to_stop(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        Path(folder.name, "scenarios.toml").write_text(
            'models = ["fixture"]', encoding="utf-8"
        )
        process = self._start(
            MODEL_FIXTURE_HOST="127.0.0.1",
            MODEL_FIXTURE_PORT=str(port),
            MODEL_FIXTURE_SCENARIOS=folder.name,
            MODEL_FIXTURE_CONNECTIONS="2",
            MODEL_FIXTURE_BODY_BYTES="1000",
            MODEL_FIXTURE_MEMORY_BYTES="1000",
        )
        until = time.monotonic() + 20
        listening = False
        while not listening and time.monotonic() < until:
            time.sleep(0.05)
            with socket.socket() as probe:
                listening = probe.connect_ex(("127.0.0.1", port)) == 0

        process.send_signal(signal.SIGTERM)

        self.assertTrue(listening)
        self.assertEqual(process.wait(timeout=5), 0)
