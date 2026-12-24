from __future__ import annotations

import os
import signal
import sys

from model_fixture import settings
from model_fixture.web import server


def _stop(_number: int, _frame: object) -> None:
    raise SystemExit(0)


def main() -> int:
    signal.signal(signal.SIGTERM, _stop)
    try:
        read = settings.read(os.environ)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    server.serve(read)
    return 0


if __name__ == "__main__":
    sys.exit(main())
