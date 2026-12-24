from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

PREFIX = "MODEL_FIXTURE_"


@dataclass(frozen=True)
class Settings:
    """
    Args:
        host: the address every door listens on.
        port: the port every door listens on.
        scenarios: the scenario folder.
        connections: requests answered at the same time; more wait.
        body_bytes: largest request body.
        memory_bytes: bound of the kept requests, and again of the kept
            conversations of the responses format.
    """

    host: str
    port: int
    scenarios: Path
    connections: int
    body_bytes: int
    memory_bytes: int


def _text(environ: Mapping[str, str], name: str) -> str:
    key = PREFIX + name
    if key not in environ or not environ[key].strip():
        raise ValueError(f"{key} is not set; the role's templates/env.j2 sets it")
    return environ[key].strip()


def _number(environ: Mapping[str, str], name: str) -> int:
    value = _text(environ, name)
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"{PREFIX}{name} must be a whole number above 0: {value!r}")
    return int(value)


def read(environ: Mapping[str, str]) -> Settings:
    """
    Args:
        environ: the process environment.

    Raises:
        ValueError: a setting is missing or no number; the text names it.
    """
    return Settings(
        host=_text(environ, "HOST"),
        port=_number(environ, "PORT"),
        scenarios=Path(_text(environ, "SCENARIOS")),
        connections=_number(environ, "CONNECTIONS"),
        body_bytes=_number(environ, "BODY_BYTES"),
        memory_bytes=_number(environ, "MEMORY_BYTES"),
    )
