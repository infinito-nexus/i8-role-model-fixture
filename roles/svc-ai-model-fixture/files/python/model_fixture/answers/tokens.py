from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

CHARACTERS = 4


def pieces(text: str) -> Iterator[str]:
    """
    Args:
        text: any text.

    Returns:
        The text cut into tokens: four characters each, the last one shorter.
    """
    return (text[at : at + CHARACTERS] for at in range(0, len(text), CHARACTERS))


def count(*texts: str) -> int:
    """
    Args:
        texts: the parts of a request or an answer, counted one by one.
    """
    return sum(-(-len(text) // CHARACTERS) for text in texts)
