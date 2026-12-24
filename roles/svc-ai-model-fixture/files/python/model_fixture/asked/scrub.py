from __future__ import annotations

import json
import re
from typing import Any

HIDDEN = "[hidden]"
NAMES = re.compile(
    r"(?:api|private|access|secret|signing|encryption)[-_ ]?key"
    r"|(?:^|[-_ ])keys?$|(?-i:(?<=[A-Za-z0-9])Keys?$)|^tokens$"
    r"|authoriz|^auth$|^auth[-_]|[-_]auth$|bearer|cookie|credential"
    r"|passw|passphrase|passcode|^pass$|pwd|secret|session[-_]?id"
    r"|token$|(?:access|api|auth|bearer|id|refresh)[-_]?tokens$|headers$",
    re.IGNORECASE,
)
SHAPES = re.compile(
    r"\b(?:sk|pk|rk|xox[a-z]|gh[a-z]|glpat|github_pat|hf)[-_][A-Za-z0-9_-]{12,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bAIza[A-Za-z0-9_-]{30,}"
    r"|(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"
    r"|(?<=\bBearer )[A-Za-z0-9._~+/=-]{8,}"
    r"|(?<=://)[^\s/@\"']{1,300}(?=@)"
    r"|-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----.*?(?:-----END [A-Z ]{0,30}-----|\Z)",
    re.IGNORECASE | re.DOTALL,
)
QUOTE = r"(?:\\{0,3}[\"'])?"
GIVEN = rf"{QUOTE}\s{{0,3}}[:=]\s{{0,3}}"
LINES = re.compile(
    rf"((?:authorization|cookie){GIVEN}{QUOTE})[^\r\n\"'\\]+", re.IGNORECASE
)
PAIRS = re.compile(
    r"((?:(?:api|private|access|secret)[-_ ]?key|passw(?:or)?d|passphrase|passcode"
    r"|pwd|secret|credentials?|session[-_]?id|token"
    r"|(?:access|api|auth|bearer|id|refresh)[-_]?tokens"
    r"|(?<=[A-Za-z0-9][-_])keys?|(?-i:(?<=[A-Za-z0-9])Keys?)"
    r"|(?<![A-Za-z0-9])(?:key|(?<![_-])tokens)(?==|\\{0,3}[\"']))"
    r"(?:[-_][A-Za-z0-9_-]{0,40})?"
    rf"{GIVEN})(?:(?P<quote>\\{{0,3}}(?:\"{{3}}|'{{3}}|[\"']))(?:(?!(?<!\\)(?P=quote)).)+|\S+)",
    re.IGNORECASE | re.DOTALL,
)


def text(value: str, sent: tuple[str, ...]) -> str:
    """
    Args:
        value: a text of a request.
        sent: the keys the request itself carried in its headers.

    Returns:
        The text with *sent*, everything shaped like a key and whatever follows
        the name of a key hidden.
    """
    for key in sorted(sent, key=len, reverse=True):
        alone = rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])"
        value = (
            re.sub(alone, HIDDEN, value) if len(key) < 8 else value.replace(key, HIDDEN)
        )
    value = SHAPES.sub(HIDDEN, value)
    value = LINES.sub(rf"\1{HIDDEN}", value)
    return PAIRS.sub(rf"\1\g<quote>{HIDDEN}", value)


def _string(value: str, sent: tuple[str, ...]) -> str:
    if value.lstrip()[:1] in ("{", "["):
        try:
            inner = json.loads(value)
            cleaned = clean(inner, sent)
        except (ValueError, RecursionError):
            return text(value, sent)
        if cleaned != inner:
            return json.dumps(cleaned)
    return text(value, sent)


def _covered(item: Any, sent: tuple[str, ...]) -> Any:
    if isinstance(item, dict):
        return {text(name, sent): _covered(inner, sent) for name, inner in item.items()}
    if isinstance(item, list):
        return [_covered(inner, sent) for inner in item]
    return item if item is None or isinstance(item, bool) else HIDDEN


def clean(value: Any, sent: tuple[str, ...]) -> Any:
    """
    Args:
        value: a parsed request, or a part of one.
        sent: the keys the request itself carried in its headers.

    Returns:
        A copy without keys: hidden is every text and number anywhere below a
        name that says key, password, secret, token or headers, and whatever
        :func:`text` finds, in names and in JSON texts such as tool arguments
        too.
    """
    if isinstance(value, str):
        return _string(value, sent)
    if isinstance(value, list):
        return [clean(item, sent) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        text(name, sent): (_covered if NAMES.search(name) else clean)(item, sent)
        for name, item in value.items()
    }
