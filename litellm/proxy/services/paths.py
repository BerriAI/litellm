"""Reads the path of a relayed request the one way every server would, or refuses it."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Final
from urllib.parse import unquote_to_bytes

from litellm.proxy.agent_sessions.errors import SessionRefusal
from litellm.types.proxy.services import SERVICE_PATH_PREFIX, ServiceRule

_BAD_ESCAPE: Final = re.compile(rb"%(?![0-9A-Fa-f]{2})")
# An encoded slash, backslash, or percent sign, which some servers decode a second time
_HIDDEN_SEPARATOR: Final = re.compile(rb"%(?:2f|5c|25)", re.IGNORECASE)
_SAFE_RAW: Final = re.compile(rb"[!$&'()*+,\-./0-9:=@A-Z_a-z~%]*")
_CONTROL: Final = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True, slots=True)
class ServicePath:
    """``raw`` is what goes to the API, byte for byte. ``plain`` is the same path decoded, which rules match."""

    raw: str
    plain: str


def _unclear(why: str) -> SessionRefusal:
    return SessionRefusal("invalid_path", f"This path is not clear, so it was not sent: {why}")


def service_path(raw_path: bytes, root_path: str, service: str) -> ServicePath | SessionRefusal:
    mount: Final = f"{SERVICE_PATH_PREFIX}/{service}".encode()
    unrooted: Final = raw_path.removeprefix(root_path.rstrip("/").encode())
    if not unrooted.startswith(mount):
        return _unclear("the service name is written with escapes")
    raw: Final = unrooted[len(mount) :] or b"/"
    if not raw.startswith(b"/") or _SAFE_RAW.fullmatch(raw) is None:
        return _unclear("it has characters that a URL path can't hold")
    if _BAD_ESCAPE.search(raw) or _HIDDEN_SEPARATOR.search(raw):
        return _unclear("it hides a slash, a backslash, or a percent sign in an escape")
    try:
        plain: Final = unquote_to_bytes(raw).decode()
    except UnicodeDecodeError:
        return _unclear("it is not UTF-8")
    if _CONTROL.search(plain) or ";" in plain or "\\" in plain:
        return _unclear("it has a control character, a semicolon, or a backslash")
    segments: Final = plain.split("/")[1:]
    if any(segment in (".", "..") for segment in segments) or "" in segments[:-1]:
        return _unclear("it has a . or .. or empty segment")
    return ServicePath(raw=raw.decode(), plain=plain)


@lru_cache(maxsize=1024)
def _pattern(path: str) -> re.Pattern[str]:
    below: Final = path.endswith("/*")
    head: Final = path.removesuffix("*") if below else path
    body: Final = "[^/]+".join(re.escape(part) for part in head.split("*"))
    return re.compile(f"{body}.*" if below else body, re.DOTALL)


def rule_covers(rule: ServiceRule, method: str, path: ServicePath) -> bool:
    return method in rule.methods and any(_pattern(allowed).fullmatch(path.plain) for allowed in rule.paths)


def _covers_loosely(rule: ServiceRule, method: str, path: ServicePath) -> bool:
    """Like ``rule_covers``, for an API that ignores case or a slash at the end."""
    plain: Final = path.plain.casefold().rstrip("/") or "/"
    return method in rule.methods and any(_pattern(asked.casefold()).fullmatch(plain) for asked in rule.paths)


def approval_needed(rules: Sequence[ServiceRule], method: str, path: ServicePath) -> bool:
    return any(
        rule_covers(rule, method, path) or _covers_loosely(rule, method, path)
        for rule in rules
        if rule.approval == "required"
    )


def request_allowed(rules: Sequence[ServiceRule], method: str, path: ServicePath) -> bool:
    return any(rule_covers(rule, method, path) for rule in rules)
