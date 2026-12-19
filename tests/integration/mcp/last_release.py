"""Which answers differ from the last release, and why.

``INTENDED`` is a change we made on purpose, and the entry goes when a release ships it. ``KNOWN_BUGS`` is a difference
we mean to fix, and the fix removes the entry. An entry whose question answers as the last release did is an error."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from difflib import unified_diff
from typing import Final

from integration._support.mcp import ARTIFACT_TOOL_NAMES
from pydantic import JsonValue, TypeAdapter, ValidationError

from tests.unit.proxy.mcp_server.auth.last_release.record import VERSION

_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_LISTING: Final = TypeAdapter(list[dict[str, JsonValue]])


@dataclass(frozen=True, slots=True)
class Differs:
    """``holds`` gets the last release's answer and today's, and says whether this is the difference we expect."""

    why: str
    questions: frozenset[str]
    holds: Callable[[JsonValue, JsonValue], bool]


def judge(question: str, then: JsonValue, now: JsonValue, declared: tuple[Differs, ...]) -> str | None:
    entries: Final = tuple(entry for entry in declared if question in entry.questions)
    if _same(then, now):
        return f"{question}: answers as {VERSION} did, so remove it from {entries[0].why!r}" if entries else None
    if entries and all(entry.holds(then, now) for entry in entries):
        return None
    return "\n".join(
        (
            f"{question}:",
            *unified_diff(
                json.dumps(then, indent=1).splitlines(),
                json.dumps(now, indent=1).splitlines(),
                f"litellm {VERSION}",
                "this code",
                lineterm="",
            ),
        )
    )


def _same(then: object, now: object) -> bool:
    """Compared as JSON, because Python calls ``True`` and ``1`` equal."""
    return json.dumps(then, sort_keys=True) == json.dumps(now, sort_keys=True)


def _without_artifacts(answer: JsonValue) -> object:
    seen: Final = _OBJECT.validate_python(answer)
    body: Final = _OBJECT.validate_python(seen["body"])
    result: Final = _OBJECT.validate_python(body["result"])
    meta: Final = _OBJECT.validate_python(result["_meta"])
    outcomes: Final = _OBJECT.validate_python(meta["litellm.ai/server_outcomes"])
    tools: Final = [
        tool for tool in _LISTING.validate_python(result["tools"]) if tool["name"] not in ARTIFACT_TOOL_NAMES
    ]
    kept: Final = {name: outcome for name, outcome in outcomes.items() if name != "artifacts"}
    return {
        **seen,
        "body": {
            **body,
            "result": {**result, "_meta": {**meta, "litellm.ai/server_outcomes": kept}, "tools": tools},
        },
    }


def _lists_artifacts_too(then: JsonValue, now: JsonValue) -> bool:
    try:
        return _same(_without_artifacts(now), then)
    except (KeyError, ValidationError):
        return False


def _only_says(text: str) -> Callable[[JsonValue, JsonValue], bool]:
    """The same refusal as before in every other field, in these words."""

    def holds(then: JsonValue, now: JsonValue) -> bool:
        try:
            seen: Final = _OBJECT.validate_python(then)
            body: Final = _OBJECT.validate_python(seen["body"])
        except (KeyError, ValidationError):
            return False
        result: Final = {"content": [{"type": "text", "text": text}], "isError": True}
        return _same(now, {**seen, "body": {**body, "result": result}})

    return holds


INTENDED: Final = (
    Differs(
        "the gateway lists its own artifact tools for a caller with a user (#57870, #58235)",
        frozenset({"user-limited lists", "without-own-credential lists", "oauth-user lists", "admin lists"}),
        _lists_artifacts_too,
    ),
    Differs(
        "a call to a server that still needs sign-in says so, where it said the tool was not found (#57551)",
        frozenset({"oauth-user calls delegated-ping"}),
        _only_says(
            "Error: MCP server 'delegated' requires authorization before tool 'delegated-ping' can be called"
            " (upstream HTTP 401)"
        ),
    ),
)
KNOWN_BUGS: Final[tuple[Differs, ...]] = ()
