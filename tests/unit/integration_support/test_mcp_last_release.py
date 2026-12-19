import importlib
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest
from pydantic import JsonValue

from tests.unit.proxy.mcp_server.auth.last_release.record import VERSION


@pytest.fixture
def last_release(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    return importlib.import_module("integration.mcp.last_release")


def test_a_known_bug_is_tolerated_until_it_is_fixed_and_nothing_else_is(last_release: ModuleType) -> None:
    bug: Final = last_release.Differs("answers 5 for 4", frozenset({"two and two"}), lambda then, now: now == 5)
    assert last_release.judge("two and two", 4, 5, (bug,)) is None
    fixed: Final = last_release.judge("two and two", 4, 4, (bug,))
    assert fixed == f"two and two: answers as {VERSION} did, so remove it from 'answers 5 for 4'"
    assert "-4\n+6" in (last_release.judge("two and two", 4, 6, (bug,)) or "")
    assert "-9\n+5" in (last_release.judge("four and five", 9, 5, (bug,)) or "")


REFUSED_BEFORE: Final = {
    "status": 200,
    "www-authenticate": "",
    "body": {"jsonrpc": "2.0", "id": 1, "result": {"content": [], "isError": True}},
    "reached upstream": [],
}
SIGN_IN: Final = {
    "content": [
        {
            "type": "text",
            "text": "Error: MCP server 'delegated' requires authorization before tool 'delegated-ping' can be called"
            " (upstream HTTP 401)",
        }
    ],
    "isError": True,
}
REFUSED_NOW: Final = {**REFUSED_BEFORE, "body": {"jsonrpc": "2.0", "id": 1, "result": SIGN_IN}}


@pytest.mark.parametrize(
    ("now", "tolerated"),
    (
        pytest.param(REFUSED_NOW, True, id="the declared words"),
        pytest.param({**REFUSED_NOW, "status": 500}, False, id="another status"),
        pytest.param({**REFUSED_NOW, "www-authenticate": "Bearer"}, False, id="another challenge"),
        pytest.param({**REFUSED_NOW, "reached upstream": [{"params": {}}]}, False, id="a call that got through"),
        pytest.param({**REFUSED_NOW, "body": "oops"}, False, id="no result"),
    ),
)
def test_a_declared_sign_in_message_excuses_only_the_words(
    last_release: ModuleType, now: JsonValue, tolerated: bool
) -> None:
    assert (
        last_release.judge("oauth-user calls delegated-ping", REFUSED_BEFORE, now, last_release.INTENDED) is None
    ) is tolerated


def test_a_listing_that_became_an_error_is_reported(last_release: ModuleType) -> None:
    listing: Final = {"status": 200, "body": {"result": {"_meta": {"litellm.ai/server_outcomes": {}}, "tools": []}}}
    assert '+ "status": 401' in (
        last_release.judge("admin lists", listing, {"status": 401, "body": {}}, last_release.INTENDED) or ""
    )


def test_true_is_not_one(last_release: ModuleType) -> None:
    assert last_release.judge("two and two", {"ok": True}, {"ok": 1}, ()) is not None


def test_every_declared_difference_names_a_question(last_release: ModuleType) -> None:
    replay: Final = importlib.import_module("integration.mcp.test_mcp_upgrade")
    asked: Final = frozenset(question.name for question in replay.EVERYONE + replay.ORGANIZATIONS)
    assert frozenset().union(*(entry.questions for entry in last_release.INTENDED + last_release.KNOWN_BUGS)) <= asked
