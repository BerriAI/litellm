import asyncio
from typing import Final

import pytest

import litellm
from litellm.integrations.lens.collection import (
    CollectionMode,
    CollectionSettings,
    CollectionState,
    Subject,
    capture_locked,
    decide,
    message_capture,
)
from tests.unit.integrations.lens.collection_store import CollectionStore

_CALLER: Final = Subject(key="key-1", user="user-1", team="team-1", organization="org-1")


@pytest.mark.parametrize(
    ("mode", "rules", "expected"),
    (
        ("everyone", {}, (True, "gateway")),
        ("selected", {}, (False, "gateway")),
        ("selected", {"organization:org-1": True}, (True, "organization")),
        ("selected", {"organization:org-1": True, "team:team-1": False}, (False, "team")),
        ("selected", {"team:team-1": False, "user:user-1": True}, (True, "user")),
        ("everyone", {"user:user-1": True, "key:key-1": False}, (False, "key")),
        ("everyone", {"team:another-team": False}, (True, "gateway")),
        ("paused", {"key:key-1": True}, (False, "paused")),
    ),
    ids=(
        "everyone-by-default",
        "selected-needs-a-rule",
        "organization-rule",
        "team-beats-organization",
        "user-beats-team",
        "key-beats-user",
        "another-teams-rule-is-ignored",
        "paused-beats-every-rule",
    ),
)
def test_the_most_specific_rule_decides_whether_a_request_is_collected(
    mode: CollectionMode, rules: dict[str, bool], expected: tuple[bool, str]
) -> None:
    decision: Final = decide(CollectionSettings(mode=mode, rules=rules), _CALLER)
    assert (decision.enabled, decision.source) == expected


@pytest.mark.parametrize(
    ("subject", "rules", "expected"),
    (
        (Subject(key="key-1", team="team-1", key_off=True), {}, (False, "key")),
        (Subject(key="key-1", team="team-1", team_off=True), {}, (False, "team")),
        (Subject(key="key-1", team="team-1", key_off=True), {"key:key-1": True}, (True, "key")),
        (Subject(key="key-1", team="team-1", team_off=True), {"team:team-1": True}, (True, "team")),
    ),
    ids=("key-switched-off", "team-switched-off", "key-rule-turns-it-back-on", "team-rule-turns-it-back-on"),
)
def test_a_key_or_team_switched_off_before_stays_off_until_an_administrator_sets_a_rule(
    subject: Subject, rules: dict[str, bool], expected: tuple[bool, str]
) -> None:
    decision: Final = decide(CollectionSettings(mode="everyone", rules=rules), subject)
    assert (decision.enabled, decision.source) == expected


@pytest.mark.asyncio
async def test_a_worker_announces_the_first_saved_default_once_and_keeps_its_settings_through_a_failed_read() -> None:
    store: Final = CollectionStore()
    announced: Final[list[str]] = []
    state: Final = CollectionState(store, lambda: announced.append("gateway traces on"))

    await state.refresh()
    assert (state.settings, announced) == (CollectionSettings(), [])

    store.settings = CollectionSettings(mode="selected", rules={"team:team-1": True})
    await state.refresh()
    store.settings = CollectionSettings(mode="paused")
    await state.refresh()
    assert (state.settings, announced) == (CollectionSettings(mode="paused"), ["gateway traces on"])

    store.available = False
    await state.refresh()
    assert state.settings == CollectionSettings(mode="paused")


@pytest.mark.asyncio
async def test_a_worker_retries_every_second_until_it_has_read_the_settings_then_every_five() -> None:
    store: Final = CollectionStore(CollectionSettings(mode="everyone"))
    store.available = False
    waits: Final[list[float]] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)
        store.available = True
        if len(waits) == 3:
            raise asyncio.CancelledError

    state: Final = CollectionState(store, lambda: None, sleep=wait)
    await state.refresh()
    state.start()
    assert state.task is not None
    with pytest.raises(asyncio.CancelledError):
        await state.task
    assert (waits, state.settings) == ([1.0, 5.0, 5.0], CollectionSettings(mode="everyone"))


@pytest.mark.parametrize(
    ("stored", "deployment_turns_logging_off", "expected"),
    ((True, False, True), (False, False, False), (None, False, False), (True, True, None)),
    ids=("switch-on", "switch-off", "never-set", "deployment-decides"),
)
def test_message_capture_follows_the_saved_switch_unless_the_deployment_configuration_decides(
    stored: bool | None, deployment_turns_logging_off: bool, expected: bool | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    monkeypatch.setattr(litellm, "turn_off_message_logging", deployment_turns_logging_off)
    monkeypatch.setattr(litellm, "callback_settings", {})
    assert capture_locked() is deployment_turns_logging_off
    assert message_capture(CollectionSettings(mode="everyone", message_content=stored)) is expected
