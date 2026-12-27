import asyncio
from dataclasses import replace
from typing import Final

import pytest

import litellm
from litellm.integrations.lens.collection import (
    UNMANAGED,
    CollectionMode,
    CollectionSettings,
    CollectionState,
    Subject,
    capture_locked,
    decide,
    message_capture,
)
from tests.unit.integrations.lens.collection_store import CollectionStore

pytestmark = pytest.mark.usefixtures("row_stores")

_CALLER: Final = Subject(user="user-1", organization="org-1")


@pytest.mark.parametrize(
    ("mode", "key_switch", "team_switch", "rules", "expected"),
    (
        ("everyone", None, None, {}, (True, "gateway")),
        ("selected", None, None, {}, (False, "gateway")),
        ("selected", None, None, {"organization:org-1": True}, (True, "organization")),
        ("selected", None, False, {"organization:org-1": True}, (False, "team")),
        ("selected", None, False, {"user:user-1": True}, (True, "user")),
        ("everyone", False, None, {"user:user-1": True}, (False, "key")),
        ("selected", True, False, {"user:user-1": False}, (True, "key")),
        ("everyone", None, None, {"user:another-user": False}, (True, "gateway")),
        ("paused", True, True, {"user:user-1": True}, (False, "paused")),
    ),
    ids=(
        "everyone-by-default",
        "selected-needs-a-setting",
        "organization-rule",
        "team-switch-beats-organization-rule",
        "user-rule-beats-team-switch",
        "key-switch-off-beats-user-rule",
        "key-switch-on-beats-everything-below",
        "another-users-rule-is-ignored",
        "paused-beats-every-setting",
    ),
)
def test_the_most_specific_setting_decides_whether_a_request_is_collected(
    mode: CollectionMode,
    key_switch: bool | None,
    team_switch: bool | None,
    rules: dict[str, bool],
    expected: tuple[bool, str],
) -> None:
    caller: Final = replace(_CALLER, key_rule=key_switch, team_rule=team_switch)
    decision: Final = decide(CollectionSettings(mode=mode, rules=rules), caller)
    assert (decision.enabled, decision.source) == expected


@pytest.mark.parametrize(
    ("key_switch", "team_switch", "expected"),
    ((None, None, True), (None, False, False), (False, True, False), (True, False, True)),
    ids=("collected-by-default", "team-off", "key-off", "key-on-over-team-off"),
)
def test_a_gateway_with_no_saved_default_follows_only_the_key_and_team_switches(
    key_switch: bool | None, team_switch: bool | None, expected: bool
) -> None:
    assert decide(UNMANAGED, replace(_CALLER, key_rule=key_switch, team_rule=team_switch)).enabled is expected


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
async def test_a_worker_whose_gateway_traces_fail_to_start_follows_the_saved_settings_and_starts_them_later() -> None:
    attempts: Final[list[str]] = []

    def start_gateway_traces() -> None:
        attempts.append("start")
        if len(attempts) == 1:
            raise RuntimeError("the gateway logger could not be built")

    state: Final = CollectionState(CollectionStore(CollectionSettings(mode="paused")), start_gateway_traces)

    state.apply(CollectionSettings(mode="paused"))
    assert (attempts, state.announced, state.settings) == (["start"], False, CollectionSettings(mode="paused"))

    await state.refresh()
    await state.refresh()
    assert (attempts, state.announced, state.settings) == (
        ["start", "start"],
        True,
        CollectionSettings(mode="paused"),
    )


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
    ("stored", "deployment_turns_logging_off", "environment", "expected", "locked"),
    (
        (True, False, None, True, False),
        (False, False, None, False, False),
        (None, False, None, False, False),
        (True, True, None, False, True),
        (True, False, "false", False, True),
        (True, False, "NO_CONTENT", False, True),
        (False, False, "true", None, True),
        (False, False, "SPAN_ONLY", None, True),
    ),
    ids=(
        "switch-on",
        "switch-off",
        "never-set",
        "deployment-turns-message-logging-off",
        "environment-says-false",
        "environment-says-no-content",
        "environment-says-true",
        "environment-names-a-capture-mode",
    ),
)
def test_message_capture_follows_the_saved_switch_unless_the_deployment_decides(
    stored: bool | None,
    deployment_turns_logging_off: bool,
    environment: str | None,
    expected: bool | None,
    locked: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    if environment is not None:
        monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", environment)
    monkeypatch.setattr(litellm, "turn_off_message_logging", deployment_turns_logging_off)
    monkeypatch.setattr(litellm, "callback_settings", {})
    assert capture_locked() is locked
    assert message_capture(CollectionSettings(mode="everyone", message_content=stored)) is expected
