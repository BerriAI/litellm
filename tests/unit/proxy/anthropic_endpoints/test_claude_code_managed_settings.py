from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import JsonValue

from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable, UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.claude_code_managed_settings import (
    effective_managed_settings,
    load_team_managed_settings,
    merge_managed_settings,
    parse_managed_settings,
)
from litellm.proxy.auth.auth_checks import TeamNotFoundError


def test_team_cannot_drop_a_global_deny_rule_and_adds_its_own():
    merged = merge_managed_settings(
        {"permissions": {"deny": ["Bash(curl:*)"], "defaultMode": "acceptEdits"}},
        {"permissions": {"deny": ["Bash(rm:*)", "Bash(curl:*)"], "defaultMode": "plan"}},
    )
    assert merged == {"permissions": {"deny": ["Bash(curl:*)", "Bash(rm:*)"], "defaultMode": "plan"}}


def test_hooks_from_both_levels_run_and_untouched_keys_survive():
    global_hook: JsonValue = {"matcher": "Bash", "hooks": [{"type": "command", "command": "audit.sh"}]}
    team_hook: JsonValue = {"matcher": "Edit", "hooks": [{"type": "command", "command": "lint.sh"}]}
    merged = merge_managed_settings(
        {"hooks": {"PreToolUse": [global_hook]}, "env": {"OTEL": "1"}},
        {"hooks": {"PreToolUse": [team_hook], "Stop": [global_hook]}},
    )
    assert merged == {
        "hooks": {"PreToolUse": [global_hook, team_hook], "Stop": [global_hook]},
        "env": {"OTEL": "1"},
    }


@pytest.mark.parametrize(
    ("base", "override", "expected"),
    [
        pytest.param({"model": "a"}, {"model": "b"}, {"model": "b"}, id="scalar-replaced"),
        pytest.param({"model": None}, {"model": {"a": 1}}, {"model": {"a": 1}}, id="scalar-replaced-by-object"),
        pytest.param({"env": {"A": "1"}}, {"env": "off"}, {"env": {"A": "1"}}, id="object-kept-over-scalar"),
        pytest.param({"hooks": {"Stop": []}}, {"hooks": None}, {"hooks": {"Stop": []}}, id="object-kept-over-null"),
        pytest.param({"deny": ["x"]}, {"deny": None}, {"deny": ["x"]}, id="list-kept-over-null"),
        pytest.param({"deny": ["x"]}, {"deny": {"x": True}}, {"deny": ["x"]}, id="list-kept-over-object"),
    ],
)
def test_team_cannot_replace_a_global_object_or_list_with_another_shape(
    base: dict[str, JsonValue], override: dict[str, JsonValue], expected: dict[str, JsonValue]
):
    assert merge_managed_settings(base, override) == expected


@pytest.mark.parametrize(
    ("global_settings", "team_settings", "expected"),
    [
        pytest.param(None, None, None, id="neither"),
        pytest.param({"a": 1}, None, {"a": 1}, id="global-only"),
        pytest.param(None, {"b": 2}, {"b": 2}, id="team-only"),
        pytest.param({"a": 1}, {"b": 2}, {"a": 1, "b": 2}, id="both"),
    ],
)
def test_effective_settings_fall_back_to_whichever_level_exists(
    global_settings: dict[str, JsonValue] | None,
    team_settings: dict[str, JsonValue] | None,
    expected: dict[str, JsonValue] | None,
):
    assert effective_managed_settings(global_settings, team_settings) == expected


@pytest.mark.parametrize("raw", [None, "plan", ["plan"], {1: "x"}])
def test_settings_that_are_not_a_json_object_are_ignored(raw: object):
    assert parse_managed_settings(raw) is None


@pytest.fixture
def team_lookup(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth import auth_checks

    lookup = AsyncMock(
        return_value=LiteLLM_TeamTable(
            team_id="team-ds", metadata={"claude_code_gateway_managed_settings": {"env": {"TEAM": "ds"}}}
        )
    )
    monkeypatch.setattr(auth_checks, "get_team_object", lookup)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    return lookup


@pytest.mark.asyncio
async def test_loader_reads_the_settings_of_the_callers_team(team_lookup: AsyncMock):
    settings = await load_team_managed_settings(UserAPIKeyAuth(api_key="sk-user", team_id="team-ds"))
    assert settings == {"env": {"TEAM": "ds"}}
    assert team_lookup.await_args is not None
    assert team_lookup.await_args.kwargs["team_id"] == "team-ds"


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, UI_TEAM_ID])
async def test_loader_skips_callers_without_a_real_team(team_lookup: AsyncMock, team_id: str | None):
    assert await load_team_managed_settings(UserAPIKeyAuth(api_key="sk-user", team_id=team_id)) is None
    team_lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_loader_falls_back_to_global_only_when_the_team_is_gone(team_lookup: AsyncMock):
    team_lookup.side_effect = TeamNotFoundError("team-gone")
    assert await load_team_managed_settings(UserAPIKeyAuth(api_key="sk-user", team_id="team-gone")) is None
