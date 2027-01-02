"""
Tests for key and team `model_aliases` on the model listing endpoints: GET /v1/models
(`model_list`, OpenAI and Anthropic shapes), GET /v1/models/{id} (`model_info`) and
GET /model_group/info (`model_group_info`). An alias the caller can complete on is listed
next to its target and resolves by name.
"""

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from itertools import chain
from typing import Final

import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter
from starlette.requests import Request
from time_machine import TimeMachineFixture

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, Patch, on
from litellm.integrations.custom_logger_v2.enforcement import DeclaredView
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_access_groups import AgentAccessGroupCeiling, CeilingResolver
from litellm.proxy.utils import ProxyLogging, get_available_models_for_user


def _deployment(model_name: str, model: str = "openai/gpt-4.1-mini", **model_info: str | bool) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"model": model, "api_key": "sk-fake"},
        "model_info": {"id": f"{model_name}-id", **model_info},
    }


class _ListingGate(CustomLogger):
    def __init__(self, hidden: frozenset[str]) -> None:
        super().__init__()
        self.hidden = hidden

    async def async_filter_listed_models(
        self, user_api_key_dict: UserAPIKeyAuth, model_names: Sequence[str]
    ) -> Sequence[str]:
        return [name for name in model_names if name not in self.hidden]


_LISTED_NAMES: TypeAdapter[tuple[str, ...]] = TypeAdapter(tuple[str, ...])


class _V2ListingGate(CustomLoggerV2):
    def __init__(self, hidden: frozenset[str]) -> None:
        super().__init__()
        self.hidden = hidden

    @on(Hook.list_models, reads={Field.model_list}, writes={Field.model_list})
    async def list_models(self, view: DeclaredView, ctx: CallContext[object]) -> Patch:
        names: Final = _LISTED_NAMES.validate_python(view.model_list)
        return Patch().set(Field.model_list, tuple(name for name in names if name not in self.hidden))


_LISTING_GATES = pytest.mark.parametrize("gate", [_ListingGate, _V2ListingGate])


class _ListingRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.offered: tuple[tuple[str, ...], ...] = ()

    async def async_filter_listed_models(
        self, user_api_key_dict: UserAPIKeyAuth, model_names: Sequence[str]
    ) -> Sequence[str]:
        self.offered = (*self.offered, tuple(model_names))
        return model_names


class _ListingAllowList(CustomLogger):
    def __init__(self, kept: frozenset[str]) -> None:
        super().__init__()
        self.kept = kept

    async def async_filter_listed_models(
        self, user_api_key_dict: UserAPIKeyAuth, model_names: Sequence[str]
    ) -> Sequence[str]:
        return [name for name in model_names if name in self.kept]


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> Router:
    router = Router(
        model_list=[
            _deployment("gpt-4.1-mini"),
            _deployment("gpt-4.1", model="openai/gpt-4.1", display_name="GPT 4.1"),
            _deployment(
                "model_name_team1_abc", model="openai/gpt-4o", team_id="team1", team_public_model_name="team-chat"
            ),
            _deployment("hidden", model="anthropic/claude-sonnet-4-5", discoverable=False),
            _deployment("paused", model="openai/gpt-4.1", blocked=True),
        ],
        model_group_alias={"legacy": "gpt-4.1"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "user_model", None)
    return router


def _team_member(
    team_id: str = "team1",
    models: list[str] | None = None,
    team_models: list[str] | None = None,
    **aliases: dict[str, str] | None,
) -> UserAPIKeyAuth:
    effective_models: Final = models or ["gpt-4.1-mini", "model_name_team1_abc"]
    return UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id=team_id,
        team_models=team_models if team_models is not None else effective_models,
        models=effective_models,
        **aliases,
    )


def _anthropic_request(*extra_headers: tuple[bytes, bytes]) -> Request:
    return Request(
        scope={
            "type": "http",
            "method": "GET",
            "path": "/v1/models",
            "query_string": b"",
            "headers": [(b"anthropic-version", b"2023-06-01"), *extra_headers],
        }
    )


def _claude_code_request() -> Request:
    return _anthropic_request((b"user-agent", b"claude-cli/2.1.267 (external, cli)"))


async def _v1_models(user_api_key_dict: UserAPIKeyAuth, request: Request | None = None) -> list[str]:
    response = await proxy_server.model_list(user_api_key_dict=user_api_key_dict, request=request)
    return [m["id"] for m in response["data"]]


@pytest.mark.asyncio
async def test_v1_models_lists_team_alias_next_to_its_target_in_both_shapes(router: Router) -> None:
    caller = _team_member(team_model_aliases={"claude-sonnet-4-5": "gpt-4.1-mini"})

    assert await _v1_models(caller) == ["gpt-4.1-mini", "team-chat", "claude-sonnet-4-5"]
    assert await _v1_models(caller, request=_anthropic_request()) == ["gpt-4.1-mini", "team-chat", "claude-sonnet-4-5"]


@pytest.mark.asyncio
async def test_claude_code_picker_lists_the_alias_under_its_own_name(router: Router) -> None:
    caller = _team_member(team_model_aliases={"claude-sonnet-4-5": "gpt-4.1-mini"})

    picker_ids = await _v1_models(caller, request=_claude_code_request())
    assert any(picker_id.startswith("claude-sonnet-4-5") for picker_id in picker_ids), picker_ids


@pytest.mark.asyncio
async def test_v1_models_lists_key_alias_and_hides_alias_to_a_model_the_caller_cannot_list(router: Router) -> None:
    caller = _team_member(aliases={"mini": "gpt-4.1-mini", "big": "gpt-4.1"})

    assert await _v1_models(caller) == ["gpt-4.1-mini", "team-chat", "mini"]


@pytest.mark.asyncio
async def test_v1_models_resolves_a_team_alias_through_the_key_alias_like_chat_completions_does(router: Router) -> None:
    caller = _team_member(team_model_aliases={"fast": "mid"}, aliases={"fast": "gpt-4.1", "mid": "gpt-4.1-mini"})

    assert await _v1_models(caller) == ["gpt-4.1-mini", "team-chat", "fast", "mid"]
    response = await proxy_server.model_info(model_id="fast", user_api_key_dict=caller)
    assert response["id"] == "fast"


@pytest.mark.asyncio
async def test_v1_models_skips_only_the_malformed_alias_entries(router: Router) -> None:
    caller = _team_member(team_model_aliases={"claude-sonnet-4-5": 5, "fast": "gpt-4.1-mini"})

    assert await _v1_models(caller) == ["gpt-4.1-mini", "team-chat", "fast"]


@pytest.mark.asyncio
async def test_v1_models_by_id_resolves_a_team_alias_to_its_target_metadata(router: Router) -> None:
    caller = _team_member(team_model_aliases={"claude-sonnet-4-5": "gpt-4.1-mini"})

    response = await proxy_server.model_info(model_id="claude-sonnet-4-5", user_api_key_dict=caller)
    assert response["id"] == "claude-sonnet-4-5"
    assert response["owned_by"] == "openai"


@pytest.mark.asyncio
async def test_v1_models_by_id_retrieves_the_listed_model_when_an_alias_collides_with_its_id(router: Router) -> None:
    caller = _team_member(aliases={"team-chat": "gpt-4.1"})

    assert await _v1_models(caller) == ["gpt-4.1-mini", "team-chat"]
    response = await proxy_server.model_info(model_id="team-chat", user_api_key_dict=caller)
    assert response["id"] == "team-chat"


@pytest.mark.asyncio
async def test_v1_models_by_id_resolves_an_alias_named_like_an_undiscoverable_model_to_the_alias_target(
    router: Router,
) -> None:
    caller = _team_member(aliases={"hidden": "gpt-4.1-mini"}, models=["gpt-4.1-mini", "model_name_team1_abc", "hidden"])

    assert await _v1_models(caller) == ["gpt-4.1-mini", "team-chat", "hidden"]
    target = await proxy_server.model_info(model_id="gpt-4.1-mini", user_api_key_dict=caller)
    response = await proxy_server.model_info(model_id="hidden", user_api_key_dict=caller)
    assert response == {**target, "id": "hidden"}


@pytest.mark.asyncio
async def test_v1_models_by_id_keeps_the_alias_as_id_when_it_targets_a_team_scoped_model(router: Router) -> None:
    caller = _team_member(team_model_aliases={"chat": "team-chat"})

    assert "chat" in await _v1_models(caller)
    response = await proxy_server.model_info(model_id="chat", user_api_key_dict=caller)
    assert response["id"] == "chat"


@pytest.mark.asyncio
async def test_alias_the_key_also_lists_reports_its_target_metadata_at_list_and_retrieval(router: Router) -> None:
    caller = _team_member(
        models=["gpt-4.1-mini", "model_name_team1_abc", "fast"], team_model_aliases={"fast": "gpt-4.1-mini"}
    )

    response = await proxy_server.model_list(user_api_key_dict=caller, request=None)
    rows = {row["id"]: row for row in response["data"]}
    assert rows["fast"] == {**rows["gpt-4.1-mini"], "id": "fast"}
    target = await proxy_server.model_info(model_id="gpt-4.1-mini", user_api_key_dict=caller)
    assert await proxy_server.model_info(model_id="fast", user_api_key_dict=caller) == {**target, "id": "fast"}


def _keyholder(*models: str) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test", user_id="u", user_role=LitellmUserRoles.INTERNAL_USER, models=list(models))


@pytest.mark.asyncio
async def test_team_alias_to_a_model_the_team_does_not_list_reports_that_model_at_list_and_retrieval(
    router: Router,
) -> None:
    caller = _team_member(
        models=["gpt-4.1-mini", "model_name_team1_abc", "fast"], team_model_aliases={"fast": "gpt-4.1"}
    )
    target_holder = _keyholder("gpt-4.1")

    rows = {row["id"]: row for row in (await proxy_server.model_list(user_api_key_dict=caller, request=None))["data"]}
    target_rows = (await proxy_server.model_list(user_api_key_dict=target_holder, request=None))["data"]
    assert [rows["fast"]] == [{**row, "id": "fast"} for row in target_rows if row["id"] == "gpt-4.1"]
    target = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=target_holder)
    assert await proxy_server.model_info(model_id="fast", user_api_key_dict=caller) == {**target, "id": "fast"}


@pytest.mark.asyncio
async def test_alias_named_like_a_listed_model_keeps_that_model_s_metadata_at_list_and_retrieval(
    router: Router,
) -> None:
    plain = await proxy_server.model_list(user_api_key_dict=_team_member(), request=None)
    shadowing = _team_member(team_model_aliases={"gpt-4.1-mini": "team-chat"})

    assert (await proxy_server.model_list(user_api_key_dict=shadowing, request=None))["data"] == plain["data"]
    assert await proxy_server.model_info(model_id="gpt-4.1-mini", user_api_key_dict=shadowing) == (
        await proxy_server.model_info(model_id="gpt-4.1-mini", user_api_key_dict=_team_member())
    )


@pytest.mark.asyncio
async def test_router_alias_the_caller_lists_resolves_at_retrieval_like_its_listing_row(router: Router) -> None:
    caller = _keyholder("gpt-4.1", "legacy")

    rows = {row["id"]: row for row in (await proxy_server.model_list(user_api_key_dict=caller, request=None))["data"]}
    assert rows["legacy"] == {**rows["gpt-4.1"], "id": "legacy"}
    target = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=caller)
    assert await proxy_server.model_info(model_id="legacy", user_api_key_dict=caller) == {**target, "id": "legacy"}


def _alias_holder(**aliases: dict[str, object]) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=["gpt-4.1", "fast"],
        **aliases,
    )


@pytest.mark.asyncio
async def test_listed_alias_keeps_its_own_display_name_in_the_anthropic_and_codex_listings(router: Router) -> None:
    caller = _alias_holder(aliases={"fast": "gpt-4.1"})

    anthropic = await proxy_server.model_list(user_api_key_dict=caller, request=_anthropic_request())
    assert {row["id"]: row["display_name"] for row in anthropic["data"]} == {"gpt-4.1": "GPT 4.1", "fast": "fast"}
    codex = await proxy_server.model_list(user_api_key_dict=caller, request=None, client_version="0.200.0")
    target, alias = json.loads(codex.body)["models"]
    assert (target["display_name"], alias["display_name"]) == ("GPT 4.1", "fast")
    assert {**alias, "slug": "gpt-4.1", "display_name": "GPT 4.1", "priority": 0} == target


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group_alias", [{"fast": "gpt-4.1"}, {"fast": {"model": "gpt-4.1", "hidden": True}}])
async def test_key_router_settings_alias_the_key_lists_reports_its_target_at_list_and_retrieval(
    router: Router, model_group_alias: dict[str, object]
) -> None:
    caller = _alias_holder(router_settings={"model_group_alias": model_group_alias})

    rows = {row["id"]: row for row in (await proxy_server.model_list(user_api_key_dict=caller, request=None))["data"]}
    assert rows["fast"] == {**rows["gpt-4.1"], "id": "fast"}
    target = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=caller)
    assert await proxy_server.model_info(model_id="fast", user_api_key_dict=caller) == {**target, "id": "fast"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "team_id"), [("paused", "team1"), ("hidden", "team1"), ("model_name_team1_abc", "team2")]
)
async def test_alias_to_a_model_the_listing_hides_is_not_described_by_it(
    router: Router, target: str, team_id: str
) -> None:
    models = ["gpt-4.1-mini", "fast"]
    caller = _team_member(team_id=team_id, models=models, team_model_aliases={"fast": target})

    listing = await proxy_server.model_list(user_api_key_dict=caller, request=None, include_metadata=True)
    unaliased = await proxy_server.model_list(
        user_api_key_dict=_team_member(team_id=team_id, models=models), request=None, include_metadata=True
    )
    assert listing["data"] == unaliased["data"]
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="fast", user_api_key_dict=caller)
    assert retrieval.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "gated", "models"),
    [
        ("gpt-4.1", "gpt-4.1", ["gpt-4.1-mini", "fast"]),
        ("gpt-4.1", "gpt-4.1", ["gpt-4.1-mini", "fast", "gpt-4.1"]),
        ("legacy", "legacy", ["gpt-4.1-mini", "fast"]),
        ("legacy", "gpt-4.1", ["gpt-4.1-mini", "fast"]),
        ("model_name_team1_abc", "team-chat", ["gpt-4.1-mini", "fast", "model_name_team1_abc"]),
    ],
)
@_LISTING_GATES
async def test_alias_to_a_model_a_listing_callback_hides_is_not_described_by_it(
    router: Router,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    gated: str,
    models: list[str],
    gate: type[_ListingGate | _V2ListingGate],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({gated}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller = _team_member(models=models, team_model_aliases={"fast": target})

    listing = await proxy_server.model_list(user_api_key_dict=caller, request=None, include_metadata=True)
    unaliased = await proxy_server.model_list(
        user_api_key_dict=_team_member(models=models), request=None, include_metadata=True
    )
    assert listing["data"] == unaliased["data"]
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="fast", user_api_key_dict=caller)
    assert retrieval.value.status_code == 404


@pytest.mark.asyncio
async def test_allow_list_callback_keeps_every_name_it_allows_when_an_alias_points_past_them(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller = _team_member(models=["gpt-4.1-mini", "legacy", "fast"], team_model_aliases={"fast": "gpt-4.1"})
    listed = await _v1_models(caller)

    monkeypatch.setattr(litellm, "callbacks", [_ListingAllowList(frozenset(listed))])
    ProxyLogging._callback_capabilities_cache.clear()
    assert await _v1_models(caller) == listed


@pytest.mark.asyncio
async def test_hidden_router_settings_alias_the_key_does_not_list_is_not_retrievable(router: Router) -> None:
    caller = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=["gpt-4.1"],
        router_settings={"model_group_alias": {"fast": "gpt-4.1", "quiet": {"model": "gpt-4.1", "hidden": True}}},
    )

    target = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=caller)
    assert await proxy_server.model_info(model_id="fast", user_api_key_dict=caller) == {**target, "id": "fast"}
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="quiet", user_api_key_dict=caller)
    assert retrieval.value.status_code == 404


async def _model_group_rows(
    user_api_key_dict: UserAPIKeyAuth, model_group: str | None = None
) -> dict[str, dict[str, object]]:
    response: Final = await proxy_server.model_group_info(user_api_key_dict=user_api_key_dict, model_group=model_group)
    return {row.model_group: row.model_dump() for row in response["data"]}


def _team_listing(*extra: str, **aliases: dict[str, str]) -> UserAPIKeyAuth:
    return _team_member(models=["gpt-4.1-mini", "team-chat", *extra], **aliases)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "alias", "target"),
    [
        (_team_listing(aliases={"mini": "gpt-4.1-mini"}), "mini", "gpt-4.1-mini"),
        (_team_listing(team_model_aliases={"claude-sonnet-4-5": "gpt-4.1-mini"}), "claude-sonnet-4-5", "gpt-4.1-mini"),
        (_team_listing("fast", team_model_aliases={"fast": "gpt-4.1-mini"}), "fast", "gpt-4.1-mini"),
        (_team_listing(team_model_aliases={"chat": "team-chat"}), "chat", "team-chat"),
        (_alias_holder(aliases={"fast": "gpt-4.1"}), "fast", "gpt-4.1"),
        (_alias_holder(router_settings={"model_group_alias": {"fast": "gpt-4.1"}}), "fast", "gpt-4.1"),
    ],
)
async def test_model_group_info_describes_every_alias_v1_models_lists_as_its_target(
    router: Router, caller: UserAPIKeyAuth, alias: str, target: str
) -> None:
    rows: Final = await _model_group_rows(caller)

    assert list(rows) == await _v1_models(caller)
    assert rows[alias] == {**rows[target], "model_group": alias}
    assert await _model_group_rows(caller, model_group=alias) == {alias: rows[alias]}


@pytest.mark.asyncio
async def test_model_group_info_describes_a_team_alias_to_a_model_the_team_does_not_list(router: Router) -> None:
    caller: Final = _team_listing("fast", team_model_aliases={"fast": "gpt-4.1"})

    rows: Final = await _model_group_rows(caller)
    assert list(rows) == await _v1_models(caller)
    assert rows["fast"] == {**(await _model_group_rows(_keyholder("gpt-4.1")))["gpt-4.1"], "model_group": "fast"}


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", [None, _ListingGate, _V2ListingGate])
async def test_model_group_info_describes_a_team_alias_to_a_team_model_the_key_lists_by_internal_name(
    router: Router, monkeypatch: pytest.MonkeyPatch, gate: type[_ListingGate | _V2ListingGate] | None
) -> None:
    caller: Final = _team_member(team_model_aliases={"chat": "team-chat"})
    monkeypatch.setattr(litellm, "callbacks", [] if gate is None else [gate(frozenset({"unrelated"}))])
    ProxyLogging._callback_capabilities_cache.clear()

    rows: Final = await _model_group_rows(caller)
    assert rows["chat"] == {**rows["model_name_team1_abc"], "model_group": "chat"}
    assert await _model_group_rows(caller, model_group="chat") == {"chat": rows["chat"]}


@pytest.mark.asyncio
@_LISTING_GATES
async def test_a_team_alias_to_a_team_model_a_listing_callback_hides_gets_no_model_group_row(
    router: Router, monkeypatch: pytest.MonkeyPatch, gate: type[_ListingGate | _V2ListingGate]
) -> None:
    caller: Final = _team_member(team_model_aliases={"chat": "team-chat"})
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({"team-chat"}))])
    ProxyLogging._callback_capabilities_cache.clear()

    assert list(await _model_group_rows(caller)) == ["gpt-4.1-mini"]
    assert await _model_group_rows(caller, model_group="chat") == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "team_id"), [("paused", "team1"), ("hidden", "team1"), ("model_name_team1_abc", "team2")]
)
async def test_model_group_info_does_not_describe_an_alias_to_a_model_the_listing_hides(
    router: Router, target: str, team_id: str
) -> None:
    models: Final = ["gpt-4.1-mini", "fast"]
    caller: Final = _team_member(team_id=team_id, models=models, team_model_aliases={"fast": target})

    assert await _model_group_rows(caller) == await _model_group_rows(_team_member(team_id=team_id, models=models))


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [["gpt-4.1-mini", "paused"], ["gpt-4.1-mini", "fast", "paused"]])
async def test_model_group_info_lists_a_paused_model_but_describes_no_alias_by_it(
    router: Router, models: list[str]
) -> None:
    caller: Final = _team_member(models=models, team_model_aliases={"fast": "paused"})

    assert await _model_group_rows(caller) == await _model_group_rows(_team_member(models=models))


@pytest.mark.asyncio
async def test_a_key_lists_a_team_alias_to_a_model_its_team_does_not_list(router: Router) -> None:
    caller: Final = _team_member(
        models=["gpt-4.1-mini", "gpt-4.1"], team_models=["gpt-4.1-mini"], team_model_aliases={"fast": "gpt-4.1"}
    )
    target_caller: Final = _team_member(models=["gpt-4.1"])

    listing: Final = await proxy_server.model_list(user_api_key_dict=caller, request=None)
    assert sorted(row["id"] for row in listing["data"]) == ["fast", "gpt-4.1-mini"]
    groups: Final = await _model_group_rows(caller)
    assert groups["fast"] == {**(await _model_group_rows(target_caller))["gpt-4.1"], "model_group": "fast"}
    assert "gpt-4.1" not in groups
    target: Final = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=target_caller)
    assert await proxy_server.model_info(model_id="fast", user_api_key_dict=caller) == {**target, "id": "fast"}


@pytest.mark.asyncio
@pytest.mark.parametrize("key_models", [["gpt-4.1-mini"], ["all-proxy-models"]])
async def test_a_key_lists_its_no_default_models_team_s_alias_to_a_model_the_key_holds(
    router: Router, key_models: list[str]
) -> None:
    caller: Final = _team_member(
        models=key_models, team_models=["no-default-models"], team_model_aliases={"fast": "gpt-4.1-mini"}
    )
    target_caller: Final = _team_member(models=["gpt-4.1-mini"])

    assert await _v1_models(caller) == ["fast"]
    groups: Final = await _model_group_rows(caller)
    assert groups == {"fast": {**(await _model_group_rows(target_caller))["gpt-4.1-mini"], "model_group": "fast"}}
    target: Final = await proxy_server.model_info(model_id="gpt-4.1-mini", user_api_key_dict=target_caller)
    assert await proxy_server.model_info(model_id="fast", user_api_key_dict=caller) == {**target, "id": "fast"}


@pytest.mark.asyncio
@pytest.mark.parametrize("team_models", [["no-default-models"], ["gpt-4.1"]])
@pytest.mark.parametrize(
    ("key_models", "listed"),
    [
        (["gpt-4.1-mini"], ["b"]),
        (["a", "gpt-4.1-mini"], ["b"]),
        (["a"], []),
    ],
)
async def test_a_team_alias_chat_leaves_at_another_team_alias_is_not_listed(
    router: Router, team_models: list[str], key_models: list[str], listed: list[str]
) -> None:
    caller: Final = _team_member(
        models=key_models, team_models=team_models, team_model_aliases={"a": "b", "b": "gpt-4.1-mini"}
    )

    assert await _v1_models(caller) == listed
    assert list(await _model_group_rows(caller)) == listed
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="a", user_api_key_dict=caller)
    assert retrieval.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("team_models", [["no-default-models"], ["fast", "openai/gpt-4.1-mini"]])
async def test_a_team_alias_chat_leaves_at_a_team_alias_a_wildcard_route_serves_stays_listed(
    router: Router, monkeypatch: pytest.MonkeyPatch, team_models: list[str]
) -> None:
    wildcard_router: Final = Router(model_list=[_deployment("openai/*", "openai/*")])
    monkeypatch.setattr(proxy_server, "llm_router", wildcard_router)
    monkeypatch.setattr(proxy_server, "llm_model_list", wildcard_router.model_list)
    caller: Final = _team_member(
        models=["fast", "openai/gpt-4.1-mini"],
        team_models=team_models,
        team_model_aliases={"fast": "openai/gpt-4.1-mini", "openai/gpt-4.1-mini": "openai/gpt-4.1"},
    )

    assert await _v1_models(caller) == ["fast", "openai/gpt-4.1-mini"]
    assert list(await _model_group_rows(caller)) == ["fast", "openai/gpt-4.1-mini"]


@pytest.mark.asyncio
async def test_a_team_alias_to_a_deleted_team_model_is_not_listed(router: Router) -> None:
    caller: Final = _team_member(
        models=["model_name_team1_gone"],
        team_models=["no-default-models"],
        team_model_aliases={"x": "model_name_team1_gone"},
    )

    assert await _v1_models(caller) == []
    assert await _model_group_rows(caller) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_models", "team_models"),
    [
        (["gpt-4.1"], ["no-default-models"]),
        (["gpt-4.1"], ["gpt-4.1-mini"]),
        (["*"], ["no-default-models"]),
        (["gpt-*"], ["no-default-models"]),
    ],
)
async def test_a_model_stays_listed_when_a_same_named_team_alias_points_at_a_deleted_team_model(
    router: Router, key_models: list[str], team_models: list[str]
) -> None:
    caller: Final = _team_member(
        models=key_models, team_models=team_models, team_model_aliases={"gpt-4.1": "model_name_team1_gone"}
    )
    holder: Final = _team_member(models=["gpt-4.1"])

    assert await _v1_models(caller) == ["gpt-4.1"]
    assert await _model_group_rows(caller) == await _model_group_rows(holder)
    assert await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=caller) == await proxy_server.model_info(
        model_id="gpt-4.1", user_api_key_dict=holder
    )


@pytest.mark.asyncio
async def test_a_no_default_models_team_s_alias_named_like_a_model_lists_only_as_the_model_chat_sends_it_to(
    router: Router,
) -> None:
    aliases: Final = {"gpt-4.1": "gpt-4.1-mini"}
    holds_only_the_name: Final = _team_member(
        models=["gpt-4.1"], team_models=["no-default-models"], team_model_aliases=aliases
    )
    holds_the_target: Final = _team_member(
        models=["gpt-4.1", "gpt-4.1-mini"], team_models=["no-default-models"], team_model_aliases=aliases
    )
    target_holder: Final = _team_member(models=["gpt-4.1-mini"])

    assert await _v1_models(holds_only_the_name) == []
    assert await _model_group_rows(holds_only_the_name) == {}
    target_row: Final = (await _rows_by_id(target_holder))["gpt-4.1-mini"]
    assert await _rows_by_id(holds_the_target) == {"gpt-4.1": {**target_row, "id": "gpt-4.1"}}
    target_group: Final = (await _model_group_rows(target_holder))["gpt-4.1-mini"]
    assert await _model_group_rows(holds_the_target) == {"gpt-4.1": {**target_group, "model_group": "gpt-4.1"}}


@pytest.mark.asyncio
async def test_aliases_to_one_model_are_described_by_reading_that_model_once(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import utils as proxy_utils

    read_model_ids: Final[list[str]] = []
    create_model_info_response: Final = proxy_utils.create_model_info_response

    def _recording(model_id: str, *args: object, **kwargs: object) -> object:
        read_model_ids.append(model_id)
        return create_model_info_response(model_id, *args, **kwargs)

    monkeypatch.setattr(proxy_utils, "create_model_info_response", _recording)
    alias_names: Final = [f"alias-{index:02d}" for index in range(40)]
    caller: Final = _team_member(
        models=["gpt-4.1-mini"],
        team_models=["no-default-models"],
        team_model_aliases=dict.fromkeys(alias_names, "gpt-4.1-mini"),
    )

    rows: Final = (await proxy_server.model_list(user_api_key_dict=caller, request=None))["data"]

    assert [row["id"] for row in rows] == alias_names
    assert read_model_ids == ["gpt-4.1-mini"]
    assert len({id(row) for row in rows}) == len(alias_names)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alias", "chain", "global_aliases"),
    [
        ("fast", {"aliases": {"model-a": "model-d"}}, {}),
        ("model-c", {"aliases": {"model-a": "model-d"}}, {}),
        ("fast", {}, {"model-a": "model-d"}),
        ("fast", {"router_settings": {"model_group_alias": {"fast": "model-d"}}}, {}),
        ("model-c", {"router_settings": {"model_group_alias": {"model-c": "model-d"}}}, {}),
        ("fast", {"aliases": {"model-a": "rd"}, "router_settings": {"model_group_alias": {"rd": "model-d"}}}, {}),
    ],
)
async def test_a_team_alias_listed_in_place_of_its_target_reads_like_the_model_chat_sends_it_to(
    router: Router,
    monkeypatch: pytest.MonkeyPatch,
    alias: str,
    chain: dict[str, object],
    global_aliases: dict[str, str],
) -> None:
    chained_router: Final = Router(
        model_list=[
            _deployment("model-a", model="openai/gpt-4o-mini", display_name="Model A"),
            _deployment("model-c", model="openai/gpt-4o-mini", display_name="Model C"),
            _deployment("model-d", display_name="Model D"),
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", chained_router)
    monkeypatch.setattr(proxy_server, "llm_model_list", chained_router.model_list)
    served_holder: Final = _team_member(models=["model-d"])
    served: Final = await proxy_server.model_info(model_id="model-d", user_api_key_dict=served_holder)
    raw_target: Final = await proxy_server.model_info(
        model_id="model-a", user_api_key_dict=_team_member(models=["model-a"])
    )
    assert {**raw_target, "id": "model-d"} != served
    monkeypatch.setattr(litellm, "model_alias_map", global_aliases)
    caller: Final = _team_member(
        models=["model-a", "model-d"], team_models=["model-d"], team_model_aliases={alias: "model-a"}
    ).model_copy(update=chain)

    assert alias in await _v1_models(caller)
    assert (await _rows_by_id(caller))[alias] == {**(await _rows_by_id(served_holder))["model-d"], "id": alias}
    served_anthropic_row: Final = (await _rows_by_id(served_holder, _anthropic_request()))["model-d"]
    assert (await _rows_by_id(caller, _anthropic_request()))[alias] == {**served_anthropic_row, "id": alias}
    served_group: Final = (await _model_group_rows(served_holder))["model-d"]
    assert (await _model_group_rows(caller))[alias] == {**served_group, "model_group": alias}
    assert await _model_group_rows(caller, model_group=alias) == {alias: {**served_group, "model_group": alias}}
    assert await proxy_server.model_info(model_id=alias, user_api_key_dict=caller) == {**served, "id": alias}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chain",
    [
        {"router_settings": {"model_group_alias": {"fast": "model-c"}}},
        {"router_settings": {"model_group_alias": {"fast": "model-a"}}},
        {"aliases": {"model-a": "model-c"}},
        {"aliases": {"model-a": "rc"}, "router_settings": {"model_group_alias": {"rc": "model-c"}}},
    ],
)
async def test_a_key_lists_no_team_alias_chat_sends_to_a_model_the_key_cannot_call(
    router: Router, monkeypatch: pytest.MonkeyPatch, chain: dict[str, object]
) -> None:
    chained_router: Final = Router(
        model_list=[_deployment("model-a"), _deployment("model-c"), _deployment("model-d", model="openai/gpt-4.1")]
    )
    monkeypatch.setattr(proxy_server, "llm_router", chained_router)
    monkeypatch.setattr(proxy_server, "llm_model_list", chained_router.model_list)
    caller: Final = _team_member(
        models=["model-a", "model-d"], team_models=["model-d"], team_model_aliases={"fast": "model-a"}
    ).model_copy(update=chain)

    assert await _v1_models(caller) == ["model-d"]
    assert list(await _model_group_rows(caller)) == ["model-d"]
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="fast", user_api_key_dict=caller)
    assert retrieval.value.status_code == 404


@pytest.mark.asyncio
async def test_a_team_alias_a_key_alias_sends_to_a_team_s_public_model_name_reads_like_that_team_model(
    router: Router,
) -> None:
    caller: Final = _team_member(
        models=["gpt-4.1", "model_name_team1_abc"],
        team_models=["model_name_team1_abc"],
        team_model_aliases={"fast": "gpt-4.1"},
        aliases={"gpt-4.1": "team-chat"},
    )
    raw_target_group: Final = (await _model_group_rows(_team_member(models=["gpt-4.1"])))["gpt-4.1"]
    groups: Final = await _model_group_rows(caller)
    team_group: Final = groups["model_name_team1_abc"]
    assert {**raw_target_group, "model_group": "model_name_team1_abc"} != team_group

    assert groups["fast"] == {**team_group, "model_group": "fast"}
    rows: Final = await _rows_by_id(caller)
    assert rows["fast"] == {**rows["team-chat"], "id": "fast"}


@pytest.mark.asyncio
async def test_a_team_alias_named_like_its_team_s_own_model_reads_like_its_target_when_listed_in_its_place(
    router: Router,
) -> None:
    caller: Final = _team_member(
        models=["gpt-4.1", "model_name_team1_abc"],
        team_models=["gpt-4.1-mini", "model_name_team1_abc"],
        team_model_aliases={"team-chat": "gpt-4.1"},
    )
    target_holder: Final = _team_member(models=["gpt-4.1"])
    target_row: Final = (await _rows_by_id(target_holder))["gpt-4.1"]
    assert (await _rows_by_id(_team_member(models=["model_name_team1_abc"])))["team-chat"] != {
        **target_row,
        "id": "team-chat",
    }

    assert (await _rows_by_id(caller))["team-chat"] == {**target_row, "id": "team-chat"}
    target_anthropic_row: Final = (await _rows_by_id(target_holder, _anthropic_request()))["gpt-4.1"]
    anthropic_rows: Final = await _rows_by_id(caller, _anthropic_request())
    assert anthropic_rows["team-chat"] == {**target_anthropic_row, "id": "team-chat"}
    target_group: Final = (await _model_group_rows(target_holder))["gpt-4.1"]
    assert (await _model_group_rows(caller))["team-chat"] == {**target_group, "model_group": "team-chat"}
    target_info: Final = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=target_holder)
    assert await proxy_server.model_info(model_id="team-chat", user_api_key_dict=caller) == {
        **target_info,
        "id": "team-chat",
    }


def _key_holding_a_team_alias_target(target: str) -> UserAPIKeyAuth:
    return _team_member(
        models=["gpt-4.1-mini", target], team_models=["gpt-4.1-mini"], team_model_aliases={"fast": target}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("target", "gated"), [("paused", "unrelated"), ("hidden", "unrelated"), ("gpt-4.1", "gpt-4.1")])
@_LISTING_GATES
async def test_a_key_lists_no_team_alias_to_a_model_its_team_does_not_list_when_the_listing_hides_that_model(
    router: Router,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    gated: str,
    gate: type[_ListingGate | _V2ListingGate],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({gated}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = _key_holding_a_team_alias_target(target)

    assert await _v1_models(caller) == ["gpt-4.1-mini"]
    assert list(await _model_group_rows(caller)) == ["gpt-4.1-mini"]


@pytest.mark.asyncio
async def test_a_team_alias_to_an_undiscoverable_model_its_team_does_not_list_stays_retrievable(router: Router) -> None:
    target: Final = await proxy_server.model_info(model_id="hidden", user_api_key_dict=_team_member(models=["hidden"]))
    caller: Final = _key_holding_a_team_alias_target("hidden")

    assert await proxy_server.model_info(model_id="fast", user_api_key_dict=caller) == {**target, "id": "fast"}
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="hidden", user_api_key_dict=caller)
    assert retrieval.value.status_code == 404


async def _retrieval_status(model_id: str, user_api_key_dict: UserAPIKeyAuth) -> int:
    try:
        await proxy_server.model_info(model_id=model_id, user_api_key_dict=user_api_key_dict)
    except HTTPException as error:
        return error.status_code
    return 200


async def _rows_by_id(
    user_api_key_dict: UserAPIKeyAuth, request: Request | None = None
) -> dict[str, dict[str, object]]:
    response: Final = await proxy_server.model_list(user_api_key_dict=user_api_key_dict, request=request)
    return {row["id"]: row for row in response["data"]}


async def _assert_listed_alias_reads_like_its_target(
    caller: UserAPIKeyAuth, target_holder: UserAPIKeyAuth, alias: str, target: str
) -> None:
    target_rows: Final = await _rows_by_id(target_holder)
    target_anthropic_rows: Final = await _rows_by_id(target_holder, _anthropic_request())
    target_group: Final = (await _model_group_rows(target_holder))[target]

    assert await _rows_by_id(caller) == {alias: {**target_rows[target], "id": alias}}
    anthropic_rows: Final = await _rows_by_id(caller, _anthropic_request())
    assert anthropic_rows == {
        alias: {**target_anthropic_rows[target], "id": alias, "display_name": anthropic_rows[alias]["display_name"]}
    }
    assert await _model_group_rows(caller) == {alias: {**target_group, "model_group": alias}}
    assert await _model_group_rows(caller, model_group=alias) == {alias: {**target_group, "model_group": alias}}


@pytest.mark.asyncio
async def test_a_team_alias_named_like_another_model_reads_like_its_target_when_listed_in_its_place(
    router: Router,
) -> None:
    caller: Final = _team_member(
        models=["gpt-4.1"], team_models=["model_name_team1_abc"], team_model_aliases={"gpt-4.1-mini": "gpt-4.1"}
    )

    target_holder: Final = _team_member(models=["gpt-4.1"])

    await _assert_listed_alias_reads_like_its_target(caller, target_holder, "gpt-4.1-mini", "gpt-4.1")
    target_info: Final = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=target_holder)
    assert await proxy_server.model_info(model_id="gpt-4.1-mini", user_api_key_dict=caller) == {
        **target_info,
        "id": "gpt-4.1-mini",
    }
    v1_model_info: Final = await proxy_server.model_info_v1(user_api_key_dict=caller, litellm_model_id=None)
    assert json.loads(v1_model_info.body)["data"] == []


@pytest.mark.asyncio
async def test_a_team_alias_to_a_model_only_a_wildcard_route_serves_reads_like_its_target_when_listed_in_its_place(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    wildcard_router: Final = Router(model_list=[_deployment("gpt-4.1-mini"), _deployment("openai/*", model="openai/*")])
    monkeypatch.setattr(proxy_server, "llm_router", wildcard_router)
    monkeypatch.setattr(proxy_server, "llm_model_list", wildcard_router.model_list)
    target: Final = "openai/gpt-4.1-nano"
    caller: Final = _team_member(models=[target], team_models=["gpt-4.1-mini"], team_model_aliases={"nano": target})
    target_holder: Final = _team_member(models=[target])

    assert (await _model_group_rows(target_holder))[target]["providers"] == ["openai"]
    await _assert_listed_alias_reads_like_its_target(caller, target_holder, "nano", target)


_HEALTH_CHECKED_AT: Final = datetime(2026, 12, 1, 12, tzinfo=UTC)


@pytest.mark.asyncio
async def test_a_key_lists_no_team_alias_to_a_model_its_team_does_not_list_when_healthy_only_hides_that_model(
    router: Router, time_machine: TimeMachineFixture
) -> None:
    time_machine.move_to(_HEALTH_CHECKED_AT, tick=False)
    router.health().health_checks.set_deployment_health_states(
        {"gpt-4.1-id": {"is_healthy": False, "timestamp": _HEALTH_CHECKED_AT.timestamp(), "reason": "down"}}
    )
    caller: Final = _key_holding_a_team_alias_target("gpt-4.1")

    healthy: Final = await proxy_server.model_list(user_api_key_dict=caller, request=None, healthy_only=True)
    assert [row["id"] for row in healthy["data"]] == ["gpt-4.1-mini"]
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="fast", user_api_key_dict=caller, healthy_only=True)
    assert retrieval.value.status_code == 404
    assert sorted(await _v1_models(caller)) == ["fast", "gpt-4.1-mini"]
    assert (await proxy_server.model_info(model_id="fast", user_api_key_dict=caller))["id"] == "fast"


def _key_holding_a_team_alias_target_its_key_alias_sends_to(served: str) -> UserAPIKeyAuth:
    return _key_holding_a_team_alias_target("gpt-4.1").model_copy(update={"aliases": {"gpt-4.1": served}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("served", "gated", "listed"),
    [
        ("paused", "unrelated", ["gpt-4.1-mini"]),
        ("hidden", "unrelated", ["gpt-4.1-mini"]),
        ("gpt-4.1-mini", "gpt-4.1-mini", []),
        ("gpt-4.1-mini", "gpt-4.1", ["gpt-4.1-mini", "fast"]),
    ],
)
@_LISTING_GATES
async def test_a_key_lists_no_team_alias_its_key_alias_sends_to_a_model_the_listing_hides(
    router: Router,
    monkeypatch: pytest.MonkeyPatch,
    served: str,
    gated: str,
    listed: list[str],
    gate: type[_ListingGate | _V2ListingGate],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({gated}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = _key_holding_a_team_alias_target_its_key_alias_sends_to(served)

    assert await _v1_models(caller) == listed
    assert list(await _model_group_rows(caller)) == listed


@pytest.mark.asyncio
async def test_a_key_lists_no_team_alias_its_key_alias_sends_to_a_model_healthy_only_hides(
    router: Router, time_machine: TimeMachineFixture
) -> None:
    time_machine.move_to(_HEALTH_CHECKED_AT, tick=False)
    router.health().health_checks.set_deployment_health_states(
        {"gpt-4.1-mini-id": {"is_healthy": False, "timestamp": _HEALTH_CHECKED_AT.timestamp(), "reason": "down"}}
    )
    caller: Final = _key_holding_a_team_alias_target_its_key_alias_sends_to("gpt-4.1-mini")

    healthy: Final = await proxy_server.model_list(user_api_key_dict=caller, request=None, healthy_only=True)
    assert healthy["data"] == []
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="fast", user_api_key_dict=caller, healthy_only=True)
    assert retrieval.value.status_code == 404
    assert "fast" in await _v1_models(caller)
    assert (await proxy_server.model_info(model_id="fast", user_api_key_dict=caller))["id"] == "fast"


def _agent_ceiling(models: frozenset[str]) -> CeilingResolver:
    async def resolve(agent_id: str) -> AgentAccessGroupCeiling:
        return AgentAccessGroupCeiling(
            access_group_ids=("ag-agent",), models=models, mcp_server_ids=frozenset(), agent_ids=frozenset()
        )

    return resolve


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ceiling", "listed"), [(frozenset({"gpt-4.1"}), ["fast"]), (frozenset({"gpt-4.1-mini"}), ["gpt-4.1-mini"])]
)
async def test_an_agent_key_lists_a_team_alias_to_a_model_its_team_does_not_list_only_inside_its_ceiling(
    router: Router, ceiling: frozenset[str], listed: list[str]
) -> None:
    caller: Final = _key_holding_a_team_alias_target("gpt-4.1").model_copy(update={"agent_id": "agent-1"})

    assert (
        await get_available_models_for_user(
            user_api_key_dict=caller,
            llm_router=router,
            general_settings={},
            user_model=None,
            resolve_agent_ceiling=_agent_ceiling(ceiling),
        )
        == listed
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "gated", "models"),
    [
        ("gpt-4.1", "gpt-4.1", ["gpt-4.1-mini", "fast"]),
        ("gpt-4.1", "gpt-4.1", ["gpt-4.1-mini", "fast", "gpt-4.1"]),
        ("model_name_team1_abc", "team-chat", ["gpt-4.1-mini", "fast", "model_name_team1_abc"]),
    ],
)
@_LISTING_GATES
async def test_model_group_info_hides_an_alias_whose_target_a_listing_callback_hides(
    router: Router,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    gated: str,
    models: list[str],
    gate: type[_ListingGate | _V2ListingGate],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({gated}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = _team_member(models=models, team_model_aliases={"fast": target})

    assert await _model_group_rows(caller) == await _model_group_rows(_team_member(models=models))


@pytest.mark.asyncio
async def test_model_group_info_keeps_every_group_an_allow_list_callback_allows_when_an_alias_points_past_them(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller: Final = _team_member(models=["gpt-4.1-mini", "legacy", "fast"], team_model_aliases={"fast": "gpt-4.1"})
    listed: Final = await _v1_models(caller)

    monkeypatch.setattr(litellm, "callbacks", [_ListingAllowList(frozenset(listed))])
    ProxyLogging._callback_capabilities_cache.clear()
    assert list(await _model_group_rows(caller)) == listed


@pytest.mark.asyncio
@_LISTING_GATES
async def test_a_name_a_listing_callback_hides_stays_hidden_when_it_is_also_an_alias(
    router: Router, monkeypatch: pytest.MonkeyPatch, gate: type[_ListingGate | _V2ListingGate]
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({"fast"}))])
    ProxyLogging._callback_capabilities_cache.clear()
    models: Final = ["gpt-4.1-mini", "fast"]
    caller: Final = _team_member(models=models, team_model_aliases={"fast": "gpt-4.1-mini"})
    unaliased: Final = _team_member(models=models)

    assert await _v1_models(caller) == await _v1_models(unaliased)
    assert await _model_group_rows(caller) == await _model_group_rows(unaliased)
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="fast", user_api_key_dict=caller)
    with pytest.raises(HTTPException) as unaliased_retrieval:
        await proxy_server.model_info(model_id="fast", user_api_key_dict=unaliased)
    assert retrieval.value.status_code == unaliased_retrieval.value.status_code


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [["gpt-4.1-mini", "gpt-4.1"], ["gpt-4.1-mini"]])
@_LISTING_GATES
async def test_a_key_alias_named_like_a_model_a_listing_callback_hides_stays_hidden(
    router: Router, monkeypatch: pytest.MonkeyPatch, models: list[str], gate: type[_ListingGate | _V2ListingGate]
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({"gpt-4.1"}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = _team_member(models=models, team_models=["gpt-4.1-mini"], aliases={"gpt-4.1": "gpt-4.1-mini"})

    assert await _v1_models(caller) == ["gpt-4.1-mini"]
    assert list(await _model_group_rows(caller)) == ["gpt-4.1-mini"]
    with pytest.raises(HTTPException) as retrieval:
        await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=caller)
    assert retrieval.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alias", "listed", "retrieval_status"), [("fast", ["model-b", "fast"], 200), ("model-c", ["model-b"], 404)]
)
async def test_an_allow_list_callback_judges_a_team_alias_listed_in_place_of_its_target_by_the_models_it_names(
    router: Router, monkeypatch: pytest.MonkeyPatch, alias: str, listed: list[str], retrieval_status: int
) -> None:
    allowing_router: Final = Router(
        model_list=[_deployment("model-a"), _deployment("model-b"), _deployment("model-c", model="openai/gpt-4.1")]
    )
    monkeypatch.setattr(proxy_server, "llm_router", allowing_router)
    monkeypatch.setattr(proxy_server, "llm_model_list", allowing_router.model_list)
    monkeypatch.setattr(litellm, "callbacks", [_ListingAllowList(frozenset({"model-a", "model-b"}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = _team_member(
        models=["model-a", "model-b"], team_models=["model-b"], team_model_aliases={alias: "model-a"}
    )

    assert await _v1_models(caller) == listed
    assert list(await _model_group_rows(caller)) == listed
    assert await _retrieval_status(alias, caller) == retrieval_status


@pytest.mark.asyncio
@_LISTING_GATES
async def test_an_alias_to_an_unlisted_model_a_listing_callback_keeps_is_described_by_that_model(
    router: Router, monkeypatch: pytest.MonkeyPatch, gate: type[_ListingGate | _V2ListingGate]
) -> None:
    caller: Final = _team_listing("fast", team_model_aliases={"fast": "gpt-4.1"})
    target_holder: Final = _keyholder("gpt-4.1")
    target_row: Final = {
        row["id"]: row for row in (await proxy_server.model_list(user_api_key_dict=target_holder, request=None))["data"]
    }
    target_info: Final = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=target_holder)
    target_group: Final = {**(await _model_group_rows(target_holder))["gpt-4.1"], "model_group": "fast"}
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({"unrelated"}))])
    ProxyLogging._callback_capabilities_cache.clear()

    rows: Final = {
        row["id"]: row for row in (await proxy_server.model_list(user_api_key_dict=caller, request=None))["data"]
    }
    assert rows["fast"] == {**target_row["gpt-4.1"], "id": "fast"}
    assert await proxy_server.model_info(model_id="fast", user_api_key_dict=caller) == {**target_info, "id": "fast"}
    assert (await _model_group_rows(caller))["fast"] == target_group
    assert await _model_group_rows(caller, model_group="fast") == {"fast": target_group}


@pytest.mark.asyncio
@_LISTING_GATES
async def test_an_alias_to_an_unlisted_model_a_listing_callback_hides_is_not_described_by_that_model(
    router: Router, monkeypatch: pytest.MonkeyPatch, gate: type[_ListingGate | _V2ListingGate]
) -> None:
    caller: Final = _team_listing("fast", team_model_aliases={"fast": "gpt-4.1"})
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({"gpt-4.1"}))])
    ProxyLogging._callback_capabilities_cache.clear()

    assert (await _model_group_rows(caller))["fast"]["providers"] == []
    with pytest.raises(HTTPException) as lookup:
        await proxy_server.model_info(model_id="fast", user_api_key_dict=caller)
    assert lookup.value.status_code == 404


@pytest.mark.asyncio
@_LISTING_GATES
async def test_an_alias_named_like_a_router_alias_to_a_hidden_model_is_listed_as_its_own_target(
    router: Router, monkeypatch: pytest.MonkeyPatch, gate: type[_ListingGate | _V2ListingGate]
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({"gpt-4.1"}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=["gpt-4.1-mini", "gpt-4.1"],
        aliases={"legacy": "gpt-4.1-mini"},
    )

    listing: Final = await proxy_server.model_list(user_api_key_dict=caller, request=None)
    rows: Final = {row["id"]: row for row in listing["data"]}
    assert rows["legacy"] == {**rows["gpt-4.1-mini"], "id": "legacy"}
    target: Final = await proxy_server.model_info(model_id="gpt-4.1-mini", user_api_key_dict=caller)
    assert await proxy_server.model_info(model_id="legacy", user_api_key_dict=caller) == {**target, "id": "legacy"}
    groups: Final = await _model_group_rows(caller)
    assert groups["legacy"] == {**groups["gpt-4.1-mini"], "model_group": "legacy"}
    assert await _model_group_rows(caller, model_group="legacy") == {"legacy": groups["legacy"]}


@pytest.mark.asyncio
@pytest.mark.parametrize(("model_group", "offered"), [("gpt-4.1-mini", {"gpt-4.1-mini"}), ("fast", {"gpt-4.1"})])
async def test_model_group_info_for_one_group_offers_listing_callbacks_only_the_names_it_reads(
    router: Router, monkeypatch: pytest.MonkeyPatch, model_group: str, offered: set[str]
) -> None:
    recorder: Final = _ListingRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = _team_member(
        models=["gpt-4.1-mini", "gpt-4.1", "model_name_team1_abc"], team_model_aliases={"fast": "gpt-4.1"}
    )

    rows: Final = await _model_group_rows(caller, model_group=model_group)

    assert list(rows) == [model_group]
    assert set(chain.from_iterable(recorder.offered)) == offered
    assert rows[model_group] == (await _model_group_rows(caller))[model_group]
