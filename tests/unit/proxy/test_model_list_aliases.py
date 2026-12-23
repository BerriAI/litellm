"""
Tests for key and team `model_aliases` on the model listing endpoints: GET /v1/models
(`model_list`, OpenAI and Anthropic shapes), GET /v1/models/{id} (`model_info`) and
GET /model_group/info (`model_group_info`). An alias the caller can complete on is listed
next to its target and resolves by name.
"""

import json
from collections.abc import Sequence
from itertools import chain
from typing import Final

import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter
from starlette.requests import Request

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, Patch, on
from litellm.integrations.custom_logger_v2.enforcement import DeclaredView
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.utils import ProxyLogging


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
    team_id: str = "team1", models: list[str] | None = None, **aliases: dict[str, str] | None
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id=team_id,
        team_models=["gpt-4.1-mini", "model_name_team1_abc"],
        models=models or ["gpt-4.1-mini", "model_name_team1_abc"],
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
    caller = _team_member(models=["gpt-4.1-mini", "model_name_team1_abc", "fast"], team_model_aliases={"fast": "gpt-4.1"})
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
@pytest.mark.parametrize(
    "model_group_alias", [{"fast": "gpt-4.1"}, {"fast": {"model": "gpt-4.1", "hidden": True}}]
)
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
@_LISTING_GATES
async def test_an_alias_to_an_unlisted_model_a_listing_callback_keeps_is_described_by_that_model(
    router: Router, monkeypatch: pytest.MonkeyPatch, gate: type[_ListingGate | _V2ListingGate]
) -> None:
    caller: Final = _team_listing("fast", team_model_aliases={"fast": "gpt-4.1"})
    target_holder: Final = _keyholder("gpt-4.1")
    target_row: Final = {row["id"]: row for row in (await proxy_server.model_list(user_api_key_dict=target_holder, request=None))["data"]}
    target_info: Final = await proxy_server.model_info(model_id="gpt-4.1", user_api_key_dict=target_holder)
    target_group: Final = {**(await _model_group_rows(target_holder))["gpt-4.1"], "model_group": "fast"}
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({"unrelated"}))])
    ProxyLogging._callback_capabilities_cache.clear()

    rows: Final = {row["id"]: row for row in (await proxy_server.model_list(user_api_key_dict=caller, request=None))["data"]}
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
@pytest.mark.parametrize("models", [["gpt-4.1-mini", "gpt-4.1"], ["gpt-4.1-mini", "gpt-4.1", "legacy"]])
async def test_an_alias_named_like_a_router_alias_to_a_hidden_model_is_listed_as_its_own_target(
    router: Router, monkeypatch: pytest.MonkeyPatch, gate: type[_ListingGate | _V2ListingGate], models: list[str]
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [gate(frozenset({"gpt-4.1"}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=models,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group", ["mine", "legacy"])
@pytest.mark.parametrize("gate", [None, _ListingGate, _V2ListingGate])
async def test_model_group_info_for_a_name_that_reaches_a_router_alias_agrees_with_the_full_listing(
    router: Router,
    monkeypatch: pytest.MonkeyPatch,
    gate: type[_ListingGate | _V2ListingGate] | None,
    model_group: str,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [] if gate is None else [gate(frozenset({"gpt-4.1"}))])
    ProxyLogging._callback_capabilities_cache.clear()
    caller: Final = UserAPIKeyAuth(
        api_key="<API_KEY>",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=["gpt-4.1-mini", "gpt-4.1", "legacy"],
        aliases={"mine": "legacy"},
    )

    rows: Final = await _model_group_rows(caller)

    assert (model_group in rows) == (gate is None)
    assert await _model_group_rows(caller, model_group=model_group) == {
        name: row for name, row in rows.items() if name == model_group
    }


def _shared_name_router(monkeypatch: pytest.MonkeyPatch, **global_model_info: str | bool) -> Router:
    shared_name_router: Final = Router(
        model_list=[
            _deployment(
                "model_name_team1_abc",
                model="anthropic/claude-sonnet-4-5",
                team_id="team1",
                team_public_model_name="shared",
            ),
            _deployment("shared", **global_model_info),
            _deployment("visible", model="gemini/gemini-2.5-flash"),
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", shared_name_router)
    monkeypatch.setattr(proxy_server, "llm_model_list", shared_name_router.model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "user_model", None)
    return shared_name_router


@pytest.fixture
def shared_name_router(monkeypatch: pytest.MonkeyPatch) -> Router:
    return _shared_name_router(monkeypatch)


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [["model_name_team1_abc", "shared"], ["shared", "model_name_team1_abc"]])
@pytest.mark.parametrize(("team_id", "provider"), [(None, "openai"), ("team1", "anthropic")])
async def test_model_group_info_describes_a_name_shared_by_a_global_and_a_team_model_as_the_caller_reaches_it(
    shared_name_router: Router, models: list[str], team_id: str | None, provider: str
) -> None:
    caller: Final = UserAPIKeyAuth(
        api_key="<API_KEY>",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id=team_id,
        team_models=models if team_id else [],
        models=models,
    )

    rows: Final = await _model_group_rows(caller)

    assert rows["shared"]["providers"] == [provider]
    assert await _model_group_rows(caller, model_group="shared") == {"shared": rows["shared"]}


@pytest.mark.asyncio
async def test_model_group_info_lists_a_key_alias_to_a_team_model_whose_public_name_a_global_also_uses(
    shared_name_router: Router,
) -> None:
    caller: Final = UserAPIKeyAuth(
        api_key="<API_KEY>",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=["model_name_team1_abc", "shared"],
        aliases={"x": "model_name_team1_abc"},
    )

    rows: Final = await _model_group_rows(caller)

    assert rows["x"]["providers"] == ["anthropic"]
    assert await _model_group_rows(caller, model_group="x") == {"x": rows["x"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [["model_name_team1_abc", "shared"], ["shared", "model_name_team1_abc"]])
@pytest.mark.parametrize("listed_target", [[], ["visible"]])
@pytest.mark.parametrize("alias_field", ["aliases", "router_settings"])
@pytest.mark.parametrize(("team_id", "provider"), [(None, "openai"), ("team1", "anthropic")])
async def test_model_group_info_describes_a_listed_shared_name_by_itself_when_the_key_aliases_it_elsewhere(
    shared_name_router: Router,
    models: list[str],
    listed_target: list[str],
    alias_field: str,
    team_id: str | None,
    provider: str,
) -> None:
    aliases: Final = {"shared": "visible"}
    caller: Final = UserAPIKeyAuth.model_validate(
        {
            "api_key": "<API_KEY>",
            "user_id": "u",
            "user_role": LitellmUserRoles.INTERNAL_USER,
            "team_id": team_id,
            "team_models": [*models, *listed_target] if team_id else [],
            "models": [*models, *listed_target],
            alias_field: aliases if alias_field == "aliases" else {"model_group_alias": aliases},
        }
    )

    rows: Final = await _model_group_rows(caller)

    assert rows["shared"]["providers"] == [provider]
    assert await _model_group_rows(caller, model_group="shared") == {"shared": rows["shared"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [["model_name_team1_abc", "shared"], ["shared", "model_name_team1_abc"]])
@pytest.mark.parametrize(("team_id", "provider"), [(None, "openai"), ("team1", "anthropic")])
async def test_model_group_info_describes_a_key_alias_to_a_shared_name_as_the_caller_reaches_that_name(
    shared_name_router: Router, models: list[str], team_id: str | None, provider: str
) -> None:
    caller: Final = UserAPIKeyAuth(
        api_key="<API_KEY>",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id=team_id,
        team_models=models if team_id else [],
        models=models,
        aliases={"y": "shared"},
    )

    rows: Final = await _model_group_rows(caller)

    assert rows["y"]["providers"] == [provider]
    assert await _model_group_rows(caller, model_group="y") == {"y": rows["y"]}


@pytest.mark.asyncio
async def test_model_group_info_describes_a_paused_global_by_itself_when_a_team_model_shares_its_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _shared_name_router(monkeypatch, blocked=True)
    caller: Final = UserAPIKeyAuth(
        api_key="<API_KEY>",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=["model_name_team1_abc", "shared"],
    )

    rows: Final = await _model_group_rows(caller)

    assert rows["shared"]["providers"] == ["openai"]


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [["visible", "shared"], ["shared", "visible"]])
@pytest.mark.parametrize(
    "alias_settings",
    [
        {"aliases": {"visible": "shared"}},
        {"router_settings": {"model_group_alias": {"visible": "shared"}}},
        {"team_id": "team9", "team_model_aliases": {"visible": "shared"}},
    ],
)
async def test_model_group_info_describes_a_listed_model_by_itself_when_an_alias_reuses_its_name(
    shared_name_router: Router, models: list[str], alias_settings: dict[str, object]
) -> None:
    caller: Final = UserAPIKeyAuth.model_validate(
        {
            "api_key": "<API_KEY>",
            "user_id": "u",
            "user_role": LitellmUserRoles.INTERNAL_USER,
            "models": models,
            "team_models": models,
            **alias_settings,
        }
    )

    rows: Final = await _model_group_rows(caller)

    assert rows["visible"]["providers"] == ["gemini"]
    assert await _model_group_rows(caller, model_group="visible") == {"visible": rows["visible"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [["model_name_team1_abc", "shared"], ["shared", "model_name_team1_abc"]])
@pytest.mark.parametrize(("team_id", "providers"), [(None, None), ("team1", ["anthropic"])])
async def test_model_group_info_lists_a_key_alias_to_a_paused_shared_name_only_where_its_calls_still_go(
    monkeypatch: pytest.MonkeyPatch, models: list[str], team_id: str | None, providers: list[str] | None
) -> None:
    _ = _shared_name_router(monkeypatch, blocked=True)
    caller: Final = UserAPIKeyAuth(
        api_key="<API_KEY>",
        user_id="u",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id=team_id,
        team_models=models if team_id else [],
        models=models,
        aliases={"z": "shared"},
    )

    rows: Final = await _model_group_rows(caller)

    assert (rows["z"]["providers"] if "z" in rows else None) == providers
    assert await _model_group_rows(caller, model_group="z") == {name: row for name, row in rows.items() if name == "z"}
