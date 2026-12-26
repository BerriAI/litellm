import logging
import re
from typing import Final
from unittest.mock import MagicMock

import meteorjson
import pytest
from starlette.requests import Request

import litellm
from litellm.litellm_core_utils.model_latest_aliases import expand_model_latest_alias
from litellm.proxy._types import (
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth import core as auth_core
from litellm.models.end_user import LiteLLM_EndUserTable
from litellm.proxy.auth.auth_checks import (
    _check_agent_caller_model_access,
    can_agent_call_model,
    can_customer_access_model,
    can_key_call_model,
    can_team_access_model,
)
from litellm.proxy.auth.auth_utils import get_model_from_request
from litellm.proxy.auth.user_api_key_auth import (
    _resolve_latest_alias_before_jwt_auth,
    is_model_allowed_for_key,
    normalize_model_for_auth,
    user_api_key_auth,
)
from litellm.proxy.common_utils.latest_alias_model_group import (
    alias_target_model,
    latest_alias_counted_models,
    latest_alias_versioned_models,
)
from litellm.proxy.common_utils.latest_alias_startup_warning import warn_of_settings_on_latest_aliases
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks.model_max_budget_limiter import proxy_latest_alias_counted_models
from litellm.redis.stores.auth_cache import AuthObject
from litellm.router_api import ChangeSet
from litellm.types.agents import AgentCaller, AgentResponse
from litellm.types.router import RouterModelGroupAliasItem

ALIAS = "anthropic/claude-opus-latest"
VERSIONED = expand_model_latest_alias(ALIAS)[1]


def _router(*entries: tuple[str, str] | tuple[str, str, dict[str, object]]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": entry[0],
                "litellm_params": {"model": entry[1], "api_key": "k", **(entry[2] if len(entry) > 2 else {})},
            }
            for entry in entries
        ]
    )


def _chat_request(model: str) -> tuple[Request, dict[str, object]]:
    body = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    raw = meteorjson.dumps(body)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": raw, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
        "parsed_body": (tuple(body), body),
    }
    return Request(scope, receive), body


async def _model_auth_sees(
    monkeypatch: pytest.MonkeyPatch, router: litellm.Router, requested: str, key: UserAPIKeyAuth
) -> object:
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    request, body = _chat_request(requested)
    await normalize_model_for_auth(body, key, request, "/v1/chat/completions")
    return body["model"]


@pytest.mark.parametrize(
    ("entries", "requested", "expected"),
    [
        pytest.param(
            (("flash-latest", ALIAS), ("flash-pinned", VERSIONED)),
            "flash-latest",
            ("flash-pinned",),
            id="config model on the alias",
        ),
        pytest.param((("flash-latest", ALIAS),), "flash-latest", (), id="no config model on the versioned model"),
        pytest.param(
            (("flash-latest", ALIAS), ("flash-pinned", VERSIONED)), "flash-pinned", (), id="versioned config model"
        ),
        pytest.param((("anthropic/*", "anthropic/*"),), ALIAS, (VERSIONED,), id="provider name through a wildcard"),
        pytest.param(
            (("flash-latest", ALIAS), ("a", VERSIONED), ("b", VERSIONED)), "flash-latest", ("a", "b"), id="config order"
        ),
        pytest.param(
            (("flash-latest", ALIAS), ("mixed", VERSIONED), ("mixed", "anthropic/claude-other")),
            "flash-latest",
            (),
            id="a config model that also serves another model is not a target",
        ),
        pytest.param(
            (("flash-latest", ALIAS), ("flash-latest", "openai/gpt-x"), ("flash-pinned", VERSIONED)),
            "flash-latest",
            (),
            id="a config model only partly on the alias stays itself",
        ),
    ],
)
def test_latest_alias_request_is_served_as_the_versioned_models(
    entries: tuple[tuple[str, str], ...], requested: str, expected: tuple[str, ...]
) -> None:
    assert latest_alias_versioned_models(requested, _router(*entries)) == expected


def _router_aliasing(alias: str, target: str | RouterModelGroupAliasItem = "ours") -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": "ours", "litellm_params": {"model": "openai/gpt-x", "api_key": "k"}},
            {"model_name": "pinned", "litellm_params": {"model": VERSIONED, "api_key": "k"}},
        ],
        model_group_alias={alias: target},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["ours", {"model": "ours", "hidden": True}], ids=["plain", "hidden item"])
@pytest.mark.parametrize("alias", [ALIAS, ALIAS.split("/", 1)[1]], ids=["provider name", "bare name"])
async def test_a_latest_name_the_model_group_alias_maps_is_left_to_the_alias(
    monkeypatch: pytest.MonkeyPatch, alias: str, target: str | RouterModelGroupAliasItem
) -> None:
    router: Final = _router_aliasing(alias, target)
    other: Final = ALIAS if alias != ALIAS else ALIAS.split("/", 1)[1]
    key: Final = UserAPIKeyAuth(token="t")
    assert latest_alias_versioned_models(alias, router) == ()
    assert await _model_auth_sees(monkeypatch, router, alias, key) == alias
    assert await _model_auth_sees(monkeypatch, router, other, key) == expand_model_latest_alias(other)[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "target", ["", {"model": "", "hidden": False}, None], ids=["blank string", "blank item", "null"]
)
async def test_an_empty_model_group_alias_entry_leaves_the_latest_rewrite_on(
    monkeypatch: pytest.MonkeyPatch, target: object
) -> None:
    router: Final = _router(("ours", "openai/gpt-x"), ("pinned", VERSIONED))
    _ = router.apply(ChangeSet(settings={"model_group_alias": {ALIAS: target}}))
    assert latest_alias_versioned_models(ALIAS, router) == expand_model_latest_alias(ALIAS)[1:]
    assert await _model_auth_sees(monkeypatch, router, ALIAS, UserAPIKeyAuth(token="t")) == VERSIONED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed", "expected"),
    [
        pytest.param(["b"], "b", id="the config model the key may call"),
        pytest.param(["a", "b"], "a", id="first allowed in config order"),
        pytest.param(
            ["flash-latest"], "b", id="a grant on the alias selects nothing, auth refuses the versioned model"
        ),
    ],
)
async def test_auth_checks_the_versioned_config_model_for_a_latest_alias_request(
    monkeypatch: pytest.MonkeyPatch, allowed: list[str], expected: str
) -> None:
    router = _router(("flash-latest", ALIAS), ("a", VERSIONED), ("b", VERSIONED))
    seen = await _model_auth_sees(monkeypatch, router, "flash-latest", UserAPIKeyAuth(token="t", models=allowed))
    assert seen == expected


def test_a_config_model_the_callers_team_serves_with_another_model_is_not_a_target() -> None:
    router = litellm.Router(
        model_list=[
            {"model_name": "flash-latest", "litellm_params": {"model": ALIAS, "api_key": "k"}},
            {"model_name": "a", "litellm_params": {"model": VERSIONED, "api_key": "k"}},
            {
                "model_name": "a_team-1",
                "litellm_params": {"model": "openai/gpt-x", "api_key": "k"},
                "model_info": {"team_id": "team-1", "team_public_model_name": "a"},
            },
            {"model_name": "b", "litellm_params": {"model": VERSIONED, "api_key": "k"}},
        ]
    )
    assert [latest_alias_versioned_models("flash-latest", router, team) for team in ("team-1", "team-2", None)] == [
        ("b",),
        ("a", "b"),
        ("a", "b"),
    ]


@pytest.mark.asyncio
async def test_a_personal_key_is_served_by_the_first_config_model_its_owner_may_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("owner-1"), value=LiteLLM_UserTable(user_id="owner-1", models=["b"])
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    router = _router(("flash-latest", ALIAS), ("a", VERSIONED), ("b", VERSIONED), ("c", VERSIONED))
    key = UserAPIKeyAuth(token="t", user_id="owner-1", models=["a", "b", "c"])
    assert await _model_auth_sees(monkeypatch, router, "flash-latest", key) == "b"


@pytest.mark.asyncio
async def test_a_key_whose_owner_cannot_be_read_is_served_by_the_first_config_model_the_key_may_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    router = _router(("flash-latest", ALIAS), ("a", VERSIONED), ("b", VERSIONED), ("c", VERSIONED))
    key = UserAPIKeyAuth(token="t", user_id="owner-1", models=["b", "c"])
    assert await _model_auth_sees(monkeypatch, router, "flash-latest", key) == "b"


@pytest.mark.asyncio
async def test_an_agent_key_is_served_by_the_first_config_model_its_agent_may_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    router = _router(("flash-latest", ALIAS), ("a", VERSIONED), ("b", VERSIONED), ("c", VERSIONED))
    agent = AgentResponse(
        agent_id="agent-1", agent_name="agent", agent_card_params={}, object_permission={"models": ["b"]}
    )
    key = UserAPIKeyAuth(token="t", agent_id="agent-1", models=["a", "b", "c"])
    key.managed_agent_policy = agent
    assert await _model_auth_sees(monkeypatch, router, "flash-latest", key) == "b"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "aliases", "expected"),
    [("flash-latest", {}, "a"), ("my-chain", {"my-chain": ALIAS}, "my-chain")],
    ids=["latest alias", "key alias to a latest name"],
)
@pytest.mark.parametrize("action", ["generateContent", "streamGenerateContent", "countTokens"])
async def test_auth_rewrites_a_latest_alias_in_a_google_native_url_and_leaves_a_caller_alias_to_one(
    monkeypatch: pytest.MonkeyPatch, action: str, requested: str, aliases: dict[str, str], expected: str
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router", _router(("flash-latest", ALIAS), (ALIAS, ALIAS), ("a", VERSIONED))
    )
    body: dict[str, object] = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    raw = meteorjson.dumps(body)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": raw, "more_body": False}

    route = f"/v1beta/models/{requested}:{action}"
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "path_params": {"model_name": requested},
            "parsed_body": (tuple(body), body),
        },
        receive,
    )
    await normalize_model_for_auth(body, UserAPIKeyAuth(token="t", models=["a"], aliases=aliases), request, route)
    assert (
        get_model_from_request(body, route, request=request),
        request.path_params["model_name"],
        (await request.json())["contents"],
    ) == (expected, expected, body["contents"])


@pytest.mark.asyncio
async def test_a_custom_auth_request_for_a_latest_alias_is_served_as_the_versioned_config_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def custom_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, models=["a"])

    server = litellm.proxy.proxy_server
    monkeypatch.setattr(server, "user_custom_auth", custom_auth)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "prisma_client", None)
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "llm_router", _router(("flash-latest", ALIAS), ("a", VERSIONED)))
    request, _ = _chat_request("flash-latest")
    await user_api_key_auth(request=request, api_key="Bearer external-token")
    assert get_model_from_request(await request.json(), "/v1/chat/completions", request=request) == "a"


class _BudgetSpentOn:
    def __init__(self, model: str) -> None:
        self.model = model

    async def is_key_within_model_budget(self, user_api_key_dict: UserAPIKeyAuth, model: str) -> bool:
        if model == self.model:
            raise litellm.BudgetExceededError(current_cost=1.0, max_budget=0.5)
        return True

    async def get_fallback_model_within_budget(self, user_api_key_dict: UserAPIKeyAuth, model: str) -> None:
        return None


@pytest.mark.asyncio
async def test_a_custom_auth_request_for_a_latest_alias_is_refused_on_the_versioned_config_models_spent_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def custom_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, model_max_budget={"a": {"budget_limit": 0.5, "time_period": "1d"}})

    server = litellm.proxy.proxy_server
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    monkeypatch.setattr(server, "user_custom_auth", custom_auth)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "prisma_client", None)
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "model_max_budget_limiter", _BudgetSpentOn("a"))
    monkeypatch.setattr(server, "llm_router", _router(("flash-latest", ALIAS), ("a", VERSIONED)))
    request, _ = _chat_request("flash-latest")
    with pytest.raises(Exception, match=r"(?i)budget"):
        await user_api_key_auth(request=request, api_key="Bearer external-token")


@pytest.mark.asyncio
async def test_a_latest_alias_with_no_versioned_config_model_is_authorized_as_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router = _router(("flash-latest", ALIAS))
    seen = await _model_auth_sees(
        monkeypatch, router, "flash-latest", UserAPIKeyAuth(token="t", models=["flash-latest"])
    )
    assert seen == "flash-latest"


@pytest.mark.asyncio
async def test_a_key_that_sets_access_on_the_alias_is_warned_about(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    router = _router(("flash-latest", ALIAS), ("flash-pinned", VERSIONED))
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await _model_auth_sees(
            monkeypatch, router, "flash-latest", UserAPIKeyAuth(token="t", key_alias="ops", models=["flash-latest"])
        )
        await _model_auth_sees(
            monkeypatch, router, "flash-latest", UserAPIKeyAuth(token="t", key_alias="fine", models=["flash-pinned"])
        )
    warned = [record.getMessage() for record in caplog.records if "Latest alias" in record.getMessage()]
    assert len(warned) == 1 and "key=ops" in warned[0] and "flash-pinned" in warned[0], warned


class _Row:
    def __init__(self, **fields: object) -> None:
        self.__dict__.update(fields)


class _Table:
    def __init__(self, *rows: _Row) -> None:
        self._rows = rows

    async def find_many(self, *, where: dict[str, dict[str, list[str]]], take: int) -> list[_Row]:
        wanted = set(where["models"]["hasSome"])
        return [row for row in self._rows if wanted & set(row.models)][:take]


class _Db:
    litellm_verificationtoken = _Table(
        _Row(key_alias="ops", models=["flash-latest"]), _Row(key_alias="fine", models=["flash-pinned"])
    )
    litellm_teamtable = _Table(_Row(team_id="team-1", models=["other", "flash-latest"]))


@pytest.mark.asyncio
async def test_startup_names_each_config_entry_key_and_team_that_sets_something_on_a_latest_alias(
    caplog: pytest.LogCaptureFixture,
) -> None:
    router = _router(("flash-latest", ALIAS, {"rpm": 2}), ("flash-pinned", VERSIONED, {"rpm": 5}))
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await warn_of_settings_on_latest_aliases(router, _Db())
    warned = [record.getMessage() for record in caplog.records]
    assert [
        (("model_list entry flash-latest sets rpm" in w), ("Key ops" in w), ("Team team-1" in w)) for w in warned
    ] == [
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ], warned


class _UnreadableTable:
    async def find_many(self, *, where: dict[str, dict[str, list[str]]], take: int) -> list[_Row]:
        raise ConnectionError("database is away")


class _DbWithUnreadableKeys:
    litellm_verificationtoken = _UnreadableTable()
    litellm_teamtable = _Db.litellm_teamtable


@pytest.mark.asyncio
async def test_startup_still_names_teams_and_config_entries_when_the_key_read_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    router = _router(("flash-latest", ALIAS, {"rpm": 2}), ("flash-pinned", VERSIONED, {"rpm": 5}))
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await warn_of_settings_on_latest_aliases(router, _DbWithUnreadableKeys())
    warned = [record.getMessage() for record in caplog.records]
    assert [
        (("model_list entry flash-latest sets rpm" in w), ("database is away" in w), ("Team team-1" in w))
        for w in warned
    ] == [
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ], warned


@pytest.mark.asyncio
async def test_startup_is_silent_when_no_latest_alias_is_served_as_another_config_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await warn_of_settings_on_latest_aliases(_router(("flash-latest", ALIAS, {"rpm": 2})), _Db())
    assert [record.getMessage() for record in caplog.records] == []


async def _jwt_auth_checks(
    monkeypatch: pytest.MonkeyPatch, router: litellm.Router, requested: str, **body_extras: object
) -> tuple[str | None, object]:
    """The model a JWT's role, scope and team models are checked on, and the model the request is then served as."""
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    request, body = _chat_request(requested)
    body.update(body_extras)
    facts = auth_core.request("header.payload.signature", "/v1/chat/completions", "POST", model=requested)
    checked = await _resolve_latest_alias_before_jwt_auth(facts, body, request)
    return checked.model, body["model"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entries", "requested", "extras", "expected"),
    [
        pytest.param([("luna-latest", ALIAS), ("luna-v", VERSIONED)], "luna-latest", {}, "luna-v", id="latest alias"),
        pytest.param(
            [("luna-latest", ALIAS), ("luna-v", VERSIONED), ("luna-v2", VERSIONED)],
            "luna-latest",
            {},
            "luna-v",
            id="first of several versioned config models",
        ),
        pytest.param([("luna-latest", ALIAS), ("luna-v", VERSIONED)], "luna-v", {}, "luna-v", id="versioned name"),
        pytest.param([("luna-latest", ALIAS)], "luna-latest", {}, "luna-latest", id="no versioned config model"),
        pytest.param(
            [("luna-latest", ALIAS), ("luna-v", VERSIONED)],
            "luna-latest",
            {"user_config": {"model_list": []}},
            "luna-latest",
            id="request brings its own router config",
        ),
    ],
)
async def test_a_jwt_is_authenticated_on_the_versioned_config_model_a_latest_alias_is_served_as(
    monkeypatch: pytest.MonkeyPatch,
    entries: list[tuple[str, str]],
    requested: str,
    extras: dict[str, object],
    expected: str,
) -> None:
    assert await _jwt_auth_checks(monkeypatch, _router(*entries), requested, **extras) == (expected, expected)


BARE_ALIAS: Final = ALIAS.split("/", 1)[1]
OTHER_ALIAS: Final = "anthropic/claude-sonnet-latest"
ELSEWHERE: Final = expand_model_latest_alias(OTHER_ALIAS)[1]
OURS: Final = {"model_name": "ours", "litellm_params": {"model": ELSEWHERE, "api_key": "k"}}


def _team_model(team_id: str, public_name: str) -> dict[str, object]:
    return {
        "model_name": f"ours_{team_id}",
        "litellm_params": {"model": ELSEWHERE, "api_key": "k"},
        "model_info": {"team_id": team_id, "team_public_model_name": public_name},
    }


def _operator_router(mapping: str, alias: str) -> litellm.Router | None:
    match mapping:
        case "router model_group_alias":
            return litellm.Router(model_list=[OURS], model_group_alias={alias: "ours"})
        case "routing group":
            return litellm.Router(
                model_list=[OURS],
                routing_groups=[{"group_name": alias, "models": ["ours"], "routing_strategy": "simple-shuffle"}],
            )
        case "the caller's team model":
            return litellm.Router(model_list=[OURS, _team_model("team-1", alias)])
        case "config model named after it":
            return _router((alias, ELSEWHERE))
        case "nothing":
            return litellm.Router(model_list=[OURS])
        case "config model on the alias":
            return _router((alias, ALIAS))
        case "config model on the versioned model":
            return _router((alias, VERSIONED))
        case "router model_group_alias to the versioned model":
            return litellm.Router(
                model_list=[{"model_name": "pinned", "litellm_params": {"model": VERSIONED, "api_key": "k"}}],
                model_group_alias={alias: "pinned"},
            )
        case "another team's team model":
            return litellm.Router(model_list=[OURS, _team_model("team-2", alias)])
        case _:
            return None


OPERATOR_MAPPINGS: Final = (
    "router model_group_alias",
    "routing group",
    "the caller's team model",
    "config model named after it",
)


@pytest.mark.parametrize("alias", [ALIAS, BARE_ALIAS], ids=["provider name", "bare name"])
@pytest.mark.parametrize("mapping", OPERATOR_MAPPINGS)
def test_a_latest_name_the_operator_maps_is_counted_only_as_itself(mapping: str, alias: str) -> None:
    assert latest_alias_counted_models(alias, _operator_router(mapping, alias), "team-1") == (alias,)


@pytest.mark.parametrize(("team_id", "counted"), [("team-1", (ALIAS, VERSIONED)), ("team-2", (ALIAS,))])
def test_a_latest_name_mapped_to_a_group_counts_the_versioned_model_only_for_the_team_that_group_serves_it_to(
    team_id: str, counted: tuple[str, ...]
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "pool", "litellm_params": {"model": ELSEWHERE, "api_key": "k"}},
            {
                "model_name": "pool_team-1",
                "litellm_params": {"model": VERSIONED, "api_key": "k"},
                "model_info": {"team_id": "team-1", "team_public_model_name": "pool"},
            },
        ],
        model_group_alias={ALIAS: "pool"},
    )
    assert latest_alias_counted_models(ALIAS, router, team_id) == counted


MIXED_POOL: Final = (
    {"model_name": "pool", "litellm_params": {"model": ELSEWHERE, "api_key": "k"}},
    {"model_name": "pool", "litellm_params": {"model": VERSIONED, "api_key": "k"}},
)


def _mixed_pool_router(mapping: str) -> litellm.Router:
    match mapping:
        case "router model_group_alias":
            return litellm.Router(model_list=list(MIXED_POOL), model_group_alias={ALIAS: "pool"})
        case "routing group":
            return litellm.Router(
                model_list=list(MIXED_POOL),
                routing_groups=[{"group_name": ALIAS, "models": ["pool"], "routing_strategy": "simple-shuffle"}],
            )
        case _:
            return litellm.Router(model_list=[{**deployment, "model_name": ALIAS} for deployment in MIXED_POOL])


@pytest.mark.parametrize("mapping", ["router model_group_alias", "routing group", "config model named after it"])
def test_a_latest_name_mapped_to_a_pool_that_also_serves_its_cost_map_model_counts_against_it(mapping: str) -> None:
    assert latest_alias_counted_models(ALIAS, _mixed_pool_router(mapping), "team-1") == (ALIAS, VERSIONED)


@pytest.mark.parametrize("alias", [ALIAS, BARE_ALIAS], ids=["provider name", "bare name"])
@pytest.mark.parametrize(
    "mapping",
    [
        "nothing",
        "config model on the alias",
        "config model on the versioned model",
        "router model_group_alias to the versioned model",
        "another team's team model",
        "no router",
    ],
)
def test_a_latest_name_nothing_maps_elsewhere_is_counted_as_its_cost_map_model(mapping: str, alias: str) -> None:
    assert latest_alias_counted_models(alias, _operator_router(mapping, alias), "team-1") == (
        expand_model_latest_alias(alias)
    )


def _caller_aliasing(
    monkeypatch: pytest.MonkeyPatch,
    mapping: str,
    source: str,
    target: str,
    team_id: str = "team-1",
    models: tuple[str, ...] = (),
    team_models: tuple[str, ...] = (),
) -> UserAPIKeyAuth:
    if mapping == "global model_alias_map":
        monkeypatch.setattr(litellm, "model_alias_map", {source: target})
    return UserAPIKeyAuth(
        token="t",
        team_id=team_id,
        models=list(models),
        team_models=list(team_models),
        team_model_aliases={source: target} if mapping == "team model_aliases" else None,
        aliases={source: target} if mapping == "key aliases" else {},
    )


async def _auth_with_mapping(monkeypatch: pytest.MonkeyPatch, mapping: str, team_id: str) -> object:
    router: Final = _operator_router(mapping, ALIAS) or litellm.Router(model_list=[OURS])
    key: Final = _caller_aliasing(monkeypatch, mapping, ALIAS, "ours", team_id)
    return await _model_auth_sees(monkeypatch, router, ALIAS, key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mapping",
    [
        "the caller's team model",
        "team model_aliases",
        "key aliases",
        "global model_alias_map",
        "routing group",
        "router model_group_alias",
        "config model named after it",
    ],
)
async def test_auth_leaves_a_latest_name_the_operator_maps_to_the_operators_mapping(
    monkeypatch: pytest.MonkeyPatch, mapping: str
) -> None:
    assert await _auth_with_mapping(monkeypatch, mapping, "team-1") == ALIAS


@pytest.mark.asyncio
@pytest.mark.parametrize("mapping", ["nothing", "another team's team model"])
async def test_auth_serves_a_latest_name_nothing_maps_as_its_cost_map_model(
    monkeypatch: pytest.MonkeyPatch, mapping: str
) -> None:
    assert await _auth_with_mapping(monkeypatch, mapping, "team-1") == VERSIONED


@pytest.mark.asyncio
async def test_a_team_model_named_after_a_latest_name_leaves_other_teams_on_the_cost_map_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert await _auth_with_mapping(monkeypatch, "the caller's team model", "team-2") == VERSIONED


@pytest.mark.asyncio
@pytest.mark.parametrize("mapping", ["global model_alias_map", "routing group"])
async def test_a_jwt_request_for_a_latest_name_the_proxy_maps_is_authenticated_on_the_name(
    monkeypatch: pytest.MonkeyPatch, mapping: str
) -> None:
    if mapping == "global model_alias_map":
        monkeypatch.setattr(litellm, "model_alias_map", {ALIAS: "ours"})
    router: Final = _operator_router(mapping, ALIAS) or litellm.Router(model_list=[OURS])
    assert await _jwt_auth_checks(monkeypatch, router, ALIAS) == (ALIAS, ALIAS)


CALLER_ROUTER_ENTRIES: Final = (("ours", ELSEWHERE), ("pinned", VERSIONED))


def _granted(names: tuple[str, ...], source: str) -> tuple[str, ...]:
    return tuple(source if name == "the alias name" else name for name in names)


async def _alias_authorized(
    monkeypatch: pytest.MonkeyPatch,
    mapping: str,
    source: str,
    target: str,
    models: tuple[str, ...],
    team_models: tuple[str, ...],
) -> tuple[object, bool]:
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    router: Final = _router(*CALLER_ROUTER_ENTRIES)
    key: Final = _caller_aliasing(
        monkeypatch,
        mapping,
        source,
        target,
        models=_granted(models, source),
        team_models=_granted(team_models, source),
    )
    checked: Final = await _model_auth_sees(monkeypatch, router, source, key)
    return checked, await is_model_allowed_for_key(str(checked), key, router)


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [OTHER_ALIAS, "my-chain"], ids=["latest name", "other name"])
@pytest.mark.parametrize(
    ("mapping", "models", "team_models", "authorized"),
    [
        pytest.param("global model_alias_map", ("the alias name",), (), True, id="global alias, key on the alias"),
        pytest.param("global model_alias_map", (), ("the alias name",), True, id="global alias, team on the alias"),
        pytest.param("team model_aliases", ("the alias name",), (), True, id="team alias, key on the alias"),
        pytest.param("global model_alias_map", (VERSIONED,), (), True, id="global alias, key on the versioned model"),
        pytest.param("key aliases", (VERSIONED,), (), True, id="key alias, key on the versioned model"),
        pytest.param("key aliases", ("the alias name",), (), False, id="key alias, key on the alias"),
        pytest.param("key aliases", ("other",), (), False, id="key alias, key on another model"),
        pytest.param("global model_alias_map", ("other",), (), False, id="global alias, key on another model"),
    ],
)
async def test_a_name_the_caller_aliases_to_a_latest_name_is_authorized_like_an_alias_to_its_versioned_model(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    mapping: str,
    models: tuple[str, ...],
    team_models: tuple[str, ...],
    authorized: bool,
) -> None:
    to_latest: Final = await _alias_authorized(monkeypatch, mapping, source, ALIAS, models, team_models)
    to_versioned: Final = await _alias_authorized(monkeypatch, mapping, source, VERSIONED, models, team_models)
    assert to_latest == to_versioned == (source, authorized)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("models", "team_models", "agent_models", "authorized"),
    [
        pytest.param((BARE_ALIAS,), (), None, True, id="key on the latest name"),
        pytest.param(("opus-b",), (), None, False, id="key on a versioned config model"),
        pytest.param(("my-opus-map",), ("opus-a",), None, False, id="key on the alias, team on a versioned model"),
        pytest.param(("opus-a",), ("opus-b",), None, False, id="key and team on different versioned models"),
        pytest.param(("my-opus-map",), ("my-opus-map",), None, True, id="key and team on the alias"),
        pytest.param(("my-opus-map",), (BARE_ALIAS,), None, True, id="key on the alias, team on the latest name"),
        pytest.param(("my-opus-map",), (), ("opus-a",), False, id="key on the alias, agent on a versioned model"),
        pytest.param(("my-opus-map",), (), (BARE_ALIAS,), True, id="key on the alias, agent on the latest name"),
    ],
)
async def test_an_alias_to_a_latest_name_with_its_own_config_model_is_authorized_on_that_config_model(
    monkeypatch: pytest.MonkeyPatch,
    models: tuple[str, ...],
    team_models: tuple[str, ...],
    agent_models: tuple[str, ...] | None,
    authorized: bool,
) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", {"my-opus-map": BARE_ALIAS})
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    router: Final = _router((BARE_ALIAS, ALIAS), ("opus-a", VERSIONED), ("opus-b", VERSIONED))
    key: Final = UserAPIKeyAuth(
        token="t",
        team_id="team-1",
        models=list(models),
        team_models=list(team_models),
        agent_id=None if agent_models is None else "agent-1",
    )
    if agent_models is not None:
        key.managed_agent_policy = AgentResponse(
            agent_id="agent-1",
            agent_name="agent",
            agent_card_params={},
            object_permission={"models": list(agent_models)},
        )
    assert await is_model_allowed_for_key("my-opus-map", key, router) is authorized


@pytest.mark.asyncio
@pytest.mark.parametrize("mapping", OPERATOR_MAPPINGS)
async def test_a_name_the_caller_aliases_to_a_latest_name_the_operator_maps_is_left_to_the_aliases(
    monkeypatch: pytest.MonkeyPatch, mapping: str
) -> None:
    router: Final = _operator_router(mapping, ALIAS) or litellm.Router(model_list=[OURS])
    key: Final = _caller_aliasing(monkeypatch, "key aliases", OTHER_ALIAS, ALIAS)
    assert await _model_auth_sees(monkeypatch, router, OTHER_ALIAS, key) == OTHER_ALIAS
    assert alias_target_model(ALIAS, router, "team-1") == ALIAS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("models", "authorized"), [((VERSIONED,), True), (("ours",), False)], ids=["versioned", "other"]
)
async def test_another_teams_team_model_named_after_a_latest_name_leaves_an_alias_to_it_on_the_versioned_model(
    monkeypatch: pytest.MonkeyPatch, models: tuple[str, ...], authorized: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    router: Final = litellm.Router(model_list=[OURS, _team_model("team-2", ALIAS)])
    key: Final = _caller_aliasing(monkeypatch, "global model_alias_map", "my-chain", ALIAS, models=models)
    assert alias_target_model(ALIAS, router, "team-1") == VERSIONED
    assert await is_model_allowed_for_key("my-chain", key, router) is authorized


@pytest.mark.parametrize(
    ("models", "authorized"), [((VERSIONED,), False), ((ALIAS,), True)], ids=["versioned", "latest"]
)
def test_a_customer_grant_sees_the_callers_team_model_an_alias_to_a_latest_name_is_served_by(
    monkeypatch: pytest.MonkeyPatch, models: tuple[str, ...], authorized: bool
) -> None:
    router: Final = litellm.Router(model_list=[OURS, _team_model("team-1", ALIAS)])
    key: Final = _caller_aliasing(monkeypatch, "key aliases", "my-chain", ALIAS)
    customer: Final = LiteLLM_EndUserTable(user_id="customer-1", blocked=False, models=list(models))
    try:
        can_customer_access_model("my-chain", customer, router, key)
    except ProxyException:
        assert not authorized
        return
    assert authorized


@pytest.mark.asyncio
@pytest.mark.parametrize("grantee", ["agent", "customer"])
@pytest.mark.parametrize("realias", ["key aliases", "global model_alias_map"])
@pytest.mark.parametrize(("models", "authorized"), [((VERSIONED,), False), (("ours",), True)], ids=["versioned", "ours"])
async def test_a_team_alias_to_a_latest_name_the_caller_realiases_is_authorized_on_the_model_it_is_served_by(
    monkeypatch: pytest.MonkeyPatch, grantee: str, realias: str, models: tuple[str, ...], authorized: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    if realias == "global model_alias_map":
        monkeypatch.setattr(litellm, "model_alias_map", {ALIAS: "ours"})
    router: Final = litellm.Router(model_list=[OURS])
    key: Final = UserAPIKeyAuth(
        token="t",
        team_id="team-1",
        team_model_aliases={"my-chain": ALIAS},
        aliases={ALIAS: "ours"} if realias == "key aliases" else {},
        agent_id="agent-1" if grantee == "agent" else None,
    )
    if grantee == "agent":
        key.managed_agent_policy = AgentResponse(
            agent_id="agent-1", agent_name="agent", agent_card_params={}, object_permission={"models": list(models)}
        )
        assert await is_model_allowed_for_key("my-chain", key, router) is authorized
        return
    customer: Final = LiteLLM_EndUserTable(user_id="customer-1", blocked=False, models=list(models))
    try:
        can_customer_access_model("my-chain", customer, router, key)
    except ProxyException:
        assert not authorized
        return
    assert authorized


async def _team_may_call(model: str, team: LiteLLM_TeamTable, router: litellm.Router) -> bool:
    try:
        await can_team_access_model(model=model, team_object=team, llm_router=router)
    except ProxyException:
        return False
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [OTHER_ALIAS, "my-chain"], ids=["latest name", "other name"])
@pytest.mark.parametrize(
    ("team_models", "authorized"),
    [(("the alias name",), True), ((VERSIONED,), True), (("other",), False)],
    ids=["team on the alias", "team on the versioned model", "team on another model"],
)
async def test_a_jwt_request_for_a_name_the_proxy_aliases_to_a_latest_name_is_authorized_on_the_name(
    monkeypatch: pytest.MonkeyPatch, source: str, team_models: tuple[str, ...], authorized: bool
) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", {source: ALIAS})
    router: Final = _router(*CALLER_ROUTER_ENTRIES)
    checked, served = await _jwt_auth_checks(monkeypatch, router, source)
    team: Final = LiteLLM_TeamTable(team_id="team-1", models=list(_granted(team_models, source)))
    assert (checked, served, await _team_may_call(str(checked), team, router)) == (source, source, authorized)


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["my-chain", ["my-chain"]], ids=["one model", "model list"])
@pytest.mark.parametrize("caller_team_id", [None, "team-2"], ids=["teamless user", "another team"])
@pytest.mark.parametrize(("caller_models", "authorized"), [((VERSIONED,), False), ((ALIAS,), True)])
async def test_an_agent_callers_access_is_checked_on_the_model_the_agent_keys_team_serves_an_alias_with(
    requested: str | list[str], caller_team_id: str | None, caller_models: tuple[str, ...], authorized: bool
) -> None:
    agent_key: Final = UserAPIKeyAuth(
        token="agent-token", agent_id="agent-1", team_id="team-1", aliases={"my-chain": ALIAS}
    ).model_copy(update={"agent_caller": AgentCaller(user_id="alice", team_id=caller_team_id)})
    caller_team: Final = (
        None if caller_team_id is None else LiteLLM_TeamTable(team_id=caller_team_id, models=list(caller_models))
    )
    caller_user: Final = LiteLLM_UserTable(user_id="alice", models=list(caller_models))
    cache: Final = UserApiKeyCache()
    if caller_team_id is not None:
        await cache.async_set_cache(
            key=AuthObject.team_membership_reservation(user_id="alice", team_id=caller_team_id),
            value=LiteLLM_TeamMembership(user_id="alice", team_id=caller_team_id),
            model_type=LiteLLM_TeamMembership,
        )

    async def load_team(_: UserAPIKeyAuth) -> LiteLLM_TeamTable | None:
        return caller_team

    async def load_user(_: UserAPIKeyAuth) -> LiteLLM_UserTable | None:
        return caller_user

    check: Final = _check_agent_caller_model_access(
        model=requested,
        valid_token=agent_key,
        llm_router=litellm.Router(model_list=[OURS, _team_model("team-1", ALIAS)]),
        prisma_client=None,
        user_api_key_cache=cache,
        proxy_logging_obj=MagicMock(),
        load_team=load_team,
        load_user=load_user,
    )
    if authorized:
        await check
        return
    with pytest.raises(ProxyException):
        await check


@pytest.mark.asyncio
@pytest.mark.parametrize(("models", "authorized"), [((VERSIONED,), False), (("ours",), True)], ids=["versioned", "ours"])
async def test_an_agent_request_for_a_model_list_checks_each_team_alias_on_the_model_it_is_served_by(
    models: tuple[str, ...], authorized: bool
) -> None:
    key: Final = UserAPIKeyAuth(
        token="t", team_id="team-1", team_model_aliases={"my-chain": ALIAS}, aliases={ALIAS: "ours"}, agent_id="agent-1"
    ).model_copy(
        update={
            "managed_agent_policy": AgentResponse(
                agent_id="agent-1", agent_name="agent", agent_card_params={}, object_permission={"models": list(models)}
            )
        }
    )
    check: Final = can_agent_call_model(
        model=["my-chain"],
        valid_token=key,
        llm_router=litellm.Router(model_list=[OURS]),
        prisma_client=None,
        user_api_key_cache=UserApiKeyCache(),
        proxy_logging_obj=MagicMock(),
    )
    if authorized:
        await check
        return
    with pytest.raises(ProxyException):
        await check


class _BudgetSpentOnCountedModel:
    def __init__(self, model: str) -> None:
        self.model = model

    async def is_key_within_model_budget(self, user_api_key_dict: UserAPIKeyAuth, model: str) -> bool:
        if self.model in proxy_latest_alias_counted_models(model, user_api_key_dict.team_id):
            raise litellm.BudgetExceededError(current_cost=1.0, max_budget=0.5)
        return True

    async def get_fallback_model_within_budget(self, user_api_key_dict: UserAPIKeyAuth, model: str) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(("spent", "refused"), [(VERSIONED, False), ("ours", True)], ids=["cost map model", "target"])
@pytest.mark.parametrize("mapping", ["team model_aliases", "key aliases", "global model_alias_map"])
async def test_a_latest_name_a_caller_alias_sends_elsewhere_is_budgeted_as_the_model_it_is_sent_to(
    monkeypatch: pytest.MonkeyPatch, mapping: str, spent: str, refused: bool
) -> None:
    budget: Final = {"budget_limit": 0.5, "time_period": "1d"}
    key: Final = _caller_aliasing(monkeypatch, mapping, ALIAS, "ours")

    async def custom_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
        return key.model_copy(update={"api_key": api_key, "model_max_budget": {VERSIONED: budget, "ours": budget}})

    server = litellm.proxy.proxy_server
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    monkeypatch.setattr(server, "user_custom_auth", custom_auth)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "prisma_client", None)
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "model_max_budget_limiter", _BudgetSpentOnCountedModel(spent))
    monkeypatch.setattr(server, "llm_router", _router(("ours", ELSEWHERE), (VERSIONED, VERSIONED)))
    request, _ = _chat_request(ALIAS)
    if not refused:
        await user_api_key_auth(request=request, api_key="Bearer external-token")
        return
    with pytest.raises(Exception, match=r"(?i)budget"):
        await user_api_key_auth(request=request, api_key="Bearer external-token")


@pytest.mark.parametrize(("snapshot_of", "counted"), [(VERSIONED, (ALIAS, VERSIONED)), (ELSEWHERE, (ALIAS,))])
@pytest.mark.parametrize("mapping", ["config model named after it", "router model_group_alias"])
def test_a_latest_name_served_by_a_dated_snapshot_counts_against_the_model_it_snapshots(
    mapping: str, snapshot_of: str, counted: tuple[str, ...]
) -> None:
    dated: Final = f"{snapshot_of}-2026-01-01"
    litellm.register_model(
        {dated: {"litellm_provider": "anthropic", "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    name: Final = ALIAS if mapping == "config model named after it" else "pool"
    router: Final = litellm.Router(
        model_list=[{"model_name": name, "litellm_params": {"model": dated, "api_key": "k"}}],
        model_group_alias={} if name == ALIAS else {ALIAS: "pool"},
    )
    assert latest_alias_counted_models(ALIAS, router, None) == counted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_models", "allowed"),
    [((VERSIONED,), True), (("my-chain",), True), ((ALIAS,), False), (("ours",), False)],
    ids=["served model", "alias name", "latest name", "another model"],
)
async def test_a_narrowed_key_calls_a_team_alias_to_a_latest_name_by_the_alias_or_the_model_that_serves_it(
    key_models: tuple[str, ...], allowed: bool
) -> None:
    key: Final = UserAPIKeyAuth(
        token="t", team_id="team-1", models=list(key_models), team_model_aliases={"my-chain": ALIAS}
    )
    check: Final = can_key_call_model(
        model="my-chain", llm_model_list=None, valid_token=key, llm_router=_router(("ours", ELSEWHERE), ("pinned", VERSIONED))
    )
    if allowed:
        await check
        return
    with pytest.raises(ProxyException):
        await check


@pytest.mark.asyncio
async def test_a_narrowed_key_is_checked_on_the_model_a_team_alias_to_a_latest_name_dispatches_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", {VERSIONED: "allowed"})
    key: Final = UserAPIKeyAuth(token="t", team_id="team-1", models=["allowed"], team_model_aliases={"my-chain": ALIAS})
    with pytest.raises(ProxyException):
        await can_key_call_model(
            model="my-chain",
            llm_model_list=None,
            valid_token=key,
            llm_router=_router(("ours", ELSEWHERE), ("allowed", "openai/gpt-x")),
        )


class _BudgetSpentWithFallback(_BudgetSpentOnCountedModel):
    def __init__(self, model: str, fallback: str) -> None:
        super().__init__(model)
        self.fallback = fallback

    async def get_fallback_model_within_budget(self, user_api_key_dict: UserAPIKeyAuth, model: str) -> str | None:
        return self.fallback if model == self.model else None


@pytest.mark.asyncio
@pytest.mark.parametrize(("target", "spent"), [("ours", "ours"), (OTHER_ALIAS, ELSEWHERE)], ids=["model", "latest name"])
@pytest.mark.parametrize("mapping", ["key aliases", "global model_alias_map", "team model_aliases"])
async def test_a_latest_name_an_alias_sends_to_a_spent_model_falls_back_like_that_model(
    monkeypatch: pytest.MonkeyPatch, mapping: str, target: str, spent: str
) -> None:
    budget: Final = {"budget_limit": 0.5, "time_period": "1d"}
    key: Final = _caller_aliasing(monkeypatch, mapping, ALIAS, target)

    async def custom_auth(request: Request, api_key: str) -> UserAPIKeyAuth:
        return key.model_copy(update={"api_key": api_key, "model_max_budget": {spent: budget}})

    server = litellm.proxy.proxy_server
    monkeypatch.setattr(litellm, "enable_post_custom_auth_checks", True, raising=False)
    monkeypatch.setattr(server, "user_custom_auth", custom_auth)
    monkeypatch.setattr(server, "general_settings", {})
    monkeypatch.setattr(server, "prisma_client", None)
    monkeypatch.setattr(server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(server, "model_max_budget_limiter", _BudgetSpentWithFallback(spent, "pinned"))
    monkeypatch.setattr(server, "llm_router", _router(("ours", ELSEWHERE), ("pinned", VERSIONED), (ELSEWHERE, ELSEWHERE)))
    request, _ = _chat_request(ALIAS)
    await user_api_key_auth(request=request, api_key="Bearer external-token")
    assert get_model_from_request(await request.json(), "/v1/chat/completions", request=request) == "pinned"


HOST_COPIES: Final = (
    ("azure", "azure/eu/{stem}"),
    ("vertex_ai", "vertex_ai/{stem}@default"),
    ("bedrock", "bedrock/claude_platform/{stem}"),
    ("databricks", "databricks/system.ai.{stem}"),
)


@pytest.mark.parametrize(("provider", "shape"), HOST_COPIES, ids=[shape for _, shape in HOST_COPIES])
@pytest.mark.parametrize(("copy_of", "counted"), [(VERSIONED, (ALIAS, VERSIONED)), (ELSEWHERE, (ALIAS,))])
def test_a_latest_name_served_by_a_hosts_copy_counts_against_the_model_it_copies(
    provider: str, shape: str, copy_of: str, counted: tuple[str, ...]
) -> None:
    hosted: Final = shape.format(stem=copy_of.split("/", 1)[1])
    litellm.register_model(
        {hosted: {"litellm_provider": provider, "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    router: Final = litellm.Router(
        model_list=[{"model_name": ALIAS, "litellm_params": {"model": hosted, "api_key": "k"}}]
    )
    assert latest_alias_counted_models(ALIAS, router, None) == counted


def _path_alias_and_lookalike() -> tuple[str, str, str]:
    for name in litellm.model_cost:
        expanded = expand_model_latest_alias(name)
        if len(expanded) != 2 or expanded[1].count("/") < 3 or "-latest/" not in name:
            continue
        provider, last = expanded[1].split("/", 1)[0], expanded[1].rsplit("/", 1)[1]
        lookalike = next(
            (
                other
                for other in litellm.model_cost
                if other.startswith(f"{provider}/")
                and other.endswith(f"/{last}")
                and other.count("/") >= 2
                and len(expand_model_latest_alias(other)) == 1
                and other != expanded[1]
            ),
            None,
        )
        if lookalike is not None:
            return name, expanded[1], lookalike
    pytest.skip("the cost map has no latest alias with an action segment and a lookalike model")


@pytest.mark.parametrize("served", ["versioned", "lookalike"])
def test_a_path_style_latest_name_counts_only_the_model_its_whole_path_names(served: str) -> None:
    alias, versioned, lookalike = _path_alias_and_lookalike()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": alias,
                "litellm_params": {"model": versioned if served == "versioned" else lookalike, "api_key": "k"},
            }
        ]
    )
    assert latest_alias_counted_models(alias, router, None) == (
        (alias, versioned) if served == "versioned" else (alias,)
    )


def _deep_path_alias() -> tuple[str, str]:
    for name in litellm.model_cost:
        expanded = expand_model_latest_alias(name)
        last = expanded[-1].rsplit("/", 1)[-1]
        if len(expanded) == 2 and expanded[1].count("/") >= 2 and name.endswith("-latest") and any(map(str.isdigit, last)):
            return name, expanded[1]
    pytest.skip("the cost map has no latest alias whose model id is a path")


@pytest.mark.parametrize("spelling", ["short id", "region in the path", "org handle"])
def test_a_latest_name_served_by_another_spelling_of_its_path_style_model_counts_against_it(spelling: str) -> None:
    alias, versioned = _deep_path_alias()
    provider, *segments = versioned.split("/")
    served: Final = {
        "short id": f"{provider}/{segments[-1]}",
        "region in the path": "/".join((provider, *segments[:-1], "us", segments[-1])),
        "org handle": f"{provider}/@org/{segments[-1]}",
    }[spelling]
    litellm.register_model(
        {served: {"litellm_provider": provider, "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    router: Final = litellm.Router(model_list=[{"model_name": alias, "litellm_params": {"model": served, "api_key": "k"}}])
    assert latest_alias_counted_models(alias, router, None) == (alias, versioned)


@pytest.mark.parametrize(
    ("pattern", "separator"), [(r"(?<=[0-9])-(?=[0-9])", "."), (r"(?<=[0-9])-(?=[0-9])", "p"), (r"[^a-z0-9]", "")]
)
def test_a_latest_name_served_under_another_version_spelling_counts_against_its_cost_map_model(
    pattern: str, separator: str
) -> None:
    stem: Final = VERSIONED.split("/", 1)[1]
    respelled: Final = f"openrouter/anthropic/{re.sub(pattern, separator, stem)}"
    assert respelled != f"openrouter/anthropic/{stem}"
    litellm.register_model(
        {respelled: {"litellm_provider": "openrouter", "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    router: Final = litellm.Router(model_list=[{"model_name": ALIAS, "litellm_params": {"model": respelled, "api_key": "k"}}])
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS, VERSIONED)


def _host_prefixed_alias() -> tuple[str, str, str]:
    for name in litellm.model_cost:
        expanded = expand_model_latest_alias(name)
        if len(expanded) != 2 or "/" not in expanded[1]:
            continue
        model = expanded[1].rsplit("/", 1)[1]
        host, separator, rest = model.partition("-")
        if separator and host.isalpha() and not name.rsplit("/", 1)[-1].startswith(f"{host}-") and rest[:1].isalpha():
            return name, expanded[1], rest
    pytest.skip("the cost map has no latest alias whose model id carries a host prefix")


@pytest.mark.parametrize(("version_bump", "counted"), [(False, True), (True, False)])
def test_a_latest_name_served_under_another_hosts_prefix_counts_against_its_cost_map_model(
    version_bump: bool, counted: bool
) -> None:
    alias, versioned, rest = _host_prefixed_alias()
    served_model: Final = re.sub(r"[0-9]+$", lambda digits: str(int(digits.group()) + 1), rest) if version_bump else rest
    assert served_model != rest or not version_bump
    served: Final = f"openrouter/acme/zz-{served_model}"
    litellm.register_model(
        {served: {"litellm_provider": "openrouter", "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    router: Final = litellm.Router(model_list=[{"model_name": alias, "litellm_params": {"model": served, "api_key": "k"}}])
    assert latest_alias_counted_models(alias, router, None) == ((alias, versioned) if counted else (alias,))


@pytest.mark.parametrize(("member_model", "counted"), [(VERSIONED, (ALIAS, VERSIONED)), (ELSEWHERE, (ALIAS,))])
def test_a_router_alias_to_a_routing_group_counts_the_models_its_members_serve(
    member_model: str, counted: tuple[str, ...]
) -> None:
    router: Final = litellm.Router(
        model_list=[{"model_name": "member", "litellm_params": {"model": member_model, "api_key": "k"}}],
        model_group_alias={ALIAS: "grp"},
        routing_groups=[{"group_name": "grp", "models": ["member"], "routing_strategy": "simple-shuffle"}],
    )
    assert latest_alias_counted_models(ALIAS, router, None) == counted


def test_a_latest_name_served_by_another_family_with_the_same_version_is_not_counted_against_its_cost_map_model() -> None:
    version: Final = ".".join(re.findall(r"[0-9]+", VERSIONED))
    family_ending: Final = re.findall(r"[a-z]+", VERSIONED)[-1][-2:]
    other_family: Final = f"openai/zz-{family_ending}-{version}"
    litellm.register_model(
        {other_family: {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    router: Final = litellm.Router(model_list=[{"model_name": ALIAS, "litellm_params": {"model": other_family, "api_key": "k"}}])
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS,)


def test_a_latest_name_served_by_a_run_together_spelling_under_another_host_counts_against_its_cost_map_model() -> None:
    alias, versioned, rest = _host_prefixed_alias()
    served: Final = f"openrouter/acme/zz-{re.sub(r'[^A-Za-z0-9]', '', rest)}"
    litellm.register_model(
        {served: {"litellm_provider": "openrouter", "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    router: Final = litellm.Router(model_list=[{"model_name": alias, "litellm_params": {"model": served, "api_key": "k"}}])
    assert latest_alias_counted_models(alias, router, None) == (alias, versioned)


def _alias_ending_in_a_word() -> tuple[str, str, str]:
    for name in litellm.model_cost:
        expanded = expand_model_latest_alias(name)
        if len(expanded) != 2 or "/" not in expanded[1]:
            continue
        provider, model = expanded[1].split("/", 1)[0], expanded[1].rsplit("/", 1)[1]
        tokens = re.split(r"[-._]", model)
        if len(tokens) >= 2 and all(map(str.isalpha, tokens)) and name.endswith("-latest"):
            return name, provider, tokens[-1]
    pytest.skip("the cost map has no latest alias whose model id is only words")


def test_a_latest_name_served_by_a_model_named_only_by_its_tier_word_is_not_counted_against_its_cost_map_model() -> None:
    alias, provider, word = _alias_ending_in_a_word()
    served: Final = f"{provider}/zz-acme/{word}"
    litellm.register_model(
        {served: {"litellm_provider": provider, "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    router: Final = litellm.Router(model_list=[{"model_name": alias, "litellm_params": {"model": served, "api_key": "k"}}])
    assert latest_alias_counted_models(alias, router, None) == (alias,)


def _cost_map_aliases() -> tuple[tuple[str, str], ...]:
    expanded: Final = (expand_model_latest_alias(name) for name in litellm.model_cost)
    return tuple((pair[0], pair[1]) for pair in expanded if len(pair) == 2)


@pytest.mark.parametrize("deployment", ["the versioned model", "the alias itself"])
def test_every_cost_map_alias_served_by_its_own_model_counts_against_its_versioned_model(deployment: str) -> None:
    uncounted: Final = tuple(
        alias
        for alias, versioned in _cost_map_aliases()
        if versioned
        not in latest_alias_counted_models(
            alias,
            litellm.Router(
                model_list=[
                    {
                        "model_name": alias,
                        "litellm_params": {
                            "model": versioned if deployment == "the versioned model" else alias,
                            "api_key": "k",
                        },
                    }
                ]
            ),
            None,
        )
    )
    assert uncounted == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(("granted", "authorized"), [("allowed", False), (VERSIONED, True)])
async def test_an_agent_team_alias_to_a_latest_name_is_checked_on_the_model_dispatch_serves(
    granted: str, authorized: bool
) -> None:
    key: Final = UserAPIKeyAuth(
        token="t", team_id="team-1", team_model_aliases={"entry": ALIAS}, aliases={VERSIONED: "allowed"}, agent_id="agent-1"
    ).model_copy(
        update={
            "managed_agent_policy": AgentResponse(
                agent_id="agent-1", agent_name="agent", agent_card_params={}, object_permission={"models": [granted]}
            )
        }
    )
    check: Final = can_agent_call_model(
        model="entry",
        valid_token=key,
        llm_router=_router(("allowed", ELSEWHERE), ("pinned", VERSIONED)),
        prisma_client=None,
        user_api_key_cache=UserApiKeyCache(),
        proxy_logging_obj=MagicMock(),
    )
    if authorized:
        await check
        return
    with pytest.raises(ProxyException):
        await check


def _same_alias_on_two_hosts_with_different_versions() -> tuple[str, str]:
    by_name: Final = tuple((alias.rsplit("/", 1)[-1], alias, versioned) for alias, versioned in _cost_map_aliases())
    for name, alias, versioned in by_name:
        other = next(
            (
                other_versioned
                for other_name, other_alias, other_versioned in by_name
                if other_name == name
                and other_alias != alias
                and re.findall(r"[0-9]+", other_versioned) != re.findall(r"[0-9]+", versioned)
            ),
            None,
        )
        if other is not None:
            return alias, other
    pytest.skip("the cost map has no latest name that two hosts point at different versions")


def test_a_latest_name_served_by_another_hosts_version_of_it_is_not_counted_against_its_cost_map_model() -> None:
    alias, other_hosts_version = _same_alias_on_two_hosts_with_different_versions()
    router: Final = litellm.Router(
        model_list=[{"model_name": alias, "litellm_params": {"model": other_hosts_version, "api_key": "k"}}]
    )
    assert latest_alias_counted_models(alias, router, None) == (alias,)


@pytest.mark.parametrize("date", ["0813", "260813", "20260813"])
def test_a_latest_name_served_by_a_compact_dated_snapshot_counts_against_its_cost_map_model(date: str) -> None:
    snapshot: Final = f"openrouter/{VERSIONED}-{date}"
    litellm.register_model(
        {snapshot: {"litellm_provider": "openrouter", "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    router: Final = litellm.Router(model_list=[{"model_name": ALIAS, "litellm_params": {"model": snapshot, "api_key": "k"}}])
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS, VERSIONED)


def test_a_latest_name_is_counted_again_on_the_cost_map_it_sees_after_the_cost_map_changes() -> None:
    served: Final = "openai/zz-unlisted-model"
    router: Final = litellm.Router(model_list=[{"model_name": ALIAS, "litellm_params": {"model": served, "api_key": "k"}}])
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS, VERSIONED)
    litellm.register_model(
        {served: {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}}
    )
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS,)


def test_a_latest_name_is_counted_again_after_the_model_list_or_the_alias_mapping_it_changes() -> None:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": ALIAS, "litellm_params": {"model": ELSEWHERE, "api_key": "k"}},
            {
                "model_name": ALIAS,
                "litellm_params": {"model": VERSIONED, "api_key": "k"},
                "model_info": {"id": "versioned"},
            },
            {"model_name": "pinned", "litellm_params": {"model": VERSIONED, "api_key": "k"}},
        ]
    )
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS, VERSIONED)
    _ = router.apply(ChangeSet(delete=["versioned"]))
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS,)
    _ = router.apply(ChangeSet(settings={"model_group_alias": {ALIAS: "pinned"}}))
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS, VERSIONED)


def test_a_latest_name_is_counted_again_after_its_deployment_is_edited_in_place() -> None:
    router: Final = litellm.Router(
        model_list=[{"model_name": ALIAS, "litellm_params": {"model": ELSEWHERE, "api_key": "k"}}]
    )
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS,)
    router.registry().all()[0]["litellm_params"]["model"] = VERSIONED  # pyright: ignore[reportIndexIssue]  # a live deployment dict
    assert latest_alias_counted_models(ALIAS, router, None) == (ALIAS, VERSIONED)


@pytest.mark.parametrize("wildcard", ["*", "anthropic/*", "anthropic/claude-*"])
def test_a_team_wildcard_that_matches_a_latest_name_leaves_it_on_the_cost_map_model(wildcard: str) -> None:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": VERSIONED, "litellm_params": {"model": VERSIONED, "api_key": "k"}},
            {
                "model_name": wildcard,
                "litellm_params": {"model": wildcard, "api_key": "team-key"},
                "model_info": {"team_id": "team-1", "team_public_model_name": wildcard},
            },
        ]
    )
    assert latest_alias_versioned_models(ALIAS, router, "team-1") == (VERSIONED,)
    assert latest_alias_counted_models(ALIAS, router, "team-1") == (ALIAS, VERSIONED)


@pytest.mark.parametrize(("caller_team", "served_as"), [("team-1", ()), ("team-2", (VERSIONED,))])
def test_a_team_model_on_its_own_latest_name_is_served_by_that_team_model_and_not_the_shared_one(
    caller_team: str, served_as: tuple[str, ...]
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": VERSIONED, "litellm_params": {"model": VERSIONED, "api_key": "k"}},
            {
                "model_name": "ours_team-1",
                "litellm_params": {"model": ALIAS, "api_key": "team-key"},
                "model_info": {"team_id": "team-1", "team_public_model_name": ALIAS},
            },
        ]
    )
    assert latest_alias_versioned_models(ALIAS, router, caller_team) == served_as
