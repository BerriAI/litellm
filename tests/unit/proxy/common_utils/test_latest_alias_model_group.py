import logging

import orjson
import pytest
from starlette.requests import Request

import litellm
from litellm.litellm_core_utils.model_latest_aliases import expand_model_latest_alias
from litellm.proxy._types import LiteLLM_JWTAuth, LiteLLM_UserTable, ScopeMapping, UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import get_model_from_request
from litellm.proxy.auth.model_access_denied import ModelAccessDeniedHTTPException
from litellm.proxy.auth.user_api_key_auth import (
    _auth_request,  # pyright: ignore[reportPrivateUsage]  # the request facts the auth core is handed
    _authorize_authenticated_request,  # pyright: ignore[reportPrivateUsage]  # the checks that follow the rewrite
    normalize_model_for_auth,
    user_api_key_auth,
)
from litellm.proxy.common_utils.latest_alias_model_group import latest_alias_versioned_models
from litellm.proxy.common_utils.latest_alias_startup_warning import warn_of_settings_on_latest_aliases
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.agents import AgentResponse
from litellm.types.proxy.agent_identity import ManagedAgentContext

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
    raw = orjson.dumps(body)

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


def _jwt_auth_on(
    monkeypatch: pytest.MonkeyPatch, jwt_auth: LiteLLM_JWTAuth, role_models: list[str] | None = None
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_jwtauth", jwt_auth)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {} if role_models is None else {"role_permissions": [{"role": "internal_user", "models": role_models}]},
    )


_SCOPE_MODELS = LiteLLM_JWTAuth(
    enforce_scope_based_access=True,
    scope_mappings=[ScopeMapping(scope="latest", models=["flash-latest"]), ScopeMapping(scope="b", models=["b"])],
)
_ROLE_MODELS = LiteLLM_JWTAuth(enforce_rbac=True, user_id_jwt_field="sub")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("jwt_auth", "role_models", "key"),
    [
        pytest.param(_SCOPE_MODELS, None, UserAPIKeyAuth(jwt_claims={"scope": "latest"}), id="scope models"),
        pytest.param(_ROLE_MODELS, ["flash-latest"], UserAPIKeyAuth(jwt_claims={"sub": "u"}), id="role models"),
    ],
)
async def test_a_jwt_allowed_only_the_latest_alias_is_refused_the_versioned_config_model(
    monkeypatch: pytest.MonkeyPatch, jwt_auth: LiteLLM_JWTAuth, role_models: list[str] | None, key: UserAPIKeyAuth
) -> None:
    _jwt_auth_on(monkeypatch, jwt_auth, role_models)
    router = _router(("flash-latest", ALIAS), ("a", VERSIONED), ("b", VERSIONED))
    with pytest.raises(ModelAccessDeniedHTTPException) as refused:
        await _model_auth_sees(monkeypatch, router, "flash-latest", key)
    assert (refused.value.status_code, "model=b" in refused.value.internal_message) == (403, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("jwt_auth", "role_models", "key", "expected"),
    [
        pytest.param(
            _SCOPE_MODELS,
            None,
            UserAPIKeyAuth(jwt_claims={"scope": "latest b"}),
            "b",
            id="the first config model the scopes allow",
        ),
        pytest.param(
            _ROLE_MODELS,
            ["flash-latest", "b"],
            UserAPIKeyAuth(jwt_claims={"sub": "u"}),
            "b",
            id="the first config model the role allows",
        ),
        pytest.param(
            _SCOPE_MODELS,
            None,
            UserAPIKeyAuth(token="t", jwt_claims={"scope": "latest"}),
            "a",
            id="a JWT that maps to a virtual key answers to the key's models",
        ),
    ],
)
async def test_a_jwt_is_served_by_the_first_versioned_config_model_its_scopes_and_role_allow(
    monkeypatch: pytest.MonkeyPatch,
    jwt_auth: LiteLLM_JWTAuth,
    role_models: list[str] | None,
    key: UserAPIKeyAuth,
    expected: str,
) -> None:
    _jwt_auth_on(monkeypatch, jwt_auth, role_models)
    router = _router(("flash-latest", ALIAS), ("a", VERSIONED), ("b", VERSIONED))
    assert await _model_auth_sees(monkeypatch, router, "flash-latest", key) == expected


@pytest.mark.asyncio
async def test_an_autonomous_managed_agent_jwt_is_not_held_to_scope_models_on_the_versioned_config_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _jwt_auth_on(monkeypatch, _SCOPE_MODELS)
    router = _router(("flash-latest", ALIAS), ("a", VERSIONED))
    key = UserAPIKeyAuth(jwt_claims={"scope": "latest"})
    key.managed_agent_context = ManagedAgentContext(agent_id="agent-1", mode="autonomous")
    assert await _model_auth_sees(monkeypatch, router, "flash-latest", key) == "a"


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
@pytest.mark.parametrize("action", ["generateContent", "streamGenerateContent", "countTokens"])
async def test_a_latest_alias_in_a_google_native_url_is_authorized_and_served_as_the_versioned_config_model(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _router(("flash-latest", ALIAS), ("a", VERSIONED)))
    body: dict[str, object] = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    raw = orjson.dumps(body)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": raw, "more_body": False}

    route = f"/v1beta/models/flash-latest:{action}"
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "path_params": {"model_name": "flash-latest"},
            "parsed_body": (tuple(body), body),
        },
        receive,
    )
    await normalize_model_for_auth(body, UserAPIKeyAuth(token="t", models=["a"]), request, route)
    assert (
        get_model_from_request(body, route, request=request),
        request.path_params["model_name"],
        (await request.json())["contents"],
    ) == ("a", "a", body["contents"])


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


def _facts_for_auth(request: Request, body: dict[str, object], *, model_checks_follow: bool) -> bool:
    return _auth_request(
        "jwt",
        "/v1/chat/completions",
        request,
        body,
        pass_through_open=False,
        from_custom_auth=False,
        model_checks_follow=model_checks_follow,
    ).model_resolves_later


@pytest.mark.parametrize(
    ("requested", "model_checks_follow", "expected"),
    [
        pytest.param("flash-latest", True, True, id="a latest alias whose checks follow the rewrite"),
        pytest.param("flash-latest", False, False, id="a caller that runs no checks after the rewrite"),
        pytest.param("a", True, False, id="a versioned config model"),
    ],
)
def test_the_auth_core_leaves_role_and_scope_models_to_the_rewrite_only_for_a_latest_alias(
    monkeypatch: pytest.MonkeyPatch, requested: str, model_checks_follow: bool, expected: bool
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _router(("flash-latest", ALIAS), ("a", VERSIONED)))
    request, body = _chat_request(requested)
    assert _facts_for_auth(request, body, model_checks_follow=model_checks_follow) is expected


async def _authorized_model(
    monkeypatch: pytest.MonkeyPatch, router: litellm.Router, requested: str, key: UserAPIKeyAuth
) -> object:
    """The model the request is served as once the checks the auth core left to the rewrite have run."""
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    request, body = _chat_request(requested)
    assert _facts_for_auth(request, body, model_checks_follow=True) is True
    await _authorize_authenticated_request(key, request, body, "/v1/chat/completions", "jwt")
    return body["model"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("jwt_auth", "role_models", "claims"),
    [
        pytest.param(_SCOPE_MODELS, None, {"scope": "b"}, id="scope models"),
        pytest.param(_ROLE_MODELS, ["b"], {"sub": "u"}, id="role models"),
    ],
)
async def test_a_jwt_allowed_only_the_versioned_config_model_is_served_through_the_latest_alias(
    monkeypatch: pytest.MonkeyPatch, jwt_auth: LiteLLM_JWTAuth, role_models: list[str] | None, claims: dict[str, str]
) -> None:
    _jwt_auth_on(monkeypatch, jwt_auth, role_models)
    router = _router(("flash-latest", ALIAS), ("a", VERSIONED), ("b", VERSIONED))
    key = UserAPIKeyAuth(jwt_claims=claims, user_id="u")
    assert await _authorized_model(monkeypatch, router, "flash-latest", key) == "b"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_body", "expected_model"),
    [
        pytest.param({}, "model 'a'", id="rewritten to the versioned model"),
        pytest.param({"user_config": {}}, "model 'flash-latest'", id="a body the rewrite leaves alone"),
    ],
)
async def test_a_jwt_the_auth_core_left_to_the_rewrite_is_refused_a_model_its_scopes_do_not_allow(
    monkeypatch: pytest.MonkeyPatch, extra_body: dict[str, object], expected_model: str
) -> None:
    _jwt_auth_on(monkeypatch, _SCOPE_MODELS)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _router(("flash-latest", ALIAS), ("a", VERSIONED)))
    request, chat_body = _chat_request("flash-latest")
    body = {**chat_body, **extra_body}
    assert _facts_for_auth(request, body, model_checks_follow=True) is True
    with pytest.raises(litellm.proxy._types.ProxyException) as refused:
        await _authorize_authenticated_request(
            UserAPIKeyAuth(jwt_claims={"scope": "b"}, user_id="u"), request, body, "/v1/chat/completions", "jwt"
        )
    assert (str(refused.value.code), expected_model in str(refused.value.message)) == ("403", True)
