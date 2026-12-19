import asyncio
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from fastapi import Request
from pydantic import JsonValue

import litellm
from litellm.models.budget import LiteLLM_BudgetTable
from litellm.models.end_user import LiteLLM_EndUserTable
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import (
    LitellmUserRoles,
    ProxyException,
    SpecialMCPServerNames,
    UserAPIKeyAuth,
    hash_token,
)
from litellm.proxy.auth.auth_utils import is_authentication_failure
from litellm.proxy.auth.host.python import HttpCall, PythonAuthHost
from litellm.proxy.auth.v2.authentication import Authenticated
from litellm.proxy.auth.v2.bridge import (
    TOKEN_CACHE,
    authenticate_request,
    cache_key,
    evict,
    stored_owner,
    void_fill,
)
from litellm.proxy.auth.v2.token import mint
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.cache_invalidation import PythonCaches
from litellm.repositories.personal_access_token_repository import PersonalAccessTokenRepository
from tests.unit.proxy.rust_auth_stores import FakeUserStore, RustAuthStores, install_rust_auth_stores
from tests.unit.repositories.personal_access_token_table import TokenDatabase

ALL_ACTIONS: Final = ("inference.invoke", "models.read", "usage.read")
LONG_AGO: Final = datetime(2000, 1, 1, tzinfo=timezone.utc)
HostFactory = Callable[..., PythonAuthHost]


def _owner_id() -> str:
    return f"owner-{uuid.uuid4().hex}"


def _request(method: str, path: str, query: str = "") -> Request:
    return Request({"type": "http", "method": method, "path": path, "query_string": query.encode(), "headers": []})


def _host(
    auth_host: HostFactory,
    database: TokenDatabase | None,
    request: Request,
    *owners: LiteLLM_UserTable,
    body: Mapping[str, object] | None = None,
) -> PythonAuthHost:
    host: Final = auth_host()
    for owner in owners:
        host.user_api_key_cache.set_cache(AuthObject.user(owner.user_id), owner, model_type=LiteLLM_UserTable)
    return replace(
        host,
        prisma_client=database,
        route=request.scope["path"],
        http=HttpCall(request=request, request_data=dict(body or {}), start_time=LONG_AGO),
    )


async def _stored_token(
    database: TokenDatabase,
    owner: str,
    *actions: str,
    expires_at: datetime | None = None,
    name: str = "laptop",
    owner_created_at: datetime | None = None,
) -> str:
    secret: Final = mint()
    grants: Final[JsonValue] = [{"action": action, "target": {"user_id": owner}} for action in actions]
    await PersonalAccessTokenRepository(database, use_writer=True).create(
        token_id=f"token-of-{owner}",
        token_hash=hash_token(secret),
        name=name,
        user_id=owner,
        owner_created_at=owner_created_at,
        grants=grants,
        expires_at=expires_at,
    )
    return secret


async def _refusal(secret: str, request: Request, host: PythonAuthHost) -> ProxyException:
    with pytest.raises(ProxyException) as refused:
        await authenticate_request(secret, request, host)
    return refused.value


async def test_a_token_authenticates_as_an_internal_user_with_its_owners_limits_whatever_role_the_owner_holds(
    auth_host: HostFactory,
) -> None:
    owner: Final = LiteLLM_UserTable(
        user_id=_owner_id(),
        user_role="proxy_admin",
        tpm_limit=7,
        rpm_limit=3,
        max_budget=2.5,
        user_email="a@example.com",
    )
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, *ALL_ACTIONS, name="work laptop")
    request: Final = _request("POST", "/v1/chat/completions")
    caller: Final = await authenticate_request(secret, request, _host(auth_host, database, request, owner))
    assert isinstance(caller, UserAPIKeyAuth)
    assert caller.user_role == LitellmUserRoles.INTERNAL_USER
    assert (caller.user_id, caller.token, caller.api_key, caller.key_alias) == (
        owner.user_id,
        hash_token(secret),
        hash_token(secret),
        f"pat-token-of-{owner.user_id}",
    )
    assert (caller.team_id, caller.org_id, caller.models, caller.metadata, caller.max_budget) == (
        None,
        None,
        [],
        {},
        None,
    )
    assert (caller.user_tpm_limit, caller.user_rpm_limit, caller.user_max_budget, caller.user_email) == (
        7,
        3,
        2.5,
        "a@example.com",
    )
    assert caller.via_virtual_key is True
    assert request.state.requires_key_model_check is True
    assert caller.object_permission_id is None
    permission: Final = caller.object_permission
    assert permission is not None
    assert permission.mcp_servers == [SpecialMCPServerNames.no_mcp_servers.value]
    assert not any(
        (
            permission.mcp_access_groups,
            permission.mcp_tool_permissions,
            permission.mcp_toolsets,
            permission.vector_stores,
            permission.agents,
            permission.agent_access_groups,
            permission.models,
            permission.search_tools,
            permission.blocked_tools,
            permission.skills,
            permission.apps,
        )
    ), permission
    authenticated: Final = request.state.authv2
    assert isinstance(authenticated, Authenticated)
    assert (authenticated.user_id, authenticated.token_hash) == (owner.user_id, hash_token(secret))


async def test_an_unknown_token_is_left_to_the_virtual_key_path_and_looked_up_once(auth_host: HostFactory) -> None:
    database: Final = TokenDatabase()
    request: Final = _request("GET", "/v1/models")
    host: Final = _host(auth_host, database, request)
    unknown: Final = mint()
    assert await authenticate_request(unknown, request, host) is None
    assert await authenticate_request(unknown, request, host) is None
    assert database.table.finds == 1
    assert not hasattr(request.state, "authv2")


async def test_a_known_token_is_read_from_the_store_once_and_an_evicted_one_is_read_again(
    auth_host: HostFactory,
) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, "models.read")
    request: Final = _request("GET", "/v1/models")
    host: Final = _host(auth_host, database, request, owner)
    assert await authenticate_request(secret, request, host) is not None
    assert await authenticate_request(secret, request, host) is not None
    assert database.table.finds == 1

    await database.table.delete({"token_hash": hash_token(secret)})
    assert await authenticate_request(secret, request, host) is not None
    await evict(hash_token(secret))
    assert await authenticate_request(secret, request, host) is None
    assert database.table.finds == 2


@pytest.mark.parametrize(
    ("method", "path", "query", "message"),
    [
        ("POST", "/v1/chat/completions", "", "This personal access token is not granted inference.invoke"),
        ("GET", "/user/daily/activity", "", "This personal access token is not granted usage.read"),
        ("GET", "/key/info", "", "Personal access tokens cannot call GET /key/info"),
        ("POST", "/v1/models", "", "Personal access tokens cannot call POST /v1/models"),
    ],
    ids=["ungranted_inference", "ungranted_usage", "unsupported_route", "unsupported_method"],
)
async def test_a_request_outside_the_tokens_grants_is_a_403_of_an_authenticated_caller(
    auth_host: HostFactory, method: str, path: str, query: str, message: str
) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, "models.read")
    request: Final = _request(method, path, query)
    refused: Final = await _refusal(secret, request, _host(auth_host, database, request, owner))
    assert (refused.code, refused.type, refused.param, refused.message) == ("403", "auth_error", None, message)
    assert not is_authentication_failure(refused)
    assert not hasattr(request.state, "authv2")


async def test_usage_is_readable_for_the_owner_and_refused_for_anyone_else(auth_host: HostFactory) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, "usage.read")
    own: Final = _request("GET", "/user/daily/activity", f"user_id={owner.user_id}")
    assert await authenticate_request(secret, own, _host(auth_host, database, own, owner)) is not None
    other: Final = _request("GET", "/user/daily/activity", "user_id=somebody-else")
    refused: Final = await _refusal(secret, other, _host(auth_host, database, other, owner))
    assert (refused.code, refused.message) == (
        "403",
        "This personal access token is not granted usage.read for user somebody-else",
    )


async def test_an_expired_token_is_a_401_that_never_authenticated(auth_host: HostFactory) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, *ALL_ACTIONS, expires_at=LONG_AGO)
    request: Final = _request("GET", "/v1/models")
    refused: Final = await _refusal(secret, request, _host(auth_host, database, request, owner))
    assert (refused.code, refused.type, refused.param) == ("401", "expired_key", None)
    assert refused.message.startswith(
        f"Authentication Error - Expired personal access token. Expiry time {LONG_AGO.isoformat()} and current time "
    )
    assert is_authentication_failure(refused)


async def test_a_token_of_a_scim_deactivated_owner_is_a_401_that_never_authenticated(auth_host: HostFactory) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id(), metadata={"scim_active": False})
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, *ALL_ACTIONS)
    request: Final = _request("GET", "/v1/models")
    refused: Final = await _refusal(secret, request, _host(auth_host, database, request, owner))
    assert (refused.code, refused.type, refused.param, refused.message) == (
        "401",
        "auth_error",
        None,
        f"Authentication Error, User={owner.user_id} has been deactivated via SCIM. "
        "Personal access tokens owned by this user cannot be used.",
    )
    assert is_authentication_failure(refused)


@pytest.fixture
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


async def test_a_token_whose_owner_has_no_row_is_a_401_that_never_authenticated(
    auth_host: HostFactory, rust_auth_stores: RustAuthStores
) -> None:
    owner_id: Final = _owner_id()
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner_id, *ALL_ACTIONS)
    request: Final = _request("GET", "/v1/models")
    refused: Final = await _refusal(secret, request, _host(auth_host, database, request))
    assert (refused.code, refused.type, refused.param, refused.message) == (
        "401",
        "auth_error",
        None,
        f"Authentication Error, User={owner_id} who owns this personal access token no longer exists.",
    )
    assert is_authentication_failure(refused)


async def test_the_stored_owner_is_the_writers_row_whatever_the_cache_and_a_replica_hold(
    auth_host: HostFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner_id: Final = _owner_id()
    current: Final = datetime(2026, 5, 1, 8, 15, tzinfo=timezone.utc)
    earlier: Final = {"user_id": owner_id, "created_at": LONG_AGO.isoformat()}
    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            user=FakeUserStore(
                rows={owner_id: earlier}, writer={owner_id: {"user_id": owner_id, "created_at": current.isoformat()}}
            )
        ),
    )
    host: Final = _host(auth_host, TokenDatabase(), _request("POST", "/management/v1/personal_access_tokens"))
    host.user_api_key_cache.set_cache(
        AuthObject.user(owner_id), LiteLLM_UserTable.model_validate(earlier), model_type=LiteLLM_UserTable
    )

    async def stored(user_id: str) -> LiteLLM_UserTable | None:
        return await stored_owner(
            user_id,
            prisma_client=host.prisma_client,
            user_api_key_cache=host.user_api_key_cache,
            proxy_logging_obj=host.proxy_logging_obj,
        )

    owner: Final = await stored(owner_id)
    assert owner is not None
    assert (owner.user_id, owner.created_at) == (owner_id, current)
    assert await stored(_owner_id()) is None


def _host_over_users(
    auth_host: HostFactory,
    monkeypatch: pytest.MonkeyPatch,
    database: TokenDatabase,
    request: Request,
    cached: LiteLLM_UserTable,
    stored: datetime | None,
) -> PythonAuthHost:
    rows: Final = (
        {} if stored is None else {cached.user_id: {"user_id": cached.user_id, "created_at": stored.isoformat()}}
    )
    install_rust_auth_stores(monkeypatch, RustAuthStores(user=FakeUserStore(rows=rows)))
    return _host(auth_host, database, request, cached)


@pytest.mark.parametrize(
    "cached_created_at",
    [datetime(2026, 5, 1, 8, 15, tzinfo=timezone.utc) - timedelta(days=400), None],
    ids=["cached_row_of_an_earlier_user", "cached_row_without_a_creation_time"],
)
async def test_a_stale_cached_owner_does_not_refuse_a_token_the_database_row_was_minted_for(
    auth_host: HostFactory, monkeypatch: pytest.MonkeyPatch, cached_created_at: datetime | None
) -> None:
    minted_for: Final = datetime(2026, 5, 1, 8, 15, tzinfo=timezone.utc)
    stale: Final = LiteLLM_UserTable(user_id=_owner_id(), created_at=cached_created_at)
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, stale.user_id, *ALL_ACTIONS, owner_created_at=minted_for)
    request: Final = _request("GET", "/v1/models")
    host: Final = _host_over_users(auth_host, monkeypatch, database, request, stale, minted_for)
    caller: Final = await authenticate_request(secret, request, host)
    assert isinstance(caller, UserAPIKeyAuth)
    assert caller.user_id == stale.user_id


@pytest.mark.parametrize(
    "stored_created_at",
    [datetime(2026, 5, 1, 8, 15, tzinfo=timezone.utc) + timedelta(days=2), None],
    ids=["database_row_of_a_later_user", "no_database_row"],
)
async def test_a_token_is_refused_as_owner_gone_when_the_database_agrees_with_the_cache(
    auth_host: HostFactory, monkeypatch: pytest.MonkeyPatch, stored_created_at: datetime | None
) -> None:
    minted_for: Final = datetime(2026, 5, 1, 8, 15, tzinfo=timezone.utc)
    later: Final = LiteLLM_UserTable(user_id=_owner_id(), created_at=minted_for + timedelta(days=2))
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, later.user_id, *ALL_ACTIONS, owner_created_at=minted_for)
    request: Final = _request("GET", "/v1/models")
    host: Final = _host_over_users(auth_host, monkeypatch, database, request, later, stored_created_at)
    refused: Final = await _refusal(secret, request, host)
    assert (refused.code, refused.message) == (
        "401",
        f"Authentication Error, User={later.user_id} who owns this personal access token no longer exists.",
    )


class _CacheThatForgetsAfterOneRead(UserApiKeyCache):
    """Answers the first read of an owner and misses the next, as when the owner is deleted between the two."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    async def async_get_cache(self, key: AuthObject, *, local_only: bool = False, model_type: object = None) -> object:
        self.reads += 1
        if self.reads > 1:
            return None
        return await super().async_get_cache(key, local_only=local_only, model_type=model_type)


async def test_a_token_whose_owner_vanishes_while_the_request_authenticates_is_refused(
    auth_host: HostFactory, rust_auth_stores: RustAuthStores
) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, *ALL_ACTIONS)
    request: Final = _request("GET", "/v1/models")
    cache: Final = _CacheThatForgetsAfterOneRead()
    cache.set_cache(AuthObject.user(owner.user_id), owner, model_type=LiteLLM_UserTable)
    host: Final = replace(_host(auth_host, database, request), user_api_key_cache=cache)
    refused: Final = await _refusal(secret, request, host)
    assert (refused.code, refused.message) == (
        "401",
        f"Authentication Error, User={owner.user_id} who owns this personal access token no longer exists.",
    )
    assert not hasattr(request.state, "authv2")


async def test_a_store_that_cannot_answer_leaves_the_token_to_the_virtual_key_path_and_caches_nothing(
    auth_host: HostFactory,
) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, "models.read")
    request: Final = _request("GET", "/v1/models")
    host: Final = _host(auth_host, database, request, owner)
    database.table.failure = ConnectionError("the database is down")
    assert await authenticate_request(secret, request, host) is None
    database.table.failure = None
    assert await authenticate_request(secret, request, host) is not None


async def test_a_proxy_without_a_database_leaves_every_token_to_the_virtual_key_path(auth_host: HostFactory) -> None:
    request: Final = _request("GET", "/v1/models")
    assert await authenticate_request(mint(), request, _host(auth_host, None, request)) is None


async def _evicted_here(token_hash: str) -> None:
    await evict(token_hash)


async def _evicted_by_another_worker(token_hash: str) -> None:
    PythonCaches(evicted=(TOKEN_CACHE,), on_eviction=(void_fill,)).apply(cache_key(token_hash), None, None)


@pytest.mark.parametrize("evicted", [_evicted_here, _evicted_by_another_worker], ids=["here", "by_another_worker"])
@pytest.mark.parametrize("stored", [True, False], ids=["a_stored_token", "an_unknown_token"])
async def test_a_lookup_that_read_the_store_before_its_token_was_evicted_caches_nothing(
    auth_host: HostFactory, evicted: Callable[[str], Awaitable[None]], stored: bool
) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, "models.read") if stored else mint()
    request: Final = _request("GET", "/v1/models")
    host: Final = _host(auth_host, database, request, owner)
    database.table.hold_answers()
    racing: Final = asyncio.create_task(authenticate_request(secret, request, host))
    await database.table.answer_read.wait()
    await database.table.delete({"token_hash": hash_token(secret)})
    await evicted(hash_token(secret))
    database.table.answers_released.set()
    assert (await racing is not None) is stored
    assert await authenticate_request(secret, request, host) is None
    assert database.table.finds == 2


GATEWAY_MCP: Final[Mapping[str, object]] = {
    "type": "mcp",
    "server_label": "litellm",
    "server_url": "litellm_proxy",
    "require_approval": "never",
}
FUNCTION_TOOL: Final[Mapping[str, object]] = {
    "type": "function",
    "function": {"name": "look_up", "parameters": {"type": "object", "properties": {"type": {"const": "mcp"}}}},
}


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/responses", {"tools": [GATEWAY_MCP]}),
        ("/v1/chat/completions", {"tools": [GATEWAY_MCP]}),
        ("/v1/messages", {"tools": [GATEWAY_MCP]}),
        ("/v1/completions", {"tools": [GATEWAY_MCP]}),
        ("/v1/responses", {"tools": [{"type": "mcp", "server_label": "one", "server_url": "litellm_proxy/mcp/one"}]}),
        ("/v1/responses", {"tools": ["not a tool", FUNCTION_TOOL, GATEWAY_MCP]}),
        ("/v1/responses", {"tools": [{"type": "namespace", "name": "kit", "tools": [GATEWAY_MCP]}]}),
        ("/v1/responses", {"input": [{"type": "additional_tools", "tools": [GATEWAY_MCP]}, {"role": "user"}]}),
        (
            "/v1/responses",
            {"input": [{"type": "tool_search_output", "execution": "client", "call_id": "c1", "tools": [GATEWAY_MCP]}]},
        ),
        ("/v1/messages", {"mcp_servers": [{"type": "url", "url": "litellm_proxy", "name": "litellm"}]}),
    ],
    ids=[
        "responses_tools",
        "chat_tools",
        "messages_tools",
        "completions_tools",
        "one_gateway_server",
        "after_other_tools",
        "inside_a_namespace",
        "an_additional_tools_input_item",
        "a_tool_search_output_input_item",
        "anthropic_mcp_servers",
    ],
)
async def test_a_token_cannot_have_the_gateway_run_mcp_tools_wherever_the_request_names_them(
    auth_host: HostFactory, path: str, body: Mapping[str, object]
) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, *ALL_ACTIONS)
    request: Final = _request("POST", path)
    denied: Final = await _refusal(
        secret, request, _host(auth_host, database, request, owner, body={"model": "a-model", **body})
    )
    assert (denied.code, denied.type, denied.param, denied.message) == (
        "403",
        "auth_error",
        None,
        "Personal access tokens cannot have the gateway run MCP tools",
    )
    assert not is_authentication_failure(denied)
    assert not hasattr(request.state, "authv2")


@pytest.mark.parametrize(
    "body",
    [
        {"tools": [FUNCTION_TOOL]},
        {"tools": [{"type": "mcp", "server_label": "theirs", "server_url": "https://mcp.example.com/mcp/tools"}]},
        {"tools": [{"type": "web_search_preview"}]},
        {"tools": []},
        {"tools": "litellm_proxy"},
        {"mcp_servers": [{"type": "url", "url": "https://mcp.example.com/sse", "name": "theirs"}]},
        {"messages": [{"role": "user", "content": '{"type": "mcp", "server_url": "litellm_proxy"}'}]},
        {},
    ],
    ids=[
        "a_function_tool",
        "an_mcp_server_the_gateway_does_not_serve",
        "a_provider_tool",
        "no_tools",
        "tools_that_are_not_a_list",
        "anthropic_mcp_servers_elsewhere",
        "a_message_that_only_quotes_a_gateway_tool",
        "no_tools_field",
    ],
)
async def test_a_token_keeps_the_tools_its_provider_runs(auth_host: HostFactory, body: Mapping[str, object]) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, *ALL_ACTIONS)
    request: Final = _request("POST", "/v1/responses")
    host: Final = _host(auth_host, database, request, owner, body={"model": "a-model", **body})
    assert isinstance(await authenticate_request(secret, request, host), UserAPIKeyAuth)


async def test_a_token_is_refused_for_its_owners_spent_model_budget_and_served_for_another_model(
    auth_host: HostFactory,
) -> None:
    owner: Final = LiteLLM_UserTable(
        user_id=_owner_id(), model_max_budget={"spent-model": {"budget_limit": 0.0, "time_period": "1d"}}
    )
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, *ALL_ACTIONS)
    request: Final = _request("POST", "/v1/chat/completions")
    with pytest.raises(litellm.BudgetExceededError) as exceeded:
        await authenticate_request(
            secret, request, _host(auth_host, database, request, owner, body={"model": "spent-model"})
        )
    assert exceeded.value.message == f"LiteLLM User: {owner.user_id}, exceeded budget for model=spent-model"
    assert not hasattr(request.state, "authv2")
    other: Final = _request("POST", "/v1/chat/completions")
    served: Final = await authenticate_request(
        secret, other, _host(auth_host, database, other, owner, body={"model": "another-model"})
    )
    assert isinstance(served, UserAPIKeyAuth)
    listing: Final = _request("GET", "/v1/models")
    assert isinstance(
        await authenticate_request(secret, listing, _host(auth_host, database, listing, owner)), UserAPIKeyAuth
    )


async def test_a_token_carries_the_limits_and_region_of_the_end_user_its_request_names(auth_host: HostFactory) -> None:
    owner: Final = LiteLLM_UserTable(user_id=_owner_id())
    customer: Final = f"customer-{uuid.uuid4().hex}"
    database: Final = TokenDatabase()
    secret: Final = await _stored_token(database, owner.user_id, *ALL_ACTIONS)
    request: Final = _request("POST", "/v1/chat/completions")
    host: Final = _host(auth_host, database, request, owner, body={"model": "a-model", "user": customer})
    host.user_api_key_cache.set_cache(
        AuthObject.end_user(customer),
        LiteLLM_EndUserTable(
            user_id=customer,
            blocked=False,
            allowed_model_region="eu",
            litellm_budget_table=LiteLLM_BudgetTable(rpm_limit=3, tpm_limit=700, max_budget=1.5),
        ),
        model_type=LiteLLM_EndUserTable,
    )
    caller: Final = await authenticate_request(secret, request, host)
    assert isinstance(caller, UserAPIKeyAuth)
    assert (
        caller.end_user_id,
        caller.end_user_rpm_limit,
        caller.end_user_tpm_limit,
        caller.end_user_max_budget,
        caller.allowed_model_region,
    ) == (customer, 3, 700, 1.5, "eu")
    unnamed: Final = _request("POST", "/v1/chat/completions")
    plain: Final = await authenticate_request(
        secret, unnamed, _host(auth_host, database, unnamed, owner, body={"model": "a-model"})
    )
    assert isinstance(plain, UserAPIKeyAuth)
    assert (plain.end_user_id, plain.end_user_rpm_limit, plain.allowed_model_region) == (None, None, None)
