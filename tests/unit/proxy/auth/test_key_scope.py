from collections.abc import Awaitable, Callable

import pytest

from litellm.proxy._types import LitellmUserRoles, ProxyException
from litellm.proxy.auth.key_scope import (
    check_allowed_scope_change,
    enforce_key_scope,
    is_personal_model_route,
    personal_scope_denial,
)
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.utils import hash_token
from litellm.repositories.rust_database import NoDatabaseConnected
from litellm.repositories.verification_token_repository import StoredKeyScope
from litellm.rust_bridge._rust import RustDatabaseFailure
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

OWN_TOKEN = hash_token("sk-own")


def _key(allowed_scope: str | None = None, is_session_token: bool = False) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        token=OWN_TOKEN, user_id="owner", allowed_scope=allowed_scope, is_session_token=is_session_token
    )


class _StoredScope:
    def __init__(self, scope: str | None, user_id: str | None = "owner") -> None:
        self.row: StoredKeyScope | None = StoredKeyScope(user_id=user_id, allowed_scope=scope)
        self.reads: list[str] = []

    async def __call__(self, hashed_token: str) -> StoredKeyScope | None:
        self.reads.append(hashed_token)
        return self.row


async def _no_row(hashed_token: str) -> StoredKeyScope | None:
    return None


async def _database_is_down(hashed_token: str) -> StoredKeyScope | None:
    raise RustDatabaseFailure("connection refused")


async def _no_database_is_open(hashed_token: str) -> StoredKeyScope | None:
    raise NoDatabaseConnected()


async def _database_is_stalled(hashed_token: str) -> StoredKeyScope | None:
    raise DBLookupDeadlineExceeded("key_scope", 1.0)


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("POST", "/v1/chat/completions"),
        ("POST", "/chat/completions"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/messages/count_tokens"),
        ("POST", "/v1/embeddings"),
        ("GET", "/v1/models"),
        ("GET", "/models"),
        ("GET", "/v1/models/gpt-4o"),
        ("GET", "/models/gpt-4o"),
    ],
)
def test_model_invocation_and_discovery_are_personal_model_routes(method: str, route: str):
    assert is_personal_model_route(route, method) is True


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("GET", "/v1/chat/completions"),
        ("POST", "/v1/models"),
        ("POST", "/models/gemini-pro:generateContent"),
        ("DELETE", "/v1/models/gpt-4o"),
        ("GET", "/model/info"),
        ("GET", "/v1/model/info"),
        ("GET", "/v1/models/gpt-4o/versions"),
        ("GET", "/models/team/gpt-4o"),
        ("GET", "/v1/models/"),
        ("POST", "/mcp/"),
        ("POST", "/mcp/tools/call"),
        ("POST", "/v1/mcp/server"),
        ("POST", "/guardrails/apply_guardrail"),
        ("POST", "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/m:generateContent"),
        ("POST", "/v1/files"),
        ("POST", "/v1/batches"),
        ("POST", "/v1/vector_stores"),
        ("POST", "/a2a/agent-1"),
        ("GET", "/model_group/info"),
        ("POST", "/model/new"),
        (None, "/v1/realtime"),
    ],
)
def test_other_llm_api_routes_are_not_personal_model_routes(method: str | None, route: str):
    assert is_personal_model_route(route, method) is False


@pytest.mark.parametrize(
    ("method", "route", "query"),
    [
        ("POST", "/v1/chat/completions", {}),
        ("GET", "/key/info", {}),
        ("GET", "/key/info", {"key": "sk-own"}),
        ("GET", "/key/info", {"key": OWN_TOKEN}),
        ("GET", "/user/daily/activity", {}),
        ("GET", "/user/daily/activity", {"user_id": "owner"}),
    ],
)
def test_personal_key_may_call_models_and_read_itself(method: str, route: str, query: dict[str, str]):
    assert personal_scope_denial(route, method, query, _key()) is None


@pytest.mark.parametrize(
    ("method", "route", "query"),
    [
        ("GET", "/key/info", {"key": hash_token("sk-sibling")}),
        ("GET", "/key/info", {"key": "sk-sibling"}),
        ("POST", "/key/info", {}),
        ("GET", "/user/daily/activity", {"user_id": "someone-else"}),
        ("GET", "/user/daily/activity/aggregated", {}),
        ("POST", "/key/generate", {}),
        ("POST", "/key/update", {}),
        ("GET", "/user/list", {}),
        ("POST", "/mcp/", {}),
    ],
)
def test_personal_key_is_denied_everything_else(method: str, route: str, query: dict[str, str]):
    assert personal_scope_denial(route, method, query, _key()) is not None


def test_personal_key_without_an_owner_reads_no_daily_activity():
    ownerless = UserAPIKeyAuth(token=OWN_TOKEN)
    assert personal_scope_denial("/user/daily/activity", "GET", {}, ownerless) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("cached_scope", [None, "personal"])
async def test_model_call_is_served_from_the_cached_key_without_a_scope_read(cached_scope: str | None):
    stored = _StoredScope("personal")
    key = _key(allowed_scope=cached_scope)
    assert await enforce_key_scope(key, "/v1/chat/completions", "POST", b"", False, stored) is key
    assert stored.reads == []


@pytest.mark.asyncio
async def test_key_capped_after_it_was_cached_is_denied_management_routes():
    stored = _StoredScope("personal")
    with pytest.raises(ProxyException) as denied:
        await enforce_key_scope(_key(allowed_scope=None), "/user/list", "GET", b"", False, stored)
    assert (denied.value.code, denied.value.param) == ("403", "allowed_scope")
    assert stored.reads == [OWN_TOKEN]


@pytest.mark.asyncio
async def test_key_uncapped_after_it_was_cached_regains_management_routes():
    allowed = await enforce_key_scope(
        _key(allowed_scope="personal"), "/user/list", "GET", b"", False, _StoredScope(None)
    )
    assert allowed.allowed_scope is None


@pytest.mark.asyncio
async def test_self_read_carries_the_stored_scope_to_the_handler():
    allowed = await enforce_key_scope(
        _key(allowed_scope=None), "/user/daily/activity", "GET", b"", False, _StoredScope("personal")
    )
    assert allowed.allowed_scope == "personal"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/key/info", "/v1/models"])
async def test_personal_key_cannot_impersonate_even_on_routes_it_may_call(route: str):
    with pytest.raises(ProxyException) as denied:
        await enforce_key_scope(_key(), route, "GET", b"", True, _StoredScope("personal"))
    assert denied.value.code == "403"


@pytest.mark.asyncio
async def test_uncapped_key_may_still_impersonate():
    key = _key()
    assert await enforce_key_scope(key, "/key/info", "GET", b"", True, _StoredScope(None)) is key


@pytest.mark.asyncio
async def test_scope_this_proxy_does_not_know_is_denied_outside_model_routes():
    with pytest.raises(ProxyException) as denied:
        await enforce_key_scope(_key(), "/key/info", "GET", b"", False, _StoredScope("from-a-newer-version"))
    assert denied.value.code == "403"


@pytest.mark.asyncio
@pytest.mark.parametrize("cached_scope", [None, "personal"])
async def test_key_whose_stored_row_is_gone_is_denied_rather_than_read_as_uncapped(cached_scope: str | None):
    with pytest.raises(ProxyException) as denied:
        await enforce_key_scope(_key(allowed_scope=cached_scope), "/user/list", "GET", b"", False, _no_row)
    assert (denied.value.code, denied.value.param) == ("403", "allowed_scope")


@pytest.mark.asyncio
@pytest.mark.parametrize("read", [_database_is_down, _database_is_stalled, _no_database_is_open])
@pytest.mark.parametrize("cached_scope", [None, "personal"])
async def test_scope_read_failure_is_a_refusal_the_db_unavailable_fallback_does_not_answer(
    read: Callable[[str], Awaitable[StoredKeyScope | None]], cached_scope: str | None
):
    with pytest.raises(ProxyException) as refused:
        await enforce_key_scope(_key(allowed_scope=cached_scope), "/user/list", "GET", b"", False, read)
    assert (refused.value.code, refused.value.param) == ("503", "allowed_scope")
    assert PrismaDBExceptionHandler.is_database_connection_error(refused.value) is False
    assert refused.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/user/daily/activity", "/key/info"])
async def test_personal_key_cached_under_a_previous_owner_reads_nothing_until_it_is_refreshed(route: str):
    with pytest.raises(ProxyException) as denied:
        await enforce_key_scope(_key(), route, "GET", b"", False, _StoredScope("personal", user_id="new-owner"))
    assert denied.value.code == "403"


@pytest.mark.asyncio
async def test_uncapped_key_is_not_denied_for_an_owner_change():
    key = _key()
    assert await enforce_key_scope(key, "/user/list", "GET", b"", False, _StoredScope(None, user_id="new-owner")) is key


@pytest.mark.asyncio
async def test_session_token_is_not_a_stored_key_and_reads_no_scope():
    stored = _StoredScope("personal")
    session = _key(is_session_token=True)
    assert await enforce_key_scope(session, "/user/list", "GET", b"", False, stored) is session
    assert stored.reads == []


ADMIN = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.mark.parametrize(
    "caller",
    [
        UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
        UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER),
        UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, allowed_scope="personal"),
        UserAPIKeyAuth(),
    ],
)
@pytest.mark.parametrize("scope", ["personal", None])
def test_only_an_uncapped_proxy_admin_sets_or_clears_scope(caller: UserAPIKeyAuth, scope: str | None):
    with pytest.raises(ProxyException) as denied:
        check_allowed_scope_change(caller, True, scope, "owner", {})
    assert denied.value.code == "403"


@pytest.mark.parametrize("scope", ["personal", None])
def test_uncapped_proxy_admin_sets_and_clears_scope_on_a_user_key(scope: str | None):
    check_allowed_scope_change(ADMIN, True, scope, "owner", {})


@pytest.mark.parametrize(
    ("user_id", "metadata"),
    [(None, {}), ("", {}), ("owner", {"service_account_id": "svc"}), (None, {"service_account_id": "svc"})],
)
def test_scope_needs_a_user_owned_key(user_id: str | None, metadata: dict[str, object]):
    with pytest.raises(ProxyException) as refused:
        check_allowed_scope_change(ADMIN, True, "personal", user_id, metadata)
    assert refused.value.code == "400"


def test_update_that_orphans_an_already_scoped_key_is_refused_for_any_caller():
    with pytest.raises(ProxyException) as refused:
        check_allowed_scope_change(
            UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER), False, "personal", None, {}
        )
    assert refused.value.code == "400"


def test_update_that_leaves_scope_alone_needs_no_admin():
    check_allowed_scope_change(UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER), False, "personal", "owner", {})
    check_allowed_scope_change(UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER), False, None, None, {})
