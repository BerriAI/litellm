from typing import Final

import pytest

from litellm.proxy._types import LitellmUserRoles, ProxyException
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy.auth.key_scope import (
    check_allowed_scope_change,
    enforce_key_scope,
    is_personal_model_route,
    owner_with_scope_permissions,
    personal_scope_denial,
    with_scope_permissions,
)
from litellm.proxy.utils import hash_token
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

OWN_TOKEN = hash_token("sk-own")


def _key(allowed_scope: str | None = None, is_session_token: bool = False) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        token=OWN_TOKEN, user_id="owner", allowed_scope=allowed_scope, is_session_token=is_session_token
    )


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
        ("GET", "/model/info"),
        ("GET", "/v1/model/info"),
        ("GET", "/model_group/info"),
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
        ("POST", "/model/new"),
        ("POST", "/model/info"),
        ("GET", "/v2/model/info"),
        ("GET", "/model_group/info/extra"),
        (None, "/v1/realtime"),
    ],
)
def test_other_llm_api_routes_are_not_personal_model_routes(method: str | None, route: str):
    assert is_personal_model_route(route, method) is False


@pytest.mark.parametrize(
    "route",
    [
        "/openai/deployments/gpt-4o/chat/completions",
        "/openai/deployments/gpt-4o/completions",
        "/openai/deployments/gpt-4o/embeddings",
        "/engines/gpt-4o/chat/completions",
        "/engines/gpt-4o/completions",
        "/engines/gpt-4o/embeddings",
    ],
)
def test_deployment_and_engine_aliases_of_a_model_call_are_personal_model_routes(route: str):
    assert is_personal_model_route(route, "POST") is True
    assert is_personal_model_route(route, "GET") is False


@pytest.mark.parametrize(
    "route",
    [
        "/cursor/chat/completions",
        "/openai/v1/responses",
        "/engines/gpt-4o/responses",
        "/openai/deployments/gpt-4o/extra/chat/completions",
        "/openai/deployments/gpt-4o/images/generations",
        "/anthropic/v1/messages",
        "/claude_code_gateway/v1/messages",
        "/v1/skills",
    ],
)
def test_other_routes_that_end_like_a_model_call_are_not_personal_model_routes(route: str):
    assert is_personal_model_route(route, "POST") is False


@pytest.mark.parametrize(
    ("method", "route", "query"),
    [
        ("POST", "/v1/chat/completions", {}),
        ("GET", "/key/info", {}),
        ("GET", "/key/info", {"key": ""}),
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
        ("GET", "/key/info", {"key": " "}),
        ("POST", "/key/info", {}),
        ("POST", "/key/info", {"key": ""}),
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
    ownerless: Final = UserAPIKeyAuth(token=OWN_TOKEN)
    assert personal_scope_denial("/user/daily/activity", "GET", {}, ownerless) is not None


@pytest.mark.parametrize(
    ("method", "route", "query"),
    [
        ("POST", "/v1/chat/completions", b""),
        ("POST", "/openai/deployments/gpt-4o/chat/completions", b""),
        ("GET", "/v1/models", b""),
        ("GET", "/key/info", b""),
        ("GET", "/key/info", b"key="),
        ("GET", "/key/info", b"key=sk-own"),
        ("GET", "/user/daily/activity", b"user_id=owner"),
    ],
)
def test_personal_key_is_served_on_the_routes_its_scope_covers(method: str, route: str, query: bytes):
    key: Final = _key(allowed_scope="personal")
    assert enforce_key_scope(key, route, method, query, False) is key


@pytest.mark.parametrize(
    ("method", "route", "query"),
    [
        ("GET", "/user/list", b""),
        ("POST", "/v1/rerank", b""),
        ("POST", "/key/generate", b""),
        ("GET", "/key/info", b"key=sk-sibling"),
        ("GET", "/user/daily/activity", b"user_id=someone-else"),
    ],
)
def test_personal_key_is_refused_outside_its_scope_and_an_unscoped_key_is_not(method: str, route: str, query: bytes):
    unscoped: Final = _key()
    assert enforce_key_scope(unscoped, route, method, query, False) is unscoped
    with pytest.raises(ProxyException) as denied:
        enforce_key_scope(_key(allowed_scope="personal"), route, method, query, False)
    assert (denied.value.code, denied.value.param) == ("403", "allowed_scope")


@pytest.mark.parametrize(("method", "route"), [("GET", "/key/info"), ("GET", "/v1/models"), ("POST", "/v1/messages")])
def test_personal_key_cannot_impersonate_even_on_routes_it_may_call(method: str, route: str):
    unscoped: Final = _key()
    assert enforce_key_scope(unscoped, route, method, b"", True) is unscoped
    with pytest.raises(ProxyException) as denied:
        enforce_key_scope(_key(allowed_scope="personal"), route, method, b"", True)
    assert (denied.value.code, denied.value.param) == ("403", "allowed_scope")


@pytest.mark.parametrize(("method", "route"), [("GET", "/key/info"), ("POST", "/v1/chat/completions")])
def test_scope_this_proxy_does_not_know_is_refused_on_every_route(method: str, route: str):
    with pytest.raises(ProxyException) as denied:
        enforce_key_scope(_key(allowed_scope="from-a-newer-version"), route, method, b"", False)
    assert (denied.value.code, denied.value.param) == ("403", "allowed_scope")


def _owned(role: LitellmUserRoles, allowed_scope: str | None, is_session_token: bool = False) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        token=OWN_TOKEN,
        user_id="owner",
        team_id="owner-team",
        key_alias="owner-key",
        user_role=role,
        allowed_scope=allowed_scope,
        is_session_token=is_session_token,
    )


@pytest.mark.parametrize(
    "role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.ORG_ADMIN]
)
@pytest.mark.parametrize("allowed_scope", ["personal", "unknown"])
def test_scoped_key_of_an_admin_owner_acts_as_an_internal_user_and_stays_the_owners(
    role: LitellmUserRoles, allowed_scope: str
) -> None:
    key: Final = _owned(role, allowed_scope)
    acting: Final = with_scope_permissions(key)
    assert acting.model_dump(exclude={"user_role"}) == key.model_dump(exclude={"user_role"})
    assert (acting.user_role, key.user_role) == (LitellmUserRoles.INTERNAL_USER, role)


@pytest.mark.parametrize(
    "key",
    [
        *(_owned(role, None) for role in LitellmUserRoles),
        _owned(LitellmUserRoles.INTERNAL_USER, "personal"),
        _owned(LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, "personal"),
        _owned(LitellmUserRoles.PROXY_ADMIN, "personal", is_session_token=True),
    ],
)
def test_unscoped_keys_and_owners_below_admin_keep_their_role(key: UserAPIKeyAuth) -> None:
    assert with_scope_permissions(key) is key


@pytest.mark.parametrize(
    "role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.ORG_ADMIN]
)
def test_owner_row_of_a_scoped_key_is_checked_as_an_internal_user_with_its_own_grants(
    role: LitellmUserRoles,
) -> None:
    owner: Final = LiteLLM_UserTable(
        user_id="owner",
        user_role=role.value,
        teams=["owner-team"],
        models=["owner-model"],
        max_budget=5.0,
        spend=2.0,
        object_permission_id="owner-permission",
    )
    checked: Final = owner_with_scope_permissions(_owned(role, "personal"), owner)
    assert checked is not None
    assert checked.model_dump(exclude={"user_role"}) == owner.model_dump(exclude={"user_role"})
    assert (checked.user_role, owner.user_role) == ("internal_user", role.value)
    assert owner_with_scope_permissions(_owned(role, None), owner) is owner
    assert owner_with_scope_permissions(_owned(role, "personal"), None) is None


def test_session_token_is_not_held_to_a_key_scope():
    session: Final = _key(allowed_scope="personal", is_session_token=True)
    assert enforce_key_scope(session, "/user/list", "GET", b"", False) is session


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
    check_allowed_scope_change(ADMIN, True, scope, "owner", {})
    with pytest.raises(ProxyException) as denied:
        check_allowed_scope_change(caller, True, scope, "owner", {})
    assert denied.value.code == "403"


@pytest.mark.parametrize(
    ("user_id", "metadata"),
    [(None, {}), ("", {}), ("owner", {"service_account_id": "svc"}), (None, {"service_account_id": "svc"})],
)
def test_scope_needs_a_user_owned_key(user_id: str | None, metadata: dict[str, object]):
    with pytest.raises(ProxyException) as refused:
        check_allowed_scope_change(ADMIN, True, "personal", user_id, metadata)
    assert refused.value.code == "400"


def test_member_updating_a_personal_key_must_preserve_its_owner():
    member: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)
    check_allowed_scope_change(member, False, None, None, {})
    check_allowed_scope_change(member, False, "personal", "owner", {})
    with pytest.raises(ProxyException) as refused:
        check_allowed_scope_change(member, False, "personal", None, {})
    assert refused.value.code == "400"
