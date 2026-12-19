from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

import litellm
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy import proxy_server
from litellm.proxy._types import GenerateKeyRequest, LitellmUserRoles, UserAPIKeyAuth, hash_token
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.auth.v2.authentication import Authenticated, OwnerGone, authenticate
from litellm.proxy.auth.v2.grants import Grant, GrantAction, UserTarget
from litellm.proxy.auth.v2.token import PREFIX
from litellm.proxy.deps.database import get_database
from litellm.proxy.list_api.common import ManagementProblem, problem_response
from litellm.proxy.management_endpoints.management_v1.personal_access_tokens import (
    get_now,
    get_personal_access_tokens,
    get_stored_owners,
    router,
)
from litellm.repositories.personal_access_token_repository import PersonalAccessTokenRepository
from litellm.types.proxy.management_endpoints.key_management_endpoints import CustomKeyPolicyRequest
from litellm.types.proxy.management_endpoints.ui_sso import LiteLLM_UpperboundKeyGenerateParams
from tests.unit.repositories.personal_access_token_table import FIRST_CREATED_AT, TokenDatabase

TOKENS: Final = "/management/v1/personal_access_tokens"
ALL_SCOPES: Final = ["inference.invoke", "models.read", "usage.read"]
ALICE: Final = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
BOB: Final = UserAPIKeyAuth(user_id="bob", user_role=LitellmUserRoles.INTERNAL_USER)
ADMIN: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
USERLESS: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)
ROWLESS: Final = UserAPIKeyAuth(user_id="a user id no user row holds", user_role=LitellmUserRoles.INTERNAL_USER)
USER_CREATED_AT: Final = datetime(2025, 3, 1, 9, 30, tzinfo=timezone.utc)
NOW: Final = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
USER_ROWS: Final = MappingProxyType(
    {
        caller.user_id: LiteLLM_UserTable(user_id=caller.user_id, created_at=USER_CREATED_AT)
        for caller in (ALICE, BOB, ADMIN)
        if caller.user_id is not None
    }
)


async def _stored_owner(user_id: str) -> LiteLLM_UserTable | None:
    return USER_ROWS.get(user_id)


def _app(caller: UserAPIKeyAuth) -> FastAPI:
    app: Final = FastAPI()
    app.add_exception_handler(ManagementProblem, lambda request, error: problem_response(error.problem))
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller
    return app


def _client(caller: UserAPIKeyAuth, database: TokenDatabase) -> TestClient:
    app: Final = _app(caller)
    app.dependency_overrides[get_personal_access_tokens] = lambda: PersonalAccessTokenRepository(
        database, use_writer=True
    )
    app.dependency_overrides[get_stored_owners] = lambda: _stored_owner
    app.dependency_overrides[get_now] = lambda: NOW
    return TestClient(app)


def _expiry(response: Response) -> datetime:
    assert response.status_code == 201, response.text
    return datetime.fromisoformat(response.json()["expires_at"])


def _created(database: TokenDatabase, caller: UserAPIKeyAuth, name: str) -> Mapping[str, object]:
    response: Final = _client(caller, database).post(TOKENS, json={"name": name, "scopes": ALL_SCOPES})
    assert response.status_code == 201, response.text
    return response.json()


def test_creating_a_token_returns_the_secret_once_and_stores_only_its_hash_with_grants_on_the_caller() -> None:
    database: Final = TokenDatabase()
    response: Final = _client(ALICE, database).post(
        TOKENS, json={"name": "laptop", "scopes": ["models.read", "inference.invoke"]}
    )
    assert response.status_code == 201, response.text
    secret: Final = response.json()["token"]
    assert secret.startswith(PREFIX)
    (stored,) = database.table.records
    assert {name: value for name, value in response.json().items() if name != "token"} == {
        "token_id": stored.token_id,
        "name": "laptop",
        "grants": [
            {"action": "models.read", "target": {"user_id": "alice"}},
            {"action": "inference.invoke", "target": {"user_id": "alice"}},
        ],
        "expires_at": None,
        "created_at": FIRST_CREATED_AT.isoformat().replace("+00:00", "Z"),
    }
    assert (stored.token_hash, stored.user_id, stored.name, stored.owner_created_at) == (
        hash_token(secret),
        "alice",
        "laptop",
        USER_CREATED_AT,
    )
    assert secret not in repr(vars(stored))
    assert "owner_created_at" not in response.json()


async def test_a_created_token_authenticates_as_its_creator_until_a_user_is_created_again_with_that_id() -> None:
    database: Final = TokenDatabase()
    secret: Final = _created(database, ALICE, "laptop")["token"]
    tokens: Final = PersonalAccessTokenRepository(database, use_writer=True).find_by_hash
    now: Final = datetime(2026, 6, 1, tzinfo=timezone.utc)

    async def created_again(user_id: str) -> LiteLLM_UserTable | None:
        return LiteLLM_UserTable(user_id=user_id, created_at=USER_CREATED_AT + timedelta(days=1))

    outcome: Final = await authenticate(secret, tokens=tokens, owners=_stored_owner, now=now)
    assert isinstance(outcome, Authenticated)
    assert outcome.user_id == "alice"
    assert outcome.grants == tuple(Grant(action=action, target=UserTarget(user_id="alice")) for action in GrantAction)
    assert await authenticate(secret, tokens=tokens, owners=created_again, now=now) == OwnerGone(user_id="alice")


@pytest.mark.parametrize(
    "body",
    [
        {"scopes": ALL_SCOPES},
        {"name": "", "scopes": ALL_SCOPES},
        {"name": "n" * 256, "scopes": ALL_SCOPES},
        {"name": "laptop"},
        {"name": "laptop", "scopes": []},
        {"name": "laptop", "scopes": ["models.read", "models.read"]},
        {"name": "laptop", "scopes": ["keys.write"]},
        {"name": "laptop", "scopes": ALL_SCOPES, "duration": "soon"},
        {"name": "laptop", "scopes": ALL_SCOPES, "duration": "0s"},
        {"name": "laptop", "scopes": ALL_SCOPES, "duration": "-1"},
        {"name": "laptop", "scopes": ALL_SCOPES, "user_id": "bob"},
    ],
    ids=[
        "no_name",
        "blank_name",
        "name_over_255_characters",
        "no_scopes",
        "empty_scopes",
        "repeated_scope",
        "unknown_scope",
        "unparseable_duration",
        "zero_duration",
        "never_expires_sentinel",
        "another_users_id",
    ],
)
def test_a_malformed_create_request_is_rejected_and_stores_nothing(body: Mapping[str, object]) -> None:
    database: Final = TokenDatabase()
    assert _client(ALICE, database).post(TOKENS, json=dict(body)).status_code == 422
    assert database.table.records == ()


def test_a_credential_bound_to_no_user_cannot_create_or_list_tokens() -> None:
    database: Final = TokenDatabase()
    client: Final = _client(USERLESS, database)
    created: Final = client.post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert (created.status_code, created.json()["type"]) == (400, "urn:litellm:error:caller-has-no-user")
    assert client.get(TOKENS).status_code == 400
    assert database.table.records == ()


def test_a_caller_whose_user_has_no_row_cannot_create_a_token() -> None:
    database: Final = TokenDatabase()
    refused: Final = _client(ROWLESS, database).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert (refused.status_code, refused.json()["type"]) == (400, "urn:litellm:error:caller-user-not-found")
    assert database.table.records == ()


def _problem(response: Response) -> tuple[int, str, str, str]:
    return (
        response.status_code,
        response.headers["content-type"],
        response.json()["type"],
        response.json()["detail"],
    )


def _refused_by_the_key_policy(status: int, detail: str) -> tuple[int, str, str, str]:
    return (status, "application/problem+json", "urn:litellm:error:key-policy-refusal", detail)


@pytest.mark.parametrize(
    ("defaults", "caps", "named"),
    [
        ({"max_budget": 0.25}, None, "max_budget"),
        (None, LiteLLM_UpperboundKeyGenerateParams(max_budget=0.5, rpm_limit=3), "max_budget, rpm_limit"),
        ({"team_id": "team-1"}, None, "team_id"),
        ({"models": ["gpt-x"]}, None, "models"),
        ({"allowed_routes": ["llm_api_routes"]}, None, "allowed_routes"),
        ({"object_permission": {"vector_stores": ["store-1"]}}, None, "object_permission"),
    ],
    ids=[
        "default_budget",
        "capped_budget_and_rate",
        "default_team",
        "default_models",
        "default_routes",
        "default_grants",
    ],
)
def test_a_proxy_whose_keys_must_carry_a_setting_a_token_cannot_refuses_to_create_one(
    monkeypatch: pytest.MonkeyPatch,
    defaults: Mapping[str, object] | None,
    caps: LiteLLM_UpperboundKeyGenerateParams | None,
    named: str,
) -> None:
    monkeypatch.setattr(litellm, "default_key_generate_params", defaults)
    monkeypatch.setattr(litellm, "upperbound_key_generate_params", caps)
    database: Final = TokenDatabase()
    refused: Final = _client(ALICE, database).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert _problem(refused) == (
        400,
        "application/problem+json",
        "urn:litellm:error:key-limits-not-supported",
        f"A key this credential creates would carry limits a personal access token cannot carry: {named}.",
    )
    assert database.table.records == ()


def test_a_default_key_duration_bounds_a_token_that_asks_for_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "default_key_generate_params", {"duration": "2h"})
    created: Final = _client(ALICE, TokenDatabase()).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert _expiry(created) == NOW + timedelta(hours=2)


def test_the_personal_key_policy_decides_who_may_create_a_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm, "key_generation_settings", {"personal_key_generation": {"allowed_user_roles": ["proxy_admin"]}}
    )
    database: Final = TokenDatabase()
    refused: Final = _client(ALICE, database).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert _problem(refused) == _refused_by_the_key_policy(
        400,
        "Personal key creation has been restricted by admin. Allowed roles=['proxy_admin']. Your role=internal_user",
    )
    assert database.table.records == ()
    assert _client(ADMIN, database).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES}).status_code == 201


def test_a_policy_that_restricts_only_team_keys_leaves_token_creation_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm, "key_generation_settings", {"team_key_generation": {"allowed_team_member_roles": ["admin"]}}
    )
    assert (
        _client(ALICE, TokenDatabase()).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES}).status_code == 201
    )


def test_a_required_key_param_refuses_a_token_whose_request_does_not_send_it_whatever_a_default_would_fill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm, "key_generation_settings", {"personal_key_generation": {"required_params": ["key_alias", "duration"]}}
    )
    monkeypatch.setattr(litellm, "default_key_generate_params", {"duration": "30d"})
    database: Final = TokenDatabase()
    client: Final = _client(ALICE, database)
    unbounded: Final = client.post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert _problem(unbounded) == _refused_by_the_key_policy(400, "Required param duration not in data")
    assert database.table.records == ()
    bounded: Final = client.post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES, "duration": "30d"})
    assert bounded.status_code == 201, bounded.text
    monkeypatch.setattr(litellm, "key_generation_settings", {"personal_key_generation": {"required_params": ["tags"]}})
    untagged: Final = client.post(TOKENS, json={"name": "desktop", "scopes": ALL_SCOPES, "duration": "30d"})
    assert _problem(untagged) == _refused_by_the_key_policy(400, "Required param tags not in data")
    assert tuple(record.name for record in database.table.records) == ("laptop",)


class _OnlyAlicesOneHourKeys:
    def __init__(self) -> None:
        self.seen = ()

    async def decide(self, data: GenerateKeyRequest) -> Mapping[str, object]:
        self.seen = (*self.seen, (data.key_alias, data.duration))
        return {
            "decision": (data.user_id, data.duration) == ("alice", "1h"),
            "message": "Only alice's one hour keys may be created",
        }


def test_the_operators_key_generate_hook_decides_on_the_request_as_sent_before_key_defaults_and_caps_fill_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook: Final = _OnlyAlicesOneHourKeys()
    refusal: Final = _refused_by_the_key_policy(403, "Only alice's one hour keys may be created")
    monkeypatch.setattr(proxy_server, "user_custom_key_generate", hook.decide)
    monkeypatch.setattr(litellm, "default_key_generate_params", {"duration": "1h"})
    monkeypatch.setattr(litellm, "upperbound_key_generate_params", LiteLLM_UpperboundKeyGenerateParams(duration="1h"))
    database: Final = TokenDatabase()
    one_hour: Final = {"name": "laptop", "scopes": ALL_SCOPES, "duration": "1h"}
    assert _problem(_client(BOB, database).post(TOKENS, json=one_hour)) == refusal
    unsent: Final = _client(ALICE, database).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert _problem(unsent) == refusal
    assert hook.seen[-1][1] is None
    shorter: Final = {"name": "laptop", "scopes": ALL_SCOPES, "duration": "30m"}
    assert _client(ALICE, database).post(TOKENS, json=shorter).status_code == 403
    assert database.table.records == ()
    allowed: Final = _client(ALICE, database).post(TOKENS, json=one_hour)
    assert allowed.status_code == 201, allowed.text
    assert hook.seen[-1] == (f"pat-{allowed.json()['token_id']}", "1h")
    assert "laptop" not in tuple(alias for alias, _ in hook.seen)


class _NoKeyOutlivesAnHour:
    def __init__(self) -> None:
        self.asked = ()

    async def decide(self, request: CustomKeyPolicyRequest) -> Mapping[str, object]:
        self.asked = (*self.asked, request)
        expires: Final = request.effective_key.expires
        return {
            "decision": isinstance(expires, datetime) and expires <= NOW + timedelta(hours=1),
            "message": "No key may outlive an hour",
        }


def test_the_operators_key_policy_decides_on_the_personal_key_a_token_stands_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy: Final = _NoKeyOutlivesAnHour()
    monkeypatch.setattr(proxy_server, "user_custom_key_policy", policy.decide)
    database: Final = TokenDatabase()
    client: Final = _client(ALICE, database)
    for body in ({"name": "laptop", "scopes": ALL_SCOPES}, {"name": "laptop", "scopes": ALL_SCOPES, "duration": "2h"}):
        assert _problem(client.post(TOKENS, json=body)) == _refused_by_the_key_policy(403, "No key may outlive an hour")
    assert database.table.records == ()
    allowed: Final = client.post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES, "duration": "30m"})
    assert _expiry(allowed) == NOW + timedelta(minutes=30)
    asked: Final = policy.asked[-1]
    assert (asked.operation, asked.existing_key, asked.request.duration) == ("generate", None, "30m")
    assert (asked.effective_key.user_id, asked.effective_key.key_alias, asked.effective_key.expires) == (
        "alice",
        f"pat-{allowed.json()['token_id']}",
        NOW + timedelta(minutes=30),
    )


def test_a_key_that_hands_its_ip_allowlist_to_the_keys_it_creates_cannot_create_a_token() -> None:
    allowlisted: Final = UserAPIKeyAuth(
        user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER, allowed_ips=["192.0.2.0/24"]
    )
    database: Final = TokenDatabase()
    refused: Final = _client(allowlisted, database).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert _problem(refused) == (
        400,
        "application/problem+json",
        "urn:litellm:error:key-limits-not-supported",
        "A key this credential creates would carry limits a personal access token cannot carry: allowed_ips.",
    )
    assert database.table.records == ()


def test_an_admins_allowlisted_key_creates_a_token_since_the_keys_it_creates_inherit_no_allowlist() -> None:
    allowlisted: Final = UserAPIKeyAuth(
        user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN, allowed_ips=["192.0.2.0/24"]
    )
    database: Final = TokenDatabase()
    created: Final = _client(allowlisted, database).post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert created.status_code == 201, created.text
    assert len(database.table.records) == 1


def test_a_duration_over_the_key_cap_is_refused_in_the_endpoints_error_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "upperbound_key_generate_params", LiteLLM_UpperboundKeyGenerateParams(duration="1h"))
    over: Final = _client(ALICE, TokenDatabase()).post(
        TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES, "duration": "2h"}
    )
    assert _problem(over) == _refused_by_the_key_policy(
        400, "duration is over max limit set in config - user_value=2h; max_value=1h"
    )


def test_a_token_expires_after_the_duration_it_asked_for() -> None:
    database: Final = TokenDatabase()
    response: Final = _client(ALICE, database).post(
        TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES, "duration": "30d"}
    )
    assert _expiry(response) == NOW + timedelta(days=30)
    (stored,) = database.table.records
    assert stored.expires_at == NOW + timedelta(days=30)


def test_the_key_duration_cap_bounds_a_token_and_is_its_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "upperbound_key_generate_params", LiteLLM_UpperboundKeyGenerateParams(duration="1h"))
    database: Final = TokenDatabase()
    client: Final = _client(ALICE, database)
    over: Final = client.post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES, "duration": "2h"})
    assert over.status_code == 400, over.text
    assert database.table.records == ()
    capped: Final = client.post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES})
    assert _expiry(capped) == NOW + timedelta(hours=1)
    within: Final = client.post(TOKENS, json={"name": "laptop", "scopes": ALL_SCOPES, "duration": "30m"})
    assert _expiry(within) == NOW + timedelta(minutes=30)


def test_listing_shows_the_callers_tokens_newest_first_without_a_secret_or_a_hash() -> None:
    database: Final = TokenDatabase()
    older: Final = _created(database, ALICE, "older")
    _created(database, BOB, "somebody else's")
    newer: Final = _created(database, ALICE, "newer")
    listed: Final = _client(ALICE, database).get(TOKENS)
    assert listed.status_code == 200, listed.text
    assert [(entry["token_id"], entry["name"]) for entry in listed.json()] == [
        (newer["token_id"], "newer"),
        (older["token_id"], "older"),
    ]
    assert set(listed.json()[0]) == {"token_id", "name", "grants", "expires_at", "created_at"}
    for secret in (older["token"], newer["token"]):
        assert secret not in listed.text and hash_token(secret) not in listed.text


def test_only_a_proxy_admin_lists_another_users_tokens() -> None:
    database: Final = TokenDatabase()
    alices: Final = _created(database, ALICE, "laptop")
    by_admin: Final = _client(ADMIN, database).get(TOKENS, params={"user_id": "alice"})
    assert [entry["token_id"] for entry in by_admin.json()] == [alices["token_id"]]
    by_bob: Final = _client(BOB, database).get(TOKENS, params={"user_id": "alice"})
    assert (by_bob.status_code, by_bob.json()["type"]) == (403, "urn:litellm:error:forbidden")
    by_alice: Final = _client(ALICE, database).get(TOKENS, params={"user_id": "alice"})
    assert [entry["token_id"] for entry in by_alice.json()] == [alices["token_id"]]


def test_a_token_is_revoked_by_its_owner_or_a_proxy_admin_and_is_a_404_to_anyone_else() -> None:
    database: Final = TokenDatabase()
    first: Final = _created(database, ALICE, "first")
    second: Final = _created(database, ALICE, "second")
    by_bob: Final = _client(BOB, database).delete(f"{TOKENS}/{first['token_id']}")
    by_nobody: Final = _client(USERLESS, database).delete(f"{TOKENS}/{first['token_id']}")
    assert (by_bob.status_code, by_nobody.status_code) == (404, 404)
    assert by_bob.json()["type"] == "urn:litellm:error:personal-access-token-not-found"
    assert len(database.table.records) == 2

    by_alice: Final = _client(ALICE, database).delete(f"{TOKENS}/{first['token_id']}")
    assert (by_alice.status_code, by_alice.content) == (204, b"")
    assert [record.token_id for record in database.table.records] == [second["token_id"]]
    assert _client(ALICE, database).delete(f"{TOKENS}/{first['token_id']}").status_code == 404

    assert _client(ADMIN, database).delete(f"{TOKENS}/{second['token_id']}").status_code == 204
    assert database.table.records == ()


def test_token_routes_answer_503_without_a_database() -> None:
    app: Final = _app(ALICE)
    app.dependency_overrides[get_database] = lambda: None
    unavailable: Final = TestClient(app).get(TOKENS)
    assert (unavailable.status_code, unavailable.json()["type"]) == (503, "urn:litellm:error:database-unavailable")
