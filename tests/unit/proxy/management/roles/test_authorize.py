import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from itertools import product
from typing import Final

import pytest
from fastapi import Request

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.management.roles.authorize import WITHOUT_ROLES_SCOPE_KEY, permissions_from_roles
from litellm.proxy.management.roles.permissions import ROLE_TEMPLATES, Permission
from tests.unit.proxy.management.roles.role_switch import switch_roles

pytestmark = pytest.mark.usefixtures("row_stores")

VIEWER_ROW: Final = {"role_id": "viewer", "permissions": ["mcp.server.read"]}
OPERATOR: Final = next(each.permissions for each in ROLE_TEMPLATES if each.name == "MCP Operator")
OPERATOR_ROW: Final = {"role_id": "operator", "permissions": sorted(each.value for each in OPERATOR)}


@pytest.fixture(autouse=True)
def _roles_on(monkeypatch: pytest.MonkeyPatch) -> None:
    switch_roles(monkeypatch, True)


def _refused(code: str) -> Exception:
    from litellm.repositories.transactions import QueryFailure

    error: Final = QueryFailure("secret detail")
    error.sqlstate = code
    return error


@dataclass(slots=True)
class FakeDatabase:
    rows: Sequence[Mapping[str, object]] = ()
    failure: Exception | None = None
    reads: list[str] = field(default_factory=list)

    @property
    def writer_db(self) -> "FakeDatabase":
        return self

    @asynccontextmanager
    async def tx(self, **limits: object) -> AsyncIterator["FakeDatabase"]:
        yield self

    async def execute_raw(self, query: str) -> int:
        return 0

    async def query_raw(self, query: str, user_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        self.reads.extend(user_ids)
        if self.failure is not None:
            raise self.failure
        return [{**row, "user_id": user_id} for user_id, row in product(user_ids, self.rows)]


def _caller(**fields: object) -> UserAPIKeyAuth:
    person: Final = {
        "user_id": "someone",
        "user_role": LitellmUserRoles.INTERNAL_USER,
        "jwt_claims": {"sub": "someone"},
    }
    return UserAPIKeyAuth(**{**person, **fields})


def _held(
    monkeypatch: pytest.MonkeyPatch,
    database: FakeDatabase | None,
    caller: UserAPIKeyAuth | None = None,
    **scope: object,
) -> frozenset[Permission]:
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    request: Final = Request({"type": "http", "headers": [], **scope})
    return asyncio.run(permissions_from_roles(request, caller or _caller()))


@pytest.mark.parametrize(
    "rows, held",
    [
        ([], set()),
        ([VIEWER_ROW], {Permission.MCP_SERVER_READ}),
        ([VIEWER_ROW, OPERATOR_ROW], OPERATOR),
        ([{"role_id": "custom", "permissions": ["guardrail.test"]}], {Permission.GUARDRAIL_TEST}),
        ([{"role_id": "mcp-admin", "permissions": None}], set()),
        ([{"role_id": "deleted", "permissions": None}], set()),
        (
            [{"role_id": "newer", "permissions": ["from.a.newer.release", "guardrail.read"]}],
            {Permission.GUARDRAIL_READ},
        ),
    ],
    ids=["no_role", "one", "overlapping", "custom", "old_built_in_id", "deleted", "unknown_name"],
)
def test_what_the_stored_roles_grant(
    monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, object]], held: set[Permission]
) -> None:
    assert _held(monkeypatch, FakeDatabase(rows)) == held


@pytest.mark.parametrize(
    "credential, carries_roles",
    [
        ({"token": "hash", "jwt_claims": None}, False),
        ({"token": "hash", "team_id": "litellm-dashboard", "jwt_claims": None}, True),
        ({"team_id": "team", "jwt_claims": {"sub": "someone"}}, True),
        ({"token": "hash", "team_id": "team", "jwt_claims": None}, False),
        ({"token": "hash"}, False),
        ({"token": "hash", "agent_id": "agent"}, False),
        ({"agent_id": "agent", "jwt_claims": {"sub": "someone"}}, False),
    ],
    ids=["personal_key", "dashboard_login", "jwt", "team_key", "jwt_mapped_to_key", "agent_key", "agent_token"],
)
def test_only_a_credential_that_is_the_person_carries_their_roles(
    monkeypatch: pytest.MonkeyPatch, credential: dict[str, object], carries_roles: bool
) -> None:
    database: Final = FakeDatabase([VIEWER_ROW])
    assert bool(_held(monkeypatch, database, _caller(**credential))) is carries_roles
    assert bool(database.reads) is carries_roles


def test_an_introspected_token_on_a_team_is_the_person(monkeypatch: pytest.MonkeyPatch) -> None:
    caller: Final = _caller(token="hash", team_id="team")
    caller.via_oauth2_introspection = True
    assert _held(monkeypatch, FakeDatabase([VIEWER_ROW]), caller) == {Permission.MCP_SERVER_READ}


def test_a_person_an_admin_acts_for_carries_their_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    caller: Final = _caller(token="admin-key-hash", jwt_claims=None)
    caller.impersonated_by = "admin"
    assert _held(monkeypatch, FakeDatabase([VIEWER_ROW]), caller) == {Permission.MCP_SERVER_READ}


def test_a_short_lived_dashboard_token_is_a_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "session-salt-for-this-test")
    person: Final = LiteLLM_UserTable(user_id="someone", user_role=LitellmUserRoles.INTERNAL_USER.value)
    session: Final = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(
        ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(person)
    )
    assert session is not None
    assert _held(monkeypatch, FakeDatabase([VIEWER_ROW]), session) == {Permission.MCP_SERVER_READ}


def test_a_login_session_attributed_to_a_team_keeps_the_persons_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "session-salt-for-this-test")
    person: Final = LiteLLM_UserTable(user_id="someone", user_role=LitellmUserRoles.INTERNAL_USER.value)
    session: Final = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(
        ExperimentalUIJWTToken.get_cli_jwt_auth_token(person, team_id="team")
    )
    assert session is not None and session.team_id == "team"
    assert _held(monkeypatch, FakeDatabase([VIEWER_ROW]), session) == {Permission.MCP_SERVER_READ}


def test_nothing_is_read_while_roles_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    switch_roles(monkeypatch, None)
    database: Final = FakeDatabase([VIEWER_ROW])
    assert (_held(monkeypatch, database), database.reads) == (frozenset(), [])


def test_nothing_is_held_without_a_database(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _held(monkeypatch, None) == frozenset()


def test_nothing_is_read_for_a_caller_without_a_user(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = FakeDatabase([VIEWER_ROW])
    assert (_held(monkeypatch, database, _caller(user_id=None)), database.reads) == (frozenset(), [])


def test_nothing_is_read_for_a_request_the_gateway_makes_for_an_mcp_client(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = FakeDatabase([VIEWER_ROW])
    held: Final = _held(monkeypatch, database, **{WITHOUT_ROLES_SCOPE_KEY: True})
    assert (held, database.reads) == (frozenset(), [])


@pytest.mark.parametrize(
    "failure",
    [ConnectionError("secret detail"), _refused("57014"), ValueError("secret detail")],
    ids=["no_connection", "statement_cancelled", "bad_row"],
)
def test_a_failed_read_grants_nothing_and_is_logged_without_its_message(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: Exception
) -> None:
    assert _held(monkeypatch, FakeDatabase(failure=failure)) == frozenset()
    assert f"Could not read the caller's roles ({type(failure).__name__})" in caplog.text
    assert "secret detail" not in caplog.text


@pytest.mark.parametrize("code", ["42P01", "42501"], ids=["no_table", "no_grant"])
def test_missing_setup_grants_nothing_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, code: str
) -> None:
    from litellm.proxy.management.roles import authorize

    authorize._warn_not_set_up.cache_clear()
    database: Final = FakeDatabase(failure=_refused(code))
    assert [_held(monkeypatch, database), _held(monkeypatch, database)] == [frozenset(), frozenset()]
    assert caplog.text.count("Roles add nothing") == 1
    assert "secret detail" not in caplog.text


def test_a_read_past_the_deadline_grants_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.db import db_lookup_gate

    class Stuck(FakeDatabase):
        async def query_raw(self, query: str, user_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
            await asyncio.Event().wait()
            return ()

    monkeypatch.setattr(db_lookup_gate, "PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.05)
    assert _held(monkeypatch, Stuck()) == frozenset()


def test_a_route_limited_key_does_not_get_what_would_add_to_a_route_it_can_reach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database: Final = FakeDatabase([{"role_id": "everything", "permissions": [each.value for each in Permission]}])
    held: Final = _held(monkeypatch, database, _caller(allowed_routes=["llm_api_routes"]))
    assert set(Permission) - held == {
        Permission.MCP_SERVER_READ,
        Permission.MCP_SERVER_CONNECTION_UPDATE,
        Permission.MCP_SERVER_CREATE,
        Permission.MCP_SERVER_HEALTH_RUN,
        Permission.MCP_SERVER_LIMITS_UPDATE,
        Permission.MCP_SERVER_METADATA_UPDATE,
        Permission.MCP_SUBMISSION_READ,
        Permission.MCP_AUDIT_READ,
        Permission.MCP_TOOLSET_READ,
        Permission.MCP_TOOLSET_CREATE,
        Permission.MCP_TOOLSET_UPDATE,
        Permission.MCP_TOOLSET_DELETE,
        Permission.MCP_SERVER_DELETE,
        Permission.MCP_SUBMISSION_APPROVE,
        Permission.GUARDRAIL_READ,
        Permission.GUARDRAIL_TEST,
        Permission.GUARDRAIL_CREATE,
        Permission.GUARDRAIL_UPDATE,
        Permission.GUARDRAIL_DELETE,
        Permission.GUARDRAIL_SUBMISSION_READ,
        Permission.GUARDRAIL_SUBMISSION_APPROVE,
    }
