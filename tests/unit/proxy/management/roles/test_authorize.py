import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import pytest
from fastapi import HTTPException, Request
from hypothesis import given
from hypothesis import strategies as st

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management.roles.authorize import (
    WITHOUT_ROLES_SCOPE_KEY,
    CallerRoles,
    Needs,
    NeedsPermissions,
    NeedsProxyAdmin,
    require,
    roles_of,
)
from litellm.proxy.management.roles.permissions import BUILT_IN_ROLES, Permission

REFUSAL: Final = HTTPException(status_code=418, detail="what this route said before roles")
ROLES: Final = st.lists(
    st.one_of(
        st.sampled_from(sorted(BUILT_IN_ROLES)).map(lambda role_id: {"role_id": role_id, "permissions": None}),
        st.fixed_dictionaries(
            {
                "role_id": st.uuids().map(str),
                "permissions": st.none()
                | st.lists(st.sampled_from([*(each.value for each in Permission), "mcp.from.a.newer.release"])),
            }
        ),
    ),
    max_size=5,
)
NEEDS: Final = st.frozensets(st.sampled_from(Permission), min_size=1).map(NeedsPermissions)


def _refused(code: str) -> Exception:
    from prisma.errors import RawQueryError

    return RawQueryError({"user_facing_error": {"message": "refused", "meta": {"code": code}}})


@dataclass(slots=True)
class FakeDatabase:
    rows: Mapping[str, Sequence[Mapping[str, object]]] = field(default_factory=dict)
    failure: Exception | None = None
    reads: list[str] = field(default_factory=list)

    @property
    def writer_db(self) -> "FakeDatabase":
        return self

    async def query_raw(self, query: str, user_id: str) -> Sequence[Mapping[str, object]]:
        self.reads.append(user_id)
        if self.failure is not None:
            raise self.failure
        return self.rows.get(user_id, ())


def _holding(rows: Sequence[Mapping[str, object]]) -> CallerRoles:
    return CallerRoles("someone", FakeDatabase({"someone": rows}))


def _caller(role: LitellmUserRoles | None = LitellmUserRoles.INTERNAL_USER, user_id: str = "someone") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id=user_id, user_role=role)


def _allowed(rows: Sequence[Mapping[str, object]], needs: Needs, role: LitellmUserRoles | None = None) -> bool:
    try:
        asyncio.run(require(_caller(role), _holding(rows), needs, REFUSAL))
    except HTTPException:
        return False
    return True


@given(fewer=ROLES, more=ROLES, needs=NEEDS)
def test_another_role_never_takes_anything_away(
    fewer: list[dict[str, object]], more: list[dict[str, object]], needs: NeedsPermissions
) -> None:
    assert not _allowed(fewer, needs) or _allowed([*fewer, *more], needs)


@given(rows=ROLES, needs=NEEDS)
def test_everything_needed_must_be_held(rows: list[dict[str, object]], needs: NeedsPermissions) -> None:
    held: Final = asyncio.run(_holding(rows).held())
    assert _allowed(rows, needs) == (needs.permissions <= held)


@given(rows=ROLES)
def test_no_set_of_roles_does_what_needs_a_proxy_admin(rows: list[dict[str, object]]) -> None:
    assert not _allowed(rows, NeedsProxyAdmin())
    assert _allowed(rows, NeedsProxyAdmin(), LitellmUserRoles.PROXY_ADMIN)


def test_a_role_whose_row_is_gone_grants_nothing() -> None:
    rows: Final = [{"role_id": "deleted", "permissions": None}]
    assert asyncio.run(_holding(rows).held()) == frozenset()


def test_a_stored_row_cannot_redefine_a_built_in_role() -> None:
    rows: Final = [{"role_id": "mcp-viewer", "permissions": ["mcp.server.config.read"]}]
    assert asyncio.run(_holding(rows).held()) == {Permission.MCP_SERVER_READ}


def test_without_a_role_the_caller_hears_what_the_route_said_before_roles() -> None:
    needs: Final = NeedsPermissions(frozenset({Permission.MCP_SERVER_CONFIG_READ}))
    with pytest.raises(HTTPException) as refused:
        asyncio.run(require(_caller(), _holding(()), needs, REFUSAL))
    assert refused.value is REFUSAL


def test_a_role_holder_is_told_only_what_is_missing() -> None:
    needs: Final = NeedsPermissions(frozenset({Permission.MCP_SERVER_READ, Permission.MCP_SERVER_CONFIG_READ}))
    rows: Final = [{"role_id": "mcp-viewer", "permissions": None}]
    with pytest.raises(HTTPException) as refused:
        asyncio.run(require(_caller(), _holding(rows), needs, REFUSAL))
    assert refused.value.status_code == 403
    assert refused.value.detail == {"error": "Your roles do not include this. Missing: mcp.server.config.read"}


def test_a_role_holder_is_told_when_no_role_could_help() -> None:
    with pytest.raises(HTTPException) as refused:
        asyncio.run(
            require(_caller(), _holding([{"role_id": "mcp-viewer", "permissions": None}]), NeedsProxyAdmin(), REFUSAL)
        )
    assert (refused.value.status_code, "No role includes it" in str(refused.value.detail)) == (403, True)
    with pytest.raises(HTTPException) as as_before:
        asyncio.run(require(_caller(), _holding(()), NeedsProxyAdmin(), REFUSAL))
    assert as_before.value is REFUSAL


def test_naming_no_permission_is_refused_when_written_not_when_called() -> None:
    with pytest.raises(ValueError, match="NeedsProxyAdmin"):
        NeedsPermissions(frozenset())


def test_a_failed_read_is_reported_and_never_taken_as_no_roles() -> None:
    roles: Final = CallerRoles("someone", FakeDatabase(failure=ConnectionError("postgres is away")))
    with pytest.raises(HTTPException) as failed:
        asyncio.run(roles.held())
    assert failed.value.status_code == 503
    assert "postgres" not in json.dumps(failed.value.detail)


@pytest.mark.parametrize("code", ["42P01", "42501"], ids=["no_table", "no_grant"])
def test_before_the_tables_are_set_up_everyone_holds_nothing(code: str) -> None:
    roles: Final = CallerRoles("someone", FakeDatabase(failure=_refused(code)))
    assert asyncio.run(roles.held()) == frozenset()


def _request(**scope: object) -> Request:
    return Request({"type": "http", "headers": [], "method": "GET", "path": "/", "state": {}, **scope})


def test_one_request_reads_each_user_once(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = FakeDatabase({"target": [{"role_id": "mcp-viewer", "permissions": None}]})
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    request: Final = _request()

    async def ask() -> list[frozenset[Permission]]:
        return [await roles_of(request, _caller(user_id=who)).held() for who in ("actor", "target", "actor", "target")]

    nothing, viewer = frozenset(), frozenset({Permission.MCP_SERVER_READ})
    assert asyncio.run(ask()) == [nothing, viewer, nothing, viewer]
    assert database.reads == ["actor", "target"]


def test_a_request_the_gateway_makes_for_an_mcp_client_reads_no_role(monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = FakeDatabase({"someone": [{"role_id": "mcp-viewer", "permissions": None}]})
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    roles: Final = roles_of(_request(**{WITHOUT_ROLES_SCOPE_KEY: True}), _caller())
    assert (asyncio.run(roles.held()), database.reads) == (frozenset(), [])


def test_a_caller_without_a_user_holds_nothing_and_reads_nothing() -> None:
    database: Final = FakeDatabase()
    assert asyncio.run(CallerRoles(None, database).held()) == frozenset()
    assert database.reads == []


@pytest.mark.parametrize(
    "state, opened", [({}, False), ({"opened_by_role": True}, True), ({"opened_by_role": False}, False)]
)
def test_a_handler_knows_whether_a_role_opened_its_route(state: dict[str, object], opened: bool) -> None:
    request: Final = Request({"type": "http", "state": state})
    assert roles_of(request, _caller()).opened_route is opened


def test_a_holder_hears_that_no_role_covers_an_admin_only_change() -> None:
    viewer: Final = _holding([{"role_id": "mcp-viewer", "permissions": None}])
    with pytest.raises(HTTPException) as refused:
        asyncio.run(require(_caller(), viewer, NeedsProxyAdmin(), REFUSAL))
    assert refused.value.detail == {"error": "Only a proxy admin can do this. No role includes it."}


def test_a_refusal_names_every_missing_permission() -> None:
    viewer: Final = _holding([{"role_id": "mcp-viewer", "permissions": None}])
    needs: Final = NeedsPermissions(
        frozenset(
            {Permission.MCP_SERVER_READ, Permission.MCP_SERVER_LIMITS_UPDATE, Permission.MCP_SERVER_METADATA_UPDATE}
        )
    )
    with pytest.raises(HTTPException) as refused:
        asyncio.run(require(_caller(), viewer, needs, REFUSAL))
    assert refused.value.detail == {
        "error": "Your roles do not include this. Missing: mcp.server.limits.update, mcp.server.metadata.update"
    }


@pytest.mark.parametrize(
    "key, carries_roles",
    [
        ({"token": "hash"}, True),
        ({"token": "hash", "team_id": "litellm-dashboard"}, True),
        ({"team_id": "team", "jwt_claims": {"sub": "someone"}}, True),
        ({"token": "hash", "team_id": "team"}, False),
    ],
    ids=["personal", "dashboard", "jwt", "team_key"],
)
def test_a_key_its_team_can_reissue_carries_nobodys_roles(
    monkeypatch: pytest.MonkeyPatch, key: dict[str, object], carries_roles: bool
) -> None:
    rows: Final = {"someone": [{"role_id": "mcp-viewer", "permissions": None}]}
    monkeypatch.setattr(proxy_server, "prisma_client", FakeDatabase(rows))
    caller: Final = UserAPIKeyAuth(user_id="someone", user_role=LitellmUserRoles.INTERNAL_USER, **key)
    held: Final = asyncio.run(roles_of(Request({"type": "http"}), caller).held())
    assert bool(held) is carries_roles
