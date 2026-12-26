import asyncio
import copy
import itertools
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Final, cast

import fakeredis
import pytest
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, ValidationError
from pytest_mock import MockerFixture

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.integrations.prometheus import PrometheusLogger
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_TeamTable, LitellmTableNames, LitellmUserRoles, Member, UserAPIKeyAuth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.credential_endpoints.user_provider_credentials import (
    GithubCopilotUserConnectionPayload,
    aget_user_provider_credentials,
)
from litellm.proxy.list_api.common import ManagementProblem
from litellm.proxy.management_helpers.bulk_user_deletion import (
    bulk_delete_users,
    bulk_remove_team_members,
    delete_users_from_current_teams,
)
from litellm.proxy.mcp_server.byok_credential_cache import byok_credential_cache
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.mcp_server.oauth2_token_cache import mcp_per_user_token_cache
from litellm.proxy.mcp_server.operations import (
    _get_byok_credential,  # pyright: ignore[reportPrivateUsage]  # the read every BYOK tool call makes
)
from litellm.proxy.mcp_server.outbound_credentials.sso_assertion_store import fetch_sso_identity_assertion
from litellm.proxy.mcp_server.user_env_vars_cache import user_env_vars_cache
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.cache_invalidation import PythonCaches
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.management_endpoints.internal_user_endpoints import BulkDeleteUserRequest
from litellm.types.proxy.management_endpoints.team_endpoints import BulkTeamMemberDeleteRequest, TeamMemberRef
from tests.unit.proxy.rust_auth_stores import JwtMapping, RustAuthStores, install_rust_auth_stores
from tests.unit.redis.stores.auth_cache_double import shared_cache
from tests.unit.redis.stores.cache_invalidation_double import Worker, channel
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

ADMIN: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin")
INTERNAL: Final = UserAPIKeyAuth(user_id="someone", user_role=LitellmUserRoles.INTERNAL_USER)
ORG_ADMIN: Final = UserAPIKeyAuth(user_id="org-admin", user_role=LitellmUserRoles.ORG_ADMIN)


@pytest.fixture(autouse=True)
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


class _UserRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    user_id: str
    user_email: str | None = None
    user_role: str | None = None
    teams: list[str] = []


class _Record(BaseModel):
    """Attribute access like a Prisma row, over whatever columns the test seeded."""

    model_config = ConfigDict(extra="allow")


def _in(where: Mapping[str, object], field: str) -> set[str] | None:
    clause = where.get(field)
    if isinstance(clause, dict) and "in" in clause:
        return set(clause["in"])
    if isinstance(clause, str):
        return {clause}
    return None


def _matches(row: Mapping[str, object], where: Mapping[str, object]) -> bool:
    if "OR" in where:
        return any(_matches(row, clause) for clause in where["OR"])
    if "AND" in where:
        return all(_matches(row, clause) for clause in where["AND"])
    return all((wanted := _in(where, field)) is not None and row.get(field) in wanted for field in where)


class _Rows:
    """A list-backed Prisma table supporting the `in`/equality/OR/AND filters the helper issues."""

    def __init__(self, rows: Sequence[Mapping[str, object]] = ()) -> None:
        self.rows: list[dict[str, object]] = [dict(r) for r in rows]

    async def find_many(self, where: Mapping[str, object]) -> list[_Record]:
        return [_Record.model_validate(r) for r in self.rows if _matches(r, where)]

    async def find_unique(self, where: Mapping[str, object]) -> _Record | None:
        """Accepts a plain key or Prisma's compound form, ``{"user_id_server_id": {...}}``."""
        compound: Final = next(iter(where.values()))
        found: Final = await self.find_many(compound if isinstance(compound, dict) else where)
        return found[0] if found else None

    async def delete_many(self, where: Mapping[str, object]) -> int:
        before = len(self.rows)
        self.rows = [r for r in self.rows if not _matches(r, where)]
        return before - len(self.rows)

    async def create_many(self, data: Sequence[Mapping[str, object]]) -> int:
        self.rows.extend(dict(r) for r in data)
        return len(data)


class _UserTable:
    def __init__(self, users: Sequence[_UserRow], after_read: Callable[[dict[str, _UserRow]], None]) -> None:
        self.rows: dict[str, _UserRow] = {u.user_id: u for u in users}
        self._after_read = after_read

    async def find_many(self, where: Mapping[str, object]) -> list[_UserRow]:
        found = [u for u in self.rows.values() if _matches(u.model_dump(), where)]
        self._after_read(self.rows)
        return found

    async def delete_many(self, where: Mapping[str, object]) -> int:
        doomed = [uid for uid, u in self.rows.items() if _matches(u.model_dump(), where)]
        for uid in doomed:
            del self.rows[uid]
        return len(doomed)


class _TeamTable:
    def __init__(self, teams: Sequence[LiteLLM_TeamTable]) -> None:
        self.rows: dict[str, LiteLLM_TeamTable] = {t.team_id: t for t in teams}
        self.update_calls = 0

    async def find_unique(self, where: Mapping[str, str]) -> LiteLLM_TeamTable | None:
        return self.rows.get(where["team_id"])

    async def find_many(self, where: Mapping[str, object]) -> list[LiteLLM_TeamTable]:
        return [t for t in self.rows.values() if _matches({"team_id": t.team_id}, where)]

    async def update(self, where: Mapping[str, str], data: Mapping[str, str]) -> LiteLLM_TeamTable:
        self.update_calls += 1
        team = self.rows[where["team_id"]]
        team.members_with_roles = [Member(**m) for m in json.loads(data["members_with_roles"])]
        return team


class _Db:
    def __init__(
        self,
        users: Sequence[_UserRow],
        teams: Sequence[LiteLLM_TeamTable],
        memberships: Sequence[tuple[str, str]] = (),
        tokens: Sequence[Mapping[str, object]] = (),
        invitations: Sequence[Mapping[str, object]] = (),
        org_memberships: Sequence[Mapping[str, object]] = (),
        after_user_read: Callable[[dict[str, _UserRow]], None] = lambda _: None,
        provider_logins: Sequence[Mapping[str, object]] = (),
        mcp_credentials: Sequence[Mapping[str, object]] = (),
        mcp_env_vars: Sequence[Mapping[str, object]] = (),
        sso_assertions: Sequence[Mapping[str, object]] = (),
    ) -> None:
        self.litellm_usertable = _UserTable(users, after_user_read)
        self.litellm_teamtable = _TeamTable(teams)
        self.litellm_teammembership = _Rows([{"team_id": t, "user_id": u} for t, u in memberships])
        self.litellm_verificationtoken = _Rows(tokens)
        self.litellm_deletedverificationtoken = _Rows()
        self.litellm_invitationlink = _Rows(invitations)
        self.litellm_organizationmembership = _Rows(org_memberships)
        self.litellm_userprovidercredentials = _Rows(provider_logins)
        self.litellm_mcpusercredentials = _Rows(mcp_credentials)
        self.litellm_mcpuserenvvars = _Rows(mcp_env_vars)
        self.litellm_ssoidentityassertion = _Rows(sso_assertions)

    def saved_logins(self, table: str) -> _Rows:
        return {
            "LiteLLM_UserProviderCredentials": self.litellm_userprovidercredentials,
            "LiteLLM_MCPUserCredentials": self.litellm_mcpusercredentials,
            "LiteLLM_MCPUserEnvVars": self.litellm_mcpuserenvvars,
            "LiteLLM_SSOIdentityAssertion": self.litellm_ssoidentityassertion,
        }[table]


class _Tx:
    def __init__(
        self,
        db: _Db,
        on_lock: Callable[[str], None],
        fail_locks: frozenset[str],
        on_user_lock: Callable[[_Db], None],
        before_key_delete: Callable[[_Db], None],
    ) -> None:
        self._db = db
        self._on_user_lock = on_user_lock
        self._before_key_delete = before_key_delete
        self.litellm_teamtable = db.litellm_teamtable
        self.litellm_usertable = db.litellm_usertable
        self.litellm_teammembership = db.litellm_teammembership
        self.litellm_verificationtoken = db.litellm_verificationtoken
        self.litellm_deletedverificationtoken = db.litellm_deletedverificationtoken
        self.litellm_invitationlink = db.litellm_invitationlink
        self.litellm_organizationmembership = db.litellm_organizationmembership
        self._on_lock = on_lock
        self._fail_locks = fail_locks
        self.locks: list[str] = []
        self.roster_reads: list[str] = []
        self.user_locks: list[dict[str, list[str]]] = []

    async def query_raw(self, sql: str, *args: object, model: type[BaseModel] | None = None) -> list[object]:
        if sql.startswith('DELETE FROM "LiteLLM_VerificationToken"'):
            assert sql.endswith("RETURNING *") and model is not None
            self._before_key_delete(self._db)
            *team, user_ids = args
            assert ("team_id = $1" in sql) == bool(team)
            keys = self.litellm_verificationtoken
            doomed = [
                k
                for k in keys.rows
                if k["user_id"] in cast(Sequence[str], user_ids) and (not team or k.get("team_id") == team[0])
            ]
            keys.rows = [k for k in keys.rows if k not in doomed]
            return [_Record.model_validate(k) for k in doomed]
        if sql.startswith("DELETE FROM "):
            assert "WHERE user_id = ANY($1::text[]) RETURNING" in sql and model is not None
            logins = self._db.saved_logins(sql.split('"')[1])
            owners = cast(Sequence[str], args[0])
            deleted = [row for row in logins.rows if row["user_id"] in owners]
            logins.rows = [row for row in logins.rows if row["user_id"] not in owners]
            return [model.model_validate(row) for row in deleted]
        if 'ORDER BY user_id COLLATE "C" FOR UPDATE' in sql:
            self._on_user_lock(self._db)
            user_ids = [str(user_id) for user_id in cast(Sequence[object], args[0])]
            rows = self.litellm_usertable.rows
            self.user_locks.append({user_id: list(rows[user_id].teams) for user_id in user_ids if user_id in rows})
            return [{"user_id": user_id} for user_id in user_ids if user_id in rows]
        team_id = str(args[0])
        if "pg_advisory_xact_lock" in sql:
            if team_id in self._fail_locks:
                raise RuntimeError("lock timeout")
            if team_id not in self.locks:
                self.locks.append(team_id)
                self._on_lock(team_id)
            return []
        assert team_id in self.locks, "roster must be read under this team's advisory lock"
        self.roster_reads.append(team_id)
        team = self.litellm_teamtable.rows.get(team_id)
        if team is None:
            return []
        return [{"members_with_roles": json.dumps([m.model_dump() for m in team.members_with_roles])}]

    async def execute_raw(self, sql: str, team_id: str, user_ids: Sequence[str]) -> int:
        assert "array_remove(teams, $1)" in sql
        rows = self.litellm_usertable.rows
        detached = [user_id for user_id in user_ids if user_id in rows]
        for user_id in detached:
            rows[user_id] = rows[user_id].model_copy(update={"teams": [t for t in rows[user_id].teams if t != team_id]})
        return len(detached)


class _WriterDb:
    def __init__(self, chats: Sequence[Mapping[str, str]], db: _Db) -> None:
        self.chats = [dict(c) for c in chats]  # mutable-ok: the DELETE below rewrites the table
        self._db = db

    @property
    def litellm_userprovidercredentials(self) -> _Rows:
        return self._db.litellm_userprovidercredentials

    @property
    def litellm_mcpusercredentials(self) -> _Rows:
        return self._db.litellm_mcpusercredentials

    async def execute_raw(
        self, sql: str, owners: Sequence[str], key_hashes: Sequence[str], user_ids: Sequence[str]
    ) -> int:
        assert sql.startswith('DELETE FROM "LiteLLM_ChatUIConversation"')
        kept: Final = [c for c in self.chats if c["key"] not in key_hashes and c["user"] not in user_ids]
        deleted: Final = len(self.chats) - len(kept)
        self.chats = kept
        return deleted


class _FakePrisma:
    def __init__(
        self,
        users: Sequence[_UserRow] = (),
        teams: Sequence[LiteLLM_TeamTable] = (),
        memberships: Sequence[tuple[str, str]] = (),
        tokens: Sequence[Mapping[str, object]] = (),
        invitations: Sequence[Mapping[str, object]] = (),
        org_memberships: Sequence[Mapping[str, object]] = (),
        on_lock: Callable[[str], None] = lambda _: None,
        fail_locks: frozenset[str] = frozenset(),
        fail_commit: bool = False,
        on_user_lock: Callable[[_Db], None] = lambda _: None,
        before_key_delete: Callable[[_Db], None] = lambda _: None,
        after_user_read: Callable[[dict[str, _UserRow]], None] = lambda _: None,
        chats: Sequence[Mapping[str, str]] = (),
        provider_logins: Sequence[Mapping[str, object]] = (),
        mcp_credentials: Sequence[Mapping[str, object]] = (),
        mcp_env_vars: Sequence[Mapping[str, object]] = (),
        sso_assertions: Sequence[Mapping[str, object]] = (),
    ) -> None:
        self.db = _Db(
            users,
            teams,
            memberships,
            tokens,
            invitations,
            org_memberships,
            after_user_read,
            provider_logins,
            mcp_credentials,
            mcp_env_vars,
            sso_assertions,
        )
        self.writer_db = _WriterDb(chats, self.db)
        self._on_lock = on_lock
        self._on_user_lock = on_user_lock
        self._before_key_delete = before_key_delete
        self._fail_locks = fail_locks
        self._fail_commit = fail_commit
        self.locks: list[str] = []
        self.roster_reads: list[str] = []
        self.user_locks: list[dict[str, list[str]]] = []

    @asynccontextmanager
    async def tx(self, *, timeout: object = None):
        snapshot = copy.deepcopy(self.db)
        tx = _Tx(self.db, self._on_lock, self._fail_locks, self._on_user_lock, self._before_key_delete)
        try:
            yield tx
            if self._fail_commit:
                raise RuntimeError("connection reset")
        except BaseException:
            self.db.__dict__.update(snapshot.__dict__)
            raise
        self.locks.extend(tx.locks)
        self.roster_reads.extend(tx.roster_reads)
        self.user_locks.extend(tx.user_locks)


def _team(team_id: str, *members: str, org: str | None = None, alias: str | None = None) -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(
        team_id=team_id,
        team_alias=alias,
        organization_id=org,
        members_with_roles=[Member(user_id=m, user_email=f"{m}@example.com", role="user") for m in members],
    )


def _user(user_id: str, *teams: str, role: str | None = None) -> _UserRow:
    return _UserRow(user_id=user_id, user_email=f"{user_id}@example.com", user_role=role, teams=list(teams))


def _roster(prisma: _FakePrisma, team_id: str) -> list[str | None]:
    return [m.user_id for m in prisma.db.litellm_teamtable.rows[team_id].members_with_roles]


def _cache_with(*hashed_tokens: str) -> UserApiKeyCache:
    cache = UserApiKeyCache()
    for token in hashed_tokens:
        cache.set_cache(key=AuthObject.virtual_key(token), value=UserAPIKeyAuth(token=token))
    return cache


def _jwt_mapping(token: str, claim_value: str, issuer: str = "") -> JwtMapping:
    return JwtMapping(token=token, jwt_claim_name="sub", jwt_claim_value=claim_value, jwt_issuer=issuer)


def _cache_with_jwt_mapping_keys(*cache_keys: AuthObject) -> UserApiKeyCache:
    cache = UserApiKeyCache()
    for key in cache_keys:
        cache.set_cache(key=key, value={"cache_key": key.key})
    return cache


async def _delete(
    prisma: _FakePrisma,
    user_ids: Sequence[str],
    caller: UserAPIKeyAuth = ADMIN,
    cache: UserApiKeyCache | None = None,
):
    return await bulk_delete_users(
        data=BulkDeleteUserRequest(user_ids=tuple(user_ids)),
        user_api_key_dict=caller,
        prisma_client=prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        user_api_key_cache=cache or UserApiKeyCache(),
        proxy_logging_obj=None,
        litellm_proxy_admin_name="default_user_id",
        litellm_changed_by=None,
    )


async def _remove(
    prisma: _FakePrisma,
    team_id: str,
    members: Sequence[Mapping[str, str]],
    caller: UserAPIKeyAuth = ADMIN,
    cache: UserApiKeyCache | None = None,
):
    return await bulk_remove_team_members(
        team_id=team_id,
        data=BulkTeamMemberDeleteRequest(members=tuple(TeamMemberRef(**m) for m in members)),
        user_api_key_dict=caller,
        prisma_client=prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        user_api_key_cache=cache or UserApiKeyCache(),
        proxy_logging_obj=None,
    )


@pytest.mark.asyncio
async def test_bulk_delete_removes_users_from_every_team_and_store():
    prisma = _FakePrisma(
        users=[_user("u1", "t1", "t2"), _user("u2", "t1"), _user("keep", "t1")],
        teams=[_team("t1", "u1", "u2", "keep"), _team("t2", "u1", "other")],
        memberships=[("t1", "u1"), ("t2", "u1"), ("t1", "u2"), ("t1", "keep")],
        tokens=[{"token": "k1", "user_id": "u1", "team_id": "t1"}, {"token": "k2", "user_id": "keep"}],
        invitations=[
            {"id": "i1", "user_id": "u2", "created_by": "admin", "updated_by": "admin"},
            {"id": "i2", "user_id": "keep", "created_by": "u1", "updated_by": "admin"},
            {"id": "i3", "user_id": "keep", "created_by": "admin", "updated_by": "admin"},
        ],
        org_memberships=[{"user_id": "u1", "organization_id": "o1", "user_role": "internal_user"}],
    )

    results = await _delete(prisma, ["u1", "u2"])

    assert len(results) == 2
    assert [(r.user_id, r.user_email, r.success, r.teams_removed) for r in results] == [
        ("u1", "u1@example.com", True, ("t1", "t2")),
        ("u2", "u2@example.com", True, ("t1",)),
    ]
    assert _roster(prisma, "t1") == ["keep"] and _roster(prisma, "t2") == ["other"]
    assert set(prisma.db.litellm_usertable.rows) == {"keep"}
    assert prisma.db.litellm_teammembership.rows == [{"team_id": "t1", "user_id": "keep"}]
    assert [t["token"] for t in prisma.db.litellm_verificationtoken.rows] == ["k2"]
    assert [t["token"] for t in prisma.db.litellm_deletedverificationtoken.rows] == ["k1"]
    assert [i["id"] for i in prisma.db.litellm_invitationlink.rows] == ["i3"]
    assert prisma.db.litellm_organizationmembership.rows == []
    assert prisma.locks == ["t1", "t2"] and prisma.roster_reads == ["t1", "t2"]


@pytest.mark.asyncio
async def test_bulk_delete_leaves_teammates_who_share_the_deleted_users_email_alone():
    twin = _UserRow(user_id="twin", user_email="u1@example.com", teams=["t1"])
    team = LiteLLM_TeamTable(
        team_id="t1",
        members_with_roles=[
            Member(user_id="u1", user_email="u1@example.com", role="user"),
            Member(user_id="twin", user_email="u1@example.com", role="user"),
        ],
    )
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), twin],
        teams=[team],
        memberships=[("t1", "u1"), ("t1", "twin")],
        tokens=[
            {"token": "k1", "user_id": "u1", "team_id": "t1"},
            {"token": "k-twin", "user_id": "twin", "team_id": "t1"},
        ],
    )

    results = await _delete(prisma, ["u1"])

    assert [(r.success, r.teams_removed) for r in results] == [(True, ("t1",))]
    assert _roster(prisma, "t1") == ["twin"]
    assert set(prisma.db.litellm_usertable.rows) == {"twin"} and prisma.db.litellm_usertable.rows["twin"].teams == [
        "t1"
    ]
    assert prisma.db.litellm_teammembership.rows == [{"team_id": "t1", "user_id": "twin"}]
    assert [t["token"] for t in prisma.db.litellm_verificationtoken.rows] == ["k-twin"]


@pytest.mark.asyncio
async def test_bulk_delete_removes_the_deleted_users_email_only_roster_entry():
    team = LiteLLM_TeamTable(
        team_id="t1",
        members_with_roles=[
            Member(user_id=None, user_email="u1@example.com", role="user"),
            Member(user_id="keep", user_email="keep@example.com", role="user"),
        ],
    )
    prisma = _FakePrisma(users=[_user("u1", "t1"), _user("keep", "t1")], teams=[team])

    results = await _delete(prisma, ["u1"])

    assert [(r.success, r.teams_removed) for r in results] == [(True, ("t1",))]
    assert _roster(prisma, "t1") == ["keep"]
    assert set(prisma.db.litellm_usertable.rows) == {"keep"}


@pytest.mark.asyncio
async def test_bulk_delete_finds_teams_through_membership_rows_when_user_teams_array_is_stale():
    prisma = _FakePrisma(
        users=[_user("u1")],
        teams=[_team("t1", "u1", "keep")],
        memberships=[("t1", "u1")],
    )

    results = await _delete(prisma, ["u1"])

    assert results[0].teams_removed == ("t1",)
    assert _roster(prisma, "t1") == ["keep"]
    assert prisma.db.litellm_teammembership.rows == []


@pytest.mark.asyncio
async def test_bulk_delete_reads_roster_under_lock_so_a_concurrent_add_survives():
    team = _team("t1", "u1")

    def concurrent_member_add(team_id: str) -> None:
        team.members_with_roles.append(Member(user_id="late", role="user"))

    prisma = _FakePrisma(users=[_user("u1", "t1")], teams=[team], on_lock=concurrent_member_add)

    results = await _delete(prisma, ["u1"])

    assert results[0].success is True
    assert _roster(prisma, "t1") == ["late"]


@pytest.mark.asyncio
async def test_bulk_delete_still_deletes_a_user_whose_team_was_deleted_while_it_waited_on_the_team_lock():
    def team_delete_commits_first(team_id: str) -> None:
        del prisma.db.litellm_teamtable.rows[team_id]
        prisma.db.litellm_usertable.rows["u1"] = prisma.db.litellm_usertable.rows["u1"].model_copy(update={"teams": []})

    prisma = _FakePrisma(users=[_user("u1", "t1")], teams=[_team("t1", "u1")], on_lock=team_delete_commits_first)

    results = await _delete(prisma, ["u1"])

    assert results[0].success is True
    assert "u1" not in prisma.db.litellm_usertable.rows


@pytest.mark.asyncio
async def test_bulk_delete_takes_every_team_lock_before_writing_a_user_row():
    teams_when_locked: dict[str, list[str]] = {}

    def snapshot_user_row(team_id: str) -> None:
        teams_when_locked[team_id] = list(prisma.db.litellm_usertable.rows["u1"].teams)

    prisma = _FakePrisma(
        users=[_user("u1", "t1", "t2")],
        teams=[_team("t1", "u1"), _team("t2", "u1")],
        on_lock=snapshot_user_row,
    )

    results = await _delete(prisma, ["u1"])

    assert results[0].success is True
    assert teams_when_locked == {"t1": ["t1", "t2"], "t2": ["t1", "t2"]}


@pytest.mark.asyncio
async def test_bulk_delete_removes_users_from_a_team_a_push_added_them_to_while_it_waited_on_their_rows():
    pushed = itertools.count()

    def push_commits_before_the_row_lock(db: _Db) -> None:
        if next(pushed):
            return
        db.litellm_usertable.rows["u1"] = db.litellm_usertable.rows["u1"].model_copy(update={"teams": ["side", "g1"]})
        db.litellm_teamtable.rows["g1"].members_with_roles.append(Member(user_id="u1", role="user"))
        db.litellm_teammembership.rows.append({"team_id": "g1", "user_id": "u1"})

    prisma = _FakePrisma(
        users=[_user("u1", "side")],
        teams=[_team("side", "u1", "keep"), _team("g1", "keep")],
        memberships=[("side", "u1")],
        on_user_lock=push_commits_before_the_row_lock,
    )

    results = await _delete(prisma, ["u1"])

    assert results[0].success is True
    assert sorted(results[0].teams_removed) == ["g1", "side"]
    assert _roster(prisma, "g1") == ["keep"]
    assert _roster(prisma, "side") == ["keep"]
    assert prisma.db.litellm_teammembership.rows == []
    assert "u1" not in prisma.db.litellm_usertable.rows


@pytest.mark.asyncio
async def test_user_delete_takes_the_user_off_a_team_a_push_added_them_to_and_leaves_their_keys():
    pushed = itertools.count()

    def push_commits_before_the_row_lock(db: _Db) -> None:
        if next(pushed):
            return
        db.litellm_usertable.rows["u1"] = db.litellm_usertable.rows["u1"].model_copy(update={"teams": ["g1"]})
        db.litellm_teamtable.rows["g1"].members_with_roles.append(Member(user_id="u1", role="user"))
        db.litellm_teammembership.rows.append({"team_id": "g1", "user_id": "u1"})

    prisma = _FakePrisma(
        users=[_user("u1"), _user("keep", "g1")],
        teams=[_team("g1", "keep")],
        memberships=[("g1", "keep")],
        tokens=[{"token": "k1", "user_id": "u1"}],
        invitations=[{"id": "i1", "user_id": "keep", "created_by": "u1", "updated_by": "admin"}],
        org_memberships=[{"user_id": "u1", "organization_id": "o1", "user_role": "internal_user"}],
        on_user_lock=push_commits_before_the_row_lock,
    )
    cache = UserApiKeyCache()
    cache.set_cache(key=AuthObject.user("u1"), value={"user_id": "u1"})

    deleted = await delete_users_from_current_teams(
        prisma_client=prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        user_ids=("u1",),
        user_api_key_dict=ADMIN,
        user_api_key_cache=cache,
        proxy_logging_obj=None,
        litellm_changed_by=None,
    )

    assert deleted == 1
    assert _roster(prisma, "g1") == ["keep"]
    assert prisma.db.litellm_teammembership.rows == [{"team_id": "g1", "user_id": "keep"}]
    assert sorted(prisma.db.litellm_usertable.rows) == ["keep"]
    assert prisma.db.litellm_invitationlink.rows == []
    assert prisma.db.litellm_organizationmembership.rows == []
    assert prisma.db.litellm_verificationtoken.rows == [{"token": "k1", "user_id": "u1"}]
    assert cache.get_cache(key=AuthObject.user("u1")) is None


@pytest.mark.asyncio
async def test_bulk_delete_deletes_nothing_when_pushes_keep_adding_the_user_to_new_teams():
    team_numbers = itertools.count()

    def push_adds_another_team(db: _Db) -> None:
        team_id = f"g{next(team_numbers)}"
        db.litellm_teamtable.rows[team_id] = _team(team_id, "u1")
        db.litellm_teammembership.rows.append({"team_id": team_id, "user_id": "u1"})

    prisma = _FakePrisma(users=[_user("u1")], on_user_lock=push_adds_another_team)

    results = await _delete(prisma, ["u1"])

    assert results[0].success is False
    assert "u1" in prisma.db.litellm_usertable.rows
    assert all(_roster(prisma, team_id) == ["u1"] for team_id in prisma.db.litellm_teamtable.rows)


@pytest.mark.asyncio
async def test_bulk_delete_locks_every_user_row_in_id_order_before_rewriting_any_team():
    prisma = _FakePrisma(
        users=[_user("u2", "t1"), _user("u10", "t2"), _user("u1", "t1", "t2")],
        teams=[_team("t1", "u1", "u2"), _team("t2", "u1", "u10")],
    )

    results = await _delete(prisma, ["u2", "u10", "u1"])

    assert all(result.success for result in results)
    assert prisma.user_locks == [{"u1": ["t1", "t2"], "u10": ["t2"], "u2": ["t1"]}]
    assert list(prisma.user_locks[0]) == ["u1", "u10", "u2"]


@pytest.mark.asyncio
async def test_bulk_delete_reports_missing_and_duplicate_ids_per_item_and_still_deletes_the_rest():
    prisma = _FakePrisma(users=[_user("u1")])

    results = await _delete(prisma, ["u1", "ghost", "u1"])

    assert [r.success for r in results].count(True) == 1
    assert [(r.user_id, r.success, r.error) for r in results] == [
        ("u1", True, None),
        ("ghost", False, "User id=ghost not found"),
        ("u1", False, "Duplicate user_id in request: u1"),
    ]
    assert prisma.db.litellm_usertable.rows == {}


@pytest.mark.asyncio
async def test_bulk_delete_rolls_back_every_team_and_user_when_one_team_rewrite_fails():
    prisma = _FakePrisma(
        users=[_user("u1", "a-good", "z-bad"), _user("u2", "a-good")],
        teams=[_team("a-good", "u1", "u2"), _team("z-bad", "u1")],
        tokens=[{"token": "k1", "user_id": "u1", "team_id": "a-good"}],
        fail_locks=frozenset({"z-bad"}),
    )
    cache = _cache_with("k1")

    results = await _delete(prisma, ["u1", "u2"], cache=cache)

    assert [(r.user_id, r.success, r.teams_removed, r.error) for r in results] == [
        ("u1", False, (), "Failed to delete user: lock timeout"),
        ("u2", False, (), "Failed to delete user: lock timeout"),
    ]
    assert set(prisma.db.litellm_usertable.rows) == {"u1", "u2"}
    assert _roster(prisma, "a-good") == ["u1", "u2"] and _roster(prisma, "z-bad") == ["u1"]
    assert [t["token"] for t in prisma.db.litellm_verificationtoken.rows] == ["k1"]
    assert cache.get_cache(key=AuthObject.virtual_key("k1")) is not None


@pytest.mark.asyncio
async def test_bulk_delete_skips_teams_the_user_still_names_but_which_no_longer_exist():
    prisma = _FakePrisma(users=[_user("u1", "gone", "t1")], teams=[_team("t1", "u1", "keep")])

    results = await _delete(prisma, ["u1"])

    assert [(r.success, r.teams_removed) for r in results] == [(True, ("t1",))]
    assert prisma.db.litellm_usertable.rows == {} and _roster(prisma, "t1") == ["keep"]
    assert prisma.locks == ["t1"]


@pytest.mark.asyncio
async def test_bulk_delete_rolls_back_every_user_row_and_reports_it_per_row_when_the_delete_fails():
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("u2")],
        teams=[_team("t1", "u1")],
        tokens=[{"token": "k1", "user_id": "u1"}],
        fail_commit=True,
    )
    cache = _cache_with("k1")

    results = await _delete(prisma, ["u1", "u2", "ghost"], cache=cache)

    assert [(r.user_id, r.success, r.error) for r in results] == [
        ("u1", False, "Failed to delete user: connection reset"),
        ("u2", False, "Failed to delete user: connection reset"),
        ("ghost", False, "User id=ghost not found"),
    ]
    assert set(prisma.db.litellm_usertable.rows) == {"u1", "u2"}
    assert [t["token"] for t in prisma.db.litellm_verificationtoken.rows] == ["k1"]
    assert prisma.db.litellm_deletedverificationtoken.rows == []
    assert cache.get_cache(key=AuthObject.virtual_key("k1")) is not None


@pytest.mark.asyncio
async def test_bulk_delete_evicts_deleted_keys_and_users_from_the_auth_cache():
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("keep", "t1")],
        teams=[_team("t1", "u1", "keep")],
        tokens=[
            {"token": "team-key", "user_id": "u1", "team_id": "t1"},
            {"token": "personal-key", "user_id": "u1"},
            {"token": "keep-key", "user_id": "keep", "team_id": "t1"},
        ],
    )
    cache = _cache_with("team-key", "personal-key", "keep-key")
    cache.set_cache(key=AuthObject.user("u1"), value={"user_id": "u1"})

    await _delete(prisma, ["u1"], cache=cache)

    assert cache.get_cache(key=AuthObject.virtual_key("team-key")) is None
    assert cache.get_cache(key=AuthObject.virtual_key("personal-key")) is None
    assert cache.get_cache(key=AuthObject.user("u1")) is None
    assert cache.get_cache(key=AuthObject.virtual_key("keep-key")) is not None


class _TeamMembersGauge(PrometheusLogger):
    def __init__(self) -> None:
        self.emitted: list[tuple[str, str | None, tuple[str | None, ...]]] = []

    def set_team_members_metric(self, team: LiteLLM_TeamTable) -> None:
        self.emitted.append((team.team_id, team.team_alias, tuple(m.user_id for m in team.members_with_roles)))


@pytest.fixture
def team_members_gauge() -> _TeamMembersGauge:
    gauge: Final = _TeamMembersGauge()
    litellm.logging_callback_manager.add_litellm_callback(gauge)
    return gauge


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "remove",
    [
        lambda prisma: _delete(prisma, ["u1"]),
        lambda prisma: _remove(prisma, "t1", [{"user_id": "u1"}]),
    ],
    ids=["user_delete", "member_bulk_delete"],
)
async def test_team_members_gauge_keeps_the_team_alias_label_after_a_removal(team_members_gauge, remove):
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("keep", "t1")], teams=[_team("t1", "u1", "keep", alias="Alpha")]
    )

    await remove(prisma)

    assert team_members_gauge.emitted == [("t1", "Alpha", ("keep",))]


@pytest.mark.asyncio
async def test_bulk_delete_evicts_jwt_key_mappings_of_the_deleted_users_keys(rust_auth_stores: RustAuthStores):
    issuer: Final = "https://issuer.example"
    doomed_global: Final = AuthObject.jwt_key_mapping("sub", "alice")
    doomed_scoped: Final = AuthObject.jwt_key_mapping("sub", "alice", issuer)
    kept: Final = AuthObject.jwt_key_mapping("sub", "bob")
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("keep", "t1")],
        teams=[_team("t1", "u1", "keep")],
        tokens=[
            {"token": "team-key", "user_id": "u1", "team_id": "t1"},
            {"token": "personal-key", "user_id": "u1"},
            {"token": "keep-key", "user_id": "keep", "team_id": "t1"},
        ],
    )
    rust_auth_stores.jwt_key_mapping.mappings.extend(
        [
            _jwt_mapping("personal-key", "alice"),
            _jwt_mapping("team-key", "alice", issuer=issuer),
            _jwt_mapping("keep-key", "bob"),
        ]
    )
    cache = _cache_with_jwt_mapping_keys(doomed_global, doomed_scoped, kept)

    await _delete(prisma, ["u1"], cache=cache)

    assert cache.get_cache(key=doomed_global) is None and cache.get_cache(key=doomed_scoped) is None
    assert cache.get_cache(key=kept) is not None


async def _delete_through_scim_or_user_delete(
    prisma: _FakePrisma, user_ids: Sequence[str], cache: UserApiKeyCache | None = None
) -> object:
    return await delete_users_from_current_teams(
        prisma_client=prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        user_ids=user_ids,
        user_api_key_dict=ADMIN,
        user_api_key_cache=cache or UserApiKeyCache(),
        proxy_logging_obj=None,
        litellm_changed_by=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [_delete, _delete_through_scim_or_user_delete])
async def test_user_deletes_drop_the_committed_spend_of_the_users_they_deleted(
    delete: Callable[[_FakePrisma, Sequence[str]], Awaitable[object]], mocker: MockerFixture
) -> None:
    spend: Final = FakeSpendCounters(
        redis=None, memory={"spend:committed:user:u1": 7.0, "spend:committed:user:keep": 3.0}
    )
    mocker.patch(
        "litellm.proxy.proxy_server.spend_counter_store", spend.store()
    )  # test-quality-ok: substitute the spend counter dependency
    prisma: Final = _FakePrisma(users=[_user("u1"), _user("keep")])

    _ = await delete(prisma, ["u1"])

    assert sorted(prisma.db.litellm_usertable.rows) == ["keep"]
    assert spend.memory == {"spend:committed:user:keep": 3.0}


@pytest.mark.asyncio
async def test_bulk_delete_rejects_non_admin_callers_before_touching_the_db():
    prisma = _FakePrisma(users=[_user("u1")])

    with pytest.raises(ManagementProblem) as exc:
        await _delete(prisma, ["u1"], caller=INTERNAL)

    assert exc.value.problem.status == 403
    assert set(prisma.db.litellm_usertable.rows) == {"u1"}


@pytest.mark.asyncio
async def test_org_admin_deletes_only_users_fully_inside_their_orgs():
    prisma = _FakePrisma(
        users=[_user("inside"), _user("straddles"), _user("orgless")],
        org_memberships=[
            {"user_id": "org-admin", "organization_id": "o1", "user_role": LitellmUserRoles.ORG_ADMIN.value},
            {"user_id": "inside", "organization_id": "o1", "user_role": "internal_user"},
            {"user_id": "straddles", "organization_id": "o1", "user_role": "internal_user"},
            {"user_id": "straddles", "organization_id": "o2", "user_role": "internal_user"},
        ],
    )

    results = await _delete(prisma, ["inside", "straddles", "orgless"], caller=ORG_ADMIN)

    assert [r.success for r in results] == [True, False, False]
    assert all("not within your admin scope" in (r.error or "") for r in results[1:])
    assert set(prisma.db.litellm_usertable.rows) == {"straddles", "orgless"}
    assert {(m["user_id"], m["organization_id"]) for m in prisma.db.litellm_organizationmembership.rows} == {
        ("org-admin", "o1"),
        ("straddles", "o1"),
        ("straddles", "o2"),
    }


@pytest.mark.asyncio
async def test_bulk_member_delete_removes_by_id_and_email_and_keeps_the_rest():
    prisma = _FakePrisma(
        users=[_user("u1", "t1", "t2"), _user("u2", "t1"), _user("keep", "t1")],
        teams=[_team("t1", "u1", "u2", "keep")],
        memberships=[("t1", "u1"), ("t1", "u2"), ("t1", "keep")],
        tokens=[
            {"token": "team-key", "user_id": "u1", "team_id": "t1"},
            {"token": "other-team-key", "user_id": "u1", "team_id": "t2"},
            {"token": "keep-key", "user_id": "keep", "team_id": "t1"},
        ],
    )

    results = await _remove(prisma, "t1", [{"user_id": "u1"}, {"user_email": "u2@example.com"}])

    assert [(r.user_id, r.user_email, r.success) for r in results] == [
        ("u1", None, True),
        (None, "u2@example.com", True),
    ]
    assert _roster(prisma, "t1") == ["keep"]
    users = prisma.db.litellm_usertable.rows
    assert users["u1"].teams == ["t2"] and users["u2"].teams == [] and users["keep"].teams == ["t1"]
    assert prisma.db.litellm_teammembership.rows == [{"team_id": "t1", "user_id": "keep"}]
    assert sorted(t["token"] for t in prisma.db.litellm_verificationtoken.rows) == ["keep-key", "other-team-key"]
    assert [t["token"] for t in prisma.db.litellm_deletedverificationtoken.rows] == ["team-key"]
    assert prisma.locks == ["t1"] and prisma.roster_reads == ["t1"]


@pytest.mark.asyncio
async def test_bulk_member_delete_keeps_a_team_a_push_added_the_member_to_after_the_delete_read_them():
    pushed = itertools.count()

    def push_commits_after_the_read(rows: dict[str, _UserRow]) -> None:
        if next(pushed):
            return
        rows["u1"] = rows["u1"].model_copy(update={"teams": [*rows["u1"].teams, "g1"]})

    prisma = _FakePrisma(
        users=[_user("u1", "t1")],
        teams=[_team("t1", "u1", "keep"), _team("g1", "u1")],
        memberships=[("t1", "u1")],
        after_user_read=push_commits_after_the_read,
    )

    results = await _remove(prisma, "t1", [{"user_id": "u1"}])

    assert results[0].success is True
    assert _roster(prisma, "t1") == ["keep"]
    assert prisma.db.litellm_usertable.rows["u1"].teams == ["g1"]


@pytest.mark.asyncio
async def test_bulk_member_delete_locks_the_members_rows_in_id_order_before_detaching_them():
    prisma = _FakePrisma(
        users=[_user("u2", "t1"), _user("u10", "t1"), _user("u1", "t1")],
        teams=[_team("t1", "u1", "u2", "u10")],
    )

    results = await _remove(prisma, "t1", [{"user_id": "u2"}, {"user_id": "u10"}, {"user_id": "u1"}])

    assert all(result.success for result in results)
    assert prisma.user_locks == [{"u1": ["t1"], "u10": ["t1"], "u2": ["t1"]}]
    assert list(prisma.user_locks[0]) == ["u1", "u10", "u2"]
    assert all(user.teams == [] for user in prisma.db.litellm_usertable.rows.values())


@pytest.mark.asyncio
async def test_bulk_member_delete_reports_members_not_on_the_team_without_rewriting_the_roster():
    prisma = _FakePrisma(users=[_user("u1", "t1"), _user("elsewhere")], teams=[_team("t1", "u1")])

    results = await _remove(prisma, "t1", [{"user_id": "elsewhere"}, {"user_email": "nobody@example.com"}])

    assert [(r.success, r.error) for r in results] == [
        (False, "User not found in team"),
        (False, "User not found in team"),
    ]
    assert prisma.db.litellm_teamtable.update_calls == 0
    assert _roster(prisma, "t1") == ["u1"]


@pytest.mark.asyncio
async def test_bulk_member_delete_leaves_keys_and_memberships_of_unmatched_members_alone():
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("elsewhere")],
        teams=[_team("t1", "u1")],
        memberships=[("t1", "elsewhere")],
        tokens=[{"token": "orphan-key", "user_id": "elsewhere", "team_id": "t1"}],
    )

    results = await _remove(prisma, "t1", [{"user_id": "elsewhere"}])

    assert results[0].success is False
    assert prisma.db.litellm_teammembership.rows == [{"team_id": "t1", "user_id": "elsewhere"}]
    assert [t["token"] for t in prisma.db.litellm_verificationtoken.rows] == ["orphan-key"]


@pytest.mark.asyncio
async def test_bulk_member_delete_reports_repeated_members_as_duplicates_and_removes_them_once():
    prisma = _FakePrisma(users=[_user("u1", "t1"), _user("u2", "t1")], teams=[_team("t1", "u1", "u2", "keep")])

    results = await _remove(
        prisma, "t1", [{"user_id": "u1"}, {"user_id": "u1"}, {"user_email": "u1@example.com"}, {"user_id": "u2"}]
    )

    assert [(r.success, r.error) for r in results] == [
        (True, None),
        (False, "Duplicate member in request"),
        (True, None),
        (True, None),
    ]
    assert _roster(prisma, "t1") == ["keep"]


@pytest.mark.asyncio
async def test_bulk_member_delete_evicts_the_removed_team_keys_from_the_auth_cache():
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("keep", "t1")],
        teams=[_team("t1", "u1", "keep")],
        tokens=[
            {"token": "team-key", "user_id": "u1", "team_id": "t1"},
            {"token": "keep-key", "user_id": "keep", "team_id": "t1"},
        ],
    )
    cache = _cache_with("team-key", "keep-key")

    await _remove(prisma, "t1", [{"user_id": "u1"}], cache=cache)

    assert cache.get_cache(key=AuthObject.virtual_key("team-key")) is None
    assert cache.get_cache(key=AuthObject.virtual_key("keep-key")) is not None


@pytest.mark.asyncio
async def test_bulk_member_delete_evicts_jwt_key_mappings_of_the_removed_team_keys(rust_auth_stores: RustAuthStores):
    issuer: Final = "https://issuer.example"
    doomed: Final = AuthObject.jwt_key_mapping("sub", "alice", issuer)
    kept: Final = AuthObject.jwt_key_mapping("sub", "bob")
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("keep", "t1")],
        teams=[_team("t1", "u1", "keep")],
        tokens=[
            {"token": "team-key", "user_id": "u1", "team_id": "t1"},
            {"token": "keep-key", "user_id": "keep", "team_id": "t1"},
        ],
    )
    rust_auth_stores.jwt_key_mapping.mappings.extend(
        [_jwt_mapping("team-key", "alice", issuer=issuer), _jwt_mapping("keep-key", "bob")]
    )
    cache = _cache_with_jwt_mapping_keys(doomed, kept)

    await _remove(prisma, "t1", [{"user_id": "u1"}], cache=cache)

    assert cache.get_cache(key=doomed) is None
    assert cache.get_cache(key=kept) is not None


@pytest.mark.asyncio
async def test_bulk_member_delete_cleans_a_user_whose_teams_array_still_names_the_team():
    prisma = _FakePrisma(users=[_user("stale", "t1")], teams=[_team("t1", "other")], memberships=[("t1", "stale")])

    results = await _remove(prisma, "t1", [{"user_id": "stale"}])

    assert results[0].success is True
    assert prisma.db.litellm_usertable.rows["stale"].teams == []
    assert prisma.db.litellm_teammembership.rows == []
    assert _roster(prisma, "t1") == ["other"] and prisma.db.litellm_teamtable.update_calls == 0


@pytest.mark.asyncio
async def test_bulk_member_delete_by_id_removes_the_members_email_only_roster_entry():
    team = LiteLLM_TeamTable(
        team_id="t1",
        members_with_roles=[
            Member(user_id=None, user_email="u1@example.com", role="user"),
            Member(user_id="twin", user_email="u1@example.com", role="user"),
            Member(user_id="keep", user_email="keep@example.com", role="user"),
        ],
    )
    twin = _UserRow(user_id="twin", user_email="u1@example.com", teams=["t1"])
    prisma = _FakePrisma(users=[_user("u1", "t1"), twin, _user("keep", "t1")], teams=[team])

    results = await _remove(prisma, "t1", [{"user_id": "u1"}])

    assert [(r.success, r.error) for r in results] == [(True, None)]
    assert _roster(prisma, "t1") == ["twin", "keep"]
    users = prisma.db.litellm_usertable.rows
    assert users["u1"].teams == [] and users["twin"].teams == ["t1"]


@pytest.mark.asyncio
async def test_bulk_member_delete_by_id_of_a_non_member_leaves_a_same_email_users_roster_entry():
    team = LiteLLM_TeamTable(
        team_id="t1",
        members_with_roles=[
            Member(user_id=None, user_email="shared@example.com", role="user"),
            Member(user_id="keep", user_email="keep@example.com", role="user"),
        ],
    )
    outsider = _UserRow(user_id="outsider", user_email="shared@example.com", teams=[])
    member = _UserRow(user_id="member", user_email="shared@example.com", teams=["t1"])
    prisma = _FakePrisma(users=[outsider, member, _user("keep", "t1")], teams=[team])

    results = await _remove(prisma, "t1", [{"user_id": "outsider"}])

    assert [(r.success, r.error) for r in results] == [(False, "User not found in team")]
    assert _roster(prisma, "t1") == [None, "keep"]
    assert prisma.db.litellm_usertable.rows["member"].teams == ["t1"]


@pytest.mark.asyncio
async def test_bulk_member_delete_rejects_unknown_team_and_unauthorized_callers():
    prisma = _FakePrisma(users=[_user("u1", "t1")], teams=[_team("t1", "u1")])

    with pytest.raises(ManagementProblem) as missing:
        await _remove(prisma, "nope", [{"user_id": "u1"}])
    with pytest.raises(ManagementProblem) as forbidden:
        await _remove(prisma, "t1", [{"user_id": "u1"}], caller=INTERNAL)

    assert missing.value.problem.status == 404
    assert forbidden.value.problem.status == 403
    assert _roster(prisma, "t1") == ["u1"] and prisma.locks == []


@pytest.mark.asyncio
async def test_bulk_member_delete_answers_404_when_the_team_was_deleted_while_it_waited_on_the_team_lock():
    def team_delete_commits_first(team_id: str) -> None:
        del prisma.db.litellm_teamtable.rows[team_id]

    prisma = _FakePrisma(users=[_user("u1", "t1")], teams=[_team("t1", "u1")], on_lock=team_delete_commits_first)

    with pytest.raises(ManagementProblem) as missing:
        await _remove(prisma, "t1", [{"user_id": "u1"}])

    assert missing.value.problem.status == 404
    assert prisma.db.litellm_usertable.rows["u1"].teams == ["t1"]


@pytest.mark.asyncio
async def test_team_admin_may_bulk_remove_members():
    team = _team("t1", "lead", "u1")
    team.members_with_roles[0].role = "admin"
    prisma = _FakePrisma(users=[_user("lead", "t1"), _user("u1", "t1")], teams=[team])

    results = await _remove(prisma, "t1", [{"user_id": "u1"}], caller=UserAPIKeyAuth(user_id="lead"))

    assert results[0].success is True
    assert _roster(prisma, "t1") == ["lead"]


def test_request_models_enforce_batch_bounds():
    with pytest.raises(ValidationError):
        BulkDeleteUserRequest(user_ids=())
    with pytest.raises(ValidationError):
        BulkDeleteUserRequest(user_ids=tuple(f"u{i}" for i in range(501)))
    with pytest.raises(ValidationError):
        BulkTeamMemberDeleteRequest(members=())
    with pytest.raises(ValidationError):
        BulkTeamMemberDeleteRequest(members=tuple(TeamMemberRef(user_id=f"u{i}") for i in range(501)))
    assert len(BulkDeleteUserRequest(user_ids=tuple(f"u{i}" for i in range(500))).user_ids) == 500


def test_bulk_member_delete_request_requires_exactly_one_identifier_per_member():
    with pytest.raises(ValidationError, match="exactly one of user_id or user_email"):
        BulkTeamMemberDeleteRequest.model_validate({"members": [{"user_id": "u1", "user_email": "other@example.com"}]})
    with pytest.raises(ValidationError):
        BulkTeamMemberDeleteRequest.model_validate({"members": [{}]})
    assert BulkTeamMemberDeleteRequest(members=(TeamMemberRef(user_id="u1"),)).members[0].user_id == "u1"


def test_request_models_reject_unknown_fields():
    with pytest.raises(ValidationError, match="team_id"):
        BulkTeamMemberDeleteRequest.model_validate({"team_id": "t1", "members": [{"user_id": "u1"}]})
    with pytest.raises(ValidationError, match="role"):
        BulkTeamMemberDeleteRequest.model_validate({"members": [{"user_id": "u1", "role": "admin"}]})
    with pytest.raises(ValidationError, match="dry_run"):
        BulkDeleteUserRequest.model_validate({"user_ids": ["u1"], "dry_run": True})


@pytest.mark.asyncio
async def test_bulk_delete_writes_deleted_audit_log_for_deleted_keys(mocker):
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("keep", "t1")],
        teams=[_team("t1", "u1", "keep")],
        tokens=[
            {"token": "team-key", "user_id": "u1", "team_id": "t1"},
            {"token": "personal-key", "user_id": "u1"},
            {"token": "keep-key", "user_id": "keep", "team_id": "t1"},
        ],
    )

    captured: Final[list] = []

    async def _capture(rows):
        captured.extend(rows)

    mocker.patch("litellm.store_audit_logs", True)
    mocker.patch(
        "litellm.proxy.management_helpers.audit_logs.create_audit_logs_for_updates",
        new=_capture,
    )
    await _delete(prisma, ["u1"])
    for _ in range(100):
        if len([r for r in captured if r.table_name == LitellmTableNames.KEY_TABLE_NAME]) >= 2:
            break
        await asyncio.sleep(0.01)

    key_rows: Final = [r for r in captured if r.table_name == LitellmTableNames.KEY_TABLE_NAME]
    assert {r.object_id for r in key_rows} == {"team-key", "personal-key"}
    assert {r.action for r in key_rows} == {"deleted"}
    assert all(r.changed_by for r in key_rows)
    assert {json.loads(r.before_value)["token"] for r in key_rows} == {"team-key", "personal-key"}


@pytest.mark.asyncio
async def test_bulk_member_delete_writes_deleted_audit_log_for_removed_team_keys(mocker):
    prisma = _FakePrisma(
        users=[_user("u1", "t1"), _user("keep", "t1")],
        teams=[_team("t1", "u1", "keep")],
        tokens=[
            {"token": "team-key", "user_id": "u1", "team_id": "t1"},
            {"token": "keep-key", "user_id": "keep", "team_id": "t1"},
        ],
    )

    captured: Final[list] = []

    async def _capture(rows):
        captured.extend(rows)

    mocker.patch("litellm.store_audit_logs", True)
    mocker.patch(
        "litellm.proxy.management_helpers.audit_logs.create_audit_logs_for_updates",
        new=_capture,
    )
    await _remove(prisma, "t1", [{"user_id": "u1"}])
    for _ in range(100):
        if captured:
            break
        await asyncio.sleep(0.01)

    key_rows: Final = [r for r in captured if r.table_name == LitellmTableNames.KEY_TABLE_NAME]
    assert len(key_rows) == 1
    audit_row: Final = key_rows[0]
    assert audit_row.action == "deleted"
    assert audit_row.object_id == "team-key"
    assert audit_row.changed_by
    assert json.loads(audit_row.before_value)["token"] == "team-key"


@pytest.mark.asyncio
async def test_bulk_delete_skips_the_key_audit_log_when_the_tx_rolls_back(mocker):
    prisma = _FakePrisma(
        users=[_user("u1", "a-good", "z-bad"), _user("u2", "a-good")],
        teams=[_team("a-good", "u1", "u2"), _team("z-bad", "u1")],
        tokens=[{"token": "k1", "user_id": "u1", "team_id": "a-good"}],
        fail_locks=frozenset({"z-bad"}),
    )
    cache = _cache_with("k1")

    mocker.patch("litellm.store_audit_logs", True)
    mock_audit_write = mocker.patch(
        "litellm.proxy.management_helpers.audit_logs.create_audit_logs_for_updates",
        new=mocker.AsyncMock(),
    )
    results = await _delete(prisma, ["u1", "u2"], cache=cache)

    assert [(r.user_id, r.success) for r in results] == [("u1", False), ("u2", False)]
    assert [t["token"] for t in prisma.db.litellm_verificationtoken.rows] == ["k1"]
    mock_audit_write.assert_not_called()


def _org_member(user_id: str, org: str = "o1") -> Mapping[str, object]:
    return {"user_id": user_id, "organization_id": org, "user_role": "internal_user"}


_ORG_ADMIN_OF_O1: Final = {
    "user_id": "org-admin",
    "organization_id": "o1",
    "user_role": LitellmUserRoles.ORG_ADMIN.value,
}


_GLOBAL_ADMIN_ROW_ERROR: Final = (
    "User global-admin is a global admin. "
    "Only PROXY_ADMIN may delete a global PROXY_ADMIN or PROXY_ADMIN_VIEW_ONLY user."
)
_OUT_OF_SCOPE_ROW_ERROR: Final = (
    "User global-admin is not within your admin scope. "
    "Only PROXY_ADMIN may delete users outside your administered organizations."
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("roles", "target_org", "caller", "expected", "kept"),
    [
        (
            {"global-admin": LitellmUserRoles.PROXY_ADMIN.value, "member": "internal_user"},
            "o1",
            ORG_ADMIN,
            [("global-admin", False, _GLOBAL_ADMIN_ROW_ERROR), ("member", True, None)],
            {"global-admin"},
        ),
        (
            {"global-admin": LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value},
            "o1",
            ORG_ADMIN,
            [("global-admin", False, _GLOBAL_ADMIN_ROW_ERROR)],
            {"global-admin"},
        ),
        (
            {"global-admin": LitellmUserRoles.PROXY_ADMIN.value},
            "o2",
            ORG_ADMIN,
            [("global-admin", False, _OUT_OF_SCOPE_ROW_ERROR)],
            {"global-admin"},
        ),
        (
            {"global-admin": LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value},
            "o1",
            ADMIN,
            [("global-admin", True, None)],
            set(),
        ),
        ({"member": None}, "o1", ORG_ADMIN, [("member", True, None)], set()),
        ({"member": "org_admin"}, "o1", ORG_ADMIN, [("member", True, None)], set()),
    ],
)
async def test_bulk_delete_applies_the_target_global_role_for_org_admins(
    roles: Mapping[str, str | None],
    target_org: str,
    caller: UserAPIKeyAuth,
    expected: list[tuple[str, bool, str | None]],
    kept: set[str],
) -> None:
    prisma: Final = _FakePrisma(
        users=[_user(uid, role=role) for uid, role in roles.items()],
        org_memberships=[_ORG_ADMIN_OF_O1, *(_org_member(uid, org=target_org) for uid in roles)],
    )

    results: Final = await _delete(prisma, list(roles), caller=caller)

    assert [(r.user_id, r.success, r.error) for r in results] == expected
    assert set(prisma.db.litellm_usertable.rows) == kept


def _granted_before_the_row_lock(user_id: str, role: str) -> Callable[[_Db], None]:
    def grant(db: _Db) -> None:
        db.litellm_usertable.rows[user_id] = db.litellm_usertable.rows[user_id].model_copy(update={"user_role": role})

    return grant


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "granted_role", [LitellmUserRoles.PROXY_ADMIN.value, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value]
)
async def test_bulk_delete_refuses_an_org_admin_when_the_target_was_granted_a_global_admin_role_after_the_precheck(
    granted_role: str,
) -> None:
    prisma: Final = _FakePrisma(
        users=[_user("global-admin", role="internal_user"), _user("member", role="internal_user")],
        tokens=[{"token": "k1", "user_id": "global-admin"}, {"token": "k2", "user_id": "member"}],
        org_memberships=[_ORG_ADMIN_OF_O1, _org_member("global-admin"), _org_member("member")],
        on_user_lock=_granted_before_the_row_lock("global-admin", granted_role),
    )

    results: Final = await _delete(prisma, ["global-admin", "member"], caller=ORG_ADMIN)

    refusal: Final = f"Failed to delete user: {_GLOBAL_ADMIN_ROW_ERROR}"
    assert [(r.user_id, r.success, r.error) for r in results] == [
        ("global-admin", False, refusal),
        ("member", False, refusal),
    ]
    assert sorted(prisma.db.litellm_usertable.rows) == ["global-admin", "member"]
    assert [t["token"] for t in prisma.db.litellm_verificationtoken.rows] == ["k1", "k2"]
    assert prisma.db.litellm_deletedverificationtoken.rows == []


@pytest.mark.asyncio
async def test_bulk_delete_lets_a_proxy_admin_delete_a_target_granted_a_global_admin_role_after_the_precheck() -> None:
    prisma: Final = _FakePrisma(
        users=[_user("global-admin", role="internal_user")],
        tokens=[{"token": "k1", "user_id": "global-admin"}],
        on_user_lock=_granted_before_the_row_lock("global-admin", LitellmUserRoles.PROXY_ADMIN.value),
    )

    results: Final = await _delete(prisma, ["global-admin"])

    assert [(r.user_id, r.success) for r in results] == [("global-admin", True)]
    assert prisma.db.litellm_usertable.rows == {}
    assert prisma.db.litellm_verificationtoken.rows == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "granted_role", "deleted"),
    [
        (ORG_ADMIN, LitellmUserRoles.PROXY_ADMIN.value, False),
        (ORG_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value, False),
        (ORG_ADMIN, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value, True),
        (ADMIN, LitellmUserRoles.PROXY_ADMIN.value, True),
    ],
)
async def test_user_delete_deletes_keys_only_after_the_locked_row_passes_the_global_admin_check(
    caller: UserAPIKeyAuth, granted_role: str, deleted: bool
) -> None:
    prisma: Final = _FakePrisma(
        users=[_user("target", role="internal_user")],
        tokens=[{"token": "k1", "user_id": "target"}],
        on_user_lock=_granted_before_the_row_lock("target", granted_role),
    )
    call: Final = delete_users_from_current_teams(
        prisma_client=prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        user_ids=("target",),
        user_api_key_dict=caller,
        user_api_key_cache=UserApiKeyCache(),
        proxy_logging_obj=None,
        litellm_changed_by=None,
        user_keys="delete",
    )

    if deleted:
        assert await call == 1
        assert (prisma.db.litellm_usertable.rows, prisma.db.litellm_verificationtoken.rows) == ({}, [])
        assert [r["token"] for r in prisma.db.litellm_deletedverificationtoken.rows] == ["k1"]
        return
    with pytest.raises(HTTPException) as refused:
        await call
    assert (refused.value.status_code, refused.value.detail) == (
        403,
        {
            "error": "User target is a global admin. "
            "Only PROXY_ADMIN may delete a global PROXY_ADMIN or PROXY_ADMIN_VIEW_ONLY user."
        },
    )
    assert sorted(prisma.db.litellm_usertable.rows) == ["target"]
    assert prisma.db.litellm_verificationtoken.rows == [{"token": "k1", "user_id": "target"}]
    assert prisma.db.litellm_deletedverificationtoken.rows == []


def _moved_before_the_key_delete(token: str, **owner: str) -> Callable[[_Db], None]:
    def move(db: _Db) -> None:
        for row in db.litellm_verificationtoken.rows:
            if row["token"] == token:
                row.update(owner)

    return move


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, "t1"], ids=["personal-keys", "team-keys"])
async def test_user_delete_keeps_the_chats_of_a_key_reassigned_to_another_user_after_it_was_read(
    team_id: str | None,
) -> None:
    prisma: Final = _FakePrisma(
        users=[_user("target", *([team_id] if team_id else []))],
        teams=[_team(team_id, "target")] if team_id else [],
        memberships=[(team_id, "target")] if team_id else [],
        tokens=[
            {"token": "k1", "user_id": "target", "team_id": team_id},
            {"token": "k2", "user_id": "target", "team_id": team_id},
        ],
        before_key_delete=_moved_before_the_key_delete("k2", user_id="new-owner"),
        chats=[
            {"key": "k1", "user": "target"},
            {"key": "k2", "user": "new-owner"},
            {"key": "k3", "user": "new-owner"},
        ],
    )
    cache: Final = _cache_with("k1", "k2")

    deleted: Final = await delete_users_from_current_teams(
        prisma_client=prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        user_ids=("target",),
        user_api_key_dict=ADMIN,
        user_api_key_cache=cache,
        proxy_logging_obj=None,
        litellm_changed_by=None,
        user_keys="delete",
    )

    assert deleted == 1
    assert prisma.db.litellm_verificationtoken.rows == [{"token": "k2", "user_id": "new-owner", "team_id": team_id}]
    assert [k["token"] for k in prisma.db.litellm_deletedverificationtoken.rows] == ["k1"]
    assert prisma.writer_db.chats == [{"key": "k2", "user": "new-owner"}, {"key": "k3", "user": "new-owner"}]
    assert cache.get_cache(key=AuthObject.virtual_key("k1")) is None
    assert cache.get_cache(key=AuthObject.virtual_key("k2")) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("moved_to", [{"user_id": "new-owner"}, {"team_id": "t2"}], ids=["other-user", "other-team"])
async def test_team_member_removal_keeps_a_key_moved_away_after_it_was_read(moved_to: dict[str, str]) -> None:
    prisma: Final = _FakePrisma(
        users=[_user("u1", "t1")],
        teams=[_team("t1", "u1")],
        memberships=[("t1", "u1")],
        tokens=[{"token": "k1", "user_id": "u1", "team_id": "t1"}, {"token": "k2", "user_id": "u1", "team_id": "t1"}],
        before_key_delete=_moved_before_the_key_delete("k2", **moved_to),
    )
    cache: Final = _cache_with("k1", "k2")

    results: Final = await _remove(prisma, "t1", [{"user_id": "u1"}], cache=cache)

    assert [(r.user_id, r.success) for r in results] == [("u1", True)]
    assert prisma.db.litellm_verificationtoken.rows == [{"token": "k2", "user_id": "u1", "team_id": "t1", **moved_to}]
    assert [k["token"] for k in prisma.db.litellm_deletedverificationtoken.rows] == ["k1"]
    assert cache.get_cache(key=AuthObject.virtual_key("k1")) is None
    assert cache.get_cache(key=AuthObject.virtual_key("k2")) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, "t1"], ids=["personal-keys", "team-keys"])
async def test_user_delete_deletes_evicts_and_clears_the_chats_of_a_key_moved_to_the_user_after_it_was_read(
    team_id: str | None,
) -> None:
    prisma: Final = _FakePrisma(
        users=[_user("target", *([team_id] if team_id else []))],
        teams=[_team(team_id, "target")] if team_id else [],
        memberships=[(team_id, "target")] if team_id else [],
        tokens=[
            {"token": "k1", "user_id": "target", "team_id": team_id},
            {"token": "k2", "user_id": "old-owner", "team_id": team_id},
        ],
        before_key_delete=_moved_before_the_key_delete("k2", user_id="target"),
        chats=[{"key": "k2", "user": "old-owner"}, {"key": "k3", "user": "old-owner"}],
    )
    cache: Final = _cache_with("k1", "k2")

    deleted: Final = await delete_users_from_current_teams(
        prisma_client=prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        user_ids=("target",),
        user_api_key_dict=ADMIN,
        user_api_key_cache=cache,
        proxy_logging_obj=None,
        litellm_changed_by=None,
        user_keys="delete",
    )

    assert deleted == 1
    assert prisma.db.litellm_verificationtoken.rows == []
    assert sorted(k["token"] for k in prisma.db.litellm_deletedverificationtoken.rows) == ["k1", "k2"]
    assert [cache.get_cache(key=AuthObject.virtual_key(t)) for t in ("k1", "k2")] == [None, None]
    assert prisma.writer_db.chats == [{"key": "k3", "user": "old-owner"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("moved_from", [{"user_id": "old-owner"}, {"team_id": "t2"}], ids=["other-user", "other-team"])
async def test_team_member_removal_deletes_and_evicts_a_key_moved_in_after_it_was_read(
    moved_from: dict[str, str],
) -> None:
    prisma: Final = _FakePrisma(
        users=[_user("u1", "t1")],
        teams=[_team("t1", "u1")],
        memberships=[("t1", "u1")],
        tokens=[
            {"token": "k1", "user_id": "u1", "team_id": "t1"},
            {"token": "k2", "user_id": "u1", "team_id": "t1", **moved_from},
        ],
        before_key_delete=_moved_before_the_key_delete("k2", user_id="u1", team_id="t1"),
    )
    cache: Final = _cache_with("k1", "k2")

    results: Final = await _remove(prisma, "t1", [{"user_id": "u1"}], cache=cache)

    assert [(r.user_id, r.success) for r in results] == [("u1", True)]
    assert prisma.db.litellm_verificationtoken.rows == []
    assert sorted(k["token"] for k in prisma.db.litellm_deletedverificationtoken.rows) == ["k1", "k2"]
    assert [cache.get_cache(key=AuthObject.virtual_key(t)) for t in ("k1", "k2")] == [None, None]


@pytest.fixture
def two_workers(monkeypatch: pytest.MonkeyPatch) -> tuple[UserApiKeyCache, UserApiKeyCache]:
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "test-master-key")
    server: Final = fakeredis.FakeAsyncRedis()

    def worker() -> UserApiKeyCache:
        redis: Final = RedisCache(host="localhost", port=6379)
        monkeypatch.setattr(redis, "init_async_client", lambda: server)
        cache: Final = shared_cache()[0]
        cache.attach_redis_cache(redis)
        return cache

    return worker(), worker()


def _copilot_login(user_id: str, credential_name: str = "copilot") -> Mapping[str, object]:
    payload: Final = GithubCopilotUserConnectionPayload(
        access_token=f"token-of-{user_id}", github_login=f"github-{user_id}"
    )
    return {
        "user_id": user_id,
        "credential_name": credential_name,
        "provider": "github_copilot",
        "credential_b64": encrypt_value_helper(payload.model_dump_json()),
    }


async def _usable_logins(prisma: _FakePrisma, cache: UserApiKeyCache, user_id: str) -> Mapping[str, str]:
    connections: Final = await aget_user_provider_credentials(
        prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        cache,
        user_id,
        ("copilot", "copilot-eu"),
    )
    return {name: connection["access_token"] for name, connection in connections.items()}


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [_delete, _delete_through_scim_or_user_delete])
async def test_user_deletes_revoke_the_users_provider_logins_on_every_worker(
    delete: Callable[..., Awaitable[object]], two_workers: tuple[UserApiKeyCache, UserApiKeyCache]
) -> None:
    deleting_worker, other_worker = two_workers
    prisma: Final = _FakePrisma(
        users=[_user("u1"), _user("u2"), _user("keep")],
        provider_logins=[
            _copilot_login("u1"),
            _copilot_login("u1", "copilot-eu"),
            {"user_id": "u1", "credential_name": "claude", "provider": "anthropic", "credential_b64": "sealed"},
            _copilot_login("u2"),
            _copilot_login("keep"),
        ],
    )
    assert await _usable_logins(prisma, other_worker, "u1") == {"copilot": "token-of-u1", "copilot-eu": "token-of-u1"}
    assert await _usable_logins(prisma, other_worker, "u2") == {"copilot": "token-of-u2"}
    assert await _usable_logins(prisma, other_worker, "keep") == {"copilot": "token-of-keep"}

    _ = await delete(prisma, ["u1", "u2"], cache=deleting_worker)

    assert [(r["user_id"], r["provider"]) for r in prisma.db.litellm_userprovidercredentials.rows] == [
        ("keep", "github_copilot")
    ]
    for worker in two_workers:
        assert await _usable_logins(prisma, worker, "u1") == {}
        assert await _usable_logins(prisma, worker, "u2") == {}
        assert await _usable_logins(prisma, worker, "keep") == {"copilot": "token-of-keep"}


@pytest.mark.asyncio
async def test_a_rolled_back_user_delete_keeps_the_users_provider_logins_working(
    two_workers: tuple[UserApiKeyCache, UserApiKeyCache],
) -> None:
    deleting_worker, other_worker = two_workers
    prisma: Final = _FakePrisma(users=[_user("u1")], provider_logins=[_copilot_login("u1")], fail_commit=True)

    results: Final = await _delete(prisma, ["u1"], cache=deleting_worker)

    assert [r.success for r in results] == [False]
    assert await _usable_logins(prisma, other_worker, "u1") == {"copilot": "token-of-u1"}


@pytest.mark.asyncio
async def test_user_delete_succeeds_when_redis_cannot_revoke_the_cached_login(
    two_workers: tuple[UserApiKeyCache, UserApiKeyCache], monkeypatch: pytest.MonkeyPatch
) -> None:
    deleting_worker, _ = two_workers

    def unreachable() -> None:
        raise ConnectionError("redis is down")

    monkeypatch.setattr(deleting_worker.redis_connection, "init_async_client", unreachable)
    prisma: Final = _FakePrisma(users=[_user("u1")], provider_logins=[_copilot_login("u1")])

    results: Final = await _delete(prisma, ["u1"], cache=deleting_worker)

    assert [r.success for r in results] == [True]
    assert prisma.db.litellm_userprovidercredentials.rows == []


_BYOK_SERVER: Final = MCPServer(
    server_id="byok", name="byok", transport=MCPTransport.http, url="https://byok.example.com", is_byok=True
)
_ENV_SERVER: Final = MCPServer(
    server_id="env", name="env", transport=MCPTransport.http, url="https://env.example.com"
)
_OAUTH_SERVER_ID: Final = "oauth"


def _forget_cached_mcp_credentials() -> None:
    byok_credential_cache.flush_cache()
    user_env_vars_cache.flush_cache()


@pytest.fixture
def mcp_worker(monkeypatch: pytest.MonkeyPatch) -> Iterator[Worker]:
    """A peer worker listening on the invalidation channel with the caches the proxy really subscribes.

    The process holds one copy of each cache, so a test plays the peer by reading the credentials back into them
    after the delete and then applying what the deleting worker published."""
    monkeypatch.setenv("LITELLM_SALT_KEY", "unit-test-salt")
    monkeypatch.setattr(proxy_server, "mcp_state_cache", DualCache())
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    subscribed: Final[list[PythonCaches]] = []  # mutable-ok: captures what the proxy subscribes

    def connect(*args: object) -> None:
        subscribed.append(cast(PythonCaches, args[-1]))

    _forget_cached_mcp_credentials()
    monkeypatch.setattr(proxy_server, "connect_invalidation", connect)
    proxy_server.ProxyConfig().start_cache_invalidation_subscriber(
        redis_cache=RedisCache(host="localhost", port=6379), user_api_key_cache=UserApiKeyCache()
    )
    yield Worker(UserApiKeyCache(), subscribed[0])
    _forget_cached_mcp_credentials()


def _saved_mcp_rows(*user_ids: str) -> Mapping[str, Sequence[Mapping[str, object]]]:
    return {
        "mcp_credentials": [
            {"user_id": u, "server_id": server_id, "credential_b64": encrypt_value_helper(f"{server_id}-of-{u}")}
            for u in user_ids
            for server_id in ("byok", _OAUTH_SERVER_ID)
        ],
        "mcp_env_vars": [
            {"user_id": u, "server_id": "env", "values_b64": encrypt_value_helper(json.dumps({"TOKEN": f"env-of-{u}"}))}
            for u in user_ids
        ],
        "sso_assertions": [
            {"user_id": u, "assertion_b64": encrypt_value_helper(json.dumps({"id_token": f"assertion-of-{u}"}))}
            for u in user_ids
        ],
    }


async def _usable_mcp_credentials(user_id: str) -> Mapping[str, str | None]:
    caller: Final = UserAPIKeyAuth(user_id=user_id)
    assertion: Final = await fetch_sso_identity_assertion(user_id)
    return {
        "byok": await _get_byok_credential(_BYOK_SERVER, caller),
        "oauth": await mcp_per_user_token_cache.get(user_id, _OAUTH_SERVER_ID),
        "env": (await global_mcp_server_manager._load_user_env_vars(_ENV_SERVER, caller)).get("TOKEN"),
        "assertion": None if assertion is None else assertion.id_token.get_secret_value(),
    }


async def _sign_in_to_oauth_server(*user_ids: str) -> None:
    for user_id in user_ids:
        await mcp_per_user_token_cache.set(user_id, _OAUTH_SERVER_ID, f"oauth-of-{user_id}", ttl=600)


def _all_credentials_of(user_id: str) -> Mapping[str, str]:
    return {name: f"{name}-of-{user_id}" for name in ("byok", "oauth", "env", "assertion")}


_NO_CREDENTIALS: Final = {"byok": None, "oauth": None, "env": None, "assertion": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [_delete, _delete_through_scim_or_user_delete])
async def test_user_deletes_revoke_the_users_mcp_credentials_on_every_worker(
    delete: Callable[..., Awaitable[object]], mcp_worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    invalidation, channel_double = channel()
    monkeypatch.setattr(proxy_server.proxy_config, "cache_invalidation", invalidation)
    users: Final = ("mcp-u1", "mcp-u2", "mcp-keep")
    prisma: Final = _FakePrisma(users=[_user(u) for u in users], **_saved_mcp_rows(*users))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    await _sign_in_to_oauth_server(*users)
    for user_id in users:
        assert await _usable_mcp_credentials(user_id) == _all_credentials_of(user_id)

    _ = await delete(prisma, ["mcp-u1", "mcp-u2"])

    db: Final = prisma.db
    for table in (db.litellm_mcpusercredentials, db.litellm_mcpuserenvvars, db.litellm_ssoidentityassertion):
        assert {row["user_id"] for row in table.rows} == {"mcp-keep"}
    assert await _usable_mcp_credentials("mcp-u1") == _NO_CREDENTIALS
    assert await _usable_mcp_credentials("mcp-u2") == _NO_CREDENTIALS
    assert await _usable_mcp_credentials("mcp-keep") == _all_credentials_of("mcp-keep")

    _forget_cached_mcp_credentials()
    before_the_delete: Final = _FakePrisma(**_saved_mcp_rows(*users))
    monkeypatch.setattr(proxy_server, "prisma_client", before_the_delete)
    await _sign_in_to_oauth_server(*users)
    for user_id in users:
        assert await _usable_mcp_credentials(user_id) == _all_credentials_of(user_id)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    for message in channel_double.published:
        mcp_worker.apply(message)

    assert await _usable_mcp_credentials("mcp-u1") == _NO_CREDENTIALS
    assert await _usable_mcp_credentials("mcp-u2") == _NO_CREDENTIALS
    assert await _usable_mcp_credentials("mcp-keep") == _all_credentials_of("mcp-keep")


@pytest.mark.asyncio
async def test_a_rolled_back_user_delete_keeps_the_users_mcp_credentials_working(
    mcp_worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    prisma: Final = _FakePrisma(users=[_user("mcp-u1")], fail_commit=True, **_saved_mcp_rows("mcp-u1"))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    await _sign_in_to_oauth_server("mcp-u1")

    results: Final = await _delete(prisma, ["mcp-u1"])

    assert [r.success for r in results] == [False]
    assert await _usable_mcp_credentials("mcp-u1") == _all_credentials_of("mcp-u1")
