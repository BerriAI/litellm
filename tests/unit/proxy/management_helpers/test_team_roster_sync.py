import asyncio
import copy
import hashlib
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Final, Literal

import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm.proxy.common_utils.cache_invalidation_pubsub as pubsub_module
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, Member, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_helpers.access_group_team_sync import USER_IDS_ADVISORY_LOCK_SQL
from litellm.proxy.management_helpers.team_roster_sync import (
    MembersMissing,
    RosterDelta,
    RosterPlan,
    RosterSync,
    RosterTarget,
    TeamGone,
    new_team_request_with_defaults,
    sync_team_roster,
)
from tests.unit.proxy.rust_auth_stores import JwtMapping, RustAuthStores, install_rust_auth_stores
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.cache_invalidation import CacheInvalidation
from tests.unit.redis.stores.auth_cache_double import FakeAuthCache, shared_cache
from tests.unit.redis.stores.cache_invalidation_double import FakeChannel

ADMIN: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin")
TEAM: Final = "t1"
READS: Final = ("query_raw", "teamtable.find_unique", "usertable.find_many", "budgettable.find_unique")
_STRINGS: Final = TypeAdapter(list[str])
_FILTER: Final = TypeAdapter(dict[str, object])
_FILTERS: Final = TypeAdapter(list[dict[str, object]])
_MEMBERS: Final = TypeAdapter(list[Member])


@pytest.fixture(autouse=True)
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


class _UserRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    user_id: str
    user_email: str | None = None
    teams: list[str] = []


class _Record(BaseModel):
    """Attribute access like a Prisma row, over whatever columns the test seeded."""

    model_config = ConfigDict(extra="allow")


class _Ledger:
    """Every statement the fake ran, shared by reference so a transaction snapshot never forks it."""

    def __init__(self) -> None:
        self.statements: list[str] = []
        self.locked_users: list[list[str]] = []

    def __deepcopy__(self, memo: dict[int, object]) -> "_Ledger":
        return self


def _clause_matches(row: Mapping[str, object], field: str, clause: object) -> bool:
    if field == "OR":
        return any(_matches(row, inner) for inner in _FILTERS.validate_python(clause))
    if field == "AND":
        return all(_matches(row, inner) for inner in _FILTERS.validate_python(clause))
    if field == "NOT":
        return not _matches(row, _FILTER.validate_python(clause))
    if not isinstance(clause, dict):
        return row.get(field) == clause
    operator = _FILTER.validate_python(clause)
    if "in" in operator:
        if operator.get("mode") == "insensitive":
            return str(row.get(field)).casefold() in {
                value.casefold() for value in _STRINGS.validate_python(operator["in"])
            }
        return row.get(field) in set(_STRINGS.validate_python(operator["in"]))
    if "has" in operator:
        return operator["has"] in _STRINGS.validate_python(row.get(field) or [])
    raise AssertionError(f"unsupported filter {field}={clause!r}")


def _matches(row: Mapping[str, object], where: Mapping[str, object]) -> bool:
    return all(_clause_matches(row, field, clause) for field, clause in where.items())


class _Rows:
    """A list-backed Prisma table over the filters the roster sync issues."""

    def __init__(self, name: str, ledger: _Ledger, rows: Sequence[Mapping[str, object]] = ()) -> None:
        self.name = name
        self.ledger = ledger
        self.rows: list[dict[str, object]] = [dict(r) for r in rows]

    def _ran(self, method: str) -> None:
        self.ledger.statements.append(f"{self.name}.{method}")

    async def find_many(self, where: Mapping[str, object]) -> list[_Record]:
        self._ran("find_many")
        return [_Record.model_validate(r) for r in self.rows if _matches(r, where)]

    async def find_unique(self, where: Mapping[str, object]) -> _Record | None:
        self._ran("find_unique")
        return next((_Record.model_validate(r) for r in self.rows if _matches(r, where)), None)

    async def create(self, data: Mapping[str, object]) -> _Record:
        self._ran("create")
        self.rows.append(dict(data))
        return _Record.model_validate(data)

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> _Record | None:
        self._ran("update")
        row: Final = next((r for r in self.rows if _matches(r, where)), None)
        if row is None:
            return None
        row.update(data)
        return _Record.model_validate(row)

    async def delete_many(self, where: Mapping[str, object]) -> int:
        self._ran("delete_many")
        before = len(self.rows)
        self.rows = [r for r in self.rows if not _matches(r, where)]
        return before - len(self.rows)

    async def create_many(self, data: Sequence[Mapping[str, object]], skip_duplicates: bool = False) -> int:
        self._ran("create_many")
        present = {(r.get("team_id"), r.get("user_id")) for r in self.rows}
        fresh = [dict(r) for r in data if not (skip_duplicates and (r.get("team_id"), r.get("user_id")) in present)]
        self.rows.extend(fresh)
        return len(fresh)


class _UserTable:
    def __init__(self, ledger: _Ledger, users: Sequence[_UserRow]) -> None:
        self.ledger = ledger
        self.rows: dict[str, _UserRow] = {u.user_id: u for u in users}

    async def find_many(
        self,
        where: Mapping[str, object],
        *,
        take: int | None = None,
        skip: int | None = None,
        order: Mapping[str, str] | None = None,
    ) -> list[_UserRow]:
        self.ledger.statements.append("usertable.find_many")
        return [u for u in self.rows.values() if _matches(u.model_dump(), where)]

    def deactivate(self, user_id: str) -> list[dict[str, object]]:
        self.ledger.statements.append("usertable.deactivate")
        user: Final = self.rows.get(user_id)
        if user is None:
            return []
        metadata: Final = {**(user.model_dump().get("metadata") or {}), "scim_active": False}
        self.rows[user_id] = user.model_copy(update={"metadata": metadata})
        return [{"metadata": metadata}]

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, Mapping[str, Sequence[str]]]) -> int:
        self.ledger.statements.append("usertable.update_many")
        hit = [u for u in self.rows.values() if _matches(u.model_dump(), where)]
        for user in hit:
            self.rows[user.user_id] = user.model_copy(update={"teams": [*user.teams, *data["teams"]["push"]]})
        return len(hit)

    def detach(self, team_id: str, user_ids: Sequence[str]) -> None:
        for user in (self.rows[user_id] for user_id in user_ids if user_id in self.rows):
            self.rows[user.user_id] = user.model_copy(update={"teams": [t for t in user.teams if t != team_id]})


class _TeamTable:
    def __init__(self, ledger: _Ledger, teams: Sequence[LiteLLM_TeamTable], deleted_before_update: bool) -> None:
        """``deleted_before_update`` stands for a team delete that commits after the roster read, before its write."""
        self.ledger = ledger
        self.rows: dict[str, LiteLLM_TeamTable] = {t.team_id: t for t in teams}
        self.deleted_before_update = deleted_before_update

    async def find_unique(self, where: Mapping[str, str]) -> LiteLLM_TeamTable | None:
        self.ledger.statements.append("teamtable.find_unique")
        return self.rows.get(where["team_id"])

    async def count(self) -> int:
        return len(self.rows)

    async def create(self, data: Mapping[str, object], include: object = None) -> LiteLLM_TeamTable:
        self.ledger.statements.append("teamtable.create")
        team: Final = LiteLLM_TeamTable.model_validate(data)
        self.rows[team.team_id] = team
        return team

    async def update(self, where: Mapping[str, str], data: Mapping[str, str]) -> LiteLLM_TeamTable | None:
        self.ledger.statements.append("teamtable.update")
        if self.deleted_before_update:
            return None
        roster = _MEMBERS.validate_json(data["members_with_roles"])
        updated = self.rows[where["team_id"]].model_copy(
            update={"members_with_roles": roster, "updated_at": datetime(2026, 1, 1, tzinfo=UTC)}
        )
        self.rows[where["team_id"]] = updated
        return updated


class _Db:
    def __init__(
        self,
        ledger: _Ledger,
        users: Sequence[_UserRow],
        teams: Sequence[LiteLLM_TeamTable],
        memberships: Sequence[tuple[str, str]],
        tokens: Sequence[Mapping[str, object]],
        budgets: Sequence[Mapping[str, object]],
        team_deleted_before_update: bool = False,
    ) -> None:
        self.litellm_usertable = _UserTable(ledger, users)
        self.litellm_teamtable = _TeamTable(ledger, teams, team_deleted_before_update)
        self.litellm_teammembership = _Rows(
            "teammembership", ledger, [{"team_id": t, "user_id": u, "budget_id": None} for t, u in memberships]
        )
        self.litellm_verificationtoken = _Rows("verificationtoken", ledger, tokens)
        self.litellm_deletedverificationtoken = _Rows("deletedverificationtoken", ledger)
        self.litellm_budgettable = _Rows("budgettable", ledger, budgets)
        self.litellm_auditlog = _Rows("auditlog", ledger)
        self.organization_roles: dict[tuple[str, str], str] = {}

    async def query_raw(self, sql: str, *args: object) -> list[dict[str, object]]:
        assert """|| '{"scim_active": false}'::jsonb""" in sql
        return self.litellm_usertable.deactivate(str(args[0]))

    @asynccontextmanager
    async def tx(self):
        snapshot: Final = copy.deepcopy(self)
        try:
            yield _Tx(self, self.litellm_teamtable.ledger)
        except BaseException:
            self.__dict__.update(snapshot.__dict__)
            raise


class _Tx:
    def __init__(self, db: _Db, ledger: _Ledger) -> None:
        self.litellm_usertable = db.litellm_usertable
        self.litellm_teamtable = db.litellm_teamtable
        self.litellm_teammembership = db.litellm_teammembership
        self.litellm_verificationtoken = db.litellm_verificationtoken
        self.litellm_deletedverificationtoken = db.litellm_deletedverificationtoken
        self.litellm_budgettable = db.litellm_budgettable
        self.organization_roles = db.organization_roles
        self.ledger = ledger

    async def query_raw(self, sql: str, *args: object) -> list[dict[str, object]]:
        self.ledger.statements.append("query_raw")
        if "LiteLLM_AccessGroupTable" in sql or "SELECT access_group_ids" in sql:
            return []
        if "SELECT members_with_roles" in sql:
            team: Final = self.litellm_teamtable.rows.get(str(args[0]))
            return [{"members_with_roles": [member.model_dump() for member in team.members_with_roles]}] if team else []
        if sql == USER_IDS_ADVISORY_LOCK_SQL:
            return [{"locked": False}]
        if "pg_advisory_xact_lock" in sql:
            assert args == (TEAM,)
            return [{"locked": False}]
        strict: Final = proxy_server.general_settings.get("strict_organization_membership") is True
        assert sql.endswith(f'ORDER BY user_id COLLATE "C" FOR {"NO KEY " if strict else ""}UPDATE')
        user_ids = _STRINGS.validate_python(args[0])
        self.ledger.locked_users.append(user_ids)
        return [{"user_id": user_id} for user_id in user_ids if user_id in self.litellm_usertable.rows]

    async def execute_raw(self, sql: str, *args: object) -> int:
        self.ledger.statements.append("execute_raw")
        if 'INSERT INTO "LiteLLM_OrganizationMembership"' in sql:
            return self._add_organization_memberships(str(args[0]), _STRINGS.validate_python(args[1]), str(args[2]))
        assert "array_remove(teams, $1)" in sql
        user_ids = _STRINGS.validate_python(args[1])
        self.litellm_usertable.detach(str(args[0]), user_ids)
        return len(user_ids)

    def _add_organization_memberships(self, team_id: str, user_ids: Sequence[str], role: str) -> int:
        organization_id: Final = self.litellm_teamtable.rows[team_id].organization_id
        missing: Final = [
            (user_id, organization_id)
            for user_id in user_ids
            if organization_id is not None
            and user_id in self.litellm_usertable.rows
            and (user_id, organization_id) not in self.organization_roles
        ]
        self.organization_roles.update(dict.fromkeys(missing, role))
        return len(missing)


class _FakePrisma:
    def __init__(
        self,
        users: Sequence[_UserRow] = (),
        teams: Sequence[LiteLLM_TeamTable] = (),
        memberships: Sequence[tuple[str, str]] = (),
        tokens: Sequence[Mapping[str, object]] = (),
        budgets: Sequence[Mapping[str, object]] = (),
        fail_commit: bool = False,
        replica_teams: Sequence[LiteLLM_TeamTable] | None = None,
        team_deleted_before_update: bool = False,
    ) -> None:
        """``db`` is the routed client, which a read replica may serve; ``writer_db`` is the writer."""
        self.ledger = _Ledger()
        self.writer_db = _Db(self.ledger, users, teams, memberships, tokens, budgets, team_deleted_before_update)
        self.db = (
            _Db(self.ledger, users, replica_teams, memberships, tokens, budgets)
            if replica_teams is not None
            else self.writer_db
        )
        self._fail_commit = fail_commit
        self.transactions = 0

    async def get_data(self, *, team_id: str, table_name: str, query_type: str) -> LiteLLM_TeamTable | None:
        assert (table_name, query_type) == ("team", "find_unique")
        return self.writer_db.litellm_teamtable.rows.get(team_id)

    def jsonify_team_object(self, db_data: Mapping[str, object]) -> Mapping[str, object]:
        return db_data

    @asynccontextmanager
    async def tx(self, *, timeout: object = None):
        self.transactions += 1
        snapshot = copy.deepcopy(self.writer_db)
        try:
            yield _Tx(self.writer_db, self.ledger)
            if self._fail_commit:
                raise RuntimeError("connection reset")
        except BaseException:
            self.writer_db.__dict__.update(snapshot.__dict__)
            raise


def _member(user_id: str, role: Literal["admin", "user"] = "user") -> Member:
    return Member(user_id=user_id, user_email=f"{user_id}@example.com", role=role)


def _team(
    *members: Member,
    default_team_member_models: list[str] | None = None,
    metadata: dict[str, object] | None = None,
) -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(
        team_id=TEAM,
        members_with_roles=list(members),
        default_team_member_models=default_team_member_models,
        metadata=metadata,
    )


def _user(user_id: str, *teams: str) -> _UserRow:
    return _UserRow(user_id=user_id, user_email=f"{user_id}@example.com", teams=list(teams))


def _roster(prisma: _FakePrisma) -> list[tuple[str | None, str]]:
    return [(m.user_id, m.role) for m in prisma.writer_db.litellm_teamtable.rows[TEAM].members_with_roles]


def _memberships(prisma: _FakePrisma) -> list[tuple[object, object]]:
    return sorted((r["team_id"], r["user_id"]) for r in prisma.writer_db.litellm_teammembership.rows)


def _membership_budget(prisma: _FakePrisma, user_id: str) -> object:
    return next(r["budget_id"] for r in prisma.writer_db.litellm_teammembership.rows if r["user_id"] == user_id)


def _teams_of(prisma: _FakePrisma, user_id: str) -> list[str]:
    return prisma.writer_db.litellm_usertable.rows[user_id].teams


def _tokens(prisma: _FakePrisma) -> set[object]:
    return {r["token"] for r in prisma.writer_db.litellm_verificationtoken.rows}


def _writes(prisma: _FakePrisma) -> list[str]:
    return [s for s in prisma.ledger.statements if s not in READS]


def _cache_with(*keys: AuthObject) -> UserApiKeyCache:
    cache = UserApiKeyCache()
    for key in keys:
        cache.set_cache(key=key, value={"cache_key": key.key})
    return cache


async def _sync(prisma: _FakePrisma, plan: RosterPlan, cache: UserApiKeyCache | None = None):
    return await sync_team_roster(
        prisma_client=prisma,  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        team_id=TEAM,
        plan=plan,
        user_api_key_dict=ADMIN,
        litellm_proxy_admin_name="default_user_id",
        user_api_key_cache=cache or UserApiKeyCache(),
        proxy_logging_obj=None,
    )


@pytest.mark.asyncio
async def test_target_adds_the_missing_members_and_removes_the_extra_ones():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM, "t2"), _user("carol")],
        teams=[_team(_member("alice", role="admin"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
    )
    cache = _cache_with(AuthObject.user("bob"), AuthObject.user("carol"), AuthObject.team(TEAM))

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"alice", "carol"})), cache)

    assert isinstance(outcome, RosterSync)
    assert (outcome.added, outcome.removed) == (frozenset({"carol"}), frozenset({"bob"}))
    written = prisma.writer_db.litellm_teamtable.rows[TEAM]
    assert written.updated_at is not None and outcome.team.updated_at == written.updated_at
    assert [(m.user_id, m.user_email, m.role) for m in outcome.team.members_with_roles] == [
        ("alice", "alice@example.com", "admin"),
        ("carol", "carol@example.com", "user"),
    ]
    assert _roster(prisma) == [("alice", "admin"), ("carol", "user")]
    assert _memberships(prisma) == [(TEAM, "alice"), (TEAM, "carol")]
    assert (_teams_of(prisma, "bob"), _teams_of(prisma, "carol")) == (["t2"], [TEAM])
    assert (
        cache.get_cache(AuthObject.user("bob")),
        cache.get_cache(AuthObject.user("carol")),
        cache.get_cache(AuthObject.team(TEAM)),
    ) == (None, None, None)


@pytest.mark.asyncio
async def test_delta_touches_only_the_named_members_and_tolerates_drift():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM), _user("carol", TEAM), _user("dave")],
        teams=[_team(_member("alice"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob"), (TEAM, "carol")],
    )

    outcome = await _sync(prisma, RosterDelta(add=frozenset({"alice", "carol"}), remove=frozenset({"bob", "dave"})))

    assert isinstance(outcome, RosterSync)
    assert (outcome.added, outcome.removed) == (frozenset({"carol"}), frozenset({"bob"}))
    assert _roster(prisma) == [("alice", "user"), ("carol", "user")]
    assert _memberships(prisma) == [(TEAM, "alice"), (TEAM, "carol")]
    assert (_teams_of(prisma, "alice"), _teams_of(prisma, "carol"), _teams_of(prisma, "bob")) == (
        [TEAM],
        [TEAM],
        [],
    )


@pytest.mark.asyncio
async def test_a_plan_matching_the_roster_only_takes_the_lock_and_leaves_the_cached_team_in_place():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM)],
        teams=[_team(_member("alice"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
    )
    cache = _cache_with(AuthObject.team(TEAM))

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"alice", "bob"})), cache)

    assert isinstance(outcome, RosterSync)
    assert (outcome.added, outcome.removed) == (frozenset(), frozenset())
    assert prisma.ledger.statements == ["query_raw", "teamtable.find_unique", "usertable.find_many"]
    assert cache.get_cache(AuthObject.team(TEAM)) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plan",
    [RosterTarget(member_ids=frozenset({"alice", "bob"})), RosterDelta(add=frozenset({"bob"}), remove=frozenset())],
)
async def test_a_roster_member_the_plan_names_gets_the_team_back_on_their_user_row(plan: RosterPlan):
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", "t2")],
        teams=[_team(_member("alice", role="admin"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
    )
    cache = _cache_with(AuthObject.user("alice"), AuthObject.user("bob"))

    outcome = await _sync(prisma, plan, cache)

    assert isinstance(outcome, RosterSync)
    assert (outcome.added, outcome.removed, outcome.restored) == (frozenset(), frozenset(), frozenset({"bob"}))
    assert (_teams_of(prisma, "alice"), _teams_of(prisma, "bob")) == ([TEAM], ["t2", TEAM])
    assert _roster(prisma) == [("alice", "admin"), ("bob", "user")]
    assert (cache.get_cache(AuthObject.user("alice")), cache.get_cache(AuthObject.user("bob"))) == (
        {"cache_key": AuthObject.user("alice").key},
        None,
    )


@pytest.mark.asyncio
async def test_a_roster_member_the_target_drops_is_removed_without_getting_the_team_back():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob"), _user("carol")],
        teams=[_team(_member("alice"), _member("bob"), _member("carol"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob"), (TEAM, "carol")],
    )

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"alice", "carol"})))

    assert isinstance(outcome, RosterSync)
    assert (outcome.added, outcome.removed, outcome.restored) == (frozenset(), frozenset({"bob"}), frozenset({"carol"}))
    assert (_teams_of(prisma, "alice"), _teams_of(prisma, "bob"), _teams_of(prisma, "carol")) == ([TEAM], [], [TEAM])
    assert _roster(prisma) == [("alice", "user"), ("carol", "user")]


@pytest.mark.asyncio
async def test_a_delta_naming_nobody_reads_the_team_without_the_lock_or_a_transaction():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM)],
        teams=[_team(_member("alice"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
    )

    outcome = await _sync(prisma, RosterDelta(add=frozenset(), remove=frozenset()))

    assert isinstance(outcome, RosterSync)
    assert [m.user_id for m in outcome.team.members_with_roles] == ["alice", "bob"]
    assert (outcome.added, outcome.removed) == (frozenset(), frozenset())
    assert prisma.ledger.statements == ["teamtable.find_unique"]
    assert prisma.transactions == 0


@pytest.mark.asyncio
async def test_a_delta_naming_nobody_reads_the_team_from_the_writer_not_the_replica():
    prisma = _FakePrisma(
        teams=[_team(_member("alice")).model_copy(update={"team_alias": "renamed"})],
        replica_teams=[_team(_member("alice")).model_copy(update={"team_alias": "stale"})],
    )

    outcome = await _sync(prisma, RosterDelta(add=frozenset(), remove=frozenset()))

    assert isinstance(outcome, RosterSync)
    assert outcome.team.team_alias == "renamed"


@pytest.mark.asyncio
async def test_every_member_row_the_plan_touches_is_locked_in_id_order_before_the_first_write():
    prisma = _FakePrisma(
        users=[_user("carol", TEAM), _user("alice"), _user("bob")],
        teams=[_team(_member("carol"))],
        memberships=[(TEAM, "carol")],
    )

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"bob", "alice"})))

    assert isinstance(outcome, RosterSync)
    assert (outcome.added, outcome.removed) == (frozenset({"alice", "bob"}), frozenset({"carol"}))
    assert prisma.ledger.locked_users == [["alice", "bob", "carol"]]
    first_write = next(index for index, statement in enumerate(prisma.ledger.statements) if statement not in READS)
    assert prisma.ledger.statements.index("query_raw", 1) < first_write


@pytest.mark.asyncio
async def test_a_deleted_team_answers_team_gone_without_writing():
    prisma = _FakePrisma(users=[_user("alice")])

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"alice"})))

    assert outcome == TeamGone(team_id=TEAM)
    assert _writes(prisma) == []


@pytest.mark.asyncio
async def test_a_team_deleted_before_the_roster_write_answers_team_gone_and_rolls_back_the_member_writes():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob")],
        teams=[_team(_member("alice"))],
        memberships=[(TEAM, "alice")],
        tokens=[{"token": "k-alice", "user_id": "alice", "team_id": TEAM}],
        team_deleted_before_update=True,
    )
    cache = _cache_with(AuthObject.virtual_key("k-alice"), AuthObject.user("alice"))

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"bob"})), cache)

    assert outcome == TeamGone(team_id=TEAM)
    assert _memberships(prisma) == [(TEAM, "alice")]
    assert (_teams_of(prisma, "alice"), _teams_of(prisma, "bob")) == ([TEAM], [])
    assert _tokens(prisma) == {"k-alice"}
    assert prisma.writer_db.litellm_deletedverificationtoken.rows == []
    assert cache.get_cache(AuthObject.virtual_key("k-alice")) is not None
    assert cache.get_cache(AuthObject.user("alice")) is not None


@pytest.mark.asyncio
async def test_an_unknown_member_answers_members_missing_and_leaves_the_roster_alone():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM)],
        teams=[_team(_member("alice"))],
        memberships=[(TEAM, "alice")],
    )

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"zed", "ghost"})))

    assert outcome == MembersMissing(team_id=TEAM, user_ids=("ghost", "zed"))
    assert _roster(prisma) == [("alice", "user")]
    assert _memberships(prisma) == [(TEAM, "alice")]
    assert _teams_of(prisma, "alice") == [TEAM]
    assert _writes(prisma) == []


@pytest.mark.asyncio
async def test_an_unknown_member_answers_members_missing_without_restoring_a_retained_member():
    prisma = _FakePrisma(
        users=[_user("alice")],
        teams=[_team(_member("alice"))],
        memberships=[(TEAM, "alice")],
    )

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"alice", "ghost"})))

    assert outcome == MembersMissing(team_id=TEAM, user_ids=("ghost",))
    assert _teams_of(prisma, "alice") == []
    assert _writes(prisma) == []


@pytest.mark.asyncio
async def test_added_members_each_get_a_budget_when_the_team_scopes_member_models():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("carol"), _user("dave")],
        teams=[_team(_member("alice"), default_team_member_models=["gpt-x"])],
        memberships=[(TEAM, "alice")],
    )

    await _sync(prisma, RosterDelta(add=frozenset({"carol", "dave"}), remove=frozenset()))

    budgets = prisma.writer_db.litellm_budgettable.rows
    assert [(b["allowed_models"], b["created_by"], b["updated_by"]) for b in budgets] == [
        (("gpt-x",), "admin", "admin")
    ] * 2
    assert {_membership_budget(prisma, "carol"), _membership_budget(prisma, "dave")} == {
        b["budget_id"] for b in budgets
    }
    assert len({b["budget_id"] for b in budgets}) == 2
    assert _membership_budget(prisma, "alice") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budgets", "expected_budget_id"),
    [([{"budget_id": "b-team"}], "b-team"), ([], None)],
    ids=["budget-row-present", "budget-row-gone"],
)
async def test_added_members_link_the_team_member_budget_when_the_team_names_one(
    budgets: list[dict[str, object]], expected_budget_id: str | None
):
    prisma = _FakePrisma(
        users=[_user("carol")],
        teams=[_team(metadata={"team_member_budget_id": "b-team"})],
        budgets=budgets,
    )

    await _sync(prisma, RosterDelta(add=frozenset({"carol"}), remove=frozenset()))

    assert _membership_budget(prisma, "carol") == expected_budget_id
    assert len(prisma.writer_db.litellm_budgettable.rows) == len(budgets)


@pytest.mark.asyncio
async def test_removed_members_lose_their_team_keys_and_every_cache_entry_for_them(
    rust_auth_stores: RustAuthStores,
):
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM, "t2")],
        teams=[_team(_member("alice"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
        tokens=[
            {"token": "k-bob", "user_id": "bob", "team_id": TEAM},
            {"token": "k-bob-personal", "user_id": "bob"},
            {"token": "k-alice", "user_id": "alice", "team_id": TEAM},
        ],
    )
    rust_auth_stores.jwt_key_mapping.mappings.append(
        JwtMapping(token="k-bob", jwt_claim_name="sub", jwt_claim_value="bob-claim")
    )
    jwt_key = AuthObject.jwt_key_mapping("sub", "bob-claim", None)
    cache = _cache_with(
        AuthObject.virtual_key("k-bob"), AuthObject.virtual_key("k-alice"), jwt_key, AuthObject.user("bob")
    )

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset({"alice"})), cache)

    assert isinstance(outcome, RosterSync) and outcome.removed == frozenset({"bob"})
    assert _tokens(prisma) == {"k-bob-personal", "k-alice"}
    assert [(r["token"], r["deleted_by"]) for r in prisma.writer_db.litellm_deletedverificationtoken.rows] == [
        ("k-bob", "admin")
    ]
    assert _teams_of(prisma, "bob") == ["t2"]
    assert (
        cache.get_cache(AuthObject.virtual_key("k-bob")),
        cache.get_cache(jwt_key),
        cache.get_cache(AuthObject.user("bob")),
    ) == (None, None, None)
    assert cache.get_cache(AuthObject.virtual_key("k-alice")) is not None


def _install_channel(monkeypatch: pytest.MonkeyPatch, handle: FakeChannel) -> None:
    monkeypatch.setattr(proxy_server.proxy_config, "cache_invalidation", CacheInvalidation(handle))


def _broadcast_keys(handle: FakeChannel) -> frozenset[str]:
    return frozenset(cache_key for cache_key, _, _ in handle.published)


async def _until_reached_or_done(signal: asyncio.Event, sync: "asyncio.Task[object]") -> None:
    reached: Final = asyncio.create_task(signal.wait())
    _ = await asyncio.wait((reached, sync), return_when=asyncio.FIRST_COMPLETED)
    _ = reached.cancel()
    _ = await asyncio.gather(reached, return_exceptions=True)
    if not signal.is_set():
        await sync
        pytest.fail("Operation ended before reaching the expected boundary")


@pytest.mark.asyncio
async def test_removing_hundreds_of_members_at_once_broadcasts_every_key_and_member_eviction(
    monkeypatch: pytest.MonkeyPatch,
):
    handle: Final = FakeChannel()
    _install_channel(monkeypatch, handle)
    removed = [f"u{index:03d}" for index in range(500)]
    prisma = _FakePrisma(
        users=[_user(u, TEAM) for u in removed],
        teams=[_team(*(_member(u) for u in removed))],
        memberships=[(TEAM, u) for u in removed],
        tokens=[{"token": f"key-{u}-{k}", "user_id": u, "team_id": TEAM} for u in removed for k in range(3)],
    )

    outcome = await _sync(prisma, RosterTarget(member_ids=frozenset()))

    assert isinstance(outcome, RosterSync) and outcome.removed == frozenset(removed)
    broadcast: Final = _broadcast_keys(handle)
    assert {f"key-{u}-{k}" for u in removed for k in range(3)} <= broadcast
    assert set(removed) <= broadcast


class _WedgedChannel(FakeChannel):
    """Holds every bulk broadcast until ``release`` is set; ``reached`` is set once one started."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.reached = asyncio.Event()

    async def broadcast_evictions(self, cache_keys: Sequence[str]) -> None:
        self.reached.set()
        await self.release.wait()
        await super().broadcast_evictions(cache_keys)


@pytest.mark.asyncio
async def test_removing_members_clears_this_worker_before_waiting_on_a_wedged_broadcast(
    monkeypatch: pytest.MonkeyPatch,
):
    handle: Final = _WedgedChannel()
    _install_channel(monkeypatch, handle)
    removed = [f"u{index:03d}" for index in range(300)]
    token_of = {u: hashlib.sha256(f"key-{u}".encode()).hexdigest() for u in removed}
    member_keys = [
        key
        for u in removed
        for key in (
            AuthObject.user(u),
            AuthObject.virtual_key(token_of[u]),
            AuthObject.team_membership(team_id=TEAM, user_id=u),
            AuthObject.team_membership_reservation(user_id=u, team_id=TEAM),
        )
    ]  # comprehension-ok: a test fixture listing each member's four cache keys
    cache = UserApiKeyCache(max_size_in_memory=5_000)
    for key in member_keys:
        cache.set_local(key, {"cache_key": key.key}, None)
    seeded = [key for key in member_keys if cache.get_local(key) is not None]
    prisma = _FakePrisma(
        users=[_user(u, TEAM) for u in removed],
        teams=[_team(*(_member(u) for u in removed))],
        memberships=[(TEAM, u) for u in removed],
        tokens=[{"token": token_of[u], "user_id": u, "team_id": TEAM} for u in removed],
    )

    sync = asyncio.create_task(_sync(prisma, RosterTarget(member_ids=frozenset()), cache))
    await _until_reached_or_done(handle.reached, sync)
    still_cached = [key for key in seeded if cache.get_local(key) is not None]
    handle.release.set()
    outcome = await sync

    assert isinstance(outcome, RosterSync) and outcome.removed == frozenset(removed)
    assert seeded == member_keys
    assert still_cached == []
    assert {key.key for key in member_keys} <= _broadcast_keys(handle)


@pytest.mark.asyncio
async def test_removing_members_clears_the_redis_copies_before_waiting_on_a_wedged_broadcast(
    monkeypatch: pytest.MonkeyPatch,
):
    handle: Final = _WedgedChannel()
    _install_channel(monkeypatch, handle)
    removed = [f"u{index:03d}" for index in range(300)]
    token_of = {u: hashlib.sha256(f"key-{u}".encode()).hexdigest() for u in removed}
    member_keys = [
        key
        for u in removed
        for key in (
            AuthObject.user(u),
            AuthObject.virtual_key(token_of[u]),
            AuthObject.team_membership(team_id=TEAM, user_id=u),
            AuthObject.team_membership_reservation(user_id=u, team_id=TEAM),
        )
    ]  # comprehension-ok: a test fixture listing each member's four cache keys
    cache, redis = shared_cache(FakeAuthCache(redis={key.key: {"cache_key": key.key} for key in member_keys}))
    for key in member_keys:
        cache.set_local(key, {"cache_key": key.key}, None)
    prisma = _FakePrisma(
        users=[_user(u, TEAM) for u in removed],
        teams=[_team(*(_member(u) for u in removed))],
        memberships=[(TEAM, u) for u in removed],
        tokens=[{"token": token_of[u], "user_id": u, "team_id": TEAM} for u in removed],
    )

    sync = asyncio.create_task(_sync(prisma, RosterTarget(member_ids=frozenset()), cache))
    await _until_reached_or_done(handle.reached, sync)
    refilled = [key for key in member_keys if await cache.async_get_cache(key=key) is not None]
    handle.release.set()
    outcome = await sync

    assert isinstance(outcome, RosterSync) and outcome.removed == frozenset(removed)
    assert refilled == []
    assert not any(key.key in redis.redis for key in member_keys)


class _SlowToAcknowledgeRedis(FakeAuthCache):
    def __init__(self, redis: dict[str, object]) -> None:
        super().__init__(redis=redis)
        self.acknowledge = asyncio.Event()
        self.reached = asyncio.Event()

    async def delete(self, keys: Sequence[str]) -> None:
        await super().delete(keys)
        self.reached.set()
        await self.acknowledge.wait()


@pytest.mark.asyncio
async def test_a_removed_members_team_key_cannot_refill_from_redis_while_the_eviction_waits_on_redis(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pubsub_module, "_BULK_EVICTION_WAIT_SECONDS", None)
    token = hashlib.sha256(b"key-bob").hexdigest()
    cache, redis = shared_cache(_SlowToAcknowledgeRedis({token: {"token": token}}))
    cache.set_local(AuthObject.virtual_key(token), {"token": token}, None)
    prisma = _FakePrisma(
        users=[_user("bob", TEAM)],
        teams=[_team(_member("bob"))],
        memberships=[(TEAM, "bob")],
        tokens=[{"token": token, "user_id": "bob", "team_id": TEAM}],
    )

    sync = asyncio.create_task(_sync(prisma, RosterTarget(member_ids=frozenset()), cache))
    await _until_reached_or_done(redis.reached, sync)
    served_while_waiting = await cache.async_get_cache(key=AuthObject.virtual_key(token))
    redis.acknowledge.set()
    outcome = await sync

    assert isinstance(outcome, RosterSync) and outcome.removed == frozenset({"bob"})
    assert served_while_waiting is None
    assert token not in redis.redis


def _removal_of(removed: Sequence[str]) -> tuple[_FakePrisma, set[str]]:
    token_of = {u: hashlib.sha256(f"key-{u}".encode()).hexdigest() for u in removed}
    prisma = _FakePrisma(
        users=[_user(u, TEAM) for u in removed],
        teams=[_team(*(_member(u) for u in removed))],
        memberships=[(TEAM, u) for u in removed],
        tokens=[{"token": token_of[u], "user_id": u, "team_id": TEAM} for u in removed],
    )
    evicted = {
        key.key
        for u in removed
        for key in (
            AuthObject.user(u),
            AuthObject.virtual_key(token_of[u]),
            AuthObject.team_membership(team_id=TEAM, user_id=u),
            AuthObject.team_membership_reservation(user_id=u, team_id=TEAM),
        )
    }  # comprehension-ok: a test fixture listing each member's four cache keys
    return prisma, evicted


async def _broadcast_round_trips(monkeypatch: pytest.MonkeyPatch, size: int) -> tuple[int, int]:
    handle: Final = FakeChannel()
    _install_channel(monkeypatch, handle)
    removed: Final = [f"u{index:03d}" for index in range(size)]
    prisma, _ = _removal_of(removed)
    cache, redis = shared_cache()

    outcome: Final = await _sync(prisma, RosterTarget(member_ids=frozenset()), cache)

    assert isinstance(outcome, RosterSync) and outcome.removed == frozenset(removed)
    single_publishes: Final = len(handle.published) - sum(len(batch) for batch in handle.bulk)
    return len(redis.commands), len(handle.bulk) + single_publishes


@pytest.mark.asyncio
async def test_the_redis_round_trips_do_not_grow_with_the_member_count(monkeypatch: pytest.MonkeyPatch):
    """With a Redis-backed auth cache, removing 850 members used to cost a Redis delete per member."""
    assert await _broadcast_round_trips(monkeypatch, 300) == await _broadcast_round_trips(monkeypatch, 5)


@pytest.mark.asyncio
async def test_a_failed_commit_leaves_every_table_and_cache_entry_as_it_was():
    prisma = _FakePrisma(
        users=[_user("alice", TEAM), _user("bob", TEAM), _user("carol")],
        teams=[_team(_member("alice"), _member("bob"))],
        memberships=[(TEAM, "alice"), (TEAM, "bob")],
        tokens=[{"token": "k-bob", "user_id": "bob", "team_id": TEAM}],
        fail_commit=True,
    )
    cache = _cache_with(AuthObject.virtual_key("k-bob"), AuthObject.user("carol"))

    with pytest.raises(RuntimeError, match="connection reset"):
        await _sync(prisma, RosterTarget(member_ids=frozenset({"alice", "carol"})), cache)

    assert _roster(prisma) == [("alice", "user"), ("bob", "user")]
    assert _memberships(prisma) == [(TEAM, "alice"), (TEAM, "bob")]
    assert (_teams_of(prisma, "bob"), _teams_of(prisma, "carol")) == ([TEAM], [])
    assert _tokens(prisma) == {"k-bob"}
    assert prisma.writer_db.litellm_deletedverificationtoken.rows == []
    assert cache.get_cache(AuthObject.virtual_key("k-bob")) is not None
    assert cache.get_cache(AuthObject.user("carol")) is not None


def _replace_with(member_ids: Sequence[str]) -> RosterPlan:
    return RosterTarget(member_ids=frozenset(member_ids))


def _add(member_ids: Sequence[str]) -> RosterPlan:
    return RosterDelta(add=frozenset(member_ids), remove=frozenset())


def _large_push(size: int) -> tuple[_FakePrisma, list[str], list[str]]:
    old = [f"old-{index:03d}" for index in range(size)]
    new = [f"new-{index:03d}" for index in range(size)]
    prisma = _FakePrisma(
        users=[*(_user(u, TEAM) for u in old), *(_user(u) for u in new)],
        teams=[_team(*(_member(u) for u in old), default_team_member_models=["gpt-x"])],
        memberships=[(TEAM, u) for u in old],
        tokens=[{"token": f"key-{u}", "user_id": u, "team_id": TEAM} for u in old],
    )
    return prisma, old, new


@pytest.mark.asyncio
@pytest.mark.parametrize(("plan_for", "keeps_old"), [(_replace_with, False), (_add, True)], ids=["replace", "add"])
async def test_the_statement_count_does_not_grow_with_the_member_count(
    plan_for: Callable[[Sequence[str]], RosterPlan], keeps_old: bool
):
    """A 500-member push used to run thousands of statements, one batch per member."""
    counts: dict[int, int] = {}
    for size in (5, 500):
        prisma, old, new = _large_push(size)

        outcome = await _sync(prisma, plan_for(new))

        assert isinstance(outcome, RosterSync) and outcome.added == frozenset(new)
        assert {user_id for user_id, _ in _roster(prisma)} == set(new) | (set(old) if keeps_old else set())
        assert _memberships(prisma) == sorted((TEAM, u) for u in [*new, *(old if keeps_old else [])])
        assert all(_teams_of(prisma, u) == [TEAM] for u in new)
        assert _tokens(prisma) == ({f"key-{u}" for u in old} if keeps_old else set())
        counts[size] = len(prisma.ledger.statements)
    assert counts[500] == counts[5]


def _organization_push() -> _FakePrisma:
    """An organization's team that lists ``kept`` and ``drifted``. The user row of ``drifted`` lost the team."""
    prisma: Final = _FakePrisma(
        users=[_user("kept", TEAM), _user("drifted"), _user("new"), _user("org-admin")],
        teams=[_team(_member("kept"), _member("drifted")).model_copy(update={"organization_id": "org-1"})],
        memberships=[(TEAM, "kept"), (TEAM, "drifted")],
    )
    prisma.writer_db.organization_roles[("org-admin", "org-1")] = "org_admin"
    return prisma


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [True, False])
async def test_strict_membership_makes_each_member_the_sync_puts_on_the_team_an_organization_member(
    monkeypatch: pytest.MonkeyPatch, strict: bool
):
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)
    prisma: Final = _organization_push()

    outcome: Final = await _sync(prisma, _replace_with(["kept", "drifted", "new", "org-admin"]))

    assert isinstance(outcome, RosterSync)
    assert (outcome.added, outcome.restored) == ({"new", "org-admin"}, {"drifted"})
    assert prisma.writer_db.organization_roles == {
        ("org-admin", "org-1"): "org_admin",
        **({("new", "org-1"): "internal_user", ("drifted", "org-1"): "internal_user"} if strict else {}),
    }
    assert prisma.ledger.statements.count("execute_raw") == (1 if strict else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("plan", [_add(["new", "ghost"]), _add(["kept"])], ids=["unknown-member", "nothing-to-do"])
async def test_strict_membership_leaves_the_organization_alone_when_the_sync_puts_nobody_on_the_team(
    monkeypatch: pytest.MonkeyPatch, plan: RosterPlan
):
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    prisma: Final = _organization_push()

    await _sync(prisma, plan)

    assert prisma.writer_db.organization_roles == {("org-admin", "org-1"): "org_admin"}


def test_team_defaults_preserve_fields_outside_sso_model_without_mutating_configuration(
    monkeypatch: pytest.MonkeyPatch,
):
    import litellm

    defaults: Final = {
        "models": ["allowed-model"],
        "max_budget": 12.0,
        "default_team_member_models": ["member-model"],
        "metadata": {"environment": "production"},
    }
    original: Final = copy.deepcopy(defaults)
    monkeypatch.setattr(litellm, "default_team_params", defaults)
    request: Final = new_team_request_with_defaults("new-team", "New team", (), {"managed_by": "scim"})
    assert request.models == ["allowed-model"]
    assert request.max_budget == 12.0
    assert request.default_team_member_models == ["member-model"]
    assert request.metadata == {"environment": "production", "managed_by": "scim"}
    assert defaults == original
