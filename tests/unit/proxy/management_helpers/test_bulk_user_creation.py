import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
from prisma.errors import UniqueViolationError
from pydantic import BaseModel, ConfigDict, ValidationError

import litellm
import litellm.proxy.proxy_server as proxy_server
from litellm.caching.caching import DualCache
from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, Member, UserAPIKeyAuth
from litellm.proxy.list_api.common import ManagementProblem
from litellm.proxy.management_helpers.bulk_user_creation import bulk_create_users
from litellm.types.proxy.management_endpoints.internal_user_endpoints import (
    BulkNewUserItem,
    BulkNewUserRequest,
)
from litellm.types.utils import CredentialItem

ADMIN: Final = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
ORG_ADMIN: Final = UserAPIKeyAuth(user_id="org-admin", user_role=LitellmUserRoles.ORG_ADMIN)
INTERNAL: Final = UserAPIKeyAuth(user_id="someone", user_role=LitellmUserRoles.INTERNAL_USER)


class _UserRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    user_id: str
    user_email: str | None = None
    user_role: str | None = None
    teams: list[str] = []
    max_budget: float | None = None


class _UserTable:
    """Enough of the Prisma user table for the bulk path: set lookups, one create_many and per-row fallbacks."""

    def __init__(
        self,
        fail_ids: frozenset[str] = frozenset(),
        commit_then_drop: bool = False,
        raced_ids: frozenset[str] = frozenset(),
    ) -> None:
        self.rows: dict[str, _UserRow] = {}
        self.fail_ids = fail_ids
        self.commit_then_drop = commit_then_drop
        self.raced_ids = raced_ids
        self.create_many_calls = 0

    async def count(self, where: object = None) -> int:
        return 0 if where is not None else len(self.rows)

    async def find_many(self, where: dict[str, dict[str, object]]) -> list[_UserRow]:
        if "user_id" in where:
            wanted = where["user_id"]["in"]
            return [row for row in self.rows.values() if row.user_id in wanted]
        wanted_emails = {str(e).lower() for e in where["user_email"]["in"]}
        return [row for row in self.rows.values() if (row.user_email or "").lower() in wanted_emails]

    async def find_unique(self, where: dict[str, str]) -> _UserRow | None:
        row: Final = self.rows.get(where["user_id"])
        if row is None:
            return None
        stored: Final = row.model_dump()
        json_columns: Final = {name: json.loads(stored[name]) for name in ("metadata", "model_max_budget")}
        return _UserRow.model_validate({**stored, **json_columns})

    async def create(self, data: dict[str, object]) -> _UserRow:
        row = _UserRow.model_validate(data)
        if row.user_id in self.fail_ids or row.user_id in self.rows:
            raise RuntimeError(f"insert failed for {row.user_id}")
        self.rows[row.user_id] = row
        return row

    async def create_many(self, data: list[dict[str, object]]) -> int:
        self.create_many_calls += 1
        rows = [_UserRow.model_validate(d) for d in data]
        if any(row.user_id in self.fail_ids for row in rows):
            raise RuntimeError("batch insert failed")
        raced = [row.user_id for row in rows if row.user_id in self.raced_ids]
        if raced:
            for user_id in raced:
                self.rows[user_id] = _UserRow(user_id=user_id, user_email=f"{user_id}@other-request.example")
        if any(row.user_id in self.rows for row in rows):
            raise UniqueViolationError({}, message="Unique constraint failed on the fields: (`user_id`)")
        for row in rows:
            self.rows[row.user_id] = row
        if self.commit_then_drop:
            raise httpx.ReadError("connection reset after commit")
        return len(rows)

    async def update(self, where: dict[str, str], data: dict[str, object]) -> _UserRow:
        row = self.rows[where["user_id"]]
        updated = _UserRow.model_validate({**row.model_dump(), **data})
        self.rows[row.user_id] = updated
        return updated


class _TeamTable:
    def __init__(self, teams: list[LiteLLM_TeamTable]) -> None:
        self.rows = {team.team_id: team for team in teams}
        self.update_calls = 0

    async def find_many(self, where: dict[str, dict[str, list[str]]]) -> list[LiteLLM_TeamTable]:
        return [self.rows[team_id] for team_id in where["team_id"]["in"] if team_id in self.rows]

    async def update(self, where: dict[str, str], data: dict[str, str]) -> LiteLLM_TeamTable:
        self.update_calls += 1
        team = self.rows[where["team_id"]]
        team.members_with_roles = [Member(**m) for m in json.loads(data["members_with_roles"])]
        return team


class _MembershipTable:
    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    async def create_many(self, data: list[dict[str, object]], skip_duplicates: bool = False) -> int:
        self.rows.extend(data)
        return len(data)


class _BudgetRow(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    budget_id: str
    max_budget: float | None = None
    budget_duration: str | None = None


class _BudgetTable:
    def __init__(self, budgets: list[_BudgetRow]) -> None:
        self.rows = {budget.budget_id: budget for budget in budgets}

    async def find_unique(self, where: dict[str, str]) -> _BudgetRow | None:
        return self.rows.get(where["budget_id"])

    async def create(self, data: dict[str, object]) -> _BudgetRow:
        row: Final = _BudgetRow.model_validate({**data, "budget_id": f"member-budget-{len(self.rows)}"})
        self.rows[row.budget_id] = row
        return row


class _PermissionRow(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    object_permission_id: str


class _ObjectPermissionTable:
    def __init__(self) -> None:
        self.rows: list[_PermissionRow] = []

    async def create(self, data: dict[str, object]) -> _PermissionRow:
        row: Final = _PermissionRow.model_validate({**data, "object_permission_id": f"perm-{len(self.rows)}"})
        self.rows.append(row)
        return row


class _OrganizationRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    organization_id: str


class _OrganizationTable:
    def __init__(self, organization_ids: frozenset[str]) -> None:
        self.organization_ids = organization_ids

    async def find_many(self, where: dict[str, dict[str, list[str]]]) -> list[_OrganizationRow]:
        requested: Final = where["organization_id"]["in"]
        return [_OrganizationRow(organization_id=org_id) for org_id in requested if org_id in self.organization_ids]

    async def find_unique(self, where: dict[str, str]) -> _OrganizationRow | None:
        known: Final = where["organization_id"] in self.organization_ids
        return _OrganizationRow(organization_id=where["organization_id"]) if known else None


class _OrganizationMembershipRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    organization_id: str
    user_role: str
    created_at: datetime = datetime(2026, 1, 1)
    updated_at: datetime = datetime(2026, 1, 1)


class _OrganizationMembershipTable:
    """Refuses, as Postgres does, a repeated membership and one whose user or organization does not exist."""

    def __init__(
        self,
        users: _UserTable,
        organizations: _OrganizationTable,
        refused_user_ids: frozenset[str],
        events: list[str],
    ) -> None:
        self.rows: list[_OrganizationMembershipRow] = []
        self.users = users
        self.organizations = organizations
        self.refused_user_ids = refused_user_ids
        self.events = events

    def saved(self) -> set[tuple[str, str, str]]:
        return {(row.user_id, row.organization_id, row.user_role) for row in self.rows}

    async def find_many(self, where: dict[str, str]) -> list[_OrganizationMembershipRow]:
        return [row for row in self.rows if row.user_id == where["user_id"] and row.user_role == where["user_role"]]

    async def create(self, data: dict[str, str]) -> _OrganizationMembershipRow:
        await self.create_many([data])
        return self.rows[-1]

    async def create_many(self, data: list[dict[str, str]]) -> int:
        added: Final = [_OrganizationMembershipRow.model_validate(row) for row in data]
        if any(row.user_id in self.refused_user_ids for row in added):
            raise RuntimeError("organization membership refused")
        if any(
            row.user_id not in self.users.rows or row.organization_id not in self.organizations.organization_ids
            for row in added
        ):
            raise RuntimeError("Foreign key constraint failed")
        pairs: Final = [(row.user_id, row.organization_id) for row in (*self.rows, *added)]
        if len(set(pairs)) != len(pairs):
            raise UniqueViolationError({}, message="Unique constraint failed on the fields: (`user_id`)")
        self.rows.extend(added)
        self.events.append("organization membership")
        return len(added)


class _Tx:
    def __init__(self, db: "_Db") -> None:
        self.litellm_usertable = db.litellm_usertable
        self.litellm_organizationmembership = db.litellm_organizationmembership
        self.litellm_teamtable = db.litellm_teamtable
        self.litellm_teammembership = db.litellm_teammembership
        self.litellm_budgettable = db.litellm_budgettable
        self.locks: list[str] = []

    async def query_raw(self, sql: str, *args: object) -> list[dict[str, object]]:
        if "pg_advisory_xact_lock" in sql:
            self.locks.append(str(args[0]))
            return []
        team = self.litellm_teamtable.rows.get(str(args[0]))
        if team is None:
            return []
        if "organization_id" in sql:
            return [{"organization_id": team.organization_id}]
        return [{"members_with_roles": [m.model_dump() for m in team.members_with_roles]}]


class _Db:
    def __init__(
        self,
        teams: list[LiteLLM_TeamTable],
        fail_ids: frozenset[str] = frozenset(),
        commit_then_drop: bool = False,
        raced_ids: frozenset[str] = frozenset(),
        budgets: list[_BudgetRow] | None = None,
        organization_ids: frozenset[str] = frozenset(),
        refused_membership_ids: frozenset[str] = frozenset(),
        events: list[str] | None = None,
    ) -> None:
        self.litellm_organizationtable = _OrganizationTable(organization_ids)
        self.litellm_usertable = _UserTable(fail_ids, commit_then_drop, raced_ids)
        self.litellm_organizationmembership = _OrganizationMembershipTable(
            self.litellm_usertable,
            self.litellm_organizationtable,
            refused_membership_ids,
            events if events is not None else [],
        )
        self.litellm_budgettable = _BudgetTable(budgets or [])
        self.litellm_teamtable = _TeamTable(teams)
        self.litellm_teammembership = _MembershipTable()
        self.litellm_objectpermissiontable = _ObjectPermissionTable()


class _FakePrisma:
    def __init__(
        self,
        teams: list[LiteLLM_TeamTable] | None = None,
        fail_ids: frozenset[str] = frozenset(),
        commit_then_drop: bool = False,
        raced_ids: frozenset[str] = frozenset(),
        budgets: list[_BudgetRow] | None = None,
        organization_ids: frozenset[str] = frozenset(),
        refused_membership_ids: frozenset[str] = frozenset(),
        lose_commit_response: bool = False,
        events: list[str] | None = None,
    ) -> None:
        self.db = _Db(
            teams or [],
            fail_ids,
            commit_then_drop,
            raced_ids,
            budgets,
            organization_ids,
            refused_membership_ids,
            events,
        )
        self.writer_db = self.db
        self.lose_commit_response = lose_commit_response
        self.tx_duration = timedelta(0)
        self.tx_count = 0
        self.locks: list[str] = []

    def jsonify_object(self, data: dict[str, object]) -> dict[str, object]:
        return data

    @asynccontextmanager
    async def tx(self, *, timeout: timedelta = timedelta(seconds=5), max_wait: timedelta = timedelta(seconds=2)):
        self.tx_count += 1
        tx: Final = _Tx(self.writer_db)
        users: Final = dict(self.writer_db.litellm_usertable.rows)
        organization_memberships: Final = list(self.writer_db.litellm_organizationmembership.rows)
        try:
            if self.tx_duration > max_wait:
                raise RuntimeError("no connection became free in time")
            yield tx
            if self.tx_duration > timeout:
                raise RuntimeError("the transaction ran out of time")
        except BaseException:
            self.writer_db.litellm_usertable.rows = users
            self.writer_db.litellm_organizationmembership.rows = organization_memberships
            raise
        self.locks.extend(tx.locks)
        if self.lose_commit_response:
            self.lose_commit_response = False
            raise httpx.ReadError("connection dropped after the commit")


class _License:
    def __init__(self, max_users: int | None = None) -> None:
        self.max_users = max_users
        self.seen: list[int] = []

    def is_over_limit(self, total_users: int) -> bool:
        self.seen.append(total_users)
        return self.max_users is not None and total_users > self.max_users


def _team(team_id: str, members: list[Member] | None = None) -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(team_id=team_id, members_with_roles=members or [])


async def _no_keys(**kwargs: object) -> dict[str, object]:
    raise AssertionError(f"key generation was not requested: {kwargs}")


async def _run(prisma, users, caller=ADMIN, license=None, generate_key=_no_keys):
    return await bulk_create_users(
        users=[BulkNewUserItem(**u) for u in users],
        user_api_key_dict=caller,
        prisma_client=prisma,
        license_check=license or _License(),
        litellm_proxy_admin_name="default_user_id",
        user_api_key_cache=DualCache(),
        generate_key=generate_key,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default_ips", "expected"),
    [(None, ["192.0.2.0/24"]), (["192.0.2.7"], ["192.0.2.7"]), ([], None), (["198.51.100.7"], None)],
)
async def test_bulk_new_user_keys_respect_org_admin_allowlist(
    monkeypatch: pytest.MonkeyPatch, default_ips: list[str] | None, expected: list[str] | None
) -> None:
    monkeypatch.setattr(litellm, "default_internal_user_params", {"allowed_ips": default_ips})
    caller: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.ORG_ADMIN, allowed_ips=["192.0.2.0/24"])
    writes: Final = []

    async def generate_key(**kwargs: object) -> dict[str, object]:
        writes.append(kwargs["allowed_ips"])
        return {"token": "issued"}

    result: Final = await _run(
        _FakePrisma(),
        [{"user_id": "new-user", "user_role": "internal_user", "auto_create_key": True}],
        caller=caller,
        generate_key=generate_key,
    )
    assert result.data[0].success is (expected is not None)
    assert writes == ([] if expected is None else [expected])
    assert result.data[0].key == (None if expected is None else "issued")


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", [None, "", "  employee-42  ", " \t"])
async def test_bulk_keeps_existing_user_id_generation_and_whitespace_behavior(user_id: str | None) -> None:
    prisma: Final = _FakePrisma()
    response: Final = await _run(prisma, [{"user_id": user_id}])
    result: Final = response.data[0]
    assert result.success
    assert result.user_id
    assert result.user_id in prisma.db.litellm_usertable.rows
    if user_id:
        assert result.user_id == user_id


@pytest.mark.asyncio
async def test_creates_users_and_team_membership_in_every_store():
    prisma = _FakePrisma(teams=[_team("t1", [Member(user_id="existing", role="admin")]), _team("t2")])
    response = await _run(
        prisma,
        [
            {"user_id": "u1", "user_email": "a@example.com", "teams": ["t1", "t2"], "max_budget": 50},
            {"user_id": "u2", "user_email": "b@example.com", "teams": ["t1"]},
            {"user_id": "u3", "user_email": "c@example.com"},
        ],
    )

    assert (response.meta.total_requested, response.meta.created, response.meta.failed) == (3, 3, 0)
    assert [r.user_id for r in response.data] == ["u1", "u2", "u3"]
    assert all(r.success and r.key is None and r.error is None for r in response.data)
    assert [r.teams for r in response.data] == [("t1", "t2"), ("t1",), ()]

    users = prisma.db.litellm_usertable.rows
    assert users["u1"].teams == ["t1", "t2"] and users["u1"].max_budget == 50
    assert users["u2"].teams == ["t1"] and users["u3"].teams == []
    assert [m.user_id for m in prisma.db.litellm_teamtable.rows["t1"].members_with_roles] == ["existing", "u1", "u2"]
    assert [m.user_id for m in prisma.db.litellm_teamtable.rows["t2"].members_with_roles] == ["u1"]
    assert sorted((m["team_id"], m["user_id"]) for m in prisma.db.litellm_teammembership.rows) == [
        ("t1", "u1"),
        ("t1", "u2"),
        ("t2", "u1"),
    ]


@pytest.mark.asyncio
async def test_default_team_cap_joins_the_team_member_budget_and_only_explicit_caps_get_their_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared: Final = _BudgetRow(budget_id="shared", max_budget=1500, budget_duration="30d")
    budgeted: Final = LiteLLM_TeamTable(team_id="budgeted", metadata={"team_member_budget_id": shared.budget_id})
    prisma: Final = _FakePrisma(teams=[budgeted, _team("unbudgeted")], budgets=[shared])
    monkeypatch.setattr(
        litellm,
        "default_internal_user_params",
        {
            "teams": [
                {"team_id": "budgeted", "max_budget_in_team": 1500, "user_role": "user"},
                {"team_id": "unbudgeted", "max_budget_in_team": 40, "user_role": "user"},
            ]
        },
    )

    await _run(
        prisma,
        [
            {"user_id": "defaulted"},
            {"user_id": "explicit", "teams": [{"team_id": "budgeted", "max_budget_in_team": 700}]},
        ],
    )

    budgets: Final = prisma.db.litellm_budgettable.rows
    assert {
        (m["user_id"], m["team_id"]): (
            budgets[str(m["budget_id"])].max_budget,
            budgets[str(m["budget_id"])].budget_duration,
            m["budget_id"] == shared.budget_id,
        )
        for m in prisma.db.litellm_teammembership.rows
    } == {
        ("defaulted", "budgeted"): (1500, "30d", True),
        ("defaulted", "unbudgeted"): (40, None, False),
        ("explicit", "budgeted"): (700, None, False),
    }


@pytest.mark.asyncio
async def test_user_id_already_on_the_roster_keeps_the_team_and_is_not_added_twice():
    prisma = _FakePrisma(teams=[_team("t1", [Member(user_id="u1", role="user")])])
    response = await _run(prisma, [{"user_id": "u1", "teams": ["t1"]}, {"user_id": "u2", "teams": ["t1"]}])

    assert [r.success for r in response.data] == [True, True]
    assert [r.teams for r in response.data] == [("t1",), ("t1",)]
    assert [r.error for r in response.data] == [None, None]
    assert prisma.db.litellm_usertable.rows["u1"].teams == ["t1"]
    assert [m.user_id for m in prisma.db.litellm_teamtable.rows["t1"].members_with_roles] == ["u1", "u2"]


@pytest.mark.asyncio
async def test_one_insert_and_one_locked_write_per_team():
    prisma = _FakePrisma(teams=[_team("t1"), _team("t2")])
    await _run(
        prisma,
        [{"user_id": f"u{i}", "teams": ["t1"] if i % 2 else ["t1", "t2"]} for i in range(20)],
    )

    assert prisma.db.litellm_usertable.create_many_calls == 1
    assert prisma.tx_count == 2
    assert sorted(prisma.locks) == ["t1", "t2"]
    assert prisma.db.litellm_teamtable.update_calls == 2
    assert len(prisma.db.litellm_teamtable.rows["t1"].members_with_roles) == 20
    assert len(prisma.db.litellm_teamtable.rows["t2"].members_with_roles) == 10


@pytest.mark.asyncio
async def test_bad_rows_fail_alone_and_good_rows_still_land():
    prisma = _FakePrisma(teams=[_team("t1")])
    prisma.db.litellm_usertable.rows["taken"] = _UserRow(user_id="taken", user_email="Taken@Example.com")
    response = await _run(
        prisma,
        [
            {"user_id": "u1", "user_email": "a@example.com", "teams": ["t1"]},
            {"user_id": "u2", "user_email": "A@EXAMPLE.COM"},
            {"user_id": "u1", "user_email": "z@example.com"},
            {"user_id": "u3", "user_email": "taken@example.com"},
            {"user_id": "taken"},
            {"user_id": "u4", "teams": ["missing"]},
            {"user_id": "u5", "teams": ["t1", "missing"]},
            {"user_id": "u6", "budget_duration": "not-a-duration"},
            {"user_id": "u7", "user_email": "ok@example.com", "teams": ["t1"]},
        ],
    )

    assert [r.success for r in response.data] == [True, False, False, False, False, False, False, False, True]
    assert (response.meta.created, response.meta.failed) == (2, 7)
    errors = [r.error for r in response.data]
    assert "Duplicate user_email" in errors[1]
    assert "Duplicate user_id" in errors[2]
    assert "already exists" in errors[3] and "already exists" in errors[4]
    assert "missing" in errors[5] and "does not exist" in errors[5]
    assert "missing" in errors[6]
    assert errors[7] is not None

    assert set(prisma.db.litellm_usertable.rows) == {"taken", "u1", "u7"}
    assert [m.user_id for m in prisma.db.litellm_teamtable.rows["t1"].members_with_roles] == ["u1", "u7"]


@pytest.mark.asyncio
async def test_insert_failure_falls_back_to_per_row_and_reports_only_that_row():
    prisma = _FakePrisma(teams=[_team("t1")], fail_ids=frozenset({"u2"}))
    response = await _run(
        prisma,
        [{"user_id": "u1", "teams": ["t1"]}, {"user_id": "u2", "teams": ["t1"]}, {"user_id": "u3"}],
    )

    assert [r.success for r in response.data] == [True, False, True]
    assert "insert failed for u2" in (response.data[1].error or "")
    assert set(prisma.db.litellm_usertable.rows) == {"u1", "u3"}
    assert [m.user_id for m in prisma.db.litellm_teamtable.rows["t1"].members_with_roles] == ["u1"]


@pytest.mark.asyncio
async def test_insert_that_committed_but_lost_its_response_still_counts_as_created():
    prisma = _FakePrisma(teams=[_team("t1")], commit_then_drop=True)
    response = await _run(prisma, [{"user_id": "u1", "teams": ["t1"]}, {"user_id": "u2"}])

    assert [r.success for r in response.data] == [True, True]
    assert [r.error for r in response.data] == [None, None]
    assert set(prisma.db.litellm_usertable.rows) == {"u1", "u2"}
    assert [m.user_id for m in prisma.db.litellm_teamtable.rows["t1"].members_with_roles] == ["u1"]


@pytest.mark.asyncio
async def test_user_id_taken_by_a_concurrent_request_is_not_claimed_by_this_batch():
    prisma = _FakePrisma(teams=[_team("t1")], raced_ids=frozenset({"u1"}))
    response = await _run(prisma, [{"user_id": "u1", "teams": ["t1"]}, {"user_id": "u2", "teams": ["t1"]}])

    assert [r.success for r in response.data] == [False, True]
    assert "User id=u1 already exists" in (response.data[0].error or "")
    assert prisma.db.litellm_usertable.rows["u1"].user_email == "u1@other-request.example"
    assert [m.user_id for m in prisma.db.litellm_teamtable.rows["t1"].members_with_roles] == ["u2"]


@pytest.mark.asyncio
async def test_team_write_failure_keeps_user_and_reports_it_on_the_row():
    prisma = _FakePrisma(teams=[_team("t1"), _team("t2")])

    async def explode(where, data):
        raise RuntimeError("roster write failed")

    prisma.db.litellm_teamtable.update = explode
    response = await _run(prisma, [{"user_id": "u1", "teams": ["t1", "t2"]}])

    result = response.data[0]
    assert result.success is True
    assert result.teams == ()
    assert "t1" in (result.error or "") and "roster write failed" in (result.error or "")
    assert prisma.db.litellm_usertable.rows["u1"].teams == []
    assert (response.meta.created, response.meta.failed) == (1, 0)


@pytest.mark.asyncio
async def test_keys_are_opt_in_per_row():
    prisma = _FakePrisma()
    calls: list[dict[str, object]] = []

    async def generate_key(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"token": f"sk-{kwargs['user_id']}"}

    response = await _run(
        prisma,
        [
            {"user_id": "u1"},
            {
                "user_id": "u2",
                "auto_create_key": True,
                "models": ["gpt-4o"],
                "key_alias": "u2-key",
                "blocked": True,
                "permissions": {"get_spend_routes": True},
                "aliases": {"fast": "gpt-4o"},
                "config": {"tier": "gold"},
                "budget_fallbacks": {"gpt-4o": ["gpt-4o-mini"]},
            },
            {"user_id": "u3", "auto_create_key": False},
        ],
        generate_key=generate_key,
    )

    assert [r.key for r in response.data] == [None, "sk-u2", None]
    assert len(calls) == 1
    assert calls[0]["user_id"] == "u2" and calls[0]["table_name"] == "key"
    assert calls[0]["models"] == ("gpt-4o",) and calls[0]["key_alias"] == "u2-key"
    assert calls[0]["blocked"] is True
    assert calls[0]["permissions"] == {"get_spend_routes": True}
    assert calls[0]["aliases"] == {"fast": "gpt-4o"}
    assert calls[0]["config"] == {"tier": "gold"}
    assert calls[0]["budget_fallbacks"] == {"gpt-4o": ("gpt-4o-mini",)}
    assert set(prisma.db.litellm_usertable.rows) == {"u1", "u2", "u3"}


@pytest.mark.asyncio
async def test_non_admin_cannot_create_admin_users_but_other_rows_proceed():
    prisma = _FakePrisma()
    response = await _run(
        prisma,
        [{"user_id": "u1", "user_role": "proxy_admin"}, {"user_id": "u2", "user_role": "internal_user"}],
        caller=INTERNAL,
    )

    assert [r.success for r in response.data] == [False, True]
    assert "Only proxy admins" in (response.data[0].error or "")
    assert set(prisma.db.litellm_usertable.rows) == {"u2"}


@pytest.mark.asyncio
async def test_only_proxy_admin_grants_customer_management_apps_to_a_created_user() -> None:
    rows: Final = [{"user_id": "u1", "object_permission": {"apps": ["chat"]}}, {"user_id": "u2"}]

    denied_prisma: Final = _FakePrisma()
    denied: Final = await _run(denied_prisma, rows, caller=INTERNAL)

    assert [r.success for r in denied.data] == [False, True]
    assert set(denied_prisma.db.litellm_usertable.rows) == {"u2"}
    assert denied_prisma.db.litellm_objectpermissiontable.rows == []

    admin_prisma: Final = _FakePrisma()
    granted: Final = await _run(admin_prisma, rows, caller=ADMIN)

    assert [r.success for r in granted.data] == [True, True]
    permission: Final = admin_prisma.db.litellm_objectpermissiontable.rows[0]
    assert permission.model_dump()["apps"] == ["chat"]
    assert admin_prisma.db.litellm_usertable.rows["u1"].model_dump()["object_permission_id"] == (
        permission.object_permission_id
    )


@pytest.mark.asyncio
async def test_only_proxy_admin_sets_batch_limits_on_a_created_key():
    limits = {"max_file_downloads_per_minute": 1000}
    calls: list[dict[str, object]] = []

    async def generate_key(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"token": f"sk-{kwargs['user_id']}"}

    rows = [
        {"user_id": "u1", "auto_create_key": True, "metadata": limits},
        {"user_id": "u2", "auto_create_key": False, "metadata": limits},
        {"user_id": "u3", "auto_create_key": True},
    ]

    prisma = _FakePrisma()
    response = await _run(prisma, rows, caller=INTERNAL, generate_key=generate_key)

    assert [r.success for r in response.data] == [False, True, True]
    assert "Only proxy admins can set max_file_downloads_per_minute on a key" in (response.data[0].error or "")
    assert set(prisma.db.litellm_usertable.rows) == {"u2", "u3"}
    assert [call["user_id"] for call in calls] == ["u3"]

    admin_prisma = _FakePrisma()
    admin_response = await _run(admin_prisma, rows[:1], caller=ADMIN, generate_key=generate_key)

    assert [r.key for r in admin_response.data] == ["sk-u1"]
    assert calls[-1]["user_id"] == "u1"
    assert calls[-1]["metadata"] == limits


@pytest.mark.asyncio
async def test_only_proxy_admin_sets_semantic_cache_policy_on_bulk_user_creation() -> None:
    policy: Final = {"cache_params": {"enabled": False}}
    rows: Final = (
        {"user_id": "user-without-key", "metadata": policy},
        {"user_id": "user-with-key", "metadata": policy, "auto_create_key": True},
        {"user_id": "user-with-unrelated-metadata", "metadata": {"region": "us"}},
    )

    async def generate_key(**kwargs: object) -> dict[str, object]:
        return {"token": f"sk-{kwargs['user_id']}"}

    prisma: Final = _FakePrisma()
    org_admin: Final = UserAPIKeyAuth(user_id="org-admin", user_role=LitellmUserRoles.ORG_ADMIN)
    denied: Final = await _run(prisma, rows, caller=org_admin, generate_key=generate_key)
    assert [row.success for row in denied.data] == [False, False, True]
    assert [row.error for row in denied.data[:2]] == [
        "Only proxy admins can change metadata.cache_params on a user.",
        "Only proxy admins can change metadata.cache_params on a user.",
    ]
    assert set(prisma.db.litellm_usertable.rows) == {"user-with-unrelated-metadata"}

    admin_prisma: Final = _FakePrisma()
    created: Final = await _run(admin_prisma, rows, generate_key=generate_key)
    assert [row.success for row in created.data] == [True, True, True]
    assert created.data[1].key == "sk-user-with-key"
    assert json.loads(admin_prisma.db.litellm_usertable.rows["user-with-key"].metadata) == policy


@pytest.mark.asyncio
async def test_only_proxy_admin_creates_a_key_whose_logging_references_a_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="space-a", credential_values={"arize_api_key": "k"}, credential_info={})],
    )
    reference: Final = {
        "logging": [{"callback_name": "arize", "litellm_credential_name": "space-a", "callback_vars": {}}]
    }
    calls: list[dict[str, object]] = []

    async def generate_key(**kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        return {"token": f"sk-{kwargs['user_id']}"}

    rows: Final = [
        {"user_id": "u1", "auto_create_key": True, "metadata": reference},
        {"user_id": "u2", "auto_create_key": True},
    ]

    response = await _run(_FakePrisma(), rows, caller=INTERNAL, generate_key=generate_key)

    assert [r.success for r in response.data] == [False, True]
    assert "litellm_credential_name" in (response.data[0].error or "")
    assert [call["user_id"] for call in calls] == ["u2"]

    admin_response = await _run(_FakePrisma(), rows[:1], caller=ADMIN, generate_key=generate_key)

    assert [r.key for r in admin_response.data] == ["sk-u1"]
    assert calls[-1]["metadata"] == reference


@pytest.mark.asyncio
async def test_license_is_checked_once_against_the_whole_batch():
    prisma = _FakePrisma()
    prisma.db.litellm_usertable.rows["existing"] = _UserRow(user_id="existing")
    license = _License(max_users=3)

    with pytest.raises(ManagementProblem) as exc:
        await _run(prisma, [{"user_id": f"u{i}"} for i in range(3)], license=license)

    assert (exc.value.problem.status, exc.value.problem.type) == (403, "urn:litellm:error:license-limit-exceeded")
    assert license.seen == [4]
    assert set(prisma.db.litellm_usertable.rows) == {"existing"}

    ok = await _run(prisma, [{"user_id": f"u{i}"} for i in range(2)], license=license)
    assert ok.meta.created == 2

    resend = await _run(prisma, [{"user_id": f"u{i}"} for i in range(2)], license=license)
    assert [r.success for r in resend.data] == [False, False]
    assert all("already exists" in (r.error or "") for r in resend.data)
    assert license.seen == [4, 3]
    assert set(prisma.db.litellm_usertable.rows) == {"existing", "u0", "u1"}


def test_request_rejects_empty_oversized_and_invite_rows():
    with pytest.raises(ValidationError):
        BulkNewUserRequest(users=[])
    with pytest.raises(ValidationError):
        BulkNewUserRequest(users=[{"user_email": f"{i}@example.com"} for i in range(501)])
    with pytest.raises(ValidationError, match="send_invite_email"):
        BulkNewUserItem(user_email="a@example.com", send_invite_email=True)
    assert len(BulkNewUserRequest(users=[{"user_email": f"{i}@example.com"} for i in range(500)]).users) == 500
    assert BulkNewUserItem(user_email="a@example.com").auto_create_key is False


def test_request_rejects_unknown_fields_at_both_levels():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BulkNewUserRequest(users=[{"user_email": "a@example.com", "user_emial": "typo"}])
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BulkNewUserRequest(users=[{"user_email": "a@example.com"}], dry_run=True)


@pytest.mark.asyncio
async def test_only_proxy_admin_opts_a_created_key_out_of_default_guardrails() -> None:
    metadata: Final = {"opted_out_global_guardrails": ["pii"]}
    generate_key: Final = AsyncMock(return_value={"token": "test-u1-token"})
    rows: Final = [
        {"user_id": "u1", "auto_create_key": True, "metadata": metadata},
        {"user_id": "u2", "auto_create_key": False, "metadata": metadata},
    ]

    prisma: Final = _FakePrisma()
    response: Final = await _run(prisma, rows, caller=ORG_ADMIN, generate_key=generate_key)

    assert [r.success for r in response.data] == [False, True]
    assert "Only proxy admins can set" in (response.data[0].error or "")
    assert generate_key.await_count == 0

    admin_response: Final = await _run(_FakePrisma(), rows[:1], caller=ADMIN, generate_key=generate_key)

    assert [r.key for r in admin_response.data] == ["test-u1-token"]


@pytest.mark.asyncio
async def test_bulk_create_keeps_accepting_the_disable_flag_from_an_org_admin() -> None:
    generate_key: Final = AsyncMock(return_value={"token": "test-u1-token"})
    row: Final = {"user_id": "u1", "auto_create_key": True, "metadata": {"disable_global_guardrails": True}}

    response: Final = await _run(_FakePrisma(), [row], caller=ORG_ADMIN, generate_key=generate_key)

    assert [r.key for r in response.data] == ["test-u1-token"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strict", "expected_error", "expected_roster", "user_created"),
    [
        (
            True,
            "Call not allowed. Adding a member to a team in organization org-a requires a proxy admin or an "
            "org admin of that organization. team_id=t-a",
            ["team-admin"],
            False,
        ),
        (False, None, ["team-admin", "u1"], True),
    ],
    ids=["flag_on", "flag_off"],
)
async def test_bulk_create_refuses_a_team_admin_adding_to_an_organization_team_only_under_strict_membership(
    monkeypatch: pytest.MonkeyPatch,
    strict: bool,
    expected_error: str | None,
    expected_roster: list[str],
    user_created: bool,
) -> None:
    team: Final = LiteLLM_TeamTable(
        team_id="t-a", organization_id="org-a", members_with_roles=[Member(user_id="team-admin", role="admin")]
    )
    prisma: Final = _FakePrisma(teams=[team], organization_ids=frozenset({"org-a"}))
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)

    response: Final = await _run(
        prisma,
        [{"user_id": "u1", "teams": ["t-a"]}],
        caller=UserAPIKeyAuth(user_id="team-admin", user_role=LitellmUserRoles.INTERNAL_USER),
    )

    assert (
        response.data[0].error,
        [member.user_id for member in prisma.db.litellm_teamtable.rows["t-a"].members_with_roles],
        "u1" in prisma.db.litellm_usertable.rows,
    ) == (expected_error, expected_roster, user_created)


def _org_team() -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(team_id="t-a", organization_id="org-a", members_with_roles=[])


class _KeyRecorder:
    def __init__(self, events: list[str] | None = None) -> None:
        self.team_by_user: dict[object, object] = {}
        self.events = events if events is not None else []

    async def __call__(self, **kwargs: object) -> dict[str, object]:
        self.team_by_user[kwargs["user_id"]] = kwargs.get("team_id")
        self.events.append("key")
        return {"token": f"test-{kwargs['user_id']}-token"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "refused_organization", "expected_error"),
    [
        (ADMIN, "org-missing", "Organization id=org-missing does not exist"),
        (
            UserAPIKeyAuth(user_id="admin-of-org-a", user_role=LitellmUserRoles.INTERNAL_USER),
            "org-b",
            "Call not allowed. Adding a member to organization org-b requires a proxy admin or an org admin of that "
            "organization.",
        ),
    ],
    ids=["unknown_organization", "organization_the_caller_does_not_administer"],
)
async def test_strict_bulk_create_refuses_only_the_row_whose_organization_cannot_be_used(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, refused_organization: str, expected_error: str
) -> None:
    prisma: Final = _FakePrisma(organization_ids=frozenset({"org-a", "org-b"}))
    await prisma.db.litellm_usertable.create({"user_id": "admin-of-org-a"})
    await prisma.db.litellm_organizationmembership.create(
        {"user_id": "admin-of-org-a", "organization_id": "org-a", "user_role": "org_admin"}
    )
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    keys: Final = _KeyRecorder()

    response: Final = await _run(
        prisma,
        [
            {"user_id": "u1", "auto_create_key": True, "organizations": ["org-a", refused_organization]},
            {"user_id": "u2", "auto_create_key": True, "organizations": ["org-a"]},
        ],
        caller=caller,
        generate_key=keys,
    )

    assert [(row.success, row.error) for row in response.data] == [(False, expected_error), (True, None)]
    assert set(prisma.db.litellm_usertable.rows) == {"admin-of-org-a", "u2"}
    assert prisma.db.litellm_organizationmembership.saved() == {
        ("admin-of-org-a", "org-a", "org_admin"),
        ("u2", "org-a", "internal_user"),
    }
    assert keys.team_by_user == {"u2": None}


@pytest.mark.asyncio
async def test_strict_bulk_create_row_refused_for_its_organization_uses_no_license_seat_and_saves_no_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _FakePrisma(organization_ids=frozenset({"org-a"}))
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    license: Final = _License(max_users=1)

    response: Final = await _run(
        prisma,
        [
            {"user_id": "u1", "organizations": ["org-missing"], "object_permission": {"vector_stores": ["vs-1"]}},
            {"user_id": "u2", "organizations": ["org-a"]},
        ],
        license=license,
    )

    assert [(row.success, row.error) for row in response.data] == [
        (False, "Organization id=org-missing does not exist"),
        (True, None),
    ]
    assert license.seen == [1]
    assert prisma.db.litellm_objectpermissiontable.rows == []


class _NoRows:
    async def find_many(self, where: object) -> list[object]:
        return []

    async def count(self, where: object = None) -> int:
        return 0


class _LaggingReplica:
    """The same database, where the latest changes to users, organizations and teams have not arrived yet."""

    def __init__(self, writer: _Db, teams: list[LiteLLM_TeamTable] | None = None) -> None:
        self._writer = writer
        self.litellm_usertable = _NoRows()
        self.litellm_organizationtable = _OrganizationTable(frozenset())
        self.litellm_teamtable = _TeamTable(teams or [])

    def __getattr__(self, name: str) -> object:
        return getattr(self._writer, name)


@pytest.mark.asyncio
async def test_strict_bulk_create_finds_an_organization_the_read_replica_does_not_have_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _FakePrisma(organization_ids=frozenset({"org-a"}))
    prisma.db = _LaggingReplica(prisma.writer_db)
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)

    response: Final = await _run(prisma, [{"user_id": "u1", "organizations": ["org-a"]}])

    assert [(row.success, row.error) for row in response.data] == [(True, None)]
    assert prisma.writer_db.litellm_organizationmembership.saved() == {("u1", "org-a", "internal_user")}


@pytest.mark.asyncio
async def test_strict_bulk_create_uses_the_organization_a_team_moved_into_before_the_read_replica_shows_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _FakePrisma(teams=[_org_team()], organization_ids=frozenset({"org-a"}))
    prisma.db = _LaggingReplica(prisma.writer_db, teams=[_team("t-a")])
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)

    response: Final = await _run(prisma, [{"user_id": "u1", "teams": ["t-a"]}])

    assert [(row.success, row.teams, row.error) for row in response.data] == [(True, ("t-a",), None)]
    assert prisma.writer_db.litellm_organizationmembership.saved() == {("u1", "org-a", "internal_user")}


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [True, False])
async def test_strict_bulk_create_adds_nobody_to_a_team_that_moved_after_the_rows_were_checked(
    monkeypatch: pytest.MonkeyPatch, strict: bool
) -> None:
    prisma: Final = _FakePrisma(teams=[_org_team()], organization_ids=frozenset({"org-a", "org-b"}))
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", strict)
    save_users: Final = prisma.db.litellm_usertable.create_many

    async def _save_users_while_the_team_moves(**kwargs: object) -> object:
        prisma.db.litellm_teamtable.rows["t-a"].organization_id = "org-b"
        return await save_users(**kwargs)

    monkeypatch.setattr(prisma.db.litellm_usertable, "create_many", _save_users_while_the_team_moves)

    response: Final = await _run(prisma, [{"user_id": "u1", "teams": ["t-a"]}])

    (row,) = response.data
    roster: Final = [member.user_id for member in prisma.db.litellm_teamtable.rows["t-a"].members_with_roles]
    assert (roster, row.teams) == (([], ()) if strict else (["u1"], ("t-a",)))
    assert ("moved to another organization" in (row.error or "")) is strict


@pytest.mark.asyncio
async def test_strict_bulk_create_waits_for_a_slow_database(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _FakePrisma(organization_ids=frozenset({"org-a"}))
    prisma.tx_duration = timedelta(seconds=30)
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)

    response: Final = await _run(prisma, [{"user_id": "u1", "organizations": ["org-a"]}])

    assert [(row.success, row.error) for row in response.data] == [(True, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("defaults", "created", "memberships"),
    [
        ({"organizations": ["org-a"]}, True, {("u1", "org-a", "internal_user")}),
        ({"organizations": ["org-missing"]}, False, set()),
        ({"organizations": "org-a"}, False, set()),
        ({"teams": ["t-a"]}, True, {("u1", "org-a", "internal_user")}),
    ],
    ids=["known_organization", "unknown_organization", "not_a_list", "team_of_an_organization"],
)
async def test_strict_bulk_create_applies_the_default_organizations_and_teams(
    monkeypatch: pytest.MonkeyPatch,
    defaults: dict[str, object],
    created: bool,
    memberships: set[tuple[str, str, str]],
) -> None:
    prisma: Final = _FakePrisma(teams=[_org_team()], organization_ids=frozenset({"org-a"}))
    monkeypatch.setattr(litellm, "default_internal_user_params", defaults)
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)

    response: Final = await _run(prisma, [{"user_id": "u1"}])

    assert [row.success for row in response.data] == [created]
    assert ("u1" in prisma.db.litellm_usertable.rows) is created
    assert prisma.db.litellm_organizationmembership.saved() == memberships


@pytest.mark.asyncio
async def test_strict_bulk_create_saves_a_user_and_its_organization_memberships_together_or_not_at_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _FakePrisma(
        teams=[_org_team()],
        organization_ids=frozenset({"org-a", "org-b"}),
        refused_membership_ids=frozenset({"u2"}),
    )
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)
    keys: Final = _KeyRecorder()

    response: Final = await _run(
        prisma,
        [
            {
                "user_id": "u1",
                "user_role": "internal_user_viewer",
                "auto_create_key": True,
                "team_id": "t-a",
                "organizations": ["org-a", "org-b"],
            },
            {"user_id": "u2", "auto_create_key": True, "team_id": "t-a"},
            {"user_id": "u3", "auto_create_key": True},
        ],
        generate_key=keys,
    )

    assert [(row.success, row.teams, row.error) for row in response.data] == [
        (True, ("t-a",), None),
        (False, None, "organization membership refused"),
        (True, (), None),
    ]
    assert set(prisma.db.litellm_usertable.rows) == {"u1", "u3"}
    assert prisma.db.litellm_organizationmembership.saved() == {
        ("u1", "org-a", "internal_user"),
        ("u1", "org-b", "internal_user"),
    }
    assert [m.user_id for m in prisma.db.litellm_teamtable.rows["t-a"].members_with_roles] == ["u1"]
    assert keys.team_by_user == {"u1": "t-a", "u3": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("replica_lags", [False, True])
async def test_strict_bulk_create_that_committed_but_lost_its_response_still_counts_as_created(
    monkeypatch: pytest.MonkeyPatch, replica_lags: bool
) -> None:
    prisma: Final = _FakePrisma(teams=[_org_team()], organization_ids=frozenset({"org-a"}), lose_commit_response=True)
    if replica_lags:
        prisma.db = _LaggingReplica(prisma.writer_db)
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", True)

    response: Final = await _run(prisma, [{"user_id": "u1", "teams": ["t-a"]}, {"user_id": "u2", "teams": ["t-a"]}])

    assert [(row.success, row.teams, row.error) for row in response.data] == [(True, ("t-a",), None)] * 2
    assert sorted(row.user_id for row in prisma.writer_db.litellm_organizationmembership.rows) == ["u1", "u2"]


@pytest.mark.asyncio
async def test_bulk_create_with_the_strict_flag_off_adds_organizations_last_and_keeps_the_team_when_one_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: Final[list[str]] = []
    prisma: Final = _FakePrisma(teams=[_org_team()], organization_ids=frozenset({"org-b"}), events=events)
    monkeypatch.setitem(proxy_server.general_settings, "strict_organization_membership", False)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    keys: Final = _KeyRecorder(events)

    response: Final = await _run(
        prisma,
        [
            {"user_id": "u1", "auto_create_key": True, "team_id": "t-a", "organizations": ["org-b"]},
            {"user_id": "u2", "auto_create_key": True, "team_id": "t-a", "organizations": ["org-missing"]},
        ],
        generate_key=keys,
    )

    assert [(row.success, row.teams) for row in response.data] == [(True, ("t-a",))] * 2
    assert response.data[0].error is None
    assert "Failed to add user to organizations" in (response.data[1].error or "")
    assert keys.team_by_user == {"u1": "t-a", "u2": "t-a"}
    assert events == ["key", "key", "organization membership"]
    assert prisma.db.litellm_organizationmembership.saved() == {("u1", "org-b", "internal_user")}
