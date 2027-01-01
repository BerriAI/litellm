import json
from contextlib import asynccontextmanager
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
from prisma.errors import UniqueViolationError
from pydantic import BaseModel, ConfigDict, ValidationError

import litellm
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


class _Tx:
    def __init__(self, db: "_Db") -> None:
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
        return [{"members_with_roles": [m.model_dump() for m in team.members_with_roles]}]


class _Db:
    def __init__(
        self,
        teams: list[LiteLLM_TeamTable],
        fail_ids: frozenset[str] = frozenset(),
        commit_then_drop: bool = False,
        raced_ids: frozenset[str] = frozenset(),
        budgets: list[_BudgetRow] | None = None,
    ) -> None:
        self.litellm_budgettable = _BudgetTable(budgets or [])
        self.litellm_usertable = _UserTable(fail_ids, commit_then_drop, raced_ids)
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
    ) -> None:
        self.db = _Db(teams or [], fail_ids, commit_then_drop, raced_ids, budgets)
        self.tx_count = 0
        self.locks: list[str] = []

    def jsonify_object(self, data: dict[str, object]) -> dict[str, object]:
        return data

    @asynccontextmanager
    async def tx(self):
        self.tx_count += 1
        tx = _Tx(self.db)
        yield tx
        self.locks.extend(tx.locks)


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
async def test_only_proxy_admin_sets_blocked_ai_tools_on_bulk_user_creation() -> None:
    rows: Final = (
        {"user_id": "blocked-by-field", "blocked_ai_tools": ["copilot"]},
        {"user_id": "blocked-in-metadata", "metadata": {"blocked_ai_tools": ["copilot"]}},
        {"user_id": "unblocked", "metadata": {"region": "us"}},
    )

    prisma: Final = _FakePrisma()
    org_admin: Final = UserAPIKeyAuth(user_id="org-admin", user_role=LitellmUserRoles.ORG_ADMIN)
    denied: Final = await _run(prisma, rows, caller=org_admin)
    assert [row.success for row in denied.data] == [False, False, True]
    assert [row.error for row in denied.data[:2]] == [
        "Only proxy admins can set blocked_ai_tools on a user.",
        "Only proxy admins can set blocked_ai_tools on a user.",
    ]
    assert set(prisma.db.litellm_usertable.rows) == {"unblocked"}

    admin_prisma: Final = _FakePrisma()
    created: Final = await _run(admin_prisma, rows)
    assert [row.success for row in created.data] == [True, True, True]


@pytest.mark.asyncio
async def test_bulk_create_puts_blocked_ai_tools_on_the_user_and_rejects_unknown_ids_per_row() -> None:
    keys: Final[list[dict[str, object]]] = []  # mutable-ok: records each key the batch asks for

    async def generate_key(**kwargs: object) -> dict[str, object]:
        keys.append(kwargs)
        return {"token": f"sk-{kwargs['user_id']}"}

    rows: Final = (
        {"user_id": "blocked", "metadata": {"region": "us"}, "blocked_ai_tools": ["copilot"], "auto_create_key": True},
        {"user_id": "misspelled", "blocked_ai_tools": ["Copilot"]},
    )
    prisma: Final = _FakePrisma()

    response: Final = await _run(prisma, rows, generate_key=generate_key)

    assert [row.success for row in response.data] == [True, False]
    assert "'Copilot'" in (response.data[1].error or "")
    assert set(prisma.db.litellm_usertable.rows) == {"blocked"}
    assert json.loads(prisma.db.litellm_usertable.rows["blocked"].metadata) == {
        "region": "us",
        "blocked_ai_tools": ["copilot"],
    }
    assert [key.get("metadata") for key in keys] == [{"region": "us"}]


@pytest.mark.asyncio
async def test_bulk_create_gives_new_users_the_default_blocked_ai_tools_unless_a_row_sends_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "default_internal_user_params", {"blocked_ai_tools": ["copilot"]})
    rows: Final = (
        {"user_id": "defaulted", "metadata": {"region": "us"}},
        {"user_id": "own-in-metadata", "metadata": {"blocked_ai_tools": ["cursor"]}},
    )
    prisma: Final = _FakePrisma()

    response: Final = await _run(prisma, rows)

    assert [row.success for row in response.data] == [True, True]
    assert {user_id: json.loads(row.metadata) for user_id, row in prisma.db.litellm_usertable.rows.items()} == {
        "defaulted": {"region": "us", "blocked_ai_tools": ["copilot"]},
        "own-in-metadata": {"blocked_ai_tools": ["cursor"]},
    }


@pytest.mark.asyncio
async def test_bulk_create_fails_each_row_on_an_unknown_default_blocked_ai_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "default_internal_user_params", {"blocked_ai_tools": ["Copilot"]})
    prisma: Final = _FakePrisma()

    response: Final = await _run(prisma, ({"user_id": "u-1"},))

    assert [row.success for row in response.data] == [False]
    assert "default_internal_user_params.blocked_ai_tools has unknown AI tool ids 'Copilot'" in (
        response.data[0].error or ""
    )
    assert prisma.db.litellm_usertable.rows == {}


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


