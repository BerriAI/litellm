import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest
import time_machine
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from litellm.integrations.lens.proxy.adapter import Identity, delegated_identity
from litellm.models.budget import LiteLLM_BudgetTable
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import resolve_effective_team_member_budget
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_endpoints.management_v1.budget_increase_requests import get_budget_request_router
from litellm.proxy.management_endpoints.management_v1.budget_request_insights import lens_http_client
from litellm.redis.stores.auth_cache import AuthObject
from litellm.router import Router
from tests.unit.proxy.management_endpoints.management_v1.test_customers import client
from tests.unit.proxy.management_helpers.test_customer_hierarchy import Database, Record, Table

REQUESTS: Final = "/management/v1/budget_increase_requests"
ENTITY_FIELDS: Final = (
    ("user", "user_id"),
    ("team", "team_id"),
    ("organization", "organization_id"),
    ("key", "token"),
)
_STRING: Final = TypeAdapter(str)


class EntityTable(Table):
    def matches(self, row: Record, where: Mapping[str, object]) -> bool:
        models: Final = where.get("models")
        if not isinstance(models, Mapping):
            return super().matches(row, where)
        equals: Final = TypeAdapter(tuple[str, ...]).validate_python(models["equals"])
        return row.model_dump()["models"] == equals and super().matches(
            row, {key: value for key, value in where.items() if key != "models"}
        )


class TeamMembershipTable(Table):
    def __init__(self, database: Database) -> None:
        super().__init__("user_id", database)

    async def find_unique(
        self, where: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> Record | None:
        compound: Final = where.get("user_id_team_id")
        if isinstance(compound, Mapping):
            row: Final = self.rows.get(str(compound["user_id"]))
            if row is not None and row.model_dump().get("team_id") == compound["team_id"]:
                return row
            return None
        return await super().find_unique(where=where, include=include)

    def matches(self, row: Record, where: Mapping[str, object]) -> bool:
        compound: Final = where.get("user_id_team_id")
        if isinstance(compound, Mapping):
            return super().matches(row, compound)
        return super().matches(row, where)


class BudgetRequestDatabase(Database):
    def __init__(self) -> None:
        super().__init__()
        self.litellm_organizationtable = EntityTable("organization_id", self)
        self.litellm_teamtable = EntityTable("team_id", self)
        self.litellm_teammembership = TeamMembershipTable(self)
        self.litellm_usertable = EntityTable("user_id", self)
        self.litellm_verificationtoken = EntityTable("token", self)
        self.litellm_budgetincreaserequest = Table("request_id", self)

    @asynccontextmanager
    async def tx(self) -> AsyncIterator["BudgetRequestDatabase"]:
        extra: Final = (
            self.litellm_budgetincreaserequest,
            self.litellm_organizationtable,
            self.litellm_teamtable,
            self.litellm_usertable,
        )
        snapshots: Final = tuple(table.rows for table in extra)
        try:
            async with super().tx():
                yield self
        except BaseException:
            for table, rows in zip(extra, snapshots, strict=True):
                table.rows = rows
            raise

    async def query_first(self, _query: str, *_args: object) -> Mapping[str, object] | None:
        return {"locked": True}

    async def execute_raw(self, _query: str, *args: object) -> int:
        source, target, maximum, actor, clear_rollover, for_team_member = args
        budget: Final = self.litellm_budgettable.rows[_STRING.validate_python(source)]
        await self.litellm_budgettable.create(
            data={
                **budget.model_dump(),
                "budget_id": target,
                "max_budget": maximum,
                "updated_by": actor,
                **({"temp_budget_increase": None, "temp_budget_expiry": None} if for_team_member is True else {}),
                **({"rollover_max_budget": None} if clear_rollover is True else {}),
            }
        )
        return 1

    def entity_table(self, entity_type: str) -> Table:
        return {
            "user": self.litellm_usertable,
            "team": self.litellm_teamtable,
            "organization": self.litellm_organizationtable,
            "key": self.litellm_verificationtoken,
        }[entity_type]


def _entity(
    database: BudgetRequestDatabase,
    entity_type: str,
    entity_id: str,
    *,
    models: tuple[str, ...] = ("original-model",),
    budget_id: str | None = None,
    spend: float = 9,
) -> None:
    if entity_type == "organization" and budget_id is None:
        asyncio.run(database.litellm_budgettable.create(data={"budget_id": entity_id, "max_budget": 10}))
        _entity(database, entity_type, entity_id, models=models, budget_id=entity_id, spend=spend)
        return
    id_field: Final = dict(ENTITY_FIELDS)[entity_type]
    asyncio.run(
        database.entity_table(entity_type).create(
            data={
                id_field: entity_id,
                "max_budget": 10 if budget_id is None else None,
                "spend": spend,
                "models": models,
                "budget_id": budget_id,
            }
        )
    )


def _file(http: TestClient, entity_type: str, entity_id: str, maximum: float | None = 25) -> httpx.Response:
    return http.post(
        REQUESTS,
        json={
            "entity_type": entity_type,
            "entity_id": entity_id,
            "requested_max_budget": maximum,
            "justification": "Quarter close",
        },
    )


def _request_path(response: httpx.Response) -> str:
    assert response.status_code == 201, response.text
    return f"{REQUESTS}/{response.json()['request_id']}"


def _endpoint_client(
    database: BudgetRequestDatabase,
    *,
    autorouter: Router | None = None,
    cache: UserApiKeyCache | None = None,
) -> tuple[TestClient, FastAPI]:
    http: Final = client(database=database, cache=cache)
    assert isinstance(http.app, FastAPI)
    http.app.dependency_overrides[get_budget_request_router] = lambda: autorouter
    return http, http.app


@pytest.mark.parametrize("entity_type,id_field", ENTITY_FIELDS)
def test_submission_and_approval_raise_only_the_target_cap(entity_type: str, id_field: str) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    budget_id: Final = "shared" if entity_type in ("organization", "key") else None
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "shared", "max_budget": 10, "rpm_limit": 11}))
    _entity(database, entity_type, "target", budget_id=budget_id)
    _entity(database, entity_type, "other", budget_id=budget_id)

    submitted: Final = _file(http, entity_type, "target")
    path: Final = _request_path(submitted)
    assert submitted.json()["status"] == "pending_review"
    assert submitted.json()["entity_type"] == entity_type
    assert submitted.json()["entity_id"] == "target"
    assert submitted.json()["requested_max_budget"] == 25
    assert (
        database.litellm_budgetincreaserequest.rows[submitted.json()["request_id"]].model_dump()["requested_max_budget"]
        == 25
    )
    assert submitted.json()["current_spend"] == 9
    result: Final = http.post(f"{path}/approve")
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "approved"
    assert result.json()["current_max_budget"] == 25
    assert result.json()["reviewed_by"] == "admin"
    assert http.post(f"{path}/approve").status_code == 409

    target: Final = database.entity_table(entity_type).rows["target"].model_dump()
    other: Final = database.entity_table(entity_type).rows["other"].model_dump()
    assert target[id_field] == "target"
    if budget_id is not None:
        assert other["budget_id"] == "shared"
        assert database.litellm_budgettable.rows["shared"].model_dump()["max_budget"] == 10
        assert database.litellm_budgettable.rows[target["budget_id"]].model_dump()["max_budget"] == 25
        assert database.litellm_budgettable.rows[target["budget_id"]].model_dump()["rpm_limit"] == 11
    else:
        assert (target["max_budget"], other["max_budget"]) == (25, 10)


def test_only_one_pending_request_per_entity() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "team", "shared-name")
    _entity(database, "user", "shared-name")

    first: Final = _file(http, "team", "shared-name")
    path: Final = _request_path(first)
    duplicate: Final = _file(http, "team", "shared-name")
    assert duplicate.status_code == 409, duplicate.text
    pending: Final = http.get(REQUESTS, params={"entity_type": "team", "entity_id": "shared-name"})
    assert pending.json()["data"] == [first.json()]
    assert _file(http, "user", "shared-name").status_code == 201
    assert http.post(f"{path}/deny").status_code == 200
    assert _file(http, "team", "shared-name").status_code == 201


def test_member_requests_use_one_canonical_id_for_locking_and_storage() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "member-budget", "max_budget": 10}))
    asyncio.run(
        database.litellm_teammembership.create(
            data={"user_id": "user", "team_id": "team", "budget_id": "member-budget", "spend": 0}
        )
    )
    locks: list[tuple[object, ...]] = []  # mutable-ok: record both request locks
    original: Final = database.query_first

    async def record_lock(query: str, *args: object) -> Mapping[str, object] | None:
        if "pg_try_advisory_xact_lock" in query:
            locks.append(args)
        return await original(query, *args)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(database, "query_first", record_lock)
        first: Final = _file(http, "team_member", "team : user")
        duplicate: Final = _file(http, "team_member", "team:user")

    assert first.status_code == 201, first.text
    assert first.json()["entity_id"] == "team:user"
    assert duplicate.status_code == 409, duplicate.text
    assert locks == [("budget_increase_request:team_member:team:user",)] * 2
    assert http.get(REQUESTS, params={"entity_type": "team_member", "entity_id": "team:user"}).json()["data"] == [
        first.json()
    ]
    spaced: Final = http.get(REQUESTS, params={"entity_type": "team_member", "entity_id": "team : user"})
    assert spaced.status_code == 200, spaced.text
    assert spaced.json()["data"] == [first.json()]


@pytest.mark.parametrize("field", ("current_max_budget", "current_spend", "requested_budget_id"))
def test_submission_rejects_unsupported_budget_fields(field: str) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "user", "target")

    submitted: Final = http.post(
        REQUESTS,
        json={
            "entity_type": "user",
            "entity_id": "target",
            "requested_max_budget": 25,
            "justification": "Quarter close",
            field: 2,
        },
    )
    assert submitted.status_code == 422, submitted.text


@pytest.mark.parametrize("current_cap", (None, 25, 30))
def test_submission_rejects_a_finite_cap_that_would_not_raise_the_current_budget(current_cap: float | None) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "user", "target")
    asyncio.run(database.litellm_usertable.update(where={"user_id": "target"}, data={"max_budget": current_cap}))

    submitted: Final = _file(http, "user", "target")

    assert submitted.status_code == 409, submitted.text
    assert not database.litellm_budgetincreaserequest.rows


@pytest.mark.parametrize("entity_type", ("organization", "key"))
def test_approval_cannot_apply_a_finite_cap_after_a_linked_entity_becomes_unlimited(entity_type: str) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "linked", "max_budget": 10}))
    _entity(database, entity_type, "target", budget_id="linked")
    path: Final = _request_path(_file(http, entity_type, "target"))
    asyncio.run(database.litellm_budgettable.update(where={"budget_id": "linked"}, data={"max_budget": None}))

    approved: Final = http.post(f"{path}/approve")

    assert approved.status_code == 409, approved.text
    assert set(database.litellm_budgettable.rows) == {"linked"}
    assert http.get(REQUESTS).json()["data"][0]["status"] == "pending_review"


def test_request_list_reflects_current_direct_and_linked_caps_and_spend() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "linked", "max_budget": 15}))
    _entity(database, "user", "target", spend=3)
    _entity(database, "key", "target", budget_id="linked", spend=4)
    _entity(database, "key", "second", budget_id="linked", spend=5)
    _request_path(_file(http, "user", "target"))
    _request_path(_file(http, "key", "target"))
    _request_path(_file(http, "key", "second"))

    asyncio.run(database.litellm_usertable.update(where={"user_id": "target"}, data={"max_budget": 20, "spend": 7}))
    asyncio.run(database.litellm_verificationtoken.update(where={"token": "target"}, data={"spend": 8}))
    asyncio.run(database.litellm_budgettable.update(where={"budget_id": "linked"}, data={"max_budget": 30}))
    for table in (database.litellm_usertable, database.litellm_verificationtoken, database.litellm_budgettable):
        table.read_limit = table.read_count + 1
    listed: Final = http.get(REQUESTS)
    assert listed.status_code == 200, listed.text
    assert {
        (row["entity_type"], row["entity_id"]): (row["current_max_budget"], row["current_spend"])
        for row in listed.json()["data"]
    } == {("user", "target"): (20, 7), ("key", "target"): (30, 8), ("key", "second"): (30, 5)}


def test_filters_and_denials_leave_budgets_unchanged() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "team", "shared-name")
    _entity(database, "team", "other")
    _entity(database, "user", "shared-name")
    denied: Final = _file(http, "team", "shared-name")
    path: Final = _request_path(denied)
    second: Final = _request_path(_file(http, "team", "other"))
    third: Final = _request_path(_file(http, "user", "shared-name"))
    result: Final = http.post(f"{path}/deny", json={"reason": "Use the current allocation"})
    assert result.status_code == 200, result.text
    assert result.json()["denial_reason"] == "Use the current allocation"
    assert http.post(f"{path}/deny").status_code == 409
    assert http.post(f"{second}/deny").status_code == 200
    assert http.post(f"{third}/deny").status_code == 200
    _request_path(_file(http, "team", "shared-name"))
    filtered: Final = http.get(REQUESTS, params={"entity_type": "team", "entity_id": "shared-name", "status": "denied"})
    assert filtered.status_code == 200, filtered.text
    assert filtered.json()["data"] == [result.json()]
    assert database.litellm_teamtable.rows["shared-name"].model_dump()["max_budget"] == 10


@pytest.mark.parametrize("action", ("approve", "assign_autorouter", "deny"))
def test_non_admin_can_file_for_self_but_cannot_decide(action: str) -> None:
    database: Final = BudgetRequestDatabase()
    http, app = _endpoint_client(database)
    _entity(database, "user", "requester")
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="requester",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    assert _file(http, "user", "someone-else").status_code == 403
    path: Final = _request_path(_file(http, "user", "requester"))
    result: Final = http.post(
        f"{path}/{action}", json={"autorouter_model": "efficient"} if action == "assign_autorouter" else None
    )
    assert result.status_code == 403, result.text
    assert http.get(REQUESTS).status_code == 403
    assert http.get(f"{path}/insights").status_code == 403


@pytest.mark.parametrize("entity_type", ("user", "team"))
def test_approving_unlimited_budget_clears_inline_cap(entity_type: str) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, entity_type, "target")
    path: Final = _request_path(_file(http, entity_type, "target"))

    approved: Final = http.post(f"{path}/approve", json={"new_max_budget": None})
    assert approved.status_code == 200, approved.text
    assert approved.json()["current_max_budget"] is None
    assert database.entity_table(entity_type).rows["target"].model_dump()["max_budget"] is None


def test_approving_higher_cap_preserves_linked_budget_reset_date() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    reset_at: Final = datetime(2030, 2, 1, tzinfo=timezone.utc)
    asyncio.run(
        database.litellm_budgettable.create(
            data={"budget_id": "linked", "max_budget": 15, "budget_duration": "30d", "budget_reset_at": reset_at}
        )
    )
    _entity(database, "key", "target", budget_id="linked")
    _entity(database, "key", "other", budget_id="linked")
    path: Final = _request_path(_file(http, "key", "target"))
    assert set(database.litellm_budgettable.rows) == {"linked"}
    database.litellm_organizationtable.read_limit = 0

    approved: Final = http.post(f"{path}/approve")
    assert approved.status_code == 200, approved.text
    budget_id: Final = _STRING.validate_python(
        database.litellm_verificationtoken.rows["target"].model_dump()["budget_id"]
    )
    budget: Final = database.litellm_budgettable.rows[budget_id].model_dump()
    assert (budget["max_budget"], budget["budget_duration"], budget["budget_reset_at"]) == (25, "30d", reset_at)


class RelinkedKeyDatabase(BudgetRequestDatabase):
    async def execute_raw(self, query: str, *args: object) -> int:
        copied: Final = await super().execute_raw(query, *args)
        await self.litellm_verificationtoken.update(where={"token": "target"}, data={"budget_id": "replacement"})
        return copied


def test_linked_key_approval_rolls_back_if_the_key_has_changed_budgets() -> None:
    database: Final = RelinkedKeyDatabase()
    http, _ = _endpoint_client(database)
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "linked", "max_budget": 10}))
    _entity(database, "key", "target", budget_id="linked")
    path: Final = _request_path(_file(http, "key", "target"))

    approved: Final = http.post(f"{path}/approve")
    assert approved.status_code == 409, approved.text
    assert set(database.litellm_budgettable.rows) == {"linked"}
    assert http.get(REQUESTS).json()["data"][0]["status"] == "pending_review"


def test_cloned_budget_preserves_budget_reset_at() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    reset_at: Final = datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc)
    asyncio.run(
        database.litellm_budgettable.create(
            data={
                "budget_id": "timed-budget",
                "max_budget": 100.0,
                "budget_duration": "30d",
                "budget_reset_at": reset_at,
            }
        )
    )
    asyncio.run(
        database.litellm_teammembership.create(
            data={"user_id": "member-reset", "team_id": "team-reset", "spend": 91.0, "budget_id": "timed-budget"}
        )
    )
    path: Final = _request_path(_file(http, "team_member", "team-reset:member-reset", maximum=225))
    approved: Final = http.post(f"{path}/approve", json={"new_max_budget": 250.0})
    assert approved.status_code == 200, approved.text
    member_budget_id: Final = _STRING.validate_python(
        database.litellm_teammembership.rows["member-reset"].model_dump()["budget_id"]
    )
    cloned: Final = database.litellm_budgettable.rows[member_budget_id].model_dump()
    assert cloned["budget_duration"] == "30d"
    assert cloned["budget_reset_at"] == reset_at


def test_key_approval_checks_and_updates_the_inline_cap_before_the_linked_cap() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "linked", "max_budget": 15}))
    _entity(database, "key", "target", budget_id="linked")
    asyncio.run(database.litellm_verificationtoken.update(where={"token": "target"}, data={"max_budget": 30}))
    submitted: Final = _file(http, "key", "target", maximum=35)
    path: Final = _request_path(submitted)
    assert submitted.json()["current_max_budget"] == 30
    assert http.get(REQUESTS).json()["data"][0]["current_max_budget"] == 30

    rejected: Final = http.post(f"{path}/approve", json={"new_max_budget": 25})
    assert rejected.status_code == 409, rejected.text
    approved: Final = http.post(f"{path}/approve", json={"new_max_budget": 40})
    assert approved.status_code == 200, approved.text
    assert approved.json()["current_max_budget"] == 40
    assert database.litellm_verificationtoken.rows["target"].model_dump()["max_budget"] == 40
    assert database.litellm_budgettable.rows["linked"].model_dump()["max_budget"] == 15


@pytest.mark.parametrize("entity_type", ("user", "team"))
def test_amount_only_approval_preserves_existing_inline_limits(entity_type: str) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, entity_type, "target")
    table: Final = database.entity_table(entity_type)
    existing: Final = {"tpm_limit": 700, "model_max_budget": {"original-model": 8}}
    asyncio.run(table.update(where={dict(ENTITY_FIELDS)[entity_type]: "target"}, data=existing))
    path: Final = _request_path(_file(http, entity_type, "target"))
    assert not database.litellm_budgettable.rows

    approved: Final = http.post(f"{path}/approve")
    assert approved.status_code == 200, approved.text
    assert approved.json()["current_max_budget"] == 25
    row: Final = table.rows["target"].model_dump()
    assert {name: row[name] for name in existing} == existing


@pytest.mark.parametrize("entity_type", tuple(name for name, _ in ENTITY_FIELDS))
@pytest.mark.parametrize("models", (("original-model",), (), ("efficient",)))
def test_autorouter_assignment_only_adds_to_restricted_allowlists(entity_type: str, models: tuple[str, ...]) -> None:
    database: Final = BudgetRequestDatabase()
    llm_router: Final = Router(
        model_list=[
            {
                "model_name": "efficient",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_default_model": "ordinary",
                },
            },
            {"model_name": "ordinary", "litellm_params": {"model": "openai/example"}},
        ]
    )
    http, _ = _endpoint_client(database, autorouter=llm_router)
    _entity(database, entity_type, "target", models=models)
    path: Final = _request_path(_file(http, entity_type, "target"))
    action: Final = f"{path}/assign_autorouter"
    assert http.post(action, json={"autorouter_model": "missing"}).status_code == 404
    assert http.post(action, json={"autorouter_model": "ordinary"}).status_code == 400
    result: Final = http.post(action, json={"autorouter_model": "efficient"})
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "autorouter_assigned"
    assert result.json()["autorouter_model"] == "efficient"
    assert http.post(action, json={"autorouter_model": "efficient"}).status_code == 409
    target: Final = database.entity_table(entity_type).rows["target"].model_dump()
    assert target["models"] == ((*models, "efficient") if models == ("original-model",) else models)
    assert result.json()["current_max_budget"] == 10


@pytest.mark.parametrize(
    ("entity_type", "team_id", "owner_models", "alias_target", "status"),
    (
        ("user", None, ("no-default-models",), None, 400),
        ("key", None, ("ordinary",), None, 403),
        ("key", None, ("no-default-models", "efficient"), None, 403),
        ("key", None, ("efficient",), "ordinary", 403),
        ("key", None, ("efficient",), None, 200),
        ("key", "team", ("efficient",), "ordinary", 403),
        ("key", "team", ("efficient",), "efficient", 200),
    ),
)
def test_autorouter_assignment_respects_the_user_model_policy(
    entity_type: str, team_id: str | None, owner_models: tuple[str, ...], alias_target: str | None, status: int
) -> None:
    database: Final = BudgetRequestDatabase()
    router: Final = Router(
        model_list=[
            {
                "model_name": "efficient",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_default_model": "ordinary",
                },
            },
            {"model_name": "ordinary", "litellm_params": {"model": "openai/example"}},
        ]
    )
    http, _ = _endpoint_client(database, autorouter=router)
    _entity(database, "user", "owner", models=owner_models)
    if team_id is not None:
        _entity(database, "team", team_id, models=("efficient", "ordinary"))
    if entity_type == "key":
        _entity(database, "key", "personal-key")
        asyncio.run(
            database.litellm_verificationtoken.update(
                where={"token": "personal-key"},
                data={
                    "user_id": "owner",
                    "team_id": team_id,
                    "aliases": {"efficient": alias_target} if alias_target else {},
                },
            )
        )
    entity_id: Final = "personal-key" if entity_type == "key" else "owner"
    path: Final = _request_path(_file(http, entity_type, entity_id))

    assigned: Final = http.post(f"{path}/assign_autorouter", json={"autorouter_model": "efficient"})

    assert assigned.status_code == status, assigned.text
    assert database.litellm_usertable.rows["owner"].model_dump()["models"] == owner_models
    assert http.get(REQUESTS).json()["data"][0]["status"] == (
        "autorouter_assigned" if status == 200 else "pending_review"
    )
    if entity_type == "key":
        assert database.litellm_verificationtoken.rows["personal-key"].model_dump()["models"] == (
            ("original-model", "efficient") if status == 200 else ("original-model",)
        )


@pytest.mark.parametrize("blocked", (True, False))
def test_assign_autorouter_resolves_team_public_name_and_honors_pause_state(blocked: bool) -> None:
    database: Final = BudgetRequestDatabase()
    llm_router: Final = Router(
        model_list=[
            {
                "model_name": "model_name_target_internal",
                "model_info": {
                    "team_id": "target",
                    "team_public_model_name": "efficient",
                    "db_model": True,
                    "blocked": blocked,
                },
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_default_model": "ordinary",
                },
            },
            {"model_name": "ordinary", "litellm_params": {"model": "openai/example"}},
        ]
    )
    http, _ = _endpoint_client(database, autorouter=llm_router)
    _entity(database, "team", "target")
    path: Final = _request_path(_file(http, "team", "target"))

    assigned: Final = http.post(f"{path}/assign_autorouter", json={"autorouter_model": "efficient"})

    assert assigned.status_code == (404 if blocked else 200), assigned.text
    assert database.litellm_teamtable.rows["target"].model_dump()["models"] == (
        ("original-model",) if blocked else ("original-model", "efficient")
    )


def _lens_client(app: FastAPI, transport: httpx.MockTransport) -> None:
    app.dependency_overrides[delegated_identity] = lambda: Identity(
        user_id="admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        team_id=None,
        org_id=None,
        token=None,
        models=(),
        log_team_ids=(),
    )
    app.dependency_overrides[lens_http_client] = lambda: httpx.AsyncClient(transport=transport)


@pytest.mark.parametrize(
    "entity_type,plural", (("user", "users"), ("team", "teams"), ("organization", "organizations"), ("key", "keys"))
)
def test_insights_use_the_matching_lens_hierarchy_path(
    entity_type: str,
    plural: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database: Final = BudgetRequestDatabase()
    http, app = _endpoint_client(database)
    entity_id: Final = "hashed-key" if entity_type == "key" else "name/with?reserved%chars"
    encoded: Final = entity_id if entity_type == "key" else "name%2Fwith%3Freserved%25chars"
    _entity(database, entity_type, entity_id)
    path: Final = _request_path(_file(http, entity_type, entity_id))
    monkeypatch.setenv("LENS_BASE_URL", "https://lens.example/prefix/")
    monkeypatch.setenv("LITELLM_LENS_URL", "https://other.example")

    def lens(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == f"https://lens.example/prefix/lens/insights/{plural}/{encoded}"
        return httpx.Response(200, json={"summary": {"requests": 7}})

    _lens_client(app, httpx.MockTransport(lens))
    assert http.get(f"{path}/insights").json() == {"lens_connected": True, "insights": {"summary": {"requests": 7}}}


@pytest.mark.parametrize("failure", ("unconfigured", "network", "timeout", "redirect", "status", "invalid-json"))
def test_insights_degrade_cleanly_when_lens_is_unavailable(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    database: Final = BudgetRequestDatabase()
    http, app = _endpoint_client(database)
    _entity(database, "user", "target")
    path: Final = _request_path(_file(http, "user", "target"))
    monkeypatch.delenv("LENS_BASE_URL", raising=False)
    if failure == "unconfigured":
        monkeypatch.delenv("LITELLM_LENS_URL", raising=False)
    else:
        monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example")

    def lens(request: httpx.Request) -> httpx.Response:
        assert failure != "unconfigured"
        assert str(request.url) == "https://lens.example/lens/insights/users/target"
        if failure == "network":
            raise httpx.ConnectError("Unavailable", request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("Timed out", request=request)
        if failure == "redirect":
            return httpx.Response(302, headers={"location": "https://other.example"})
        if failure == "status":
            return httpx.Response(503, json={"detail": "Unavailable"})
        return httpx.Response(200, content=b"not JSON")

    _lens_client(app, httpx.MockTransport(lens))
    result: Final = http.get(f"{path}/insights")
    assert result.status_code == 200, result.text
    assert result.json() == {"lens_connected": False, "insights": None}


@pytest.mark.parametrize("new_default_cap", (None, 0))
def test_approval_rechecks_the_inherited_team_member_cap(new_default_cap: float | None) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "team", "target")
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "default", "max_budget": 10}))
    asyncio.run(
        database.litellm_teamtable.update(
            where={"team_id": "target"}, data={"metadata": {"team_member_budget_id": "default"}}
        )
    )
    asyncio.run(database.litellm_teammembership.create(data={"user_id": "member", "team_id": "target", "spend": 9}))
    path: Final = _request_path(_file(http, "team_member", "target:member"))
    asyncio.run(
        database.litellm_budgettable.update(where={"budget_id": "default"}, data={"max_budget": new_default_cap})
    )

    approved: Final = http.post(f"{path}/approve")

    assert approved.status_code == 409, approved.text
    assert set(database.litellm_budgettable.rows) == {"default"}
    assert http.get(REQUESTS).json()["data"][0]["status"] == "pending_review"
    assert http.get(REQUESTS).json()["data"][0]["current_max_budget"] is None
    assert http.post(f"{path}/deny").status_code == 200
    rejected: Final = _file(http, "team_member", "target:member")
    assert rejected.status_code == 409, rejected.text


@time_machine.travel(datetime(2026, 12, 10, tzinfo=timezone.utc))
def test_team_member_requests_use_base_cap_without_rollover_or_temporary_increases() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    asyncio.run(
        database.litellm_budgettable.create(
            data={
                "budget_id": "member-budget",
                "max_budget": 10,
                "rollover_max_budget": 100,
                "budget_duration": "30d",
                "temp_budget_increase": 20,
                "temp_budget_expiry": datetime(2027, 1, 1, tzinfo=timezone.utc),
            }
        )
    )
    asyncio.run(
        database.litellm_teammembership.create(
            data={
                "user_id": "member",
                "team_id": "target",
                "budget_id": "member-budget",
                "rollover_credit": 30,
                "spend": 9,
            }
        )
    )

    submitted: Final = _file(http, "team_member", "target:member")
    path: Final = _request_path(submitted)
    assert submitted.json()["current_max_budget"] == 10
    assert http.get(REQUESTS).json()["data"][0]["current_max_budget"] == 10
    approved: Final = http.post(f"{path}/approve")
    assert approved.status_code == 200, approved.text
    assert approved.json()["current_max_budget"] == 25


@pytest.mark.parametrize("approved_cap", (25, None), ids=("finite", "unlimited"))
@time_machine.travel(datetime(2026, 12, 10, tzinfo=timezone.utc))
def test_member_approval_supersedes_an_active_temporary_grant(approved_cap: float | None) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "team", "target")
    asyncio.run(
        database.litellm_budgettable.create(
            data={
                "budget_id": "member-budget",
                "max_budget": 10,
                "temp_budget_increase": 20,
                "temp_budget_expiry": datetime(2027, 1, 1, tzinfo=timezone.utc),
            }
        )
    )
    asyncio.run(
        database.litellm_teammembership.create(
            data={"user_id": "member", "team_id": "target", "budget_id": "member-budget", "spend": 0}
        )
    )
    path: Final = _request_path(_file(http, "team_member", "target:member"))

    approved: Final = http.post(f"{path}/approve", json={"new_max_budget": approved_cap})

    assert approved.status_code == 200, approved.text
    membership: Final = database.litellm_teammembership.rows["member"].model_dump()
    budget_id: Final = _STRING.validate_python(membership["budget_id"])
    budget: Final = LiteLLM_BudgetTable.model_validate(database.litellm_budgettable.rows[budget_id].model_dump())
    assert resolve_effective_team_member_budget(budget, None, datetime.now(tz=timezone.utc)) == approved_cap
    assert (budget.temp_budget_increase, budget.temp_budget_expiry) == (None, None)


@pytest.mark.parametrize("default_cap", (30, 0, None), ids=("finite", "zero", "null"))
def test_member_unlimited_approval_cannot_override_a_team_default(default_cap: float | None) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "team", "target")
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "default", "max_budget": default_cap}))
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "member-budget", "max_budget": 10}))
    asyncio.run(
        database.litellm_teamtable.update(
            where={"team_id": "target"}, data={"metadata": {"team_member_budget_id": "default"}}
        )
    )
    asyncio.run(
        database.litellm_teammembership.create(
            data={"user_id": "member", "team_id": "target", "budget_id": "member-budget", "spend": 0}
        )
    )
    assert _file(http, "team_member", "target:member", maximum=None).status_code == 422
    path: Final = _request_path(_file(http, "team_member", "target:member"))

    approved: Final = http.post(f"{path}/approve", json={"new_max_budget": None})

    assert approved.status_code == 400, approved.text
    assert approved.json()["detail"] == (
        "unlimited is not available for team members whose team has a default budget; approve a finite amount"
    )
    assert set(database.litellm_budgettable.rows) == {"default", "member-budget"}
    assert http.get(REQUESTS).json()["data"][0]["status"] == "pending_review"


@pytest.mark.parametrize(
    ("member_cap", "default_cap", "grant_expiry", "comparison_cap"),
    (
        pytest.param(10, 50, "2027-01-01", 10, id="member-base-overrides-default-and-grant"),
        pytest.param(None, 10, "2027-01-01", 10, id="positive-default-with-grant"),
        pytest.param(None, 0, "2027-01-01", 20, id="zero-default-active-grant"),
        pytest.param(None, 0, None, None, id="zero-default-without-grant"),
        pytest.param(None, 0, "2026-12-09", 0, id="zero-default-lapsed-grant"),
        pytest.param(None, None, None, None, id="no-default"),
        pytest.param(None, None, "2027-01-01", 20, id="no-default-active-grant"),
    ),
)
@time_machine.travel(datetime(2026, 12, 10, tzinfo=timezone.utc))
def test_team_member_requests_compare_against_the_applicable_cap(
    member_cap: float | None, default_cap: float | None, grant_expiry: str | None, comparison_cap: float | None
) -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "team", "target")
    if default_cap is not None:
        asyncio.run(database.litellm_budgettable.create(data={"budget_id": "default", "max_budget": default_cap}))
        asyncio.run(
            database.litellm_teamtable.update(
                where={"team_id": "target"}, data={"metadata": {"team_member_budget_id": "default"}}
            )
        )
    budget_id: Final = "member-budget" if member_cap is not None or grant_expiry is not None else None
    if budget_id is not None:
        asyncio.run(
            database.litellm_budgettable.create(
                data={
                    "budget_id": budget_id,
                    "max_budget": member_cap,
                    "temp_budget_increase": 20 if grant_expiry is not None else None,
                    "temp_budget_expiry": datetime.fromisoformat(grant_expiry).replace(tzinfo=timezone.utc)
                    if grant_expiry is not None
                    else None,
                }
            )
        )
    asyncio.run(
        database.litellm_teammembership.create(
            data={"user_id": "member", "team_id": "target", "budget_id": budget_id, "spend": 9}
        )
    )

    if comparison_cap is not None and comparison_cap > 0:
        same_cap: Final = _file(http, "team_member", "target:member", maximum=comparison_cap)
        assert same_cap.status_code == 409, same_cap.text
    requested: Final = 1 if comparison_cap is None else comparison_cap + 1
    submitted: Final = _file(http, "team_member", "target:member", maximum=requested)
    assert submitted.status_code == (409 if comparison_cap is None else 201), submitted.text
    if comparison_cap is not None:
        assert submitted.json()["current_max_budget"] == comparison_cap
        approved: Final = http.post(f"{_request_path(submitted)}/approve")
        assert approved.status_code == 200, approved.text
        assert approved.json()["current_max_budget"] == requested


@pytest.mark.parametrize("has_member_budget", (False, True))
def test_team_member_budget_increase_approve_and_lens_insights(
    monkeypatch: pytest.MonkeyPatch, has_member_budget: bool
) -> None:
    database: Final = BudgetRequestDatabase()
    http, app = _endpoint_client(database)
    _entity(database, "team", "team-1")
    policy: Final = {
        "budget_duration": "30d",
        "budget_reset_at": datetime(2027, 1, 1, tzinfo=timezone.utc),
        "rpm_limit": 60,
        "tpm_limit": 5000,
    }
    default_grants: Final = {
        "temp_budget_increase": 80,
        "temp_budget_expiry": datetime(2027, 1, 1, tzinfo=timezone.utc),
        "rollover_max_budget": 300,
    }
    asyncio.run(
        database.litellm_budgettable.create(
            data={"budget_id": "default", "max_budget": 100, "allowed_models": [], **policy, **default_grants}
        )
    )
    asyncio.run(
        database.litellm_teamtable.update(
            where={"team_id": "team-1"}, data={"metadata": {"team_member_budget_id": "default"}}
        )
    )
    member_budget: Final = "member-budget" if has_member_budget else None
    member_policy: Final = {
        "allowed_models": ["member-model"],
        "rpm_limit": 12,
        "tpm_limit": 500,
        "budget_duration": "7d",
        "budget_reset_at": datetime(2027, 1, 3, tzinfo=timezone.utc),
    }
    if member_budget is not None:
        asyncio.run(
            database.litellm_budgettable.create(
                data={"budget_id": member_budget, "max_budget": None, **member_policy, **default_grants}
            )
        )
    asyncio.run(
        database.litellm_teammembership.create(
            data={"user_id": "member-1", "team_id": "team-1", "spend": 90.0, "budget_id": member_budget}
        )
    )
    assert _file(http, "team_member", "team-1:member-1", maximum=100).status_code == 409
    created_resp: Final = _file(http, "team_member", "team-1:member-1", maximum=125)
    path: Final = _request_path(created_resp)
    created: Final = created_resp.json()
    assert created["entity_type"] == "team_member"
    assert created["entity_id"] == "team-1:member-1"
    assert (created["current_max_budget"], created["current_spend"]) == (100.0, 90.0)

    original: Final = database.query_first

    async def raise_default_at_lock(query: str, *args: object) -> Mapping[str, object] | None:
        if "FOR UPDATE" in query and args == ("default",):
            await database.litellm_budgettable.update(where={"budget_id": "default"}, data={"max_budget": 150.0})
        return await original(query, *args)

    monkeypatch.setattr(database, "query_first", raise_default_at_lock)
    stale_approval: Final = http.post(f"{path}/approve")
    assert stale_approval.status_code == 409, stale_approval.text
    approved: Final = http.post(f"{path}/approve", json={"new_max_budget": 175.0})
    assert approved.status_code == 200, approved.text
    assert (approved.json()["current_max_budget"], approved.json()["current_spend"]) == (175.0, 90.0)
    membership_row: Final = database.litellm_teammembership.rows["member-1"].model_dump()
    linked_budget_id: Final = _STRING.validate_python(membership_row["budget_id"])
    dedicated: Final = database.litellm_budgettable.rows[linked_budget_id].model_dump()
    assert dedicated["max_budget"] == 175.0
    expected_policy: Final = member_policy if has_member_budget else policy
    assert {field: dedicated[field] for field in expected_policy} == expected_policy
    assert {field: dedicated[field] for field in default_grants} == dict.fromkeys(default_grants)
    default: Final = database.litellm_budgettable.rows["default"].model_dump()
    assert default["max_budget"] == 150.0
    assert {field: default[field] for field in default_grants} == default_grants

    monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example")
    seen_urls: list[str] = []  # mutable-ok: test capture

    def lens(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"ai_utilization_score": 82, "recommendation": "approve"})

    _lens_client(app, httpx.MockTransport(lens))
    insights: Final = http.get(f"{path}/insights")
    assert insights.status_code == 200, insights.text
    assert seen_urls == ["https://lens.example/lens/insights/users/member-1"]
    assert insights.json()["lens_connected"] is True


def test_oss_quota_enforces_ten_all_time_requests_and_enterprise_is_unlimited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    monkeypatch.setattr(proxy_server, "premium_user", False)
    monkeypatch.delenv("LITELLM_LICENSE", raising=False)
    for idx in range(10):
        _entity(database, "user", f"u-{idx}")
        resp = _file(http, "user", f"u-{idx}")
        assert resp.status_code == 201, resp.text
    quota_oss: Final = http.get(f"{REQUESTS}/quota")
    assert quota_oss.status_code == 200, quota_oss.text
    assert quota_oss.json()["is_enterprise"] is False
    assert quota_oss.json()["limit_all_time"] == 10
    assert quota_oss.json()["remaining"] == 0
    assert quota_oss.json()["enterprise_required_for_unlimited"] is True
    assert "Enterprise" in quota_oss.json()["upgrade_message"]

    _entity(database, "user", "u-11")
    blocked: Final = _file(http, "user", "u-11")
    assert blocked.status_code == 402, blocked.text

    monkeypatch.setenv("LITELLM_LICENSE", "test-enterprise-license")
    blocked_with_license: Final = _file(http, "user", "u-11")
    assert blocked_with_license.status_code == 402, blocked_with_license.text
    assert http.get(f"{REQUESTS}/quota").json()["is_enterprise"] is False

    monkeypatch.delenv("LITELLM_LICENSE", raising=False)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    quota_ent: Final = http.get(f"{REQUESTS}/quota")
    assert quota_ent.status_code == 200, quota_ent.text
    assert quota_ent.json()["is_enterprise"] is True
    assert quota_ent.json()["limit_all_time"] is None
    assert quota_ent.json()["remaining"] is None
    allowed: Final = _file(http, "user", "u-11")
    assert allowed.status_code == 201, allowed.text


def test_on_demand_chart_png_endpoint_renders_valid_png() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    _entity(database, "key", "tok-chart")
    path: Final = _request_path(_file(http, "key", "tok-chart"))
    chart: Final = http.get(f"{path}/chart.png")
    assert chart.status_code == 200, chart.text
    assert chart.headers["content-type"] == "image/png"
    assert chart.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_liteadmin_card_payload_includes_requester_key_justification_and_lens_suggestion() -> None:
    from litellm.proxy.management_endpoints.management_v1.budget_request_notifications import (
        build_liteadmin_card_payload,
    )

    payload: Final = build_liteadmin_card_payload(
        request_id="req-12345678",
        entity_type="key",
        entity_label="eks-checkout-agent-key",
        submitted_by="@alex.rivera",
        justification="Peak holiday checkout traffic on EKS pods",
        current_spend=92.5,
        current_max_budget=100.0,
        requested_max_budget=200.0,
        lens_insights={
            "ai_utilization_score": 79,
            "recommendation": "approve",
            "recommendation_reason": "Low avoidable waste (18%) and 42% prompt cache efficiency.",
            "sessions": 148,
            "avoidable_waste_pct": 18,
            "avoidable_waste_usd": 16.65,
            "cache_hit_pct": 42,
            "model_mix": [{"model": "claude-sonnet-4-5", "pct": 59}],
        },
    )
    rendered: Final = str(payload)
    assert "@alex.rivera" in rendered
    assert "eks-checkout-agent-key" in rendered
    assert "Peak holiday checkout traffic on EKS pods" in rendered
    assert "Lens AI Utilization: 79/100" in rendered
    assert "Approve increase" in rendered


def test_team_member_approval_copies_shared_budget_and_evicts_reservation_cache() -> None:
    database: Final = BudgetRequestDatabase()
    cache: Final = UserApiKeyCache()
    membership_key: Final = AuthObject.team_membership(team_id="team-1", user_id="member-2")
    reservation_key: Final = AuthObject.team_membership_reservation(user_id="member-2", team_id="team-1")
    cache.set_cache(value={"max_budget": 100.0}, key=membership_key)
    cache.set_cache(value={"max_budget": 100.0}, key=reservation_key)
    http, _ = _endpoint_client(database, cache=cache)
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "team-default-budget", "max_budget": 100.0}))
    asyncio.run(
        database.litellm_teammembership.create(
            data={"user_id": "member-2", "team_id": "team-1", "spend": 92.0, "budget_id": "team-default-budget"}
        )
    )
    path: Final = _request_path(_file(http, "team_member", "team-1:member-2", maximum=125))
    approved: Final = http.post(f"{path}/approve", json={"new_max_budget": 200.0})
    assert approved.status_code == 200, approved.text
    assert database.litellm_budgettable.rows["team-default-budget"].model_dump()["max_budget"] == 100.0
    member_budget_id: Final = _STRING.validate_python(
        database.litellm_teammembership.rows["member-2"].model_dump()["budget_id"]
    )
    assert member_budget_id != "team-default-budget"
    assert database.litellm_budgettable.rows[member_budget_id].model_dump()["max_budget"] == 200.0
    assert cache.get_cache(key=membership_key) is None
    assert cache.get_cache(key=reservation_key) is None


def test_oss_quota_acquires_global_advisory_lock_across_entities(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    database: Final = BudgetRequestDatabase()
    seen_locks: list[tuple[object, ...]] = []  # mutable-ok: test capture
    original_query_first: Final = database.query_first

    async def recording_query_first(query: str, *args: object) -> dict[str, object] | None:
        if "pg_advisory_xact_lock" in query:
            seen_locks.append(args)
        return await original_query_first(query, *args)

    monkeypatch.setattr(database, "query_first", recording_query_first)
    monkeypatch.setattr(proxy_server, "premium_user", False)
    monkeypatch.delenv("LITELLM_LICENSE", raising=False)
    http, _ = _endpoint_client(database)
    _entity(database, "user", "u-lock-1")
    resp: Final = _file(http, "user", "u-lock-1")
    assert resp.status_code == 201, resp.text
    assert ("budget_increase_request:oss_quota",) in seen_locks


def test_key_with_own_and_linked_budget_reports_own_max_budget() -> None:
    database: Final = BudgetRequestDatabase()
    http, _ = _endpoint_client(database)
    asyncio.run(database.litellm_budgettable.create(data={"budget_id": "linked-cap", "max_budget": 500.0}))
    asyncio.run(
        database.litellm_verificationtoken.create(
            data={"token": "tok-override", "max_budget": 100.0, "budget_id": "linked-cap", "spend": 92.0}
        )
    )
    created: Final = _file(http, "key", "tok-override", maximum=125)
    assert created.status_code == 201, created.text
    listed: Final = http.get(REQUESTS)
    assert listed.status_code == 200, listed.text
    assert listed.json()["data"][0]["current_max_budget"] == 100.0
