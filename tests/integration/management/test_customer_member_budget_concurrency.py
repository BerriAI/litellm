import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final
from uuid import uuid4

import pytest
import pytest_asyncio
from pydantic import TypeAdapter

from litellm.proxy.management_helpers.customer_hierarchy import (
    CustomerHierarchy,
    CustomerHierarchyStore,
    ErrorCode,
    Failure,
    delete_unattached_customer_budget,
)
from litellm.repositories import rows, transactions
from litellm.types.proxy.management_endpoints.customer_hierarchy import (
    Budget,
    MemberCreate,
    MemberPatch,
    OrganizationCreate,
    TeamCreate,
    TeamPatch,
)
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.prisma_clients import connected_proxy_database

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_WAITERS: Final = """
    SELECT count(*)::int AS count
    FROM pg_stat_activity AS waiting
    WHERE waiting.datname = current_database()
      AND EXISTS (
        SELECT 1 FROM pg_locks AS held
        WHERE held.pid = ANY(pg_blocking_pids(waiting.pid))
          AND held.relation = '"LiteLLM_CustomerMemberTable"'::regclass
          AND held.mode = 'RowShareLock' AND held.granted
      )
"""
_ROWS: Final = TypeAdapter(tuple[Mapping[str, int], ...])
_NOW: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


async def _wait_for_contention(client: "PrismaClient") -> None:
    while not _ROWS.validate_python(await client.db.query_raw(_WAITERS))[0]["count"]:
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_member_creation_and_team_move_both_commit_under_contention(
    deletion_family: tuple["PrismaClient", CustomerHierarchy, str, str, str],
) -> None:
    client, hierarchy, org, source, member = deletion_family
    free_members: Final = CustomerHierarchy(client, premium_user=False, clock=lambda: _NOW)
    target: Final = f"target-{org}"
    assert not isinstance(
        await hierarchy.create_team(TeamCreate(customer_team_id=target, parent_org_id=org), org), Failure
    )
    async with transactions.transaction(client, timeout_ms=30000) as transaction:
        store: Final = CustomerHierarchyStore(transaction, _NOW, premium_user=False)
        await store.lock_customer_identities()
        await store.lock_member(member)
        creating: Final = asyncio.create_task(
            free_members.create_member(
                MemberCreate(customer_member_id=f"new-{org}", parent_team_ids=(target,), budget=Budget(max_budget=100)),
                org,
            )
        )
        try:
            await asyncio.wait_for(_wait_for_contention(client), timeout=10)
            moved: Final = await store.update_member(member, MemberPatch(parent_team_ids=(target,)), "admin")
            assert not isinstance(moved, Failure), moved
            assert moved.parent_team_ids == (target,)
        except BaseException:
            creating.cancel()
            await asyncio.gather(creating, return_exceptions=True)
            raise
    created: Final = await creating
    assert not isinstance(created, Failure), created
    assert created.parent_team_ids == (target,)
    stored: Final = await hierarchy.get_member(member)
    assert not isinstance(stored, Failure), stored
    assert stored.parent_team_ids == (target,)


@pytest.fixture(scope="module")
def hierarchy_database() -> Iterator[str]:
    with migrated_database() as database:
        yield database


@pytest_asyncio.fixture(loop_scope="function")
async def customer_client(hierarchy_database: str) -> AsyncIterator["PrismaClient"]:
    async with connected_proxy_database(hierarchy_database) as client:
        yield client


@pytest_asyncio.fixture(loop_scope="function")
async def deletion_family(
    customer_client: "PrismaClient",
) -> AsyncIterator[tuple["PrismaClient", CustomerHierarchy, str, str, str]]:
    client: Final = customer_client
    db: Final = client.db
    hierarchy: Final = CustomerHierarchy(client, premium_user=True, clock=lambda: _NOW)
    suffix: Final = uuid4().hex
    org, team, member = (f"{name}-{suffix}" for name in ("org", "team", "member"))
    try:
        created: Final = (
            await hierarchy.create_organization(
                OrganizationCreate(customer_org_id=org, budget=Budget(max_budget=1000)), org
            ),
            await hierarchy.create_team(TeamCreate(customer_team_id=team, parent_org_id=org), org),
            await hierarchy.create_member(
                MemberCreate(customer_member_id=member, parent_team_ids=(team,), budget=Budget(max_budget=100)), org
            ),
        )
        assert all(not isinstance(row, Failure) for row in created), created
        yield client, hierarchy, org, team, member
    finally:
        await db.litellm_apptable.delete_many(where={"created_by": org})
        await db.litellm_customermembertable.delete_many(where={"parent_org_id": org})
        await hierarchy.delete_organization(org, cascade=True)
        await db.litellm_budgettable.delete_many(where={"created_by": org})


async def _delete_family(hierarchy: CustomerHierarchy, resource: str, org: str, team: str, member: str) -> None:
    result: Final = (
        await hierarchy.delete_member(member)
        if resource == "member"
        else await hierarchy.delete_team(team, cascade=True)
        if resource == "team"
        else await hierarchy.delete_organization(org, cascade=True)
    )
    assert result is None, result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resource", "edit_team"),
    (("member", False), ("team", False), ("organization", False), ("organization_no_team", False), ("team", True)),
)
async def test_deletion_reclaims_existing_and_inflight_budgets_but_preserves_shared_profiles(
    deletion_family: tuple["PrismaClient", CustomerHierarchy, str, str, str], resource: str, edit_team: bool
) -> None:
    client, hierarchy, org, team, member = deletion_family
    db: Final = client.db
    if resource == "organization_no_team":
        await db.litellm_customermembertable.update(where={"customer_member_id": member}, data={"parent_team_ids": []})
        await db.litellm_customerteamtable.delete(where={"customer_team_id": team})
    store: Final = CustomerHierarchyStore(client, _NOW, premium_user=True)
    shared, member_base, member_override, org_base, org_override, org_member = tuple(
        [await store.create_budget(Budget(max_budget=maximum), org) for maximum in range(10, 16)]
    )
    application: Final = await db.litellm_apptable.create(
        data={"alias": org, "default_tier_budget_id": shared, "created_by": org, "updated_by": org}
    )
    await db.litellm_appcustomerorgtable.create(
        data={
            "app_id": application.app_id,
            "customer_org_id": org,
            "tier_budget_id": shared,
            "budget_id": org_base,
            "budget_override_id": org_override,
            "customer_member_budget_id": org_member,
        }
    )
    await db.litellm_appcustomermembertable.create(
        data={
            "app_id": application.app_id,
            "customer_member_id": member,
            "budget_id": member_base,
            "budget_override_id": member_override,
        }
    )
    global_org: Final = await hierarchy.get_organization(org)
    assert not isinstance(global_org, Failure)
    if resource == "organization_no_team":
        assert await hierarchy.delete_organization(org) == Failure(ErrorCode.HAS_CHILDREN)
        assert await db.litellm_customermembertable.find_unique(where={"customer_member_id": member}) is not None
    surviving: Final = frozenset({shared}) | (
        frozenset({org_base, org_override, org_member, global_org.budget_id})
        if not resource.startswith("organization")
        else frozenset()
    )
    async with transactions.transaction(client, timeout_ms=30000) as transaction:
        editing: Final = CustomerHierarchyStore(transaction, _NOW, premium_user=True)
        await editing.lock_member(member)
        if edit_team:
            await editing.lock_team(team)
        deleting: Final = asyncio.create_task(_delete_family(hierarchy, resource, org, team, member))
        try:
            await asyncio.wait_for(_wait_for_contention(client), timeout=10)
            edited: Final = (
                await editing.update_team(team, TeamPatch(budget=Budget(max_budget=300)), org)
                if edit_team
                else await editing.update_member(member, MemberPatch(budget_override=Budget(max_budget=300)), org)
            )
            assert not isinstance(edited, Failure), edited
            new_budget: Final = edited.budget_id if edit_team else edited.budget_override_id
            assert new_budget is not None
        except BaseException:
            deleting.cancel()
            await asyncio.gather(deleting, return_exceptions=True)
            raise
    await asyncio.wait_for(deleting, timeout=10)
    assert await db.litellm_appcustomermembertable.count(where={"app_id": application.app_id}) == 0
    assert (
        frozenset(row.budget_id for row in await db.litellm_budgettable.find_many(where={"created_by": org}))
        == surviving
    )


@pytest.mark.asyncio
async def test_budget_delete_rejects_locked_app_budget_without_blocking_edit(
    deletion_family: tuple["PrismaClient", CustomerHierarchy, str, str, str],
) -> None:
    client, _, org, _, member = deletion_family
    db: Final = client.db
    store: Final = CustomerHierarchyStore(client, _NOW, premium_user=True)
    budget_id: Final = await store.create_budget(Budget(max_budget=10), org)
    application: Final = await db.litellm_apptable.create(data={"alias": org, "created_by": org, "updated_by": org})
    await db.litellm_appcustomermembertable.create(
        data={
            "app_id": application.app_id,
            "customer_member_id": member,
            "budget_id": budget_id,
        }
    )
    async with transactions.transaction(client, timeout_ms=30000) as transaction:
        editing: Final = CustomerHierarchyStore(transaction, _NOW, premium_user=True)
        await editing.lock_organization(org)
        await rows.AppCustomerMemberRowsRepository(transaction).lock_association(application.app_id, member)
        rejected: Final = await asyncio.wait_for(delete_unattached_customer_budget(store.budgets, budget_id), timeout=5)
        assert rejected == Failure(ErrorCode.HAS_CHILDREN)
        await editing.update_budget(budget_id, Budget(max_budget=20), org)
    kept: Final = await db.litellm_budgettable.find_unique(where={"budget_id": budget_id})
    assert kept is not None and kept.max_budget == 20
