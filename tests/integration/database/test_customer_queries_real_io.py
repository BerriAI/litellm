import asyncio
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Final

import pytest

from litellm.proxy.management_helpers.app_groups import AppGroupStore
from litellm.proxy.management_helpers.apps import AppStore
from litellm.proxy.management_helpers.customer_hierarchy import CustomerHierarchy, ErrorCode, Failure
from litellm.repositories import transactions
from litellm.repositories.rows import BudgetRowsRepository, CustomerBudgetIncreaseRequestRowsRepository
from litellm.types.proxy.management_endpoints.app_groups import AppGroupCreate
from litellm.types.proxy.management_endpoints.apps import AppCreate, AppDefinition, AppFailure, AppResourceType
from litellm.types.proxy.management_endpoints.customer_hierarchy import (
    Budget,
    MemberCreate,
    MemberPatch,
    OrganizationCreate,
    TeamCreate,
)
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_database


@pytest.fixture(scope="module")
def writer() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.mark.asyncio
async def test_duplicate_organization_rolls_back_the_new_budget_and_keeps_the_original(writer: str) -> None:
    async with connected_proxy_database(writer) as client:
        hierarchy: Final = CustomerHierarchy(client, premium_user=True)
        created: Final = await hierarchy.create_organization(
            OrganizationCreate(customer_org_id="original", alias="literal%_", budget=Budget(max_budget=40)),
            "creator",
        )
        assert not isinstance(created, Failure)
        duplicate: Final = await hierarchy.create_organization(
            OrganizationCreate(customer_org_id="original", alias="literal42", budget=Budget(max_budget=90)),
            "other",
        )
        assert duplicate == Failure(ErrorCode.ALREADY_EXISTS)
        distinct: Final = await hierarchy.create_organization(
            OrganizationCreate(customer_org_id="unrelated", alias="literal42"), "other"
        )
        assert not isinstance(distinct, Failure)
        page: Final = await hierarchy.list_organizations(search="LITERAL%_")
        assert not isinstance(page, Failure)
        assert page.total_count == 1 and page.data == (created,)
        assert not read_rows(
            'SELECT budget_id FROM "LiteLLM_BudgetTable" WHERE created_by = %s', ("other",), database_url=writer
        )


@pytest.mark.asyncio
async def test_budget_patch_preserves_omitted_values_and_distinguishes_sql_and_json_null(writer: str) -> None:
    from prisma import Json

    async with connected_proxy_database(writer) as client:
        budgets: Final = BudgetRowsRepository(client)
        initial: Final = await budgets.insert_values(
            {
                "created_by": "admin",
                "updated_by": "admin",
                "allowed_models": ("first,second", "third"),
                "model_tpm_limit": Json({"first": 12}),
                "model_rpm_limit": Json({"first": 4}),
                "soft_budget": 1.5,
                "max_budget": 8,
            }
        )
        updated: Final = await budgets.change_values(
            initial.budget_id, {"model_tpm_limit": None, "model_rpm_limit": Json(None), "soft_budget": None}
        )
        assert updated is not None
        assert updated.max_budget == 8 and updated.soft_budget is None
        assert tuple(updated.allowed_models) == ("first,second", "third")
        flags: Final = read_rows(
            """SELECT model_tpm_limit IS NULL AS cleared, model_rpm_limit = 'null'::jsonb AS retained
               FROM "LiteLLM_BudgetTable" WHERE budget_id = %s""",
            (initial.budget_id,),
            database_url=writer,
        )
        assert flags[0]["cleared"] and flags[0]["retained"]
        assert await budgets.change_values("missing", {"max_budget": 3}) is None
        assert await budgets.delete_by_budget_id("missing") is None


@pytest.mark.asyncio
async def test_customer_review_has_one_winner_and_cascade_drops_only_unreferenced_budgets(writer: str) -> None:
    write_rows(
        'INSERT INTO "LiteLLM_TeamTable"(team_id, team_alias, members_with_roles) VALUES (%s, %s, %s::jsonb)',
        ("resource", "Chat", "[]"),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        hierarchy: Final = CustomerHierarchy(client, premium_user=False)
        org: Final = await hierarchy.create_organization(OrganizationCreate(customer_org_id="scope"), "admin")
        assert not isinstance(org, Failure)
        team: Final = await hierarchy.create_team(
            TeamCreate(customer_team_id="group", parent_org_id=org.customer_org_id), "admin"
        )
        assert not isinstance(team, Failure)
        member: Final = await hierarchy.create_member(
            MemberCreate(
                customer_member_id="member%_",
                parent_team_ids=(team.customer_team_id,),
                budget_override=Budget(max_budget=12),
            ),
            "admin",
        )
        assert not isinstance(member, Failure) and member.budget_override_id is not None
        patched: Final = await hierarchy.update_member(
            member.customer_member_id, MemberPatch(alias="changed", budget_override=Budget(max_budget=17)), "admin"
        )
        assert not isinstance(patched, Failure) and patched.budget_override is not None
        assert patched.budget_override.max_budget == 17
        page: Final = await hierarchy.list_members(team.customer_team_id, search="%_", sort="budget_desc")
        assert not isinstance(page, Failure) and page.data == (patched,)
        requests: Final = CustomerBudgetIncreaseRequestRowsRepository(client)
        request: Final = await requests.submit(
            {"customer_member_id": member.customer_member_id, "requested_max_budget": 25, "submitted_by": "requester"}
        )
        now: Final = datetime.now(timezone.utc)
        approved, rejected = await asyncio.gather(
            requests.claim_review(request.request_id, "approved", "first", now, None),
            requests.claim_review(request.request_id, "rejected", "second", now, "limit"),
        )
        assert approved + rejected == 1
        winner: Final = await requests.record_by_request_id(request.request_id)
        assert winner is not None
        assert (winner.status, winner.reviewed_by, winner.review_notes) == (
            ("approved", "first", None) if approved else ("rejected", "second", "limit")
        )
        async with transactions.transaction(client) as tx:
            apps: Final = AppStore(tx, cache_reads=False)
            groups: Final = AppGroupStore(apps)
            await apps.put_definition(AppDefinition(resource_type=AppResourceType.TEAM))
            group: Final = await groups.create(AppGroupCreate(name="Group", budget=Budget(max_budget=35)), "admin")
            assert not isinstance(group, AppFailure)
            app: Final = await apps.create(
                AppCreate(resource_id="resource", app_group_id=group.app_group_id, budget=Budget(max_budget=18)),
                "admin",
            )
            assert not isinstance(app, AppFailure) and app.budget_id is not None
            assert not await apps.list(0, 10, frozenset())
            assert await apps.list(0, 10, frozenset({app.app_id})) == (app,)
            association: Final = await apps.organization(app, org.customer_org_id)
            joined: Final = await apps.member(app, member.customer_member_id, association)
            assert joined.customer_member_id == member.customer_member_id
        assert await hierarchy.delete_organization(org.customer_org_id) == Failure(ErrorCode.HAS_CHILDREN)
        assert await hierarchy.delete_organization(org.customer_org_id, cascade=True) is None
        assert await requests.record_by_request_id(request.request_id) is None
        budgets: Final = BudgetRowsRepository(client)
        assert await budgets.record_by_budget_id(member.budget_override_id) is None
        assert await budgets.record_by_budget_id(app.budget_id) is not None
