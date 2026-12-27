import asyncio
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Final

import pytest

from litellm.proxy.management_helpers.app_groups import AppGroupStore
from litellm.proxy.management_helpers.apps import AppStore
from litellm.proxy.management_helpers.customer_hierarchy import CustomerHierarchy, ErrorCode, Failure
from litellm.repositories import transactions
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.repositories.project_repository import ProjectRepository
from litellm.repositories.rows import BudgetRowsRepository, CustomerBudgetIncreaseRequestRowsRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository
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


@pytest.mark.asyncio
async def test_organization_and_project_updates_preserve_unrelated_fields_and_membership(writer: str) -> None:
    write_rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, max_budget, created_by, updated_by)
           VALUES ('parent-budget', 500, 'creator', 'creator')""",
        (),
        database_url=writer,
    )
    write_rows(
        """INSERT INTO "LiteLLM_TeamTable" (team_id, models) VALUES ('project-owner', '{}')""",
        (),
        database_url=writer,
    )
    write_rows(
        """INSERT INTO "LiteLLM_ProjectTable" (project_id, project_alias, models, created_by, updated_by)
           VALUES ('directory-project', 'original', '{"private"}', 'creator', 'creator')""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        organizations: Final = OrganizationRepository(client)
        projects: Final = ProjectRepository(client)
        created: Final = await organizations.create_organization(
            "original", "parent-budget", "creator", models=["allowed"]
        )
        renamed: Final = await organizations.update_organization(
            created.organization_id, "editor", organization_alias="renamed"
        )
        assert renamed is not None and (renamed.updated_by, renamed.models) == ("editor", ["allowed"])
        assert await organizations.find_by_alias("original") is None
        charged: Final = await organizations.update_spend(created.organization_id, 8.25)
        assert charged is not None and charged.spend == 8.25
        assert await organizations.find_by_alias("renamed") == charged
        moved: Final = await projects.update_project(
            "directory-project", "editor", team_id="project-owner", blocked=True, description="restricted"
        )
        assert moved is not None and moved.blocked and moved.models == ["private"]
        billed: Final = await projects.update_spend("directory-project", 0.75)
        assert billed is not None and billed.spend == 0.75
        assert await projects.find_by_alias("original") == billed
        assert await projects.find_by_team_id("project-owner") == [billed]
        assert await projects.delete_project("directory-project") == billed
        assert await projects.find_by_team_id("project-owner") == []
        assert await projects.update_spend("directory-project", 1.0) is None
        assert await organizations.delete_organization(created.organization_id) == charged
        assert await organizations.delete_organization(created.organization_id) is None


@pytest.mark.asyncio
async def test_team_and_user_updates_keep_other_members_and_exact_directory_filters(writer: str) -> None:
    write_rows(
        """INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by)
           VALUES ('directory-budget', 'creator', 'creator')""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        teams: Final = TeamRepository(client)
        users: Final = UserRepository(client)
        organization: Final = await OrganizationRepository(client).create_organization(
            "directory-org", "directory-budget", "creator", models=[]
        )
        team: Final = await teams.create_team("directory-team", members=["other", "member", "member"], models=["one"])
        changed: Final = await teams.update_team(team.team_id, team_alias="changed", max_budget=12.0)
        assert changed is not None and changed.team_alias == "changed" and changed.models == ["one"]
        assert await teams.find_by_alias("changed") == changed
        assert await teams.find_by_alias("directory-team") is None
        smaller: Final = await teams.remove_member(team.team_id, "member")
        assert smaller is not None and smaller.members == ["other"]
        cost: Final = await teams.update_spend(team.team_id, 1.5)
        assert cost is not None and (cost.members, cost.spend) == (["other"], 1.5)
        await users.create_user("unrelated", teams=["directory-team-extra"])
        user: Final = await users.create_user(
            "directory-user", organization_id=organization.organization_id, teams=[team.team_id], models=["one"]
        )
        updated: Final = await users.update_user(user.user_id, user_alias="renamed", rpm_limit=0)
        assert updated is not None and (updated.user_alias, updated.rpm_limit) == ("renamed", 0)
        spent: Final = await users.update_spend(user.user_id, 3.25)
        assert spent is not None and (spent.models, spent.spend) == (["one"], 3.25)
        assert await users.find_by_organization_id(organization.organization_id) == [spent]
        assert await users.find_by_team_id(team.team_id) == [spent]
        assert await users.delete_user(user.user_id) == spent
        assert await users.delete_user(user.user_id) is None
        assert await users.find_by_team_id(team.team_id) == []


@pytest.mark.asyncio
async def test_key_lookups_distinguish_both_unique_fields_and_keep_object_permissions(writer: str) -> None:
    write_rows(
        """INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers)
           VALUES ('directory-grant', '{"one"}')""",
        (),
        database_url=writer,
    )
    write_rows(
        """INSERT INTO "LiteLLM_VerificationToken" (token, key_id, key_alias, object_permission_id, spend)
           VALUES ('first', 'second', 'third', 'directory-grant', 1.5), ('second', 'third', 'first', NULL, 4)""",
        (),
        database_url=writer,
    )
    async with connected_proxy_database(writer) as client:
        permissions: Final = ObjectPermissionRepository(client)
        keys: Final = VerificationTokenRepository(client)
        grant: Final = await permissions.find_by_id("directory-grant")
        assert grant is not None and grant.mcp_servers == ["one"]
        assert await permissions.find_by_id("missing-grant") is None
        key: Final = await keys.find_by_id("second", id_field="key_id")
        assert key is not None and key.object_permission_id == grant.object_permission_id
        assert await keys.find_by_id("first") == key
        assert await keys.find_by_alias("third") == key
        assert await keys.find_by_alias("second") is None
        charged: Final = await keys.update_spend("first", 7.25)
        assert charged is not None and charged.spend == 7.25
        other: Final = await keys.find_by_id("second")
        assert other is not None and other.spend == 4
        assert await keys.find_by_alias("first") == other
        assert await keys.update_spend("missing-key", 0) is None
