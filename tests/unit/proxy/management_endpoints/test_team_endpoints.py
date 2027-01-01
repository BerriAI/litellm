import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType, SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, call, patch

import httpx
import pytest
from fastapi import HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient
from pydantic import ValidationError

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.azure.ptu_capacity import AZURE_PTU_CAPACITY
from litellm.proxy._types import (
    LiteLLM_BudgetTable,
    LiteLLM_BudgetTableFull,
    LiteLLM_ModelTable,
    LiteLLM_OrganizationMembershipTable,
    LiteLLM_OrganizationTable,
    LiteLLM_OrganizationTableWithMembers,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    LiteLLM_VerificationToken,
    LitellmTableNames,
    LitellmUserRoles,
    Member,
    NewTeamRequest,
    PatchTeamRequest,
    ProxyErrorTypes,
    ProxyException,
    ResetSpendRequest,
    TeamMemberAddRequest,
    TeamMemberUpdateRequest,
    UpdateTeamRequest,
    UserAPIKeyAuth,  # Import UserAPIKeyAuth
)
from litellm.proxy.hooks.model_max_budget_limiter import RoutedModels, routed_models_of
from litellm.proxy.management.teams.authz import TeamAccess
from litellm.proxy.management_endpoints.team_admin_field_permissions import (
    PROXY_CONTROLLED_TEAM_METADATA_KEYS,
    SUPPORTED_TEAM_ADMIN_EDITABLE_TEAM_FIELDS,
    SUPPORTED_TEAM_ADMIN_PERMISSIONS,
)
from litellm.proxy.management_endpoints.team_endpoints import (
    _LOCK_DELETED_TEAM_MEMBERS_SQL,
    _STRIP_DELETED_TEAMS_FROM_USERS_SQL,
    _WRITE_TEAM_METADATA_KEEPING_TOOL_BLOCK_SQL,
    DeletedTeams,
    UpdateTeamMemberPermissionsRequest,
    _build_team_list_where_conditions,
    _enrich_team_list_with_caller_membership,
    _get_org_admin_org_ids,
    _persist_deleted_team_records,
    _save_deleted_team_records,
    _TeamListCallerIdentity,
    _transform_teams_to_deleted_records,
    _update_model_table,
    _validate_and_populate_member_user_info,
    _validate_team_member_reset_spend_value,
    aggregated_date_range_error,
    delete_team,
    delete_validated_team_rows,
    delete_validated_teams,
    list_available_teams,
    list_team,
    list_team_v2,
    new_team,
    patch_team,
    raise_on_invalid_team_logging_shape,
    reset_team_member_budget_fn,
    reset_team_member_spend_fn,
    team_info,
    team_member_add,
    team_member_add_duplication_check,
    team_member_delete,
    team_member_update,
    update_team,
    user_api_key_auth,  # Assuming this dependency is needed
    validate_team_org_change,
)
from litellm.proxy.management_helpers.access_group_team_sync import (
    TEAM_ADVISORY_LOCK_SQL,
)
from litellm.proxy.management_helpers.team_member_permission_checks import (
    TeamMemberPermissionChecks,
)
from litellm.proxy.proxy_server import app
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore
from litellm.router import Router
from litellm.types.proxy.management_endpoints.team_endpoints import (
    BulkTeamMemberAddRequest,
    BulkTeamMemberAddResponse,
    TeamListCallerMembership,
    TeamListItem,
    TeamMemberAddResult,
)
from litellm.types.utils import StandardAuditLogPayload
from tests._master_key import MASTER_KEY
from tests.unit.proxy._prisma import QueuedBatch
from tests.unit.proxy.db.fake_prisma_engine import statement_timeout_error, statement_timeout_reads
from tests.unit.proxy.management_endpoints.jwt_key_mapping_doubles import (
    CascadingJWTMappingTable,
    JWTMappingRow,
)
from tests.unit.proxy.rust_auth_stores import (
    FakeOrganizationStore,
    FakeTeamStore,
    RustAuthStores,
    install_rust_auth_stores,
)
from tests.unit.redis.stores.cache_invalidation_double import Worker, channel

# Setup TestClient
client = TestClient(app)


@pytest.fixture
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


@contextmanager
def _team_admin_may_edit(*fields: str):
    """Let team admins change ``fields`` on /team/update for the duration of the block.

    The registry only lists the fields shipped so far (LIT-5722 adds them one PR at a time), so tests that
    exercise the gates layered underneath the allow-list widen it here instead of asserting the early 403.
    Permission entries that are not team fields (``raise_max_budget`` and friends) stay out of the registry."""
    with (
        patch(  # test-quality-ok: the registry is a module constant update_team reads directly; no seam to inject
            "litellm.proxy.management_endpoints.team_endpoints.SUPPORTED_TEAM_ADMIN_EDITABLE_TEAM_FIELDS",
            frozenset(fields) - (SUPPORTED_TEAM_ADMIN_PERMISSIONS - SUPPORTED_TEAM_ADMIN_EDITABLE_TEAM_FIELDS),
        ),
        patch(  # test-quality-ok: the block list is a module constant update_team reads directly; no seam to inject
            "litellm.proxy.management_endpoints.team_endpoints.PROXY_CONTROLLED_TEAM_METADATA_KEYS",
            PROXY_CONTROLLED_TEAM_METADATA_KEYS - frozenset(fields),
        ),
        patch("litellm.proxy.proxy_server.general_settings", {"team_admin_editable_team_fields": list(fields)}),  # test-quality-ok: update_team reads general_settings as a proxy_server module global
    ):
        yield


@dataclass(frozen=True, slots=True)
class OrgAdmins:
    of: frozenset[tuple[str, str]]

    async def is_org_admin(self, user_id: str, organization_id: str) -> bool:
        return (user_id, organization_id) in self.of


def _org_admins(*user_org_pairs: tuple[str, str]) -> AbstractContextManager[object]:
    """Answer the team handlers' org-admin lookup from ``(user_id, organization_id)`` pairs instead of prisma."""
    team_access: Final = TeamAccess(org_roles=OrgAdmins(of=frozenset(user_org_pairs)))
    return patch(  # test-quality-ok: this file's MagicMock prisma cannot answer the org-admin lookup
        "litellm.proxy.management_endpoints.team_endpoints.get_team_access",
        lambda: team_access,
    )


def _not_org_admin() -> AbstractContextManager[object]:
    """update_team and team_info ask whether the caller administers the team's org before settling for team admin;
    a MagicMock prisma cannot answer that lookup, so nobody is an org admin."""
    return _org_admins()


def _wire_team_create_tx(prisma_client):
    """`/team/new` inserts the team and mirrors it onto the access groups in one transaction,
    so a mocked client has to hand its team table back out of `db.tx()`.

    A `/team/new` carrying members then adds them under the team's advisory lock, and those
    writes run on that lock's transaction, so `tx()` has to hand back the mocked tables too
    for the per-table assertions on `prisma_client.db.*` to keep seeing them."""

    @asynccontextmanager
    async def _tx():
        yield SimpleNamespace(
            litellm_teamtable=prisma_client.db.litellm_teamtable,
            litellm_objectpermissiontable=prisma_client.db.litellm_objectpermissiontable,
            litellm_mcpservertable=prisma_client.db.litellm_mcpservertable,
            litellm_budgettable=prisma_client.db.litellm_budgettable,
            litellm_modeltable=prisma_client.db.litellm_modeltable,
            query_raw=AsyncMock(return_value=[]),
        )

    prisma_client.db.tx = lambda *_args, **_kwargs: _tx()
    _wire_member_add_tx(prisma_client)


def _wire_member_add_tx(prisma_client):
    """/team/member_add takes the team's advisory lock, re-reads the roster under it, and runs
    the user, budget, and membership writes on that same transaction, so a mocked client has
    to hand its own table mocks back out of `tx()`.

    Tables resolve on access, not here, since tests routinely replace `db.<table>` after
    wiring the transaction."""

    class _Tx:
        query_raw = AsyncMock(return_value=[{"members_with_roles": []}])

        def __getattr__(self, table_name):
            return getattr(prisma_client.db, table_name)

    tx = _Tx()
    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)
    prisma_client.tx = MagicMock(return_value=tx_cm)


def _wire_member_delete_tx(prisma_client):
    """/team/member_delete's four cleanups and /team/member_update's role rewrite, plus the
    advisory-lock re-read that guards them, run inside one transaction, so a mocked client
    has to hand back its own table mocks (and a `query_raw` that answers the locked re-read
    from the same team row the test already configured on `find_unique`) out of `tx()` for
    the existing per-table assertions to keep seeing the calls."""

    async def _query_raw(sql, team_id):
        if sql != TEAM_ADVISORY_LOCK_SQL:
            team_row = await prisma_client.db.litellm_teamtable.find_unique(where={"team_id": team_id})
            if team_row is not None:
                return [{"members_with_roles": team_row.model_dump()["members_with_roles"]}]
        return []

    class _Tx:
        query_raw = staticmethod(_query_raw)

        def __getattr__(self, table_name):
            return getattr(prisma_client.db, table_name)

    tx = _Tx()
    tx.query_raw = AsyncMock(side_effect=_query_raw)
    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)
    prisma_client.tx = MagicMock(return_value=tx_cm)
    return tx


def _wire_team_delete_tx(
    prisma_client,
    *,
    present_team_ids=None,
    locked_teams: tuple[LiteLLM_TeamTable, ...] = (),
    team_keys: tuple[LiteLLM_VerificationToken, ...] = (),
):
    """`/team/delete` records, deletes and sweeps the team rows under every team's advisory
    lock in one transaction, so a mocked client has to hand its own table mocks back out of
    `tx()` for existing per-table assertions on `prisma_client.db.*` to keep seeing those
    calls. Under the lock every requested team still exists unless `present_team_ids` names
    the ones left, and reads as the matching `locked_teams` entry or a bare row. The keys the
    lock finds on those teams are `team_keys`. The locked sweep reads the users it detaches
    through a `query_raw` whose rows name them and their teams, so the default answers none."""
    locked_by_id = {team.team_id: team for team in locked_teams}

    async def teams_still_there(where: dict[str, dict[str, list[str]]]) -> list[LiteLLM_TeamTable]:
        return [
            locked_by_id.get(team_id, LiteLLM_TeamTable(team_id=team_id))
            for team_id in where["team_id"]["in"]
            if present_team_ids is None or team_id in present_team_ids
        ]

    async def keys_on_teams(where: dict[str, dict[str, list[str]]]) -> list[LiteLLM_VerificationToken]:
        return [key for key in team_keys if key.team_id in where["team_id"]["in"]]

    tx = SimpleNamespace(
        litellm_teamtable=SimpleNamespace(
            find_many=teams_still_there,
            delete_many=prisma_client.db.litellm_teamtable.delete_many,
        ),
        litellm_verificationtoken=SimpleNamespace(find_many=keys_on_teams, delete_many=AsyncMock(return_value=0)),
        litellm_deletedverificationtoken=SimpleNamespace(create_many=AsyncMock()),
        litellm_jwtkeymapping=SimpleNamespace(find_many=AsyncMock(return_value=[])),
        litellm_teammembership=prisma_client.db.litellm_teammembership,
        litellm_deletedteamtable=prisma_client.db.litellm_deletedteamtable,
        query_raw=AsyncMock(return_value=[]),
        execute_raw=AsyncMock(return_value=0),
    )
    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)
    prisma_client.tx = MagicMock(return_value=tx_cm)
    return tx


# Mock prisma_client
mock_prisma_client = MagicMock()
# Set up async mock for db operations
mock_prisma_client.db = MagicMock()
mock_prisma_client.db.litellm_teamtable = MagicMock()
mock_prisma_client.db.litellm_teamtable.update = AsyncMock()
mock_prisma_client.db.litellm_auditlog = MagicMock()
mock_prisma_client.db.litellm_auditlog.create = AsyncMock()


# Fixture to provide the mock prisma client
@pytest.fixture(autouse=True)
def mock_db_client():
    with patch(
        "litellm.proxy.proxy_server.prisma_client", mock_prisma_client
    ):  # Mock in both places if necessary
        yield mock_prisma_client
    mock_prisma_client.reset_mock()


@pytest.fixture
def disable_audit_logging_for_mocked_team(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("litellm.store_audit_logs", False)


# Fixture to provide a mock admin user auth object
@pytest.fixture
def mock_admin_auth():
    mock_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    return mock_auth


# Test for validate_team_org_change when organization IDs match
@pytest.mark.asyncio
async def test_validate_team_org_change_same_org_id():
    """
    Test that validate_team_org_change returns True without performing any checks
    when the team and organization have the same organization_id.

    This is a user issue, a user was editing their team and this function raised an exception even when they were not changing the organization.
    """
    # Create mock team and organization with same org ID
    org_id = "test-org-123"

    # Mock team
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.organization_id = org_id
    team.models = ["gpt-4", "claude-2"]
    team.max_budget = 100.0
    team.tpm_limit = 1000
    team.rpm_limit = 100
    team.members_with_roles = []

    # Mock organization
    organization = MagicMock(spec=LiteLLM_OrganizationTableWithMembers)
    organization.organization_id = org_id
    organization.models = []
    organization.litellm_budget_table = MagicMock()
    organization.litellm_budget_table.max_budget = (
        50.0  # This would normally fail validation
    )
    organization.litellm_budget_table.tpm_limit = (
        500  # This would normally fail validation
    )
    organization.litellm_budget_table.rpm_limit = (
        50  # This would normally fail validation
    )
    organization.members = []

    # Mock Router
    mock_router = MagicMock(spec=Router)

    # Use patch to ensure the model access check is never called
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.can_org_access_model"
    ) as mock_access_check:
        result = validate_team_org_change(
            team=team, organization=organization, llm_router=mock_router
        )

        # Assert the function returns True without checking anything
        assert result is True
        mock_access_check.assert_not_called()  # Ensure access check wasn't called


@pytest.mark.parametrize(
    "org_max_budget, team_max_budget, expect_blocked",
    [
        (0.0, 100.0, True),  # explicit zero org budget must still cap the team's budget
        (0.0, None, False),  # team has no budget of its own, nothing to compare
        (None, 100.0, False),  # unlimited (None) org budget never blocks
        (50.0, 100.0, True),  # a positive org budget is still enforced normally
    ],
)
@pytest.mark.asyncio
async def test_validate_team_org_change_zero_org_budget_is_enforced(
    org_max_budget, team_max_budget, expect_blocked
):
    """An organization with an explicit max_budget of 0 must still block moving in a
    team with a larger budget, matching key/team/user zero-budget semantics.

    Regression for LIT-7797: the truthy check `organization.litellm_budget_table.max_budget`
    treated an explicit 0 the same as no budget table at all, silently skipping this guard.
    """
    org_id = "team-org-123"
    new_org_id = "new-org-456"

    team = MagicMock(spec=LiteLLM_TeamTable)
    team.organization_id = org_id
    team.models = []
    team.max_budget = team_max_budget
    team.tpm_limit = None
    team.rpm_limit = None
    team.members_with_roles = []

    organization = MagicMock(spec=LiteLLM_OrganizationTableWithMembers)
    organization.organization_id = new_org_id
    organization.models = []
    organization.litellm_budget_table = (
        LiteLLM_BudgetTable(max_budget=org_max_budget) if org_max_budget is not None else None
    )
    organization.members = []

    mock_router = MagicMock(spec=Router)

    if expect_blocked:
        with pytest.raises(HTTPException) as exc_info:
            validate_team_org_change(team=team, organization=organization, llm_router=mock_router)
        assert exc_info.value.status_code == 403
    else:
        result = validate_team_org_change(team=team, organization=organization, llm_router=mock_router)
        assert result is None or result is True


@pytest.mark.asyncio
async def test_validate_team_org_change_members_in_org():
    """
    Test that validate_team_org_change passes when team members are in organization.members.

    This tests the fix for issue #17552 where membership was incorrectly checked against
    organization.users (deprecated) instead of organization.members (correct).
    """
    team_org_id = "team-org-123"
    new_org_id = "new-org-456"
    user_id_1 = "user-123"
    user_id_2 = "user-456"

    # Mock team with members
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.organization_id = team_org_id
    team.models = []
    team.max_budget = None
    team.tpm_limit = None
    team.rpm_limit = None

    # Create mock team members
    team_member_1 = MagicMock()
    team_member_1.user_id = user_id_1
    team_member_2 = MagicMock()
    team_member_2.user_id = user_id_2
    team.members_with_roles = [team_member_1, team_member_2]

    # Mock organization with members (using LiteLLM_OrganizationMembershipTable structure)
    organization = MagicMock(spec=LiteLLM_OrganizationTableWithMembers)
    organization.organization_id = new_org_id
    organization.models = []
    organization.litellm_budget_table = None

    # Create mock organization members - these should match team members
    org_member_1 = MagicMock(spec=LiteLLM_OrganizationMembershipTable)
    org_member_1.user_id = user_id_1
    org_member_2 = MagicMock(spec=LiteLLM_OrganizationMembershipTable)
    org_member_2.user_id = user_id_2
    organization.members = [org_member_1, org_member_2]

    # Mock Router
    mock_router = MagicMock(spec=Router)

    # Test should pass - all team members are in org members
    result = validate_team_org_change(
        team=team, organization=organization, llm_router=mock_router
    )
    assert result is True


@pytest.mark.asyncio
async def test_validate_team_org_change_member_not_in_org():
    """
    Test that validate_team_org_change raises HTTPException when team members
    are NOT in organization.members.

    This tests the fix for issue #17552 where membership was incorrectly checked against
    organization.users (deprecated) instead of organization.members (correct).
    """
    team_org_id = "team-org-123"
    new_org_id = "new-org-456"
    user_id_1 = "user-123"
    user_id_2 = "user-456"
    user_id_not_in_org = "user-not-in-org-789"

    # Mock team with members (including one not in org)
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.organization_id = team_org_id
    team.models = []
    team.max_budget = None
    team.tpm_limit = None
    team.rpm_limit = None

    # Create mock team members - user_id_not_in_org is not in the org
    team_member_1 = MagicMock()
    team_member_1.user_id = user_id_1
    team_member_2 = MagicMock()
    team_member_2.user_id = user_id_not_in_org
    team.members_with_roles = [team_member_1, team_member_2]

    # Mock organization with members (missing user_id_not_in_org)
    organization = MagicMock(spec=LiteLLM_OrganizationTableWithMembers)
    organization.organization_id = new_org_id
    organization.models = []
    organization.litellm_budget_table = None

    # Create mock organization members - only user_id_1 and user_id_2 are members
    org_member_1 = MagicMock(spec=LiteLLM_OrganizationMembershipTable)
    org_member_1.user_id = user_id_1
    org_member_2 = MagicMock(spec=LiteLLM_OrganizationMembershipTable)
    org_member_2.user_id = user_id_2
    organization.members = [org_member_1, org_member_2]

    # Mock Router
    mock_router = MagicMock(spec=Router)

    # Test should fail - user_id_not_in_org is not in org members
    with pytest.raises(HTTPException) as exc_info:
        validate_team_org_change(
            team=team, organization=organization, llm_router=mock_router
        )

    assert exc_info.value.status_code == 403
    assert "not a member of the organization" in str(exc_info.value.detail)
    assert user_id_not_in_org in str(exc_info.value.detail)


# Test for /team/permissions_list endpoint (GET)
@pytest.mark.asyncio
async def test_get_team_permissions_list_success(mock_db_client, mock_admin_auth):
    """
    Test successful retrieval of team member permissions.
    """
    test_team_id = "test-team-123"
    permissions = ["/key/generate", "/key/update"]
    mock_team_data = {
        "team_id": test_team_id,
        "team_alias": "Test Team",
        "team_member_permissions": permissions,
        "spend": 0.0,
    }
    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = mock_team_data

    # Set attributes directly on the mock object
    mock_team_row.team_id = test_team_id
    mock_team_row.team_alias = "Test Team"
    mock_team_row.team_member_permissions = permissions
    mock_team_row.spend = 0.0

    # Mock the get_team_object function used in the endpoint
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        new_callable=AsyncMock,
        return_value=mock_team_row,
    ):
        # Override the dependency for this test
        app.dependency_overrides[user_api_key_auth] = lambda: mock_admin_auth

        response = client.get(f"/team/permissions_list?team_id={test_team_id}")

        assert response.status_code == 200
        response_data = response.json()
        assert response_data["team_id"] == test_team_id
        assert (
            response_data["team_member_permissions"]
            == mock_team_data["team_member_permissions"]
        )
        assert (
            response_data["all_available_permissions"]
            == TeamMemberPermissionChecks.get_all_available_team_member_permissions()
        )

        # Clean up dependency override
        app.dependency_overrides = {}


# Test for /team/permissions_update endpoint (POST)
@pytest.mark.asyncio
async def test_update_team_permissions_success(mock_db_client, mock_admin_auth):
    """
    Test successful update of team member permissions by an admin.
    """
    test_team_id = "test-team-456"
    update_permissions = ["/key/generate", "/key/update"]
    update_payload = {
        "team_id": test_team_id,
        "team_member_permissions": update_permissions,
    }

    existing_permissions = ["/key/list"]
    mock_existing_team_data = {
        "team_id": test_team_id,
        "team_alias": "Existing Team",
        "team_member_permissions": existing_permissions,
        "spend": 0.0,
        "models": [],
    }
    mock_updated_team_data = {
        **mock_existing_team_data,
        "team_member_permissions": update_payload["team_member_permissions"],
    }

    mock_existing_team_row = MagicMock(spec=LiteLLM_TeamTable)
    mock_existing_team_row.model_dump.return_value = mock_existing_team_data

    # Set attributes directly on the existing team mock
    mock_existing_team_row.team_id = test_team_id
    mock_existing_team_row.team_alias = "Existing Team"
    mock_existing_team_row.team_member_permissions = existing_permissions
    mock_existing_team_row.spend = 0.0
    mock_existing_team_row.models = []

    mock_updated_team_row = MagicMock(spec=LiteLLM_TeamTable)
    mock_updated_team_row.model_dump.return_value = mock_updated_team_data

    # Set attributes directly on the updated team mock
    mock_updated_team_row.team_id = test_team_id
    mock_updated_team_row.team_alias = "Existing Team"
    mock_updated_team_row.team_member_permissions = update_permissions
    mock_updated_team_row.spend = 0.0
    mock_updated_team_row.models = []

    # Mock the get_team_object function used in the endpoint
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        new_callable=AsyncMock,
        return_value=mock_existing_team_row,
    ):
        # Mock the database update function
        mock_db_client.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team_row
        )

        # Override the dependency for this test
        app.dependency_overrides[user_api_key_auth] = lambda: mock_admin_auth

        response = client.post("/team/permissions_update", json=update_payload)

        assert response.status_code == 200
        response_data = response.json()

        # Use model_dump for comparison if the endpoint returns the Prisma model directly
        assert response_data == mock_updated_team_row.model_dump()

        mock_db_client.db.litellm_teamtable.update.assert_awaited_once_with(
            where={"team_id": test_team_id},
            data={"team_member_permissions": update_payload["team_member_permissions"]},
        )

        # Clean up dependency override
        app.dependency_overrides = {}


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["budget_duration", "team_member_budget_duration"])
@pytest.mark.parametrize("bad_duration", ["0s", "-5m"])
async def test_new_team_rejects_a_duration_that_never_advances(
    mock_db_client, mock_admin_auth, field, bad_duration
):
    """A zero-length window resets to "now", so the team row is due again the
    moment it is written. The reset job re-reads such rows on every tick, and a
    tenant with enough of them fills each batch and starves other tenants.
    """
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    mock_db_client.db = MagicMock()
    mock_team_create = AsyncMock()
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.create = mock_team_create
    _wire_team_create_tx(mock_db_client)

    with pytest.raises(ProxyException) as exc_info:
        await new_team(
            data=NewTeamRequest(team_alias="my-team", **{field: bad_duration}),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    assert str(exc_info.value.code) == "400"
    assert "Invalid budget_duration" in str(exc_info.value.message)
    mock_team_create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["budget_duration", "team_member_budget_duration"])
async def test_update_team_rejects_a_duration_that_never_advances(
    mock_db_client, mock_admin_auth, field
):
    """/team/update must reject the same never-advancing durations /team/new does."""
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    mock_db_client.db = MagicMock()
    mock_find_unique = AsyncMock(return_value=None)
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.find_unique = mock_find_unique

    with pytest.raises(ProxyException) as exc_info:
        await update_team(
            data=UpdateTeamRequest(team_id="team-1", **{field: "0s"}),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    assert str(exc_info.value.code) == "400"
    assert "Invalid budget_duration" in str(exc_info.value.message)
    mock_find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_team_with_object_permission(mock_db_client, mock_admin_auth):
    """
    Test that /team/new correctly handles object_permission by:
    1. Creating a record in litellm_objectpermissiontable
    2. Passing the returned object_permission_id into the team insert payload
    3. NOT passing the object_permission dict to the team table
    """
    # Configure mocked prisma client
    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.update_data = AsyncMock(return_value=MagicMock())
    mock_db_client.db = MagicMock()

    # Mock object permission table creation
    mock_object_perm_create = AsyncMock(
        return_value=MagicMock(object_permission_id="objperm123")
    )
    mock_db_client.db.litellm_objectpermissiontable = MagicMock()
    mock_db_client.db.litellm_objectpermissiontable.create = mock_object_perm_create

    # Mock model table creation
    mock_db_client.db.litellm_modeltable = MagicMock()
    mock_db_client.db.litellm_modeltable.create = AsyncMock(
        return_value=MagicMock(id="model123")
    )

    # Capture team table creation
    team_create_result = MagicMock(
        team_id="team-456",
        object_permission_id="objperm123",
    )
    team_create_result.model_dump.return_value = {
        "team_id": "team-456",
        "object_permission_id": "objperm123",
    }
    mock_team_create = AsyncMock(return_value=team_create_result)
    mock_team_count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.create = mock_team_create
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.count = mock_team_count
    mock_db_client.db.litellm_teamtable.update = AsyncMock(
        return_value=team_create_result
    )

    # Mock user table
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    from fastapi import Request

    from litellm.proxy._types import LiteLLM_ObjectPermissionBase, NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Build request with object_permission
    team_request = NewTeamRequest(
        team_alias="my-team",
        object_permission=LiteLLM_ObjectPermissionBase(vector_stores=["my-vector"]),
    )

    dummy_request = MagicMock(spec=Request)

    # Execute the endpoint function
    await new_team(
        data=team_request,
        http_request=dummy_request,
        user_api_key_dict=mock_admin_auth,
    )

    # Verify object permission creation was called
    mock_object_perm_create.assert_awaited_once()

    # Verify team creation was called
    assert mock_team_create.call_count == 1
    created_team_kwargs = mock_team_create.call_args.kwargs
    team_data = created_team_kwargs["data"]

    # Verify object_permission_id is in the team data
    assert team_data.get("object_permission_id") == "objperm123"

    # Verify object_permission dict is NOT in the team data
    assert "object_permission" not in team_data


@pytest.mark.asyncio
async def test_new_team_persists_tpd_limit(mock_db_client, mock_admin_auth):
    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.update_data = AsyncMock(return_value=MagicMock())
    mock_db_client.db = MagicMock()
    mock_db_client.db.litellm_modeltable = MagicMock()
    mock_db_client.db.litellm_modeltable.create = AsyncMock(return_value=MagicMock(id="model123"))

    team_create_result = MagicMock(team_id="team-tpd")
    team_create_result.model_dump.return_value = {"team_id": "team-tpd", "tpd_limit": 250000}
    mock_team_create = AsyncMock(return_value=team_create_result)
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.create = mock_team_create
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=team_create_result)
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    await new_team(
        data=NewTeamRequest(team_alias="tpd-team", rpm_limit=5, tpd_limit=250000),
        http_request=MagicMock(spec=Request),
        user_api_key_dict=mock_admin_auth,
    )

    team_data = mock_team_create.call_args.kwargs["data"]
    assert team_data["tpd_limit"] == 250000
    assert team_data["rpm_limit"] == 5


@pytest.mark.asyncio
async def test_new_team_with_mcp_tool_permissions(mock_db_client, mock_admin_auth):
    """
    Test that /team/new correctly handles mcp_tool_permissions in object_permission.

    This test verifies that:
    1. mcp_tool_permissions is accepted in the object_permission field
    2. The field is properly stored in the LiteLLM_ObjectPermissionTable
    3. The team is correctly linked to the object_permission record
    """
    # Configure mocked prisma client
    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.update_data = AsyncMock(return_value=MagicMock())
    mock_db_client.db = MagicMock()

    # Track what data is passed to object permission create
    created_permission_data = {}

    async def mock_obj_perm_create(**kwargs):
        created_permission_data.update(kwargs.get("data", {}))
        return MagicMock(object_permission_id="objperm_team_mcp_456")

    mock_db_client.db.litellm_objectpermissiontable = MagicMock()
    mock_db_client.db.litellm_objectpermissiontable.create = mock_obj_perm_create
    mock_db_client.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[])

    # Mock model table
    mock_db_client.db.litellm_modeltable = MagicMock()
    mock_db_client.db.litellm_modeltable.create = AsyncMock(
        return_value=MagicMock(id="model456")
    )

    # Mock team table
    team_create_result = MagicMock(
        team_id="team-mcp-789",
        object_permission_id="objperm_team_mcp_456",
    )
    team_create_result.model_dump.return_value = {
        "team_id": "team-mcp-789",
        "object_permission_id": "objperm_team_mcp_456",
    }
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.create = AsyncMock(
        return_value=team_create_result
    )
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable.update = AsyncMock(
        return_value=team_create_result
    )

    # Mock user table
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    from fastapi import Request

    from litellm.proxy._types import LiteLLM_ObjectPermissionBase, NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create team with mcp_tool_permissions
    team_request = NewTeamRequest(
        team_alias="mcp-team",
        object_permission=LiteLLM_ObjectPermissionBase(
            mcp_servers=["server_a", "server_b"],
            mcp_tool_permissions={
                "server_a": ["read_wiki_structure", "read_wiki_contents"],
                "server_b": ["ask_question"],
            },
        ),
    )

    dummy_request = MagicMock(spec=Request)

    await new_team(
        data=team_request,
        http_request=dummy_request,
        user_api_key_dict=mock_admin_auth,
    )

    # Verify mcp_tool_permissions was stored
    import json

    assert "mcp_tool_permissions" in created_permission_data
    # mcp_tool_permissions is stored as a JSON string
    assert json.loads(created_permission_data["mcp_tool_permissions"]) == {
        "server_a": ["read_wiki_structure", "read_wiki_contents"],
        "server_b": ["ask_question"],
    }
    assert created_permission_data["mcp_servers"] == ["server_a", "server_b"]


@pytest.mark.parametrize(
    "user_role,user_id,flag_value,expected",
    [
        (LitellmUserRoles.PROXY_ADMIN, "admin-1", True, False),
        (LitellmUserRoles.PROXY_ADMIN, "admin-1", False, True),
        (LitellmUserRoles.PROXY_ADMIN, "admin-1", None, True),
        (LitellmUserRoles.INTERNAL_USER, "user-1", True, True),
        (LitellmUserRoles.ORG_ADMIN, "org-admin-1", True, True),
        (LitellmUserRoles.PROXY_ADMIN, None, False, False),
    ],
)
def test_should_auto_add_team_creator(user_role, user_id, flag_value, expected):
    from litellm.proxy.management_endpoints.team_endpoints import (
        _should_auto_add_team_creator,
    )

    general_settings = (
        {} if flag_value is None else {"disable_auto_add_proxy_admin_to_teams": flag_value}
    )
    auth = UserAPIKeyAuth(user_role=user_role, user_id=user_id)
    assert _should_auto_add_team_creator(auth, general_settings) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disable_flag,expect_creator_added", [(True, False), (False, True)]
)
async def test_new_team_disable_auto_add_proxy_admin_flag(
    mock_db_client, disable_flag, expect_creator_added
):
    """
    When general_settings.disable_auto_add_proxy_admin_to_teams is True, a proxy
    admin calling /team/new must NOT be auto-added to the team's members. When
    the flag is off, the creator is auto-added as a team admin (default
    behavior, regression guard for LIT-3739).
    """
    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.update_data = AsyncMock(return_value=MagicMock())
    mock_db_client.db = MagicMock()

    team_create_result = MagicMock(team_id="team-789")
    team_create_result.model_dump.return_value = {"team_id": "team-789"}
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.create = AsyncMock(
        return_value=team_create_result
    )
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    admin_auth = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user-1"
    )

    with patch(
        "litellm.proxy.proxy_server.general_settings",
        {"disable_auto_add_proxy_admin_to_teams": disable_flag},
    ), patch(
        "litellm.proxy.management_endpoints.team_endpoints._add_team_members_to_team",
        new_callable=AsyncMock,
    ) as mock_add_members:
        await new_team(
            data=NewTeamRequest(team_alias="flag-test-team"),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=admin_auth,
        )

    mock_add_members.assert_called_once()
    member_add_request = mock_add_members.call_args.kwargs["data"]
    member_user_ids = [m.user_id for m in member_add_request.member]
    assert ("admin-user-1" in member_user_ids) is expect_creator_added


@pytest.mark.asyncio
async def test_team_update_object_permissions_existing_permission(monkeypatch):
    """
    Test updating object permissions when a team already has an existing object_permission_id.

    This test verifies that when updating vector stores for a team that already has an
    object_permission_id, the existing LiteLLM_ObjectPermissionTable record is updated
    with the new permissions and the object_permission_id remains the same.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import LiteLLM_ObjectPermissionBase, LiteLLM_TeamTable
    from litellm.proxy.management_endpoints.team_endpoints import (
        handle_update_object_permission,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    # Mock existing team with object_permission_id
    existing_team_row = LiteLLM_TeamTable(
        team_id="test_team_id",
        object_permission_id="existing_perm_id_123",
        team_alias="test_team",
    )

    # Mock existing object permission record
    existing_object_permission = MagicMock()
    existing_object_permission.model_dump.return_value = {
        "object_permission_id": "existing_perm_id_123",
        "vector_stores": ["old_store_1", "old_store_2"],
    }

    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(
        return_value=existing_object_permission
    )

    # Mock upsert operation
    updated_permission = MagicMock()
    updated_permission.object_permission_id = "existing_perm_id_123"
    mock_prisma_client.db.litellm_objectpermissiontable.upsert = AsyncMock(
        return_value=updated_permission
    )

    # Test data with new object permission
    data_json = {
        "object_permission": LiteLLM_ObjectPermissionBase(
            vector_stores=["new_store_1", "new_store_2", "new_store_3"]
        ).model_dump(exclude_unset=True, exclude_none=True),
        "team_alias": "updated_team",
    }

    # Call the function
    result = await handle_update_object_permission(
        data_json=data_json,
        existing_team_row=existing_team_row,
    )

    # Verify the object_permission was removed from data_json and object_permission_id was set
    assert "object_permission" not in result
    assert result["object_permission_id"] == "existing_perm_id_123"

    # Verify database operations were called correctly
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique.assert_called_once_with(
        where={"object_permission_id": "existing_perm_id_123"}
    )
    mock_prisma_client.db.litellm_objectpermissiontable.upsert.assert_called_once()


@pytest.mark.asyncio
async def test_team_update_object_permissions_no_existing_permission(monkeypatch):
    """
    Test creating object permissions when a team has no existing object_permission_id.

    This test verifies that when updating object permissions for a team that has
    object_permission_id set to None, a new entry is created in the
    LiteLLM_ObjectPermissionTable and the team is updated with the new object_permission_id.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import LiteLLM_ObjectPermissionBase, LiteLLM_TeamTable
    from litellm.proxy.management_endpoints.team_endpoints import (
        handle_update_object_permission,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    existing_team_row_no_perm = LiteLLM_TeamTable(
        team_id="test_team_id_2",
        object_permission_id=None,
        team_alias="test_team_2",
    )

    # Mock find_unique to return None (no existing permission)
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(
        return_value=None
    )

    # Mock upsert to create new record
    new_permission = MagicMock()
    new_permission.object_permission_id = "new_perm_id_456"
    mock_prisma_client.db.litellm_objectpermissiontable.upsert = AsyncMock(
        return_value=new_permission
    )

    data_json = {
        "object_permission": LiteLLM_ObjectPermissionBase(
            vector_stores=["brand_new_store"]
        ).model_dump(exclude_unset=True, exclude_none=True),
        "team_alias": "updated_team_2",
    }

    result = await handle_update_object_permission(
        data_json=data_json,
        existing_team_row=existing_team_row_no_perm,
    )

    # Verify new object_permission_id was set
    assert "object_permission" not in result
    assert result["object_permission_id"] == "new_perm_id_456"

    # Verify upsert was called to create new record
    mock_prisma_client.db.litellm_objectpermissiontable.upsert.assert_called_once()


@pytest.mark.asyncio
async def test_team_update_object_permissions_missing_permission_record(monkeypatch):
    """
    Test creating object permissions when existing object_permission_id record is not found.

    This test verifies that when updating object permissions for a team that has an
    object_permission_id but the corresponding record cannot be found in the database,
    a new entry is created in the LiteLLM_ObjectPermissionTable with the new permissions.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import LiteLLM_ObjectPermissionBase, LiteLLM_TeamTable
    from litellm.proxy.management_endpoints.team_endpoints import (
        handle_update_object_permission,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    existing_team_row_missing_perm = LiteLLM_TeamTable(
        team_id="test_team_id_3",
        object_permission_id="missing_perm_id_789",
        team_alias="test_team_3",
    )

    # Mock find_unique to return None (permission record not found)
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(
        return_value=None
    )

    # Mock upsert to create new record
    new_permission = MagicMock()
    new_permission.object_permission_id = "recreated_perm_id_789"
    mock_prisma_client.db.litellm_objectpermissiontable.upsert = AsyncMock(
        return_value=new_permission
    )

    data_json = {
        "object_permission": LiteLLM_ObjectPermissionBase(
            vector_stores=["recreated_store"]
        ).model_dump(exclude_unset=True, exclude_none=True),
        "team_alias": "updated_team_3",
    }

    result = await handle_update_object_permission(
        data_json=data_json,
        existing_team_row=existing_team_row_missing_perm,
    )

    # Verify new object_permission_id was set
    assert "object_permission" not in result
    assert result["object_permission_id"] == "recreated_perm_id_789"

    # Verify find_unique was called with the missing permission ID
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique.assert_called_once_with(
        where={"object_permission_id": "missing_perm_id_789"}
    )

    # Verify upsert was called to create new record
    mock_prisma_client.db.litellm_objectpermissiontable.upsert.assert_called_once()


def test_team_member_add_duplication_check_raises_proxy_exception():
    """
    Test that team_member_add_duplication_check raises ProxyException when a user is already in the team
    """
    # Create a mock team with existing members
    existing_team_row = MagicMock(spec=LiteLLM_TeamTable)
    existing_team_row.team_id = "test-team-123"
    existing_team_row.members_with_roles = [
        Member(user_id="existing-user-id", role="user"),
        Member(user_id="another-user-id", role="admin"),
    ]

    # Create a request to add a member who is already in the team
    duplicate_member = Member(user_id="existing-user-id", role="user")
    data = TeamMemberAddRequest(
        team_id="test-team-123",
        member=duplicate_member,
    )

    # Test that ProxyException is raised with the correct error type
    with pytest.raises(ProxyException) as exc_info:
        team_member_add_duplication_check(
            data=data,
            existing_team_row=existing_team_row,
        )

    # Verify the exception details
    assert exc_info.value.type == ProxyErrorTypes.team_member_already_in_team
    assert exc_info.value.param == "member"
    assert exc_info.value.code == "400"
    assert "existing-user-id" in str(exc_info.value.message)
    assert "already in team" in str(exc_info.value.message)


def test_team_member_add_duplication_check_allows_new_member():
    """
    Test that team_member_add_duplication_check allows adding a new member who is not already in the team
    """
    # Create a mock team with existing members
    existing_team_row = MagicMock(spec=LiteLLM_TeamTable)
    existing_team_row.team_id = "test-team-123"
    existing_team_row.members_with_roles = [
        Member(user_id="existing-user-id", role="user"),
        Member(user_id="another-user-id", role="admin"),
    ]

    # Create a request to add a member who is NOT already in the team
    new_member = Member(user_id="new-user-id", role="user")
    data = TeamMemberAddRequest(
        team_id="test-team-123",
        member=new_member,
    )

    # Test that no exception is raised for a new member
    try:
        team_member_add_duplication_check(
            data=data,
            existing_team_row=existing_team_row,
        )
        # If we reach here, no exception was raised, which is expected
        assert True
    except ProxyException:
        # If a ProxyException is raised, the test should fail
        pytest.fail("ProxyException should not be raised for a new member")


@pytest.mark.asyncio
async def test_add_team_member_budget_table_success():
    """
    Test _add_team_member_budget_table when budget is found successfully
    """
    from litellm.proxy._types import TeamInfoResponseObjectTeamTable
    from litellm.proxy.management_endpoints.team_endpoints import (
        _add_team_member_budget_table,
    )

    # Mock prisma client
    mock_prisma_client = MagicMock()

    # Mock budget record
    mock_budget_record = MagicMock()
    mock_budget_record.budget_id = "budget-123"
    mock_budget_record.max_budget = 1000.0

    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(
        return_value=mock_budget_record
    )

    # Create team info response object
    team_info_response = TeamInfoResponseObjectTeamTable(
        team_id="test-team-123", team_alias="Test Team"
    )

    # Call the function
    result = await _add_team_member_budget_table(
        team_member_budget_id="budget-123",
        prisma_client=mock_prisma_client,
        team_info_response_object=team_info_response,
    )

    # Verify the result
    assert result.team_member_budget_table == mock_budget_record
    assert result == team_info_response.model_copy(
        update={"team_member_budget_table": mock_budget_record}
    )
    assert team_info_response.team_member_budget_table is None

    # Verify database call was made correctly
    mock_prisma_client.db.litellm_budgettable.find_unique.assert_called_once_with(
        where={"budget_id": "budget-123"}
    )


@pytest.mark.asyncio
async def test_add_team_member_budget_table_exception_handling():
    """
    Test _add_team_member_budget_table when an exception occurs during budget lookup
    """
    from litellm.proxy._types import TeamInfoResponseObjectTeamTable
    from litellm.proxy.management_endpoints.team_endpoints import (
        _add_team_member_budget_table,
    )

    # Mock prisma client to raise an exception
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(
        side_effect=Exception("Database connection failed")
    )

    # Create team info response object
    team_info_response = TeamInfoResponseObjectTeamTable(
        team_id="test-team-456", team_alias="Test Team 2"
    )

    # Mock the verbose_proxy_logger to capture log calls
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.verbose_proxy_logger"
    ) as mock_logger:
        # Call the function
        result = await _add_team_member_budget_table(
            team_member_budget_id="nonexistent-budget-456",
            prisma_client=mock_prisma_client,
            team_info_response_object=team_info_response,
        )

        # Verify the result is returned even when exception occurs
        assert result == team_info_response

        # Verify team_member_budget_table is not set when exception occurs
        assert (
            not hasattr(result, "team_member_budget_table")
            or result.team_member_budget_table is None
        )

        # Verify the error was logged
        mock_logger.info.assert_called_once_with(
            "Team member budget table not found, passed team_member_budget_id=%s",
            "nonexistent-budget-456",
        )

        # Verify database call was attempted
        mock_prisma_client.db.litellm_budgettable.find_unique.assert_called_once_with(
            where={"budget_id": "nonexistent-budget-456"}
        )


@pytest.mark.asyncio
async def test_add_team_member_budget_table_budget_not_found():
    """
    Test _add_team_member_budget_table when budget record is not found (returns None)
    """
    from litellm.proxy._types import TeamInfoResponseObjectTeamTable
    from litellm.proxy.management_endpoints.team_endpoints import (
        _add_team_member_budget_table,
    )

    # Mock prisma client to return None (budget not found)
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=None)

    # Create team info response object
    team_info_response = TeamInfoResponseObjectTeamTable(
        team_id="test-team-789", team_alias="Test Team 3"
    )

    # Call the function
    result = await _add_team_member_budget_table(
        team_member_budget_id="nonexistent-budget-789",
        prisma_client=mock_prisma_client,
        team_info_response_object=team_info_response,
    )

    # Verify the result
    assert result == team_info_response
    assert result.team_member_budget_table is None

    # Verify database call was made correctly
    mock_prisma_client.db.litellm_budgettable.find_unique.assert_called_once_with(
        where={"budget_id": "nonexistent-budget-789"}
    )




def _make_team_member_add_request(
    member_user_id: str | None = "regular-user",
    role: str = "user",
    team_id: str = "test-team-123",
):
    """Build a TeamMemberAddRequest with one Member entry for tests below."""
    from litellm.proxy._types import Member, TeamMemberAddRequest

    return TeamMemberAddRequest(
        team_id=team_id,
        member=Member(role=role, user_id=member_user_id),
    )


@pytest.mark.asyncio
async def test_validate_team_member_add_permissions_admin():
    """
    Test _validate_team_member_add_permissions allows proxy admin
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    admin_user = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "test-team-123"

    await _validate_team_member_add_permissions(
        user_api_key_dict=admin_user,
        complete_team_data=team,
        data=_make_team_member_add_request(member_user_id="any-user", role="admin"),
    )


@pytest.mark.asyncio
async def test_validate_team_member_add_permissions_non_admin():
    """
    Test _validate_team_member_add_permissions raises exception for non-admin non-team-admin
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    regular_user = UserAPIKeyAuth(
        user_id="regular-user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        team_id="different-team",
    )

    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "test-team-123"
    team.members_with_roles = []
    team.organization_id = None

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=False,
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await _validate_team_member_add_permissions(
                user_api_key_dict=regular_user,
                complete_team_data=team,
                data=_make_team_member_add_request(),
            )

        assert exc_info.value.status_code == 403
        assert "not proxy admin OR team admin" in str(exc_info.value.detail)


# ── VERIA-56 regression tests for _is_available_team self-join enforcement ───


@pytest.mark.asyncio
async def test_available_team_self_join_with_caller_user_id_allowed():
    """A standard user adding themselves to an available team with role=user
    is the only legitimate use of the available-team bypass."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    user = UserAPIKeyAuth(
        user_id="alice",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "public-team"
    team.members_with_roles = []
    team.organization_id = None

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
    ):
        await _validate_team_member_add_permissions(
            user_api_key_dict=user,
            complete_team_data=team,
            data=_make_team_member_add_request(member_user_id="alice", role="user"),
        )


@pytest.mark.asyncio
async def test_available_team_self_join_blocks_admin_role():
    """Privesc shape from VERIA-56: caller adds themselves with role=admin
    via the available-team bypass.  Must be rejected."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    user = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "public-team"
    team.members_with_roles = []
    team.organization_id = None

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _validate_team_member_add_permissions(
            user_api_key_dict=user,
            complete_team_data=team,
            data=_make_team_member_add_request(member_user_id="alice", role="admin"),
        )

    assert exc_info.value.status_code == 403
    assert "admin" in str(exc_info.value.detail).lower()


@pytest.mark.asyncio
async def test_available_team_self_join_blocks_other_user_id():
    """Cross-user-injection shape from VERIA-56: caller adds someone else
    via the available-team bypass.  Must be rejected."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    user = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "public-team"
    team.members_with_roles = []
    team.organization_id = None

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _validate_team_member_add_permissions(
            user_api_key_dict=user,
            complete_team_data=team,
            data=_make_team_member_add_request(
                member_user_id="bob-victim", role="user"
            ),
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_available_team_self_join_blocks_when_caller_has_no_user_id():
    """If the auth context has no user_id we cannot prove self-join, so the
    bypass must fail closed."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    user = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)  # no user_id
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "public-team"
    team.members_with_roles = []
    team.organization_id = None

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _validate_team_member_add_permissions(
            user_api_key_dict=user,
            complete_team_data=team,
            data=_make_team_member_add_request(member_user_id="alice", role="user"),
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_available_team_self_join_blocks_email_only_member():
    """An email-only member entry can't be safely self-join-validated; the
    caller must use their own user_id explicitly."""
    from litellm.proxy._types import Member, TeamMemberAddRequest
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    user = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "public-team"
    team.members_with_roles = []
    team.organization_id = None

    data = TeamMemberAddRequest(
        team_id="public-team",
        member=Member(role="user", user_email="alice@example.com"),
    )

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _validate_team_member_add_permissions(
            user_api_key_dict=user,
            complete_team_data=team,
            data=data,
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_available_team_self_join_blocks_admin_role_in_member_list():
    """Bulk shape: list of members where one has role=admin must be rejected
    even if the caller's own entry is correct."""
    from litellm.proxy._types import Member, TeamMemberAddRequest
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    user = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "public-team"
    team.members_with_roles = []
    team.organization_id = None

    data = TeamMemberAddRequest(
        team_id="public-team",
        member=[
            Member(role="user", user_id="alice"),
            Member(role="admin", user_id="alice"),
        ],
    )

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _validate_team_member_add_permissions(
            user_api_key_dict=user,
            complete_team_data=team,
            data=data,
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "budget_control",
    [
        {"max_budget_in_team": 1000.0},
        {"budget_duration": "1h"},
        {"allowed_models": ["gpt-4o"]},
    ],
)
async def test_available_team_self_join_blocks_member_budget_controls(budget_control):
    """A self-joining non-admin must not be able to set their own per-member
    budget or model controls via the available-team bypass; only proxy/team/org
    admins may. Without this guard a self-joiner could shorten their budget
    reset window or widen their cap/model scope past the team default."""
    from litellm.proxy._types import Member, TeamMemberAddRequest
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    user = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "public-team"
    team.members_with_roles = []
    team.organization_id = None

    data = TeamMemberAddRequest(
        team_id="public-team",
        member=Member(role="user", user_id="alice"),
        **budget_control,
    )

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _validate_team_member_add_permissions(
            user_api_key_dict=user,
            complete_team_data=team,
            data=data,
        )

    assert exc_info.value.status_code == 403
    assert "admin-only" in str(exc_info.value.detail).lower()


@pytest.mark.asyncio
async def test_available_team_self_join_allows_no_budget_controls():
    """The clean self-join (no per-member budget/model controls) must still be
    permitted, so the new guard does not break the legitimate join path."""
    from litellm.proxy._types import Member, TeamMemberAddRequest
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_team_member_add_permissions,
    )

    user = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = "public-team"
    team.members_with_roles = []
    team.organization_id = None

    data = TeamMemberAddRequest(
        team_id="public-team",
        member=Member(role="user", user_id="alice"),
    )

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
    ):
        await _validate_team_member_add_permissions(
            user_api_key_dict=user,
            complete_team_data=team,
            data=data,
        )


@pytest.mark.asyncio
async def test_update_team_member_permissions_blocks_non_admin_via_available_team(
    mock_db_client,
):
    """A non-admin caller invoking /team/permissions_update on an available
    team must be rejected.  The previous code path delegated to
    ``_is_available_team`` and accepted the write; this PR removes that
    bypass entirely so the result is 403 even with the bypass mocked True."""
    test_team_id = "public-team"
    update_payload = {
        "team_id": test_team_id,
        "team_member_permissions": ["/key/generate"],
    }

    existing_row = MagicMock(spec=LiteLLM_TeamTable)
    existing_row.model_dump.return_value = {
        "team_id": test_team_id,
        "team_alias": "Public Team",
        "team_member_permissions": [],
        "spend": 0.0,
        "models": [],
    }
    existing_row.team_id = test_team_id
    existing_row.members_with_roles = []
    existing_row.organization_id = None

    non_admin_auth = UserAPIKeyAuth(
        user_id="alice",
        user_role=LitellmUserRoles.INTERNAL_USER,
    )

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
            new_callable=AsyncMock,
            return_value=existing_row,
        ),
        patch(
            # Even with the available-team bypass mocked True, the endpoint
            # must NOT consult it any more — the gate should reject the
            # non-admin caller outright.
            "litellm.proxy.management_endpoints.team_endpoints._is_available_team",
            return_value=True,
        ),
    ):
        app.dependency_overrides[user_api_key_auth] = lambda: non_admin_auth
        try:
            response = client.post("/team/permissions_update", json=update_payload)
        finally:
            app.dependency_overrides = {}

    assert response.status_code == 403
    body = response.json()
    assert "permissions_update" in str(body) or "not proxy admin" in str(body)


@pytest.mark.asyncio
async def test_process_team_members_single_member():
    """
    Test _process_team_members with a single member
    """
    from litellm.proxy._types import LiteLLM_TeamMembership, LiteLLM_UserTable
    from litellm.proxy.management_endpoints.team_endpoints import _process_team_members

    # Mock dependencies
    mock_prisma_client = MagicMock()
    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.metadata = {"team_member_budget_id": "budget-123"}
    mock_team.default_team_member_models = None
    mock_team.members_with_roles = []

    # Mock user and membership objects
    mock_user = MagicMock(spec=LiteLLM_UserTable)
    mock_user.user_id = "new-user-123"
    mock_membership = MagicMock(spec=LiteLLM_TeamMembership)

    # Create request with single member
    single_member = Member(user_email="new@example.com", role="user")
    request_data = TeamMemberAddRequest(
        team_id="test-team-123",
        member=single_member,
    )

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.add_new_member",
        new_callable=AsyncMock,
        return_value=(mock_user, mock_membership),
    ) as mock_add_member:
        users, memberships = await _process_team_members(
            data=request_data,
            complete_team_data=mock_team,
            prisma_client=mock_prisma_client,
            user_api_key_dict=UserAPIKeyAuth(),
            litellm_proxy_admin_name="admin",
        )

        # Verify results
        assert len(users) == 1
        assert len(memberships) == 1
        assert users[0] == mock_user
        assert memberships[0] == mock_membership

        # Verify add_new_member was called correctly
        mock_add_member.assert_called_once_with(
            new_member=single_member,
            max_budget_in_team=None,
            prisma_client=mock_prisma_client,
            user_api_key_dict=UserAPIKeyAuth(),
            litellm_proxy_admin_name="admin",
            team_id="test-team-123",
            default_team_budget_id="budget-123",
            allowed_models=None,
            budget_duration=None,
            tx=None,
        )


@pytest.mark.asyncio
async def test_process_team_members_multiple_members():
    """
    Test _process_team_members with multiple members
    """
    from litellm.proxy._types import LiteLLM_TeamMembership, LiteLLM_UserTable
    from litellm.proxy.management_endpoints.team_endpoints import _process_team_members

    # Mock dependencies
    mock_prisma_client = MagicMock()
    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.metadata = None
    mock_team.default_team_member_models = None
    mock_team.members_with_roles = []

    # Create multiple members as dictionaries (they will be converted to Member objects)
    members = [
        Member(user_email="user1@example.com", role="user"),
        Member(user_email="user2@example.com", role="admin"),
    ]
    request_data = TeamMemberAddRequest(
        team_id="test-team-123",
        member=members,
        max_budget_in_team=100.0,
    )

    # Mock different users and memberships for each call
    mock_users = [MagicMock(spec=LiteLLM_UserTable) for _ in range(2)]
    mock_memberships = [MagicMock(spec=LiteLLM_TeamMembership) for _ in range(2)]

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.add_new_member",
        new_callable=AsyncMock,
        side_effect=[
            (mock_users[0], mock_memberships[0]),
            (mock_users[1], mock_memberships[1]),
        ],
    ) as mock_add_member:
        users, memberships = await _process_team_members(
            data=request_data,
            complete_team_data=mock_team,
            prisma_client=mock_prisma_client,
            user_api_key_dict=UserAPIKeyAuth(),
            litellm_proxy_admin_name="admin",
        )

        # Verify results
        assert len(users) == 2
        assert len(memberships) == 2
        assert users == mock_users
        assert memberships == mock_memberships

        # Verify add_new_member was called for each member
        assert mock_add_member.call_count == 2


@pytest.mark.asyncio
async def test_update_team_members_list_single_member():
    """
    Test _update_team_members_list with a single member
    """
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.management_endpoints.team_endpoints import (
        _update_team_members_list,
    )

    # Create mock team with existing members
    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.members_with_roles = [Member(user_id="existing-user", role="admin")]

    # Create new member without user_id
    new_member = Member(user_email="new@example.com", role="user")
    request_data = TeamMemberAddRequest(
        team_id="test-team-123",
        member=new_member,
    )

    # Create mock user with matching email
    mock_user = MagicMock(spec=LiteLLM_UserTable)
    mock_user.user_id = "new-user-123"
    mock_user.user_email = "new@example.com"

    await _update_team_members_list(
        data=request_data,
        complete_team_data=mock_team,
        updated_users=[mock_user],
    )

    # Verify member was added
    assert len(mock_team.members_with_roles) == 2
    added_member = mock_team.members_with_roles[1]
    assert added_member.user_id == "new-user-123"
    assert added_member.user_email == "new@example.com"
    assert added_member.role == "user"


@pytest.mark.asyncio
async def test_update_team_members_list_duplicate_prevention():
    """
    Test _update_team_members_list prevents duplicate members
    """
    from litellm.proxy._types import LiteLLM_UserTable
    from litellm.proxy.management_endpoints.team_endpoints import (
        _update_team_members_list,
    )

    # Create mock team with existing members
    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.members_with_roles = [
        Member(user_id="existing-user", user_email="existing@example.com", role="admin")
    ]

    # Try to add the same member again
    duplicate_member = Member(user_id="existing-user", role="user")
    request_data = TeamMemberAddRequest(
        team_id="test-team-123",
        member=duplicate_member,
    )

    # Create mock user
    mock_user = MagicMock(spec=LiteLLM_UserTable)
    mock_user.user_id = "existing-user"
    mock_user.user_email = "existing@example.com"

    await _update_team_members_list(
        data=request_data,
        complete_team_data=mock_team,
        updated_users=[mock_user],
    )

    # Verify member was NOT added (still only 1 member)
    assert len(mock_team.members_with_roles) == 1


@pytest.mark.asyncio
async def test_add_team_members_reconciles_against_freshly_locked_row():
    """
    Regression: _add_team_members_to_team must build the new members_with_roles
    from the row it re-reads under the team's advisory lock, not from the stale
    complete_team_data snapshot captured at the start of the request.

    Two concurrent /team/member_add calls for the same team read the same
    snapshot; without the locked re-read the losing write rewrites the whole
    JSON array from its stale copy and silently drops the member the other call
    already committed. Here the snapshot holds only "zed", a concurrent writer
    has already committed "alice" (returned by the locked SELECT), and this call
    adds "bob". The write must contain all three.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        _add_team_members_to_team,
    )

    stale_snapshot = LiteLLM_TeamTable(
        team_id="test-team-lock",
        members_with_roles=[Member(user_id="zed", role="user")],
    )

    freshly_committed = [
        {"user_id": "zed", "user_email": None, "role": "user"},
        {"user_id": "alice", "user_email": None, "role": "user"},
    ]

    captured: dict = {}

    async def _capture_update(where, data):
        captured["data"] = data
        return LiteLLM_TeamTable(
            team_id="test-team-lock",
            members_with_roles=json.loads(data["members_with_roles"]),
        )

    tx = MagicMock()
    tx.query_raw = AsyncMock(return_value=[{"members_with_roles": freshly_committed}])
    tx.litellm_teamtable.update = AsyncMock(side_effect=_capture_update)

    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)

    prisma_client = MagicMock()
    prisma_client.tx = MagicMock(return_value=tx_cm)

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints._process_team_members",
        new=AsyncMock(return_value=([], [])),
    ):
        updated_team, _, _ = await _add_team_members_to_team(
            data=TeamMemberAddRequest(
                team_id="test-team-lock",
                member=Member(user_id="bob", role="user"),
            ),
            complete_team_data=stale_snapshot,
            prisma_client=cast(object, prisma_client),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            litellm_proxy_admin_name="admin",
        )

    written_ids = sorted(m["user_id"] for m in json.loads(captured["data"]["members_with_roles"]))
    assert written_ids == ["alice", "bob", "zed"]

    assert tx.query_raw.call_args_list[0].args == (TEAM_ADVISORY_LOCK_SQL, "test-team-lock"), (
        "expected the team's advisory lock to be acquired before the members_with_roles read"
    )
    assert not any(
        "FOR UPDATE" in str(call.args[0]) and "LiteLLM_TeamTable" in str(call.args[0])
        for call in tx.query_raw.call_args_list
    ), "a team row lock here can deadlock with the access-group endpoints; only the advisory lock is safe"

    assert [m.user_id for m in updated_team.members_with_roles] == ["zed", "alice", "bob"]


@pytest.mark.asyncio
async def test_add_team_members_runs_member_writes_on_the_lock_holding_transaction():
    """
    Regression pin against exhausting the connection pool with advisory-lock waiters.

    Every concurrent /team/member_add for one team holds a pooled connection while it waits
    on the team's advisory lock. If the holder's member writes went to the regular client,
    it would need a second connection to finish, so enough concurrent adds fill the pool
    with waiters and the holder can never commit or release the lock. The member writes
    therefore have to run on the transaction that already owns the connection.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        _add_team_members_to_team,
    )

    added_user = MagicMock()
    added_user.user_id = "bob"
    added_user.model_dump.return_value = {"user_id": "bob", "teams": ["team-pool"]}
    created_budget = MagicMock()
    created_budget.budget_id = "budget-pool"
    membership = MagicMock()
    membership.model_dump.return_value = {
        "team_id": "team-pool",
        "user_id": "bob",
        "budget_id": "budget-pool",
        "litellm_budget_table": None,
    }

    tx = MagicMock()
    tx.query_raw = AsyncMock(return_value=[{"members_with_roles": []}])
    tx.litellm_teamtable.update = AsyncMock(
        return_value=LiteLLM_TeamTable(team_id="team-pool", members_with_roles=[])
    )
    tx.litellm_usertable.upsert = AsyncMock(return_value=added_user)
    tx.litellm_usertable.update_many = AsyncMock()
    tx.litellm_budgettable.create = AsyncMock(return_value=created_budget)
    tx.litellm_teammembership.upsert = AsyncMock(return_value=membership)

    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)

    prisma_client = MagicMock()
    prisma_client.tx = MagicMock(return_value=tx_cm)
    type(prisma_client).db = PropertyMock(
        side_effect=AssertionError("member writes must not reach for a second pooled connection")
    )

    _, updated_users, updated_team_memberships = await _add_team_members_to_team(
        data=TeamMemberAddRequest(
            team_id="team-pool",
            member=Member(user_id="bob", role="user"),
            max_budget_in_team=50.0,
        ),
        complete_team_data=LiteLLM_TeamTable(team_id="team-pool", members_with_roles=[]),
        prisma_client=cast(object, prisma_client),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        litellm_proxy_admin_name="admin",
    )

    assert [user.user_id for user in updated_users] == ["bob"]
    assert [tm.budget_id for tm in updated_team_memberships] == ["budget-pool"]


@pytest.mark.asyncio
async def test_add_team_members_locks_every_named_user_row_in_id_order_before_the_first_member_write():
    from litellm.proxy.management_endpoints.team_endpoints import (
        _add_team_members_to_team,
    )

    events: list[object] = []
    email_match = MagicMock()
    email_match.user_id = "alice-id"

    async def query_raw(sql: str, *args: object) -> list[dict[str, object]]:
        if "FOR UPDATE" in sql:
            events.append(("locked", list(cast(list[str], args[0]))))
            return []
        return [{"members_with_roles": []}]

    async def write_members(**_: object) -> tuple[list[object], list[object]]:
        events.append("member writes")
        return [], []

    tx = MagicMock()
    tx.query_raw = AsyncMock(side_effect=query_raw)
    tx.litellm_usertable.find_many = AsyncMock(return_value=[email_match])
    tx.litellm_teamtable.update = AsyncMock(
        return_value=LiteLLM_TeamTable(team_id="team-order", members_with_roles=[])
    )
    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)
    prisma_client = MagicMock()
    prisma_client.tx = MagicMock(return_value=tx_cm)

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints._process_team_members",
        new=AsyncMock(side_effect=write_members),
    ):
        await _add_team_members_to_team(
            data=TeamMemberAddRequest(
                team_id="team-order",
                member=[
                    Member(user_id="u2", role="user"),
                    Member(user_email="alice@example.com", role="user"),
                    Member(user_id="u10", role="user"),
                    Member(user_id="u1", role="user"),
                ],
            ),
            complete_team_data=LiteLLM_TeamTable(team_id="team-order", members_with_roles=[]),
            prisma_client=cast(object, prisma_client),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            litellm_proxy_admin_name="admin",
        )

    assert events == [("locked", ["alice-id", "u1", "u10", "u2"]), "member writes"]


@pytest.mark.asyncio
async def test_add_team_members_skips_budget_and_membership_writes_for_members_already_on_the_roster():
    """
    Regression pin for orphaned budgets on a mixed /team/member_add list.

    A list naming one member already on the team and one new member must only create a
    budget and membership row for the new member. Running add_new_member for the existing
    member would create a per-member budget that nothing links to, since their membership
    row (and the budget it already carries) is left untouched.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        _add_team_members_to_team,
    )

    added_user = MagicMock()
    added_user.user_id = "bob"
    added_user.model_dump.return_value = {"user_id": "bob", "teams": ["team-mixed"]}
    created_budget = MagicMock()
    created_budget.budget_id = "budget-bob"
    membership = MagicMock()
    membership.model_dump.return_value = {
        "team_id": "team-mixed",
        "user_id": "bob",
        "budget_id": "budget-bob",
        "litellm_budget_table": None,
    }

    tx = MagicMock()
    tx.query_raw = AsyncMock(
        return_value=[{"members_with_roles": [{"user_id": "alice", "user_email": None, "role": "user"}]}]
    )
    tx.litellm_teamtable.update = AsyncMock(
        return_value=LiteLLM_TeamTable(team_id="team-mixed", members_with_roles=[])
    )
    tx.litellm_usertable.upsert = AsyncMock(return_value=added_user)
    tx.litellm_usertable.update_many = AsyncMock()
    tx.litellm_budgettable.create = AsyncMock(return_value=created_budget)
    tx.litellm_teammembership.upsert = AsyncMock(return_value=membership)

    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)

    prisma_client = MagicMock()
    prisma_client.tx = MagicMock(return_value=tx_cm)

    _, updated_users, updated_team_memberships = await _add_team_members_to_team(
        data=TeamMemberAddRequest(
            team_id="team-mixed",
            member=[Member(user_id="alice", role="user"), Member(user_id="bob", role="user")],
            max_budget_in_team=50.0,
        ),
        complete_team_data=LiteLLM_TeamTable(team_id="team-mixed", members_with_roles=[]),
        prisma_client=cast(object, prisma_client),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        litellm_proxy_admin_name="admin",
    )

    tx.litellm_budgettable.create.assert_awaited_once()
    tx.litellm_teammembership.upsert.assert_awaited_once()
    assert tx.litellm_teammembership.upsert.call_args.kwargs["where"] == {
        "user_id_team_id": {"user_id": "bob", "team_id": "team-mixed"}
    }
    assert [user.user_id for user in updated_users] == ["bob"]
    assert [tm.user_id for tm in updated_team_memberships] == ["bob"]
    written_ids = [m["user_id"] for m in json.loads(tx.litellm_teamtable.update.call_args.kwargs["data"]["members_with_roles"])]
    assert written_ids == ["alice", "bob"]


@pytest.mark.asyncio
async def test_add_team_members_writes_nothing_when_the_team_is_deleted_mid_request():
    """
    Regression pin for the /team/member_add vs /team/delete race.

    The advisory lock is acquired, and the team is gone, before any write is attempted:
    the empty locked SELECT is proof a /team/delete already committed under the same
    lock, so this request must fail without writing the user or membership rows in the
    first place, rather than writing them and then trying to sweep them back out.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        _add_team_members_to_team,
    )

    tx = MagicMock()
    tx.query_raw = AsyncMock(return_value=[])
    tx.litellm_teamtable.update = AsyncMock()

    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)

    prisma_client = MagicMock()
    prisma_client.tx = MagicMock(return_value=tx_cm)
    prisma_client.db.execute_raw = AsyncMock()
    prisma_client.db.litellm_teammembership.delete_many = AsyncMock()

    process_team_members = AsyncMock(return_value=([], []))
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints._process_team_members",
        new=process_team_members,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await _add_team_members_to_team(
                data=TeamMemberAddRequest(
                    team_id="team-deleted-mid-add",
                    member=Member(user_id="bob", role="user"),
                ),
                complete_team_data=LiteLLM_TeamTable(team_id="team-deleted-mid-add", members_with_roles=[]),
                prisma_client=cast(object, prisma_client),
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
                litellm_proxy_admin_name="admin",
            )

    assert exc_info.value.status_code == 404
    process_team_members.assert_not_awaited()
    tx.litellm_teamtable.update.assert_not_awaited()
    prisma_client.db.execute_raw.assert_not_awaited()
    prisma_client.db.litellm_teammembership.delete_many.assert_not_awaited()




@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint_name",
    ["team_model_add", "team_model_delete"],
)
async def test_team_model_add_delete_refresh_team_cache(endpoint_name):
    """
    Regression pin for LIT-3244 vector-store BYOK 403.

    `team_model_add` and `team_model_delete` mutate `team.models` in the
    DB. Without a cache refresh, the in-memory `LiteLLM_TeamTableCachedObj`
    used by `common_checks` stays stale and team members 403 on a model
    the DB has just granted (or, symmetrically, keep using a model the DB
    has just revoked).

    Pin: after the DB update, the endpoint must call `_cache_team_object`
    with the updated team row so the cached team stays in sync.
    """
    from unittest.mock import AsyncMock, MagicMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import (
        LitellmUserRoles,
        TeamModelAddRequest,
        TeamModelDeleteRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import (
        team_model_add,
        team_model_delete,
    )

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    existing_team = MagicMock()
    existing_team.model_dump.return_value = {
        "team_id": "team-1234",
        "models": ["bedrock-claude-sonnet-4", "openai/*"],
        "object_permission_id": "op-1234",
        "object_permission": {
            "object_permission_id": "op-1234",
            "search_tools": ["allowed-tool-A"],
        },
    }

    updated_team = MagicMock()
    updated_team.team_id = "team-1234"
    updated_team.model_dump.return_value = {
        "team_id": "team-1234",
        "models": ["bedrock-claude-sonnet-4", "openai/*", "team-byok-1"],
        # The Prisma update must come back with `object_permission` populated
        # (via `include={"object_permission": True}`), otherwise the cache
        # write below would null it out — see LIT-3244 follow-up.
        "object_permission_id": "op-1234",
        "object_permission": {
            "object_permission_id": "op-1234",
            "search_tools": ["allowed-tool-A"],
        },
    }

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.cache_team_object",
            new_callable=AsyncMock,
        ) as mock_cache_team,
    ):
        mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=existing_team
        )
        mock_prisma_client.db.litellm_teamtable.update = AsyncMock(
            return_value=updated_team
        )
        mock_prisma_client.db.execute_raw = AsyncMock(return_value=None)

        if endpoint_name == "team_model_add":
            await team_model_add(
                data=TeamModelAddRequest(team_id="team-1234", models=["team-byok-1"]),
                http_request=mock_request,
                user_api_key_dict=mock_user_api_key_dict,
            )
        else:
            await team_model_delete(
                data=TeamModelDeleteRequest(team_id="team-1234", models=["openai/*"]),
                http_request=mock_request,
                user_api_key_dict=mock_user_api_key_dict,
            )

        # The pin: cache refresh must run with the updated team row.
        assert mock_cache_team.await_count == 1, (
            f"{endpoint_name} must call _cache_team_object exactly once "
            f"after the DB update (LIT-3244 regression pin); "
            f"got await_count={mock_cache_team.await_count}"
        )
        call_kwargs = mock_cache_team.await_args.kwargs
        assert call_kwargs["team_id"] == "team-1234"
        # The cached object must be built from the *updated* row, not the
        # pre-mutation `existing_team` — that's the whole point. Both rows
        # share team_id, so the only assertion that actually pins this is
        # against the field that differs between them: `models`.
        assert call_kwargs["team_table"].team_id == "team-1234"
        assert call_kwargs["team_table"].models == [
            "bedrock-claude-sonnet-4",
            "openai/*",
            "team-byok-1",
        ]
        # And the cached object MUST carry the `object_permission` relation
        # (LIT-3244 follow-up). If the Prisma update were missing
        # `include={"object_permission": True}`, the cached team would have
        # object_permission=None, and downstream consumers like
        # `validate_key_search_tools_against_team` would treat that as
        # "no team-level restriction" and stop enforcing the team's
        # search-tool allowlist on key issuance.
        assert call_kwargs["team_table"].object_permission is not None
        assert call_kwargs["team_table"].object_permission.search_tools == [
            "allowed-tool-A"
        ]
        # Pin the Prisma call shape too — the regression is in *what the
        # update returns*, so the contract that the update asks for
        # `object_permission` belongs in this test.
        update_call_kwargs = (
            mock_prisma_client.db.litellm_teamtable.update.call_args.kwargs
        )
        assert update_call_kwargs.get("include", {}).get("object_permission") is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_alias", "expected_keys"),
    [
        ("team-alias", ("team_id:team-refresh", "team_alias:team-alias")),
        (None, ("team_id:team-refresh",)),
    ],
)
async def test_refresh_cached_team_broadcasts_team_and_alias_invalidations(
    monkeypatch, team_alias: str | None, expected_keys: tuple[str, ...]
) -> None:
    from litellm.proxy.management_endpoints import team_endpoints

    published: Final = MagicMock()

    async def record_cache_team_object(**_kwargs: object) -> None:
        return None

    async def record_publish(cache_key: str) -> None:
        published(cache_key)

    monkeypatch.setattr(team_endpoints, "cache_team_object", record_cache_team_object)
    monkeypatch.setattr(team_endpoints, "publish_cache_invalidation", record_publish)

    await team_endpoints.refresh_cached_team(
        team_row=LiteLLM_TeamTable(team_id="team-refresh", team_alias=team_alias),
        user_api_key_cache=MagicMock(),
        proxy_logging_obj=MagicMock(),
    )

    assert tuple(call.args[0] for call in published.call_args_list) == expected_keys


@pytest.mark.asyncio
async def test_refresh_cached_team_flushes_redis_set_before_broadcast(monkeypatch) -> None:
    from litellm.caching.redis_batch import request_redis_batch_scope
    from litellm.proxy.management_endpoints import team_endpoints
    from tests.unit.caching.redis_batch_double import FakeNatives, fake_send
    from tests.unit.redis.stores.auth_cache_double import shared_cache

    natives: Final = FakeNatives()

    async def record_publish(cache_key: str) -> None:
        natives.built[0].events.append(f"PUBLISH {cache_key}")

    cache, _auth_store = shared_cache()
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.internal_usage_cache.dual_cache = None
    monkeypatch.setattr(team_endpoints, "publish_cache_invalidation", record_publish)

    with request_redis_batch_scope(native_factory=natives, native_send_factory=fake_send):  # pyright: ignore[reportArgumentType]  # test double
        await team_endpoints.refresh_cached_team(
            team_row=LiteLLM_TeamTable(team_id="team-order", team_alias=None),
            user_api_key_cache=cache,
            proxy_logging_obj=proxy_logging_obj,
        )

    assert natives.built[0].events == [
        "declare set team_id:team-order ttl=60",
        "flush_pre",
        "PUBLISH team_id:team-order",
    ]


@pytest.mark.asyncio
async def test_get_team_object_cache_miss_does_not_broadcast_invalidation(monkeypatch) -> None:
    from unittest.mock import AsyncMock

    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.auth_checks import get_team_object
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    team_id: Final = "team-read-cache-miss"
    prisma_client: Final = MagicMock()
    install_rust_auth_stores(
        monkeypatch, RustAuthStores(team=FakeTeamStore(rows={team_id: {"team_id": team_id, "models": ["model-a"]}}))
    )
    cache: Final = UserApiKeyCache()
    publish: Final = AsyncMock()
    monkeypatch.setattr(auth_checks, "publish_cache_invalidation", publish)

    team: Final = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=cache,
    )

    assert team.team_id == team_id
    assert await cache.async_get_cache(key=AuthObject.team(team_id), model_type=LiteLLM_TeamTableCachedObj) is not None
    publish.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_name", ["team_model_add", "team_model_delete"])
async def test_team_model_add_delete_keep_model_aliases_in_team_cache(endpoint_name, monkeypatch):
    """LIT-5858: Prisma only returns `litellm_model_table` when the `update` asks for it, so the refreshed
    cache entry lost the team's model aliases and JWT alias requests 403'd until the next DB read."""
    from litellm.proxy._types import TeamModelAddRequest, TeamModelDeleteRequest
    from litellm.proxy.auth.team_grants import team_model_aliases
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.team_endpoints import team_model_add, team_model_delete

    columns = {"team_id": "team-1234", "models": ["gpt-4o", "openai/*"]}
    alias_table = {"id": 1, "model_aliases": '{"fast": "gpt-4o"}', "created_by": "admin", "updated_by": "admin"}

    async def update(where, data, include=None):
        row = {**columns, "litellm_model_table": alias_table} if (include or {}).get("litellm_model_table") else columns
        return SimpleNamespace(team_id="team-1234", model_dump=lambda: row)

    prisma_client = MagicMock()
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=SimpleNamespace(model_dump=lambda: columns))
    prisma_client.db.litellm_teamtable.update = AsyncMock(side_effect=update)
    prisma_client.db.execute_raw = AsyncMock(return_value=None)
    cache = UserApiKeyCache()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", None)

    admin = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
    if endpoint_name == "team_model_add":
        await team_model_add(
            data=TeamModelAddRequest(team_id="team-1234", models=["team-byok-1"]),
            http_request=MagicMock(),
            user_api_key_dict=admin,
        )
    else:
        await team_model_delete(
            data=TeamModelDeleteRequest(team_id="team-1234", models=["openai/*"]),
            http_request=MagicMock(),
            user_api_key_dict=admin,
        )

    cached_team = await cache.async_get_cache(key=AuthObject.team("team-1234"), model_type=LiteLLM_TeamTableCachedObj)
    assert team_model_aliases(cached_team) == {"fast": "gpt-4o"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("endpoint_name", "blocked"), [("block_team", True), ("unblock_team", False)])
async def test_team_block_unblock_reach_warmed_auth_on_every_worker(
    endpoint_name: str, blocked: bool, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy._types import BlockTeamRequest
    from litellm.proxy.auth.auth_checks import get_team_object
    from litellm.proxy.auth.team_grants import team_model_aliases
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints import team_endpoints
    from litellm.proxy.proxy_server import budget_windows_absent_cache_key
    from litellm.proxy.utils import ProxyLogging

    team_id: Final = "team-kill-switch"
    columns: Final = {"team_id": team_id, "team_alias": "kill-switch", "blocked": not blocked}
    alias_table: Final = {"id": 1, "model_aliases": '{"fast": "gpt-4o"}', "created_by": "admin", "updated_by": "admin"}

    async def update(
        where: Mapping[str, str], data: Mapping[str, bool], include: Mapping[str, bool] | None = None
    ) -> LiteLLM_TeamTable:
        relations: Final = {"litellm_model_table": alias_table} if (include or {}).get("litellm_model_table") else {}
        return LiteLLM_TeamTable.model_validate({**columns, **data, **relations})

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=LiteLLM_TeamTable(**columns))
    install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={team_id: columns})))
    prisma_client.db.litellm_teamtable.update = AsyncMock(side_effect=update)
    cache: Final = UserApiKeyCache()
    invalidation, fake = channel()
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_config.cache_invalidation", invalidation)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=cache))

    warmed: Final = await get_team_object(team_id=team_id, prisma_client=prisma_client, user_api_key_cache=cache)
    assert warmed.blocked is not blocked

    response: Final = await getattr(team_endpoints, endpoint_name)(
        data=BlockTeamRequest(team_id=team_id),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
    )

    seen_by_auth: Final = await get_team_object(team_id=team_id, prisma_client=prisma_client, user_api_key_cache=cache)
    assert seen_by_auth.blocked is blocked
    assert team_model_aliases(seen_by_auth) == {"fast": "gpt-4o"}
    assert [cache_key for cache_key, _, _ in fake.published] == [
        f"team_id:{team_id}",
        "team_alias:kill-switch",
        budget_windows_absent_cache_key("team", team_id),
    ]
    assert (response.blocked, response.litellm_model_table, response.object_permission) == (blocked, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_name", ["block_team", "unblock_team"])
@pytest.mark.parametrize(
    ("caller", "stored_team", "status_code"),
    [
        (
            UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="alice"),
            LiteLLM_TeamTable(team_id="team-1234", members_with_roles=[Member(user_id="alice", role="user")]),
            403,
        ),
        (UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"), None, 404),
    ],
)
async def test_team_block_unblock_refuse_before_writing(
    endpoint_name: str,
    caller: UserAPIKeyAuth,
    stored_team: LiteLLM_TeamTable | None,
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.proxy._types import BlockTeamRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints import team_endpoints

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=stored_team)
    prisma_client.db.litellm_teamtable.update = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())

    with pytest.raises(HTTPException) as exc_info:
        await getattr(team_endpoints, endpoint_name)(
            data=BlockTeamRequest(team_id="team-1234"), http_request=MagicMock(), user_api_key_dict=caller
        )

    assert exc_info.value.status_code == status_code
    prisma_client.db.litellm_teamtable.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint_name",
    ["team_model_add", "team_model_delete", "update_team_member_permissions", "block_team", "unblock_team"],
)
async def test_team_write_404s_when_row_vanishes_before_update(endpoint_name):
    """A team deleted between the read and the write must 404.

    Prisma's `update` returns None when no row matches `where`, and the team
    row can be deleted between the read these endpoints do first and the
    update that follows it. Without the guard, `team_model_add` /
    `team_model_delete` hand that None to `_refresh_cached_team` (which
    reads `team_row.team_id`) and `/team/permissions_update` returns None
    out of a route declared to return a team, so a plain race turns into a
    500 instead of the 404 every other not-found path in this file raises.
    """
    from unittest.mock import AsyncMock, MagicMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import (
        BlockTeamRequest,
        LitellmUserRoles,
        TeamModelAddRequest,
        TeamModelDeleteRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import (
        block_team,
        team_model_add,
        team_model_delete,
        unblock_team,
        update_team_member_permissions,
    )

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    existing_team = MagicMock()
    existing_team.team_id = "team-1234"
    existing_team.model_dump.return_value = {
        "team_id": "team-1234",
        "models": ["bedrock-claude-sonnet-4", "openai/*"],
        "team_member_permissions": [],
        "spend": 0.0,
    }

    call_endpoint_under_test: Final = {
        "team_model_add": lambda: team_model_add(
            data=TeamModelAddRequest(team_id="team-1234", models=["team-byok-1"]),
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        ),
        "team_model_delete": lambda: team_model_delete(
            data=TeamModelDeleteRequest(team_id="team-1234", models=["openai/*"]),
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        ),
        "update_team_member_permissions": lambda: update_team_member_permissions(
            data=UpdateTeamMemberPermissionsRequest(
                team_id="team-1234",
                team_member_permissions=["/key/generate"],
            ),
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        ),
        "block_team": lambda: block_team(
            data=BlockTeamRequest(team_id="team-1234"),
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        ),
        "unblock_team": lambda: unblock_team(
            data=BlockTeamRequest(team_id="team-1234"),
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        ),
    }[endpoint_name]

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.user_api_key_cache"),  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch(  # test-quality-ok: stubs the cache write so the test observes only the DB result handling
            "litellm.proxy.management_endpoints.team_endpoints.cache_team_object",
            new_callable=AsyncMock,
        ),
        patch(  # test-quality-ok: stubs the collaborator so the test pins the endpoint's own error contract
            "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
            new_callable=AsyncMock,
            return_value=existing_team,
        ),
    ):
        mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=existing_team
        )
        mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=None)
        mock_prisma_client.db.execute_raw = AsyncMock(return_value=None)

        with pytest.raises(HTTPException) as exc_info:
            await call_endpoint_under_test()

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == {"error": "Team not found, passed team_id=team-1234"}


@pytest.mark.asyncio
async def test_update_team_team_member_budget_not_passed_to_db(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that 'team_member_budget' is never passed to prisma_client.db.litellm_teamtable.update
    regardless of whether the value is set or None.

    This ensures that team_member_budget is properly handled via the separate budget table
    and not accidentally passed to the team table update operation.
    """
    from unittest.mock import AsyncMock, MagicMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Mock dependencies
    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,
        patch("litellm.proxy.proxy_server.llm_router") as mock_llm_router,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.cache_team_object",
            new_callable=AsyncMock,
        ) as mock_cache_team,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.TeamMemberBudgetHandler.upsert_team_member_budget_table"
        ) as mock_upsert_budget,
    ):
        # Setup mock prisma client
        mock_existing_team = MagicMock()
        mock_existing_team.model_dump.return_value = {
            "team_id": "test_team_id",
            "team_alias": "test_team",
            "metadata": {"team_member_budget_id": "budget_123"},
        }
        mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )

        # Mock the update return value
        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "test_team_id"
        mock_updated_team.model_dump.return_value = {"team_id": "test_team_id"}
        mock_prisma_client.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )
        mock_prisma_client.jsonify_team_object = MagicMock(
            side_effect=lambda db_data: db_data
        )

        # Mock budget upsert to return updated_kv without team_member_budget
        def mock_upsert_side_effect(
            team_table,
            user_api_key_dict,
            updated_kv,
            team_member_budget=None,
            team_member_rpm_limit=None,
            team_member_tpm_limit=None,
            team_member_budget_duration=None,
            team_member_rollover_max_budget=None,
            team_member_model_max_budget=None,
            user_api_key_cache=None,
            explicitly_set_fields=frozenset(),
        ):
            # Remove team_member_budget from updated_kv as the real function does
            result_kv = updated_kv.copy()
            result_kv.pop("team_member_budget", None)
            return result_kv

        mock_upsert_budget.side_effect = mock_upsert_side_effect

        # Test Case 1: team_member_budget is set (not None)
        update_request_with_budget = UpdateTeamRequest(
            team_id="test_team_id", team_member_budget=100.0, team_alias="updated_alias"
        )

        result = await update_team(
            data=update_request_with_budget,
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        )

        # Verify update was called
        assert mock_prisma_client.db.litellm_teamtable.update.called

        # Get the call arguments
        call_args = mock_prisma_client.db.litellm_teamtable.update.call_args
        update_data = call_args[1]["data"]  # data parameter from the update call

        # Verify team_member_budget is NOT in the update data
        assert (
            "team_member_budget" not in update_data
        ), f"team_member_budget should not be in update data, but found: {update_data}"

        # Verify other fields are present (team_alias should be there)
        assert "team_alias" in update_data or "team_id" in str(
            call_args
        ), "Expected team update fields should be present"

        # Reset mock for second test
        mock_prisma_client.db.litellm_teamtable.update.reset_mock()

        # Test Case 2: team_member_budget is None
        update_request_without_budget = UpdateTeamRequest(
            team_id="test_team_id",
            team_member_budget=None,
            team_alias="updated_alias_2",
        )

        result = await update_team(
            data=update_request_without_budget,
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        )

        # Verify update was called again
        assert mock_prisma_client.db.litellm_teamtable.update.called

        # Get the call arguments for second call
        call_args = mock_prisma_client.db.litellm_teamtable.update.call_args
        update_data = call_args[1]["data"]  # data parameter from the update call

        # Verify team_member_budget is NOT in the update data
        assert (
            "team_member_budget" not in update_data
        ), f"team_member_budget should not be in update data, but found: {update_data}"

        # Test Case 3: No team_member_budget field at all (excluded from request)
        mock_prisma_client.db.litellm_teamtable.update.reset_mock()

        update_request_no_budget_field = UpdateTeamRequest(
            team_id="test_team_id",
            team_alias="updated_alias_3",
            # team_member_budget not specified at all
        )

        result = await update_team(
            data=update_request_no_budget_field,
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        )

        # Verify update was called again
        assert mock_prisma_client.db.litellm_teamtable.update.called

        # Get the call arguments for third call
        call_args = mock_prisma_client.db.litellm_teamtable.update.call_args
        update_data = call_args[1]["data"]  # data parameter from the update call

        # Verify team_member_budget is NOT in the update data
        assert (
            "team_member_budget" not in update_data
        ), f"team_member_budget should not be in update data, but found: {update_data}"

        print(
            "✅ All test cases passed: team_member_budget is properly excluded from database update operations"
        )


def test_clean_team_member_fields():
    """
    Test that _clean_team_member_fields removes all team member fields from a dictionary.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    data_dict = {
        "team_id": "test_team",
        "team_alias": "Test Team",
        "team_member_budget": 100.0,
        "team_member_budget_duration": "30d",
        "team_member_rpm_limit": 50,
        "team_member_tpm_limit": 1000,
        "other_field": "should_remain",
    }

    TeamMemberBudgetHandler._clean_team_member_fields(data_dict)

    assert "team_member_budget" not in data_dict
    assert "team_member_budget_duration" not in data_dict
    assert "team_member_rpm_limit" not in data_dict
    assert "team_member_tpm_limit" not in data_dict
    assert data_dict["team_id"] == "test_team"
    assert data_dict["team_alias"] == "Test Team"
    assert data_dict["other_field"] == "should_remain"


def test_clean_team_member_fields_with_missing_fields():
    """
    Test that _clean_team_member_fields handles dictionaries without team member fields gracefully.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    data_dict = {
        "team_id": "test_team",
        "team_alias": "Test Team",
    }

    TeamMemberBudgetHandler._clean_team_member_fields(data_dict)

    assert data_dict["team_id"] == "test_team"
    assert data_dict["team_alias"] == "Test Team"


@pytest.mark.asyncio
async def test_create_team_member_budget_table():
    """
    Test that create_team_member_budget_table creates a budget and adds it to metadata.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from litellm.proxy._types import LitellmUserRoles, NewTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    data = NewTeamRequest(
        team_id="test_team_id",
        team_alias="Test Team",
        budget_duration="1mo",
    )
    new_team_data_json = {
        "team_id": "test_team_id",
        "team_alias": "Test Team",
        "team_member_budget": 100.0,
        "team_member_budget_duration": "30d",
        "team_member_rpm_limit": 50,
        "team_member_tpm_limit": 1000,
    }

    mock_budget_response = MagicMock()
    mock_budget_response.budget_id = "budget_123"

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.new_budget",
        new_callable=AsyncMock,
    ) as mock_new_budget:
        mock_new_budget.return_value = mock_budget_response

        result = await TeamMemberBudgetHandler.create_team_member_budget_table(
            data=data,
            new_team_data_json=new_team_data_json,
            user_api_key_dict=mock_user_api_key_dict,
            team_member_budget=100.0,
            team_member_rpm_limit=50,
            team_member_tpm_limit=1000,
            team_member_budget_duration="30d",
        )

        assert mock_new_budget.called
        call_args = mock_new_budget.call_args
        budget_request = call_args[1]["budget_obj"]

        assert budget_request.max_budget == 100.0
        assert budget_request.rpm_limit == 50
        assert budget_request.tpm_limit == 1000
        assert budget_request.budget_duration == "30d"
        assert budget_request.budget_id is not None
        assert "team-" in budget_request.budget_id

        assert "team_member_budget_id" in result["metadata"]
        assert result["metadata"]["team_member_budget_id"] == "budget_123"

        assert "team_member_budget" not in result
        assert "team_member_budget_duration" not in result
        assert "team_member_rpm_limit" not in result
        assert "team_member_tpm_limit" not in result


@pytest.mark.asyncio
async def test_create_team_member_budget_table_without_team_alias():
    """
    Test that create_team_member_budget_table generates budget_id correctly when team_alias is None.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from litellm.proxy._types import LitellmUserRoles, NewTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    data = NewTeamRequest(team_id="test_team_id")
    new_team_data_json = {
        "team_id": "test_team_id",
        "team_member_budget": 100.0,
    }

    mock_budget_response = MagicMock()
    mock_budget_response.budget_id = "budget_123"

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.new_budget",
        new_callable=AsyncMock,
    ) as mock_new_budget:
        mock_new_budget.return_value = mock_budget_response

        result = await TeamMemberBudgetHandler.create_team_member_budget_table(
            data=data,
            new_team_data_json=new_team_data_json,
            user_api_key_dict=mock_user_api_key_dict,
            team_member_budget=100.0,
        )

        assert mock_new_budget.called
        call_args = mock_new_budget.call_args
        budget_request = call_args[1]["budget_obj"]

        assert budget_request.budget_id is not None
        assert budget_request.budget_id.startswith("team-budget-")


@pytest.mark.asyncio
async def test_upsert_team_member_budget_table_existing_budget():
    """
    Test that upsert_team_member_budget_table updates an existing budget when team_member_budget_id exists.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    team_table = MagicMock(spec=LiteLLM_TeamTable)
    team_table.metadata = {"team_member_budget_id": "existing_budget_123"}

    updated_kv = {
        "team_id": "test_team_id",
        "team_member_budget": 200.0,
        "team_member_budget_duration": "60d",
        "team_member_rpm_limit": 100,
    }

    mock_budget_response = MagicMock()
    mock_budget_response.budget_id = "existing_budget_123"

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.update_budget",
        new_callable=AsyncMock,
    ) as mock_update_budget:
        mock_update_budget.return_value = mock_budget_response

        result = await TeamMemberBudgetHandler.upsert_team_member_budget_table(
            team_table=team_table,
            user_api_key_dict=mock_user_api_key_dict,
            updated_kv=updated_kv,
            team_member_budget=200.0,
            team_member_budget_duration="60d",
            team_member_rpm_limit=100,
        )

        assert mock_update_budget.called
        call_args = mock_update_budget.call_args
        budget_request = call_args[1]["budget_obj"]

        assert budget_request.budget_id == "existing_budget_123"
        assert budget_request.max_budget == 200.0
        assert budget_request.budget_duration == "60d"
        assert budget_request.rpm_limit == 100

        assert "team_member_budget_id" in result["metadata"]
        assert result["metadata"]["team_member_budget_id"] == "existing_budget_123"

        assert "team_member_budget" not in result
        assert "team_member_budget_duration" not in result
        assert "team_member_rpm_limit" not in result


@pytest.mark.asyncio
async def test_upsert_team_member_budget_table_creates_a_budget_when_the_linked_one_is_gone():
    from unittest.mock import AsyncMock, MagicMock, patch

    from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    team_table = MagicMock(spec=LiteLLM_TeamTable)
    team_table.metadata = {"team_member_budget_id": "deleted_budget"}
    team_table.team_alias = None
    team_table.budget_duration = None
    created_budget = MagicMock()
    created_budget.budget_id = "replacement_budget"

    with (
        patch(
            "litellm.proxy.management_endpoints.budget_management_endpoints.update_budget",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "litellm.proxy.management_endpoints.budget_management_endpoints.new_budget",
            new_callable=AsyncMock,
            return_value=created_budget,
        ) as mock_new_budget,
    ):
        result = await TeamMemberBudgetHandler.upsert_team_member_budget_table(
            team_table=team_table,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"),
            updated_kv={"team_id": "test_team_id", "team_member_budget": 20.0},
            team_member_budget=20.0,
        )

    assert mock_new_budget.call_args.kwargs["budget_obj"].max_budget == 20.0
    assert result == {"team_id": "test_team_id", "metadata": {"team_member_budget_id": "replacement_budget"}}


@pytest.mark.asyncio
async def test_upsert_team_member_budget_table_no_existing_budget():
    """
    Test that upsert_team_member_budget_table creates a new budget when team_member_budget_id does not exist.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    team_table = MagicMock(spec=LiteLLM_TeamTable)
    team_table.metadata = {}
    team_table.team_alias = "Test Team"
    team_table.budget_duration = None

    updated_kv = {
        "team_id": "test_team_id",
        "team_member_budget": 150.0,
        "team_member_budget_duration": "45d",
    }

    mock_budget_response = MagicMock()
    mock_budget_response.budget_id = "new_budget_456"

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.new_budget",
        new_callable=AsyncMock,
    ) as mock_new_budget:
        mock_new_budget.return_value = mock_budget_response

        result = await TeamMemberBudgetHandler.upsert_team_member_budget_table(
            team_table=team_table,
            user_api_key_dict=mock_user_api_key_dict,
            updated_kv=updated_kv,
            team_member_budget=150.0,
            team_member_budget_duration="45d",
        )

        assert mock_new_budget.called
        assert "team_member_budget_id" in result["metadata"]
        assert result["metadata"]["team_member_budget_id"] == "new_budget_456"

        assert "team_member_budget" not in result
        assert "team_member_budget_duration" not in result


@pytest.mark.asyncio
async def test_upsert_team_member_budget_table_clears_duration_kept_budget(mock_db_client):
    """
    A request that keeps team_member_budget but explicitly nulls
    team_member_budget_duration must clear the reset period and its reset time.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    team_table = MagicMock(spec=LiteLLM_TeamTable)
    team_table.metadata = {"team_member_budget_id": "existing_budget_123"}

    mock_db_client.tx.return_value.__aenter__.return_value = mock_db_client.db
    mock_db_client.db.query_raw = AsyncMock(return_value=[])
    mock_db_client.db.litellm_customermembertable.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_customerteamtable.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])

    mock_db_client.db.litellm_budgettable.find_unique = AsyncMock(
        return_value=SimpleNamespace(max_budget=100.0, budget_duration="30d", rollover_max_budget=None)
    )
    mock_db_client.db.litellm_budgettable.update = AsyncMock(
        side_effect=lambda where, data: SimpleNamespace(**data)
    )

    result = await TeamMemberBudgetHandler.upsert_team_member_budget_table(
        team_table=team_table,
        user_api_key_dict=mock_user_api_key_dict,
        updated_kv={
            "team_id": "test_team_id",
            "team_member_budget": 100.0,
            "team_member_budget_duration": None,
        },
        team_member_budget=100.0,
        team_member_budget_duration=None,
        explicitly_set_fields={
            "team_member_budget",
            "team_member_budget_duration",
        },
    )

    written = mock_db_client.db.litellm_budgettable.update.call_args.kwargs["data"]
    assert written["max_budget"] == 100.0
    assert written["budget_duration"] is None
    assert written["budget_reset_at"] is None
    assert "rpm_limit" not in written
    assert "tpm_limit" not in written
    assert result["metadata"]["team_member_budget_id"] == "existing_budget_123"
    assert "team_member_budget" not in result
    assert "team_member_budget_duration" not in result


@pytest.mark.asyncio
async def test_create_team_member_budget_table_explicit_null_duration_does_not_inherit_team_duration(
    mock_db_client,
):
    """
    A first-time member budget with an explicitly null duration must never
    reset, even when the team itself has a reset period.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    team_table = MagicMock(spec=LiteLLM_TeamTable)
    team_table.metadata = {}
    team_table.team_alias = "Test Team"
    team_table.budget_duration = "30d"

    mock_db_client.db.litellm_budgettable.create = AsyncMock(
        side_effect=lambda data: SimpleNamespace(**data)
    )

    result = await TeamMemberBudgetHandler.create_team_member_budget_table(
        data=team_table,
        new_team_data_json={"team_id": "test_team_id"},
        user_api_key_dict=mock_user_api_key_dict,
        team_member_budget=100.0,
        team_member_budget_duration=None,
        explicitly_set_fields={
            "team_member_budget",
            "team_member_budget_duration",
        },
    )

    written = mock_db_client.db.litellm_budgettable.create.call_args.kwargs["data"]
    assert written["max_budget"] == 100.0
    assert "budget_duration" not in written
    assert "budget_reset_at" not in written
    assert result["metadata"]["team_member_budget_id"] == written["budget_id"]
    assert "team_member_budget" not in result


@pytest.mark.asyncio
async def test_create_team_member_budget_table_inherits_team_duration_when_duration_omitted(
    mock_db_client,
):
    """
    Omitting team_member_budget_duration keeps the existing inheritance of the
    team's own reset period.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    team_table = MagicMock(spec=LiteLLM_TeamTable)
    team_table.metadata = {}
    team_table.team_alias = "Test Team"
    team_table.budget_duration = "30d"

    mock_db_client.db.litellm_budgettable.create = AsyncMock(
        side_effect=lambda data: SimpleNamespace(**data)
    )

    result = await TeamMemberBudgetHandler.create_team_member_budget_table(
        data=team_table,
        new_team_data_json={"team_id": "test_team_id"},
        user_api_key_dict=mock_user_api_key_dict,
        team_member_budget=100.0,
        explicitly_set_fields={"team_member_budget"},
    )

    written = mock_db_client.db.litellm_budgettable.create.call_args.kwargs["data"]
    assert written["budget_duration"] == "30d"
    assert written["budget_reset_at"] is not None
    assert result["metadata"]["team_member_budget_id"] == written["budget_id"]


@pytest.mark.asyncio
async def test_update_team_with_team_member_budget_duration(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that team/update endpoint properly handles team_member_budget_duration.
    """
    from unittest.mock import AsyncMock, MagicMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="test_user_id"
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,
        patch("litellm.proxy.proxy_server.llm_router") as mock_llm_router,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.cache_team_object",
            new_callable=AsyncMock,
        ) as mock_cache_team,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.TeamMemberBudgetHandler.upsert_team_member_budget_table"
        ) as mock_upsert_budget,
    ):
        mock_existing_team = MagicMock()
        mock_existing_team.model_dump.return_value = {
            "team_id": "test_team_id",
            "team_alias": "test_team",
            "metadata": {"team_member_budget_id": "budget_123"},
        }
        mock_existing_team.metadata = {"team_member_budget_id": "budget_123"}
        mock_existing_team.members_with_roles = []
        mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=None)
        mock_prisma_client.db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )

        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "test_team_id"
        mock_updated_team.model_dump.return_value = {"team_id": "test_team_id"}
        mock_prisma_client.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )
        mock_prisma_client.jsonify_team_object = MagicMock(
            side_effect=lambda db_data: db_data
        )
        _wire_team_metadata_statement(mock_prisma_client)

        def mock_upsert_side_effect(
            team_table,
            user_api_key_dict,
            updated_kv,
            team_member_budget=None,
            team_member_rpm_limit=None,
            team_member_tpm_limit=None,
            team_member_budget_duration=None,
            team_member_rollover_max_budget=None,
            team_member_model_max_budget=None,
            user_api_key_cache=None,
            explicitly_set_fields=frozenset(),
        ):
            result_kv = updated_kv.copy()
            result_kv.pop("team_member_budget", None)
            result_kv.pop("team_member_budget_duration", None)
            return result_kv

        mock_upsert_budget.side_effect = mock_upsert_side_effect

        update_request = UpdateTeamRequest(
            team_id="test_team_id",
            team_alias="updated_alias",
            team_member_budget=100.0,
            team_member_budget_duration="30d",
        )

        result = await update_team(
            data=update_request,
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        )

        assert mock_upsert_budget.called
        call_args = mock_upsert_budget.call_args
        assert call_args[1]["team_member_budget"] == 100.0
        assert call_args[1]["team_member_budget_duration"] == "30d"

        assert mock_prisma_client.db.litellm_teamtable.update.called
        update_call_args = mock_prisma_client.db.litellm_teamtable.update.call_args
        update_data = update_call_args[1]["data"]

        assert "team_member_budget" not in update_data
        assert "team_member_budget_duration" not in update_data


@pytest.mark.asyncio
async def test_backfill_team_member_budget_entries_creates_missing_memberships():
    """
    When backfill_team_member_budget_entries is called, it should create
    team_memberships rows only for members that don't already have one.

    Regression test for: https://github.com/BerriAI/litellm/issues/25506
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import Member
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    team_id = "team-abc"
    budget_id = "budget-xyz"

    # user-A already has a membership; user-B does not
    existing_membership = MagicMock()
    existing_membership.user_id = "user-A"

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teammembership.find_many = AsyncMock(
        return_value=[existing_membership]
    )
    mock_prisma.db.litellm_teammembership.create_many = AsyncMock(return_value=None)
    mock_prisma.db.litellm_teammembership.update_many = AsyncMock(return_value=0)

    # Test with Member instances
    members = [
        Member(user_id="user-A", role="user"),
        Member(user_id="user-B", role="user"),
    ]

    await TeamMemberBudgetHandler.backfill_team_member_budget_entries(
        team_id=team_id,
        members_with_roles=members,
        team_member_budget_id=budget_id,
        prisma_client=mock_prisma,
    )

    # find_many should have been called to fetch existing memberships
    mock_prisma.db.litellm_teammembership.find_many.assert_awaited_once_with(
        where={"team_id": team_id}
    )

    # create_many should only create an entry for user-B (user-A already has one)
    mock_prisma.db.litellm_teammembership.create_many.assert_awaited_once_with(
        data=[{"team_id": team_id, "user_id": "user-B", "budget_id": budget_id}],
        skip_duplicates=True,
    )

    # Also test with raw dicts (members_with_roles may be dicts when deserialized from DB)
    mock_prisma.db.litellm_teammembership.find_many.reset_mock()
    mock_prisma.db.litellm_teammembership.create_many.reset_mock()
    mock_prisma.db.litellm_teammembership.update_many.reset_mock()

    members_as_dicts = [
        {"user_id": "user-A", "role": "user"},
        {"user_id": "user-B", "role": "user"},
    ]

    await TeamMemberBudgetHandler.backfill_team_member_budget_entries(
        team_id=team_id,
        members_with_roles=members_as_dicts,
        team_member_budget_id=budget_id,
        prisma_client=mock_prisma,
    )

    mock_prisma.db.litellm_teammembership.create_many.assert_awaited_once_with(
        data=[{"team_id": team_id, "user_id": "user-B", "budget_id": budget_id}],
        skip_duplicates=True,
    )


@pytest.mark.asyncio
async def test_backfill_team_member_budget_entries_no_op_when_all_exist():
    """
    backfill_team_member_budget_entries should not call create_many when all
    members already have a team_memberships entry.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import Member
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    team_id = "team-abc"
    budget_id = "budget-xyz"

    existing_a = MagicMock()
    existing_a.user_id = "user-A"
    existing_b = MagicMock()
    existing_b.user_id = "user-B"

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teammembership.find_many = AsyncMock(
        return_value=[existing_a, existing_b]
    )
    mock_prisma.db.litellm_teammembership.create_many = AsyncMock(return_value=None)
    mock_prisma.db.litellm_teammembership.update_many = AsyncMock(return_value=0)

    members = [
        Member(user_id="user-A", role="user"),
        Member(user_id="user-B", role="user"),
    ]

    await TeamMemberBudgetHandler.backfill_team_member_budget_entries(
        team_id=team_id,
        members_with_roles=members,
        team_member_budget_id=budget_id,
        prisma_client=mock_prisma,
    )

    mock_prisma.db.litellm_teammembership.create_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_backfill_team_member_budget_entries_populates_null_budget_id_on_existing_rows():
    """
    backfill_team_member_budget_entries should populate budget_id on
    existing TeamMembership rows where it is currently NULL, so admins
    can configure a team member budget after members have already joined
    and have enforcement apply to those pre-existing members.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import Member
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    team_id = "team-abc"
    budget_id = "budget-xyz"

    # Both members already have rows, so create_many must not fire;
    # update_many must fire with the NULL-budget_id filter.
    existing_a = MagicMock()
    existing_a.user_id = "user-A"
    existing_b = MagicMock()
    existing_b.user_id = "user-B"

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teammembership.find_many = AsyncMock(
        return_value=[existing_a, existing_b]
    )
    mock_prisma.db.litellm_teammembership.create_many = AsyncMock(return_value=None)
    mock_prisma.db.litellm_teammembership.update_many = AsyncMock(return_value=2)

    await TeamMemberBudgetHandler.backfill_team_member_budget_entries(
        team_id=team_id,
        members_with_roles=[
            Member(user_id="user-A", role="user"),
            Member(user_id="user-B", role="user"),
        ],
        team_member_budget_id=budget_id,
        prisma_client=mock_prisma,
    )

    mock_prisma.db.litellm_teammembership.create_many.assert_not_awaited()
    mock_prisma.db.litellm_teammembership.update_many.assert_awaited_once_with(
        where={"team_id": team_id, "budget_id": None},
        data={"budget_id": budget_id},
    )


@pytest.mark.asyncio
async def test_backfill_team_member_budget_entries_empty_members():
    """
    backfill_team_member_budget_entries should be a no-op when the member list
    is empty (no DB queries at all).
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teammembership.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_teammembership.create_many = AsyncMock(return_value=None)

    await TeamMemberBudgetHandler.backfill_team_member_budget_entries(
        team_id="team-abc",
        members_with_roles=[],
        team_member_budget_id="budget-xyz",
        prisma_client=mock_prisma,
    )

    mock_prisma.db.litellm_teammembership.find_many.assert_not_awaited()
    mock_prisma.db.litellm_teammembership.create_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_bulk_team_member_add_success():
    """
    Test bulk_team_member_add with successful addition of multiple members
    """
    from litellm.proxy._types import (
        LiteLLM_TeamMembership,
        LiteLLM_UserTable,
    )
    from litellm.proxy.management_endpoints.team_endpoints import bulk_team_member_add

    # Create test data
    test_members = [
        Member(user_email="user1@example.com", role="user"),
        Member(user_email="user2@example.com", role="admin"),
    ]

    bulk_request = BulkTeamMemberAddRequest(
        team_id="test-team-123",
        members=test_members,
        max_budget_in_team=100.0,
    )

    # Mock successful team_member_add response using MagicMock for simplicity
    mock_user_1 = MagicMock(spec=LiteLLM_UserTable)
    mock_user_1.user_id = "user-1"
    mock_user_1.user_email = "user1@example.com"
    mock_user_1.model_dump.return_value = {
        "user_id": "user-1",
        "user_email": "user1@example.com",
    }

    mock_user_2 = MagicMock(spec=LiteLLM_UserTable)
    mock_user_2.user_id = "user-2"
    mock_user_2.user_email = "user2@example.com"
    mock_user_2.model_dump.return_value = {
        "user_id": "user-2",
        "user_email": "user2@example.com",
    }

    mock_updated_users = [mock_user_1, mock_user_2]

    mock_membership_1 = MagicMock(spec=LiteLLM_TeamMembership)
    mock_membership_1.user_id = "user-1"
    mock_membership_1.team_id = "test-team-123"
    mock_membership_1.model_dump.return_value = {
        "user_id": "user-1",
        "team_id": "test-team-123",
    }

    mock_membership_2 = MagicMock(spec=LiteLLM_TeamMembership)
    mock_membership_2.user_id = "user-2"
    mock_membership_2.team_id = "test-team-123"
    mock_membership_2.model_dump.return_value = {
        "user_id": "user-2",
        "team_id": "test-team-123",
    }

    mock_updated_memberships = [mock_membership_1, mock_membership_2]

    # Create a mock response that has model_dump method
    mock_team_response = MagicMock()
    mock_team_response.team_id = "test-team-123"
    mock_team_response.team_alias = "Test Team"
    mock_team_response.updated_users = mock_updated_users
    mock_team_response.updated_team_memberships = mock_updated_memberships
    mock_team_response.model_dump.return_value = {
        "team_id": "test-team-123",
        "team_alias": "Test Team",
        "updated_users": [u.model_dump() for u in mock_updated_users],
        "updated_team_memberships": [m.model_dump() for m in mock_updated_memberships],
    }

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.team_member_add",
        new_callable=AsyncMock,
        return_value=mock_team_response,
    ) as mock_team_member_add:
        mock_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        result = await bulk_team_member_add(
            data=bulk_request,
            user_api_key_dict=mock_auth,
        )

        # Verify the result structure
        assert isinstance(result, BulkTeamMemberAddResponse)
        assert result.team_id == "test-team-123"
        assert result.total_requested == 2
        assert result.successful_additions == 2
        assert result.failed_additions == 0
        assert len(result.results) == 2

        # Verify individual results
        for i, member_result in enumerate(result.results):
            assert isinstance(member_result, TeamMemberAddResult)
            assert member_result.success is True
            assert member_result.error is None
            assert member_result.user_email == test_members[i].user_email

        # Verify team_member_add was called with correct data
        mock_team_member_add.assert_called_once()
        call_args = mock_team_member_add.call_args[1]["data"]
        assert call_args.team_id == "test-team-123"
        assert call_args.member == test_members
        assert call_args.max_budget_in_team == 100.0


@pytest.mark.asyncio
async def test_bulk_team_member_add_no_members_error():
    """
    Test bulk_team_member_add raises error when no members provided
    """
    from litellm.proxy.management_endpoints.team_endpoints import bulk_team_member_add

    bulk_request = BulkTeamMemberAddRequest(
        team_id="test-team-123",
        members=[],  # Empty list
    )

    mock_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    with pytest.raises(HTTPException) as exc_info:
        await bulk_team_member_add(
            data=bulk_request,
            user_api_key_dict=mock_auth,
        )

    assert exc_info.value.status_code == 400
    assert "At least one member is required" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_bulk_team_member_add_batch_size_limit():
    """
    Test bulk_team_member_add enforces maximum batch size limit
    """
    from litellm.proxy.management_endpoints.team_endpoints import bulk_team_member_add

    # Create more than 500 members (the max batch size)
    large_member_list = [
        Member(user_email=f"user{i}@example.com", role="user") for i in range(501)
    ]

    bulk_request = BulkTeamMemberAddRequest(
        team_id="test-team-123",
        members=large_member_list,
    )

    mock_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    with pytest.raises(HTTPException) as exc_info:
        await bulk_team_member_add(
            data=bulk_request,
            user_api_key_dict=mock_auth,
        )

    assert exc_info.value.status_code == 400
    assert "Maximum 500 members can be added at once" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_bulk_team_member_add_all_users_flag():
    """
    Test bulk_team_member_add with all_users flag set to True
    """
    from litellm.proxy._types import TeamAddMemberResponse
    from litellm.proxy.management_endpoints.team_endpoints import bulk_team_member_add

    bulk_request = BulkTeamMemberAddRequest(
        team_id="test-team-123",
        all_users=True,
        max_budget_in_team=50.0,
    )

    # Mock database users
    mock_db_users = [
        MagicMock(user_id="user-1", user_email="user1@example.com"),
        MagicMock(user_id="user-2", user_email="user2@example.com"),
    ]

    mock_team_response = TeamAddMemberResponse(
        team_id="test-team-123",
        team_alias="Test Team",
        updated_users=[],
        updated_team_memberships=[],
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.team_member_add",
            new_callable=AsyncMock,
            return_value=mock_team_response,
        ) as mock_team_member_add,
    ):
        # Mock the database find_many call
        mock_prisma.db.litellm_usertable.find_many = AsyncMock(
            return_value=mock_db_users
        )

        mock_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        result = await bulk_team_member_add(
            data=bulk_request,
            user_api_key_dict=mock_auth,
        )

        # Verify that find_many was called to get all users
        mock_prisma.db.litellm_usertable.find_many.assert_called_once_with(
            order={"created_at": "desc"}
        )

        # Verify team_member_add was called with users from database
        mock_team_member_add.assert_called_once()
        call_args = mock_team_member_add.call_args[1]["data"]
        assert call_args.team_id == "test-team-123"
        assert len(call_args.member) == 2  # Should have 2 members from mock_db_users
        assert call_args.max_budget_in_team == 50.0


@pytest.mark.asyncio
async def test_bulk_team_member_add_failure_scenario():
    """
    Test bulk_team_member_add handles failures gracefully
    """
    from litellm.proxy.management_endpoints.team_endpoints import bulk_team_member_add

    test_members = [
        Member(user_email="user1@example.com", role="user"),
        Member(user_email="user2@example.com", role="admin"),
    ]

    bulk_request = BulkTeamMemberAddRequest(
        team_id="test-team-123",
        members=test_members,
    )

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.team_member_add",
        new_callable=AsyncMock,
        side_effect=Exception("Database connection failed"),
    ) as mock_team_member_add:
        mock_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        result = await bulk_team_member_add(
            data=bulk_request,
            user_api_key_dict=mock_auth,
        )

        # Verify failure response structure
        assert isinstance(result, BulkTeamMemberAddResponse)
        assert result.team_id == "test-team-123"
        assert result.total_requested == 2
        assert result.successful_additions == 0
        assert result.failed_additions == 2
        assert result.updated_team is None

        # Verify all members marked as failed
        assert len(result.results) == 2
        for member_result in result.results:
            assert member_result.success is False
            assert member_result.error == "Database connection failed"


@pytest.mark.asyncio
async def test_bulk_team_member_add_no_db_connection():
    """
    Test bulk_team_member_add handles missing database connection
    """
    from litellm.proxy.management_endpoints.team_endpoints import bulk_team_member_add

    bulk_request = BulkTeamMemberAddRequest(
        team_id="test-team-123",
        members=[Member(user_email="user1@example.com", role="user")],
    )

    with patch("litellm.proxy.proxy_server.prisma_client", None):
        mock_auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

        with pytest.raises(HTTPException) as exc_info:
            await bulk_team_member_add(
                data=bulk_request,
                user_api_key_dict=mock_auth,
            )

        assert exc_info.value.status_code == 500
        assert "DB not connected" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_list_team_v2_security_check_non_admin_user():
    """
    Test that list_team_v2 properly checks route permissions for non-admin users.
    Non-admin users should only be able to query their own teams.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import HTTPException, Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    # Mock request
    mock_request = Mock(spec=Request)

    # Test Case 1: Non-admin user trying to query all teams (user_id=None)
    mock_user_api_key_dict_non_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non_admin_user_123",
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            new_callable=AsyncMock,
            return_value=None,
        ),
    ):
        mock_prisma_client.return_value = MagicMock()  # Mock non-None prisma client

        # Should raise HTTPException with 401 status
        with pytest.raises(HTTPException) as exc_info:
            await list_team_v2(
                http_request=mock_request,
                user_id=None,  # Non-admin trying to query all teams
                user_api_key_dict=mock_user_api_key_dict_non_admin,
                status=None,
            )

        assert exc_info.value.status_code == 401
        assert "Only admin users can query all teams/other teams" in str(
            exc_info.value.detail
        )
        assert LitellmUserRoles.INTERNAL_USER.value in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_list_team_v2_security_check_non_admin_user_other_user():
    """
    Test that list_team_v2 properly checks route permissions for non-admin users
    trying to query other users' teams.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import HTTPException, Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    # Mock request
    mock_request = Mock(spec=Request)

    # Test Case 2: Non-admin user trying to query another user's teams
    mock_user_api_key_dict_non_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non_admin_user_123",
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            new_callable=AsyncMock,
            return_value=None,
        ),
    ):
        mock_prisma_client.return_value = MagicMock()  # Mock non-None prisma client

        # Should raise HTTPException with 401 status
        with pytest.raises(HTTPException) as exc_info:
            await list_team_v2(
                http_request=mock_request,
                user_id="other_user_456",  # Non-admin trying to query other user's teams
                user_api_key_dict=mock_user_api_key_dict_non_admin,
                status=None,
            )

        assert exc_info.value.status_code == 401
        assert "Only admin users can query all teams/other teams" in str(
            exc_info.value.detail
        )


@pytest.mark.asyncio
async def test_list_team_v2_security_check_non_admin_user_own_teams():
    """
    Test that list_team_v2 allows non-admin users to query their own teams.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    # Mock request
    mock_request = Mock(spec=Request)

    # Test Case 3: Non-admin user querying their own teams (should be allowed)
    mock_user_api_key_dict_non_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non_admin_user_123",
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
    ):
        # Mock prisma client and database operations
        mock_db = Mock()
        mock_prisma_client.db = mock_db

        # Mock get_user_object to return a user with teams
        from litellm.proxy._types import LiteLLM_UserTable

        mock_user = LiteLLM_UserTable(
            user_id="non_admin_user_123",
            teams=["team_1", "team_2"],
        )

        # Mock team lookup
        mock_teams = [
            Mock(model_dump=lambda: {"team_id": "team_1", "team_alias": "Team 1"}),
            Mock(model_dump=lambda: {"team_id": "team_2", "team_alias": "Team 2"}),
        ]
        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=mock_teams)
        mock_db.litellm_teamtable.count = AsyncMock(return_value=2)
        mock_db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        mock_db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])

        with patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            new_callable=AsyncMock,
            return_value=mock_user,
        ):
            # Should NOT raise an exception
            result = await list_team_v2(
                http_request=mock_request,
                user_id="non_admin_user_123",  # Non-admin querying their own teams
                user_api_key_dict=mock_user_api_key_dict_non_admin,
                team_id=None,
                page=1,
                page_size=10,
                status=None,
            )

            # Should return results without error
            assert len(result.teams) == 2
            assert result.total == 2


@pytest.mark.asyncio
async def test_list_team_v2_security_check_admin_user():
    """
    Test that list_team_v2 allows admin users to query any teams.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    # Mock request
    mock_request = Mock(spec=Request)

    # Test Case 4: Admin user querying all teams (should be allowed)
    mock_user_api_key_dict_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user_123",
    )

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client:
        # Mock prisma client and database operations
        mock_db = Mock()
        mock_prisma_client.db = mock_db

        # Mock team lookup
        mock_teams = [
            Mock(model_dump=lambda: {"team_id": "team_1", "team_alias": "Team 1"}),
            Mock(model_dump=lambda: {"team_id": "team_2", "team_alias": "Team 2"}),
        ]
        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=mock_teams)
        mock_db.litellm_teamtable.count = AsyncMock(return_value=2)
        mock_db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        mock_db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])

        # Should NOT raise an exception
        result = await list_team_v2(
            http_request=mock_request,
            user_id=None,  # Admin querying all teams
            user_api_key_dict=mock_user_api_key_dict_admin,
            page=1,
            page_size=10,
            status=None,
        )

        # Should return results without error
        assert len(result.teams) == 2
        assert result.total == 2


@pytest.mark.asyncio
async def test_list_team_v2_with_status_deleted():
    """
    Test that status="deleted" parameter correctly queries the deleted teams table.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    # Mock request
    mock_request = Mock(spec=Request)

    # Mock admin user
    mock_user_api_key_dict_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user_123",
    )

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client:
        # Mock prisma client and database operations
        mock_db = Mock()
        mock_prisma_client.db = mock_db

        # Mock deleted teams
        mock_deleted_team1 = Mock(
            model_dump=lambda: {"team_id": "team_1", "team_alias": "Deleted Team 1"}
        )
        mock_deleted_team2 = Mock(
            model_dump=lambda: {"team_id": "team_2", "team_alias": "Deleted Team 2"}
        )

        # Mock deleted teams table (should be called)
        mock_db.litellm_deletedteamtable.find_many = AsyncMock(
            return_value=[mock_deleted_team1, mock_deleted_team2]
        )
        mock_db.litellm_deletedteamtable.count = AsyncMock(return_value=2)

        # Mock regular teams table (should NOT be called)
        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=[])
        mock_db.litellm_teamtable.count = AsyncMock(return_value=0)

        # Should NOT raise an exception
        result = await list_team_v2(
            http_request=mock_request,
            user_id=None,  # Admin querying all teams
            user_api_key_dict=mock_user_api_key_dict_admin,
            page=1,
            page_size=10,
            status="deleted",  # Test the status parameter
        )

        # Verify that deleted table was queried
        mock_db.litellm_deletedteamtable.find_many.assert_called_once()
        mock_db.litellm_deletedteamtable.count.assert_called_once()

        # Verify that regular table was NOT queried
        mock_db.litellm_teamtable.find_many.assert_not_called()
        mock_db.litellm_teamtable.count.assert_not_called()

        # Should return results without error
        assert len(result.teams) == 2
        assert result.total == 2


@pytest.mark.asyncio
async def test_list_team_v2_includes_litellm_model_table():
    """
    Regression test for GH #26312: GET /v2/team/list must eagerly load the
    litellm_model_table relation for active teams, same as /team/info and
    /team/list, or a team's model_aliases always read back as null from this
    endpoint. Deleted teams are excluded: LiteLLM_DeletedTeamTable has no such
    relation in the Prisma schema, so requesting it there raises
    UnknownRelationalFieldError against a real database.

    The fake find_many below only attaches litellm_model_table when its own
    `include` kwarg actually asks for the relation, so the assertions below
    are on what the caller gets back, not on how find_many was called.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user_123",
    )

    def _team_row(team_id: str, include) -> Mock:
        model_table = (
            {
                "id": 1,
                "model_aliases": {"my-fast-model": "fake-model"},
                "created_by": "u",
                "updated_by": "u",
                "team": None,
            }
            if (include or {}).get("litellm_model_table")
            else None
        )
        return Mock(
            team_id=team_id,
            model_dump=lambda: {
                "team_id": team_id,
                "team_alias": "t",
                "litellm_model_table": model_table,
            },
        )

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client:  # test-quality-ok: this file's DB-mock convention
        mock_db = Mock()
        mock_prisma_client.db = mock_db

        mock_db.litellm_teamtable.find_many = AsyncMock(
            side_effect=lambda **kw: [_team_row("team_1", kw.get("include"))]
        )
        mock_db.litellm_teamtable.count = AsyncMock(return_value=1)
        mock_db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        mock_db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])

        result = await list_team_v2(
            http_request=mock_request,
            user_id=None,
            user_api_key_dict=mock_user_api_key_dict_admin,
            page=1,
            page_size=10,
            status=None,
        )

        assert result.teams[0].litellm_model_table is not None
        assert result.teams[0].litellm_model_table.model_aliases == {"my-fast-model": "fake-model"}

        mock_db.litellm_deletedteamtable.find_many = AsyncMock(
            side_effect=lambda **kw: [_team_row("team_2", kw.get("include"))]
        )
        mock_db.litellm_deletedteamtable.count = AsyncMock(return_value=1)

        await list_team_v2(
            http_request=mock_request,
            user_id=None,
            user_api_key_dict=mock_user_api_key_dict_admin,
            page=1,
            page_size=10,
            status="deleted",
        )

        assert "include" not in mock_db.litellm_deletedteamtable.find_many.call_args.kwargs


@pytest.mark.asyncio
async def test_list_team_v2_org_admin_sees_org_teams():
    """
    Test that an org admin (internal_user role with org_admin membership)
    can list teams scoped to their organisations without getting a 401.
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_OrganizationMembershipTable,
        LiteLLM_UserTable,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org_admin_user",
    )

    mock_user = LiteLLM_UserTable(
        user_id="org_admin_user",
        teams=[],
        organization_memberships=[
            LiteLLM_OrganizationMembershipTable(
                user_id="org_admin_user",
                organization_id="org_A",
                user_role="org_admin",
                spend=0.0,
                created_at=datetime.now(),
                updated_at=datetime.now(),
            ),
        ],
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            new_callable=AsyncMock,
            return_value=mock_user,
        ),
    ):
        mock_db = Mock()
        mock_prisma.db = mock_db

        mock_team = Mock()
        mock_team.model_dump.return_value = {
            "team_id": "team_in_org_A",
            "team_alias": "Org A Team",
            "organization_id": "org_A",
            "members_with_roles": [{"user_id": "u1", "role": "user"}],
        }
        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=[mock_team])
        mock_db.litellm_teamtable.count = AsyncMock(return_value=1)
        mock_db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        mock_db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])
        mock_db.litellm_usertable.find_unique = AsyncMock(return_value=mock_user)

        result = await list_team_v2(
            http_request=mock_request,
            user_id=None,
            organization_id=None,
            team_id=None,
            team_alias=None,
            user_api_key_dict=mock_user_api_key_dict,
            page=1,
            page_size=10,
            sort_by=None,
            sort_order="asc",
            status=None,
        )

        assert result.total == 1
        assert len(result.teams) == 1
        assert result.teams[0].members_count == 1

        # Verify org-scoped where clause
        where = mock_db.litellm_teamtable.find_many.call_args.kwargs["where"]
        assert where["organization_id"] == {"in": ["org_A"]}


@pytest.mark.asyncio
async def test_list_team_v2_org_admin_own_user_id_sees_all_org_teams():
    """
    Test that an org admin whose own user_id is sent (as the UI does for
    non-Admin roles) still sees all teams in their organization, not just
    teams they are a direct member of.

    Regression test for https://github.com/BerriAI/litellm/issues/30215
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_OrganizationMembershipTable,
        LiteLLM_UserTable,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org_admin_user",
    )

    mock_user = LiteLLM_UserTable(
        user_id="org_admin_user",
        teams=["team_1"],  # direct member of only 1 team
        organization_memberships=[
            LiteLLM_OrganizationMembershipTable(
                user_id="org_admin_user",
                organization_id="org_A",
                user_role="org_admin",
                spend=0.0,
                created_at=datetime.now(),
                updated_at=datetime.now(),
            ),
        ],
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            new_callable=AsyncMock,
            return_value=mock_user,
        ),
    ):
        mock_db = Mock()
        mock_prisma.db = mock_db

        mock_team_1 = Mock()
        mock_team_1.model_dump.return_value = {
            "team_id": "team_1",
            "team_alias": "Team One",
            "organization_id": "org_A",
            "members_with_roles": [{"user_id": "org_admin_user", "role": "admin"}],
        }
        mock_team_2 = Mock()
        mock_team_2.model_dump.return_value = {
            "team_id": "team_2",
            "team_alias": "Team Two",
            "organization_id": "org_A",
            "members_with_roles": [{"user_id": "other_user", "role": "user"}],
        }
        mock_db.litellm_teamtable.find_many = AsyncMock(
            return_value=[mock_team_1, mock_team_2]
        )
        mock_db.litellm_teamtable.count = AsyncMock(return_value=2)
        mock_db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        mock_db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])
        mock_db.litellm_usertable.find_unique = AsyncMock(return_value=mock_user)

        # UI sends the caller's own user_id for non-Admin roles
        result = await list_team_v2(
            http_request=mock_request,
            user_id="org_admin_user",  # same as caller — UI sends this
            organization_id=None,
            team_id=None,
            team_alias=None,
            user_api_key_dict=mock_user_api_key_dict,
            page=1,
            page_size=10,
            sort_by=None,
            sort_order="asc",
            status=None,
        )

        assert result.total == 2
        assert len(result.teams) == 2

        # Verify the where clause scopes by org OR own membership — no
        # top-level team_id filter that would hide org teams they aren't in
        where = mock_db.litellm_teamtable.find_many.call_args.kwargs["where"]
        assert where["AND"] == [
            {"OR": [{"organization_id": {"in": ["org_A"]}}, {"team_id": {"in": ["team_1"]}}]}
        ]
        assert "team_id" not in where
        assert "organization_id" not in where


def _team_where_matches(team, where) -> bool:
    for key, cond in where.items():
        if key == "AND":
            if not all(_team_where_matches(team, c) for c in cond):
                return False
        elif key == "OR":
            if not any(_team_where_matches(team, c) for c in cond):
                return False
        else:
            value = getattr(team, key)
            if not isinstance(cond, dict):
                if value != cond:
                    return False
            elif "in" in cond and value not in cond["in"] or "contains" in cond and cond["contains"].lower() not in (value or "").lower():
                return False
    return True


def _org_membership(user_id: str, organization_id: str, user_role: str) -> LiteLLM_OrganizationMembershipTable:
    return LiteLLM_OrganizationMembershipTable(
        user_id=user_id,
        organization_id=organization_id,
        user_role=user_role,
        spend=0.0,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )


@pytest.mark.asyncio
async def test_list_team_v2_org_admin_own_query_keeps_memberships_in_other_orgs(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    """
    /v2/team/list: an org admin of org_A who is a member of a team in org_B
    gets that team back on a self query (with and without user_id, with and
    without search), alongside every org_A team. The membership half of the
    union comes from the DB, so a stale cached user object cannot hide it.
    A query for another user stays scoped to org_A.

    Regression test for LIT-3723.
    """
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    org_admin = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="org_admin_user")
    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("org_admin_user"),
        value=LiteLLM_UserTable(
            user_id="org_admin_user",
            teams=["team_in_org_A"],
            organization_memberships=[
                _org_membership("org_admin_user", "org_A", "org_admin"),
                _org_membership("org_admin_user", "org_B", "internal_user"),
            ],
        ),
        model_type=LiteLLM_UserTable,
    )
    await cache.async_set_cache(
        key=AuthObject.user("other_user"),
        value=LiteLLM_UserTable(
            user_id="other_user",
            teams=["other_team_in_org_A", "team_in_org_B", "unrelated_team_in_org_B"],
            organization_memberships=[_org_membership("other_user", "org_B", "internal_user")],
        ),
        model_type=LiteLLM_UserTable,
    )

    def team(team_id, organization_id, *member_ids):
        return LiteLLM_TeamTable(
            team_id=team_id,
            team_alias=team_id,
            organization_id=organization_id,
            members_with_roles=[Member(user_id=m, role="user") for m in member_ids],
        )

    all_teams = [
        team("team_in_org_A", "org_A", "org_admin_user"),
        team("other_team_in_org_A", "org_A", "other_user"),
        team("team_in_org_B", "org_B", "org_admin_user", "other_user"),
        team("unrelated_team_in_org_B", "org_B", "other_user"),
    ]

    async def find_many(where=None, **kwargs):
        return [t for t in all_teams if where is None or _team_where_matches(t, where)]

    async def count(where=None, **kwargs):
        return len(await find_many(where))

    prisma_client = MagicMock()
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=find_many)
    prisma_client.db.litellm_teamtable.count = AsyncMock(side_effect=count)
    prisma_client.db.litellm_teammembership.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])
    rust_auth_stores.user.writer = {
        "org_admin_user": LiteLLM_UserTable(
            user_id="org_admin_user",
            teams=["team_in_org_A", "team_in_org_B"],
            organization_memberships=[
                _org_membership("org_admin_user", "org_A", "org_admin"),
                _org_membership("org_admin_user", "org_B", "internal_user"),
            ],
        ).model_dump()
    }

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.service_logging_obj.async_service_success_hook = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj)

    async def list_teams(user_id, search=None):
        result = await list_team_v2(
            http_request=MagicMock(),
            user_id=user_id,
            organization_id=None,
            team_id=None,
            team_alias=None,
            search=search,
            user_api_key_dict=org_admin,
            page=1,
            page_size=10,
            sort_by=None,
            sort_order="asc",
            status=None,
        )
        assert result.total == len(result.teams)
        return [t.team_id for t in result.teams]

    own_view = ["team_in_org_A", "other_team_in_org_A", "team_in_org_B"]
    assert await list_teams("org_admin_user") == own_view
    assert await list_teams(None) == own_view
    assert await list_teams("org_admin_user", search="team_in_org_B") == ["team_in_org_B"]
    assert await list_teams("other_user") == ["other_team_in_org_A"]
    sign_in, writer = rust_auth_stores.user.sign_ins[-1]
    assert (sign_in["user_id"], writer) == ("org_admin_user", True)

    rust_auth_stores.user.error = RuntimeError("db down")
    with pytest.raises(ValueError, match="db down"):
        await list_teams("org_admin_user")


@pytest.mark.asyncio
async def test_list_team_v1_org_admin_own_query_keeps_memberships_in_other_orgs():
    """
    /team/list: an org admin of org_A listing their own teams sees every team
    they belong to, including the org_B one. The bare admin listing stays the
    org_A view and a query for another user stays scoped to org_A.

    Regression test for LIT-3723.
    """
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.team_endpoints import _authorize_and_filter_teams

    org_admin = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="org_admin_user")
    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("org_admin_user"),
        value=LiteLLM_UserTable(
            user_id="org_admin_user",
            teams=["team_in_org_A", "team_in_org_B"],
            organization_memberships=[_org_membership("org_admin_user", "org_A", "org_admin")],
        ),
        model_type=LiteLLM_UserTable,
    )

    def team(team_id, organization_id, *member_ids):
        return SimpleNamespace(
            team_id=team_id,
            organization_id=organization_id,
            members_with_roles=[{"user_id": m, "role": "user"} for m in member_ids],
        )

    all_teams = [
        team("team_in_org_A", "org_A", "org_admin_user"),
        team("other_team_in_org_A", "org_A", "other_user"),
        team("team_in_org_B", "org_B", "org_admin_user", "other_user"),
        team("unrelated_team_in_org_B", "org_B", "other_user"),
    ]

    async def find_many(where=None, **kwargs):
        if where is None:
            return all_teams
        if "team_id" in where:
            return [t for t in all_teams if t.team_id in where["team_id"]["in"]]
        return [t for t in all_teams if t.organization_id in where["organization_id"]["in"]]

    async def team_ids_with_member(_sql: str, member_filter: str) -> list[dict[str, str]]:
        member_id: Final = json.loads(member_filter)[0]["user_id"]
        return [
            {"team_id": t.team_id} for t in all_teams if any(m["user_id"] == member_id for m in t.members_with_roles)
        ]

    prisma_client = MagicMock()
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=find_many)
    prisma_client.db.query_raw = AsyncMock(side_effect=team_ids_with_member)

    async def list_teams(user_id):
        teams = await _authorize_and_filter_teams(
            user_api_key_dict=org_admin,
            user_id=user_id,
            prisma_client=prisma_client,
            user_api_key_cache=cache,
            proxy_logging_obj=MagicMock(),
        )
        return [t.team_id for t in teams]

    assert await list_teams("org_admin_user") == ["team_in_org_A", "team_in_org_B"]
    assert await list_teams(None) == ["team_in_org_A", "other_team_in_org_A"]
    assert await list_teams("other_user") == ["other_team_in_org_A"]


@pytest.mark.asyncio
async def test_list_team_v2_org_admin_cannot_view_other_orgs():
    """
    Test that an org admin is rejected with 403 when filtering by an
    organisation they do not administer.
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import HTTPException, Request

    from litellm.proxy._types import (
        LiteLLM_OrganizationMembershipTable,
        LiteLLM_UserTable,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org_admin_user",
    )

    mock_user = LiteLLM_UserTable(
        user_id="org_admin_user",
        teams=[],
        organization_memberships=[
            LiteLLM_OrganizationMembershipTable(
                user_id="org_admin_user",
                organization_id="org_A",
                user_role="org_admin",
                spend=0.0,
                created_at=datetime.now(),
                updated_at=datetime.now(),
            ),
        ],
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            new_callable=AsyncMock,
            return_value=mock_user,
        ),
    ):
        mock_prisma.db = Mock()

        with pytest.raises(HTTPException) as exc_info:
            await list_team_v2(
                http_request=mock_request,
                user_id=None,
                organization_id="org_B",  # not their org
                team_id=None,
                team_alias=None,
                user_api_key_dict=mock_user_api_key_dict,
                page=1,
                page_size=10,
                sort_by=None,
                sort_order="asc",
                status=None,
            )

        assert exc_info.value.status_code == 403
        assert (
            "only view teams within your organizations"
            in str(exc_info.value.detail).lower()
        )


@pytest.mark.asyncio
async def test_list_team_v2_org_admin_with_user_id_returns_user_teams():
    """
    Test that an org admin passing user_id gets that user's direct team
    memberships (not all org teams).
    """
    from datetime import datetime
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_OrganizationMembershipTable,
        LiteLLM_UserTable,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org_admin_user",
    )

    mock_org_admin = LiteLLM_UserTable(
        user_id="org_admin_user",
        teams=["team_1"],
        organization_memberships=[
            LiteLLM_OrganizationMembershipTable(
                user_id="org_admin_user",
                organization_id="org_A",
                user_role="org_admin",
                spend=0.0,
                created_at=datetime.now(),
                updated_at=datetime.now(),
            ),
        ],
    )

    # The target user whose teams we want to list
    mock_target_user = LiteLLM_UserTable(
        user_id="target_user",
        teams=["team_X", "team_Y"],
    )

    call_count = 0

    async def mock_get_user_object(**kwargs):
        nonlocal call_count
        call_count += 1
        # First call: org admin lookup in list_team_v2
        # Second call: target user lookup in _build_team_list_where_conditions
        if call_count == 1:
            return mock_org_admin
        return mock_target_user

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            side_effect=mock_get_user_object,
        ),
    ):
        mock_db = Mock()
        mock_prisma.db = mock_db

        mock_team = Mock()
        mock_team.model_dump.return_value = {
            "team_id": "team_X",
            "team_alias": "Target Team",
            "members_with_roles": [{"user_id": "target_user", "role": "user"}],
        }
        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=[mock_team])
        mock_db.litellm_teamtable.count = AsyncMock(return_value=1)
        mock_db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        mock_db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])

        result = await list_team_v2(
            http_request=mock_request,
            user_id="target_user",
            organization_id=None,
            team_id=None,
            team_alias=None,
            user_api_key_dict=mock_user_api_key_dict,
            page=1,
            page_size=10,
            sort_by=None,
            sort_order="asc",
            status=None,
        )

        assert result.total == 1

        # Verify the where clause filters by user's teams AND org scope
        where = mock_db.litellm_teamtable.find_many.call_args.kwargs["where"]
        assert where["team_id"] == {"in": ["team_X", "team_Y"]}
        assert where["organization_id"] == {"in": ["org_A"]}


@pytest.mark.asyncio
async def test_list_team_v2_with_invalid_status():
    """
    Test that invalid status parameter raises HTTPException.
    """
    from unittest.mock import Mock, patch

    from fastapi import HTTPException, Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    # Mock request
    mock_request = Mock(spec=Request)

    # Mock admin user
    mock_user_api_key_dict_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user_123",
    )

    mock_prisma_client = Mock()

    # Mock prisma_client to be non-None
    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client):
        # Should raise HTTPException for invalid status
        with pytest.raises(HTTPException) as exc_info:
            await list_team_v2(
                http_request=mock_request,
                user_id=None,
                user_api_key_dict=mock_user_api_key_dict_admin,
                page=1,
                page_size=10,
                status="invalid_status",  # Invalid status value
            )

        assert exc_info.value.status_code == 400
        assert "Invalid status value" in str(exc_info.value.detail)
        assert "deleted" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_list_team_v2_search_builds_or_clause():
    """
    `search` should be passed as a Prisma OR across an exact team_id match and a
    case-insensitive team_alias contains, so the UI needs one backend filter.
    Exact id matching is the documented default and must not change.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
    )

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client:
        mock_db = Mock()
        mock_prisma_client.db = mock_db
        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=[])
        mock_db.litellm_teamtable.count = AsyncMock(return_value=0)

        await list_team_v2(
            http_request=mock_request,
            user_id=None,
            organization_id=None,
            team_id=None,
            team_alias=None,
            search="platform",
            user_api_key_dict=mock_admin,
            page=1,
            page_size=10,
            status=None,
        )

        find_many_kwargs = mock_db.litellm_teamtable.find_many.call_args.kwargs
        assert find_many_kwargs["where"] == {
            "OR": [
                {"team_id": "platform"},
                {"team_alias": {"contains": "platform", "mode": "insensitive"}},
            ]
        }


@pytest.mark.asyncio
async def test_list_team_v2_search_team_id_match_prefix():
    """
    Opting into `search_team_id_match="prefix"` should widen the team_id side of
    the search OR to an index-friendly prefix match, so the first characters of a
    team id quoted in a proxy error find the team.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin_user"
    )

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client:
        mock_db = Mock()
        mock_prisma_client.db = mock_db
        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=[])
        mock_db.litellm_teamtable.count = AsyncMock(return_value=0)

        await list_team_v2(
            http_request=mock_request,
            user_id=None,
            organization_id=None,
            team_id=None,
            team_alias=None,
            search="66c432fa",
            search_team_id_match="prefix",
            user_api_key_dict=mock_admin,
            page=1,
            page_size=10,
            status=None,
        )

        find_many_kwargs = mock_db.litellm_teamtable.find_many.call_args.kwargs
        assert find_many_kwargs["where"] == {
            "OR": [
                {"team_id": {"startsWith": "66c432fa"}},
                {"team_alias": {"contains": "66c432fa", "mode": "insensitive"}},
            ]
        }


@pytest.mark.asyncio
async def test_list_team_v2_search_composes_with_user_id_filter():
    """
    For non-admin users, `search` must compose with the membership filter:
    the resulting where clause should AND `team_id IN <user's teams>` with
    the search OR clause, so users still only see their own teams.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_UserTable,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, user_id="member_user"
    )

    mock_user = LiteLLM_UserTable(
        user_id="member_user",
        teams=["team_a", "team_b"],
        organization_memberships=[],
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            new=AsyncMock(return_value=mock_user),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._get_org_admin_org_ids",
            new=AsyncMock(return_value=None),
        ),
    ):
        mock_db = Mock()
        mock_prisma.db = mock_db
        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=[])
        mock_db.litellm_teamtable.count = AsyncMock(return_value=0)

        await list_team_v2(
            http_request=mock_request,
            user_id="member_user",
            organization_id=None,
            team_id=None,
            team_alias=None,
            search="team_a",
            search_team_id_match="prefix",
            user_api_key_dict=mock_user_api_key_dict,
            page=1,
            page_size=10,
            status=None,
        )

        find_many_kwargs = mock_db.litellm_teamtable.find_many.call_args.kwargs
        where = find_many_kwargs["where"]
        assert where["OR"] == [
            {"team_id": {"startsWith": "team_a"}},
            {"team_alias": {"contains": "team_a", "mode": "insensitive"}},
        ]
        assert where["team_id"] == {"in": ["team_a", "team_b"]}


@pytest.mark.asyncio
async def test_list_team_v2_populates_keys_count():
    """
    Test that list_team_v2 returns a keys_count per team derived from a single
    batched group_by against LiteLLM_VerificationToken.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user_123",
    )

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client:
        mock_db = Mock()
        mock_prisma_client.db = mock_db

        team_a = Mock()
        team_a.team_id = "team_a"
        team_a.model_dump = lambda: {
            "team_id": "team_a",
            "team_alias": "Team A",
            "members_with_roles": [{"user_id": "u1", "role": "user"}],
        }
        team_b = Mock()
        team_b.team_id = "team_b"
        team_b.model_dump = lambda: {
            "team_id": "team_b",
            "team_alias": "Team B",
            "members_with_roles": [],
        }

        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=[team_a, team_b])
        mock_db.litellm_teamtable.count = AsyncMock(return_value=2)
        mock_db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        mock_db.litellm_verificationtoken.group_by = AsyncMock(
            return_value=[
                {"team_id": "team_a", "_count": {"team_id": 3}},
                # team_b intentionally absent → expect 0
            ]
        )

        result = await list_team_v2(
            http_request=mock_request,
            user_id=None,
            user_api_key_dict=mock_user_api_key_dict_admin,
            page=1,
            page_size=10,
            status=None,
        )

        assert result.total == 2
        by_id = {t.team_id: t for t in result.teams}
        assert by_id["team_a"].keys_count == 3
        assert by_id["team_b"].keys_count == 0
        # The aggregate is one batched query, filtered by the page's team IDs.
        group_by_kwargs = mock_db.litellm_verificationtoken.group_by.call_args.kwargs
        assert group_by_kwargs["by"] == ["team_id"]
        assert group_by_kwargs["where"] == {"team_id": {"in": ["team_a", "team_b"]}}
        assert group_by_kwargs["count"] == {"team_id": True}
        membership_where: Final = mock_db.litellm_teammembership.find_many.call_args.kwargs["where"]
        assert membership_where == {
            "team_id": {"in": ("team_a", "team_b")},
            "user_id": "admin_user_123",
        }


def _team_list_prisma(
    membership_rows: Sequence[LiteLLM_TeamMembership],
    budget_rows: Sequence[LiteLLM_BudgetTableFull],
) -> tuple[MagicMock, AsyncMock, AsyncMock]:
    prisma_client: Final = MagicMock()
    membership_query: Final = AsyncMock(return_value=tuple(membership_rows))
    budget_query: Final = AsyncMock(return_value=tuple(budget_rows))
    prisma_client.db.litellm_teammembership.find_many = membership_query
    prisma_client.db.litellm_budgettable.find_many = budget_query
    return prisma_client, membership_query, budget_query


def _team_list_member(
    team_id: str,
    user_id: str = "caller",
    default_budget_id: str | None = None,
) -> TeamListItem:
    metadata: Final = {"team_member_budget_id": default_budget_id} if default_budget_id is not None else None
    return TeamListItem(
        team_id=team_id,
        metadata=metadata,
        members_with_roles=[Member(user_id=user_id, role="user")],
    )


def _team_list_caller_identity(
    user_id: str | None = "caller",
    user_email: str | None = None,
) -> _TeamListCallerIdentity:
    return _TeamListCallerIdentity(user_id=user_id, user_email=user_email)


def _budget_table(
    budget_id: str,
    max_budget: float | None,
    budget_reset_at: datetime | None = None,
    temp_budget_increase: float | None = None,
    temp_budget_expiry: datetime | None = None,
) -> LiteLLM_BudgetTableFull:
    return LiteLLM_BudgetTableFull(
        budget_id=budget_id,
        max_budget=max_budget,
        budget_reset_at=budget_reset_at,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        temp_budget_increase=temp_budget_increase,
        temp_budget_expiry=temp_budget_expiry,
    )


@pytest.mark.asyncio
async def test_team_list_caller_membership_uses_member_spend_budget_and_reset_date() -> None:
    reset_at: Final = datetime(2026, 10, 20, tzinfo=timezone.utc)
    member_budget: Final = _budget_table("member-budget", 100, reset_at)
    membership: Final = LiteLLM_TeamMembership(
        user_id="caller",
        team_id="team-a",
        spend=50,
        litellm_budget_table=member_budget,
    )
    prisma_client, _, budget_query = _team_list_prisma([membership], [])

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [_team_list_member("team-a")],
        _team_list_caller_identity(),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership == TeamListCallerMembership(
        spend=50,
        max_budget=100,
        budget_reset_at=reset_at,
    )
    budget_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_list_caller_membership_includes_roster_members_without_membership_rows() -> None:
    reset_at: Final = datetime(2026, 10, 20, tzinfo=timezone.utc)
    prisma_client, membership_query, budget_query = _team_list_prisma(
        (),
        [_budget_table("team-budget", 50, reset_at)],
    )

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [_team_list_member("team-a", default_budget_id="team-budget")],
        _team_list_caller_identity(),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership == TeamListCallerMembership(
        spend=0.0,
        max_budget=50,
        budget_reset_at=None,
    )
    membership_query.assert_awaited_once()
    budget_query.assert_awaited_once()


@pytest.mark.asyncio
async def test_team_list_caller_membership_matches_email_only_roster_member() -> None:
    reset_at: Final = datetime(2026, 10, 20, tzinfo=timezone.utc)
    team: Final = TeamListItem(
        team_id="team-a",
        metadata={"team_member_budget_id": "team-budget"},
        members_with_roles=[Member(user_id=None, user_email="caller@x.com", role="user")],
    )
    prisma_client, membership_query, budget_query = _team_list_prisma(
        (),
        [_budget_table("team-budget", 50, reset_at)],
    )

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [team],
        _team_list_caller_identity(user_email="caller@x.com"),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership == TeamListCallerMembership(
        spend=0.0,
        max_budget=50,
        budget_reset_at=None,
    )
    membership_query.assert_awaited_once()
    budget_query.assert_awaited_once()


@pytest.mark.parametrize("caller_user_email", ("other@x.com", None))
@pytest.mark.asyncio
async def test_team_list_caller_membership_ignores_email_only_roster_member_without_matching_email(
    caller_user_email: str | None,
) -> None:
    team: Final = TeamListItem(
        team_id="team-a",
        metadata={"team_member_budget_id": "team-budget"},
        members_with_roles=[Member(user_id=None, user_email="caller@x.com", role="user")],
    )
    prisma_client, membership_query, budget_query = _team_list_prisma(
        (),
        [_budget_table("team-budget", 50)],
    )

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [team],
        _team_list_caller_identity(user_email=caller_user_email),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership is None
    membership_query.assert_awaited_once()
    budget_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_list_caller_membership_uses_team_default_without_member_reset_date() -> None:
    reset_at: Final = datetime(2026, 10, 20, tzinfo=timezone.utc)
    membership: Final = LiteLLM_TeamMembership(user_id="caller", team_id="team-a", spend=12)
    prisma_client, _, budget_query = _team_list_prisma(
        [membership],
        [_budget_table("team-budget", 50, reset_at)],
    )

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [_team_list_member("team-a", default_budget_id="team-budget")],
        _team_list_caller_identity(),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership == TeamListCallerMembership(
        spend=12,
        max_budget=50,
        budget_reset_at=None,
    )
    budget_query.assert_awaited_once()


@pytest.mark.asyncio
async def test_team_list_caller_membership_uses_reset_date_from_member_linked_default_budget() -> None:
    reset_at: Final = datetime(2026, 10, 20, tzinfo=timezone.utc)
    member_budget: Final = _budget_table("team-budget", 50, reset_at)
    membership: Final = LiteLLM_TeamMembership(
        user_id="caller",
        team_id="team-a",
        litellm_budget_table=member_budget,
    )
    prisma_client, _, budget_query = _team_list_prisma([membership], [])

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [_team_list_member("team-a", default_budget_id="team-budget")],
        _team_list_caller_identity(),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership == TeamListCallerMembership(
        spend=0.0,
        max_budget=50,
        budget_reset_at=reset_at,
    )
    budget_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_list_caller_membership_ignores_zero_team_default_budget() -> None:
    membership: Final = LiteLLM_TeamMembership(user_id="caller", team_id="team-a")
    prisma_client, _, _ = _team_list_prisma(
        [membership],
        [_budget_table("team-budget", 0, datetime(2026, 10, 20, tzinfo=timezone.utc))],
    )

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [_team_list_member("team-a", default_budget_id="team-budget")],
        _team_list_caller_identity(),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership == TeamListCallerMembership(spend=0.0, max_budget=None, budget_reset_at=None)


@pytest.mark.parametrize(
    ("expiry", "expected_budget"),
    (
        (datetime(2030, 1, 2, tzinfo=timezone.utc), 110),
        (datetime(2029, 12, 31, tzinfo=timezone.utc), 100),
    ),
)
@pytest.mark.asyncio
async def test_team_list_caller_membership_applies_only_active_temporary_increases(
    expiry: datetime,
    expected_budget: float,
) -> None:
    member_budget: Final = _budget_table(
        "member-budget",
        100,
        datetime(2030, 2, 1, tzinfo=timezone.utc),
        temp_budget_increase=10,
        temp_budget_expiry=expiry,
    )
    membership: Final = LiteLLM_TeamMembership(
        user_id="caller",
        team_id="team-a",
        litellm_budget_table=member_budget,
    )
    prisma_client, _, _ = _team_list_prisma([membership], [])

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [_team_list_member("team-a")],
        _team_list_caller_identity(),
        datetime(2030, 1, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership is not None
    assert teams[0].caller_membership.max_budget == expected_budget
    assert teams[0].caller_membership.budget_reset_at == datetime(2030, 2, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "member_reset_at",
    (
        datetime(2030, 1, 15, tzinfo=timezone.utc),
        None,
    ),
)
@pytest.mark.asyncio
async def test_team_list_caller_membership_uses_private_row_reset_with_inherited_budget(
    member_reset_at: datetime | None,
) -> None:
    team_reset_at: Final = datetime(2030, 2, 1, tzinfo=timezone.utc)
    member_budget: Final = _budget_table(
        "member-budget",
        None,
        member_reset_at,
        temp_budget_increase=10,
        temp_budget_expiry=datetime(2030, 1, 2, tzinfo=timezone.utc),
    )
    membership: Final = LiteLLM_TeamMembership(
        user_id="caller",
        team_id="team-a",
        litellm_budget_table=member_budget,
    )
    prisma_client, _, _ = _team_list_prisma(
        [membership],
        [_budget_table("team-budget", 50, team_reset_at)],
    )

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [_team_list_member("team-a", default_budget_id="team-budget")],
        _team_list_caller_identity(),
        datetime(2030, 1, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership == TeamListCallerMembership(
        spend=0.0,
        max_budget=60,
        budget_reset_at=member_reset_at,
    )


@pytest.mark.asyncio
async def test_team_list_caller_membership_is_null_for_nonmember_admins() -> None:
    prisma_client, membership_query, budget_query = _team_list_prisma([], [])
    team: Final = TeamListItem(
        team_id="team-a",
        metadata={"team_member_budget_id": "team-budget"},
        members_with_roles=[Member(user_id="another-user", role="user")],
    )

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [team],
        _team_list_caller_identity(),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership is None
    membership_query.assert_awaited_once()
    budget_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_list_caller_membership_skips_queries_without_caller_user_id() -> None:
    prisma_client, membership_query, budget_query = _team_list_prisma((), ())

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [_team_list_member("team-a")],
        _team_list_caller_identity(user_id=None),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert teams[0].caller_membership is None
    membership_query.assert_not_awaited()
    budget_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_list_caller_membership_batches_page_membership_and_budget_queries() -> None:
    memberships: Final = (
        LiteLLM_TeamMembership(user_id="caller", team_id="team-a"),
        LiteLLM_TeamMembership(user_id="caller", team_id="team-b"),
    )
    prisma_client, membership_query, budget_query = _team_list_prisma(
        memberships,
        [_budget_table("budget-a", 50), _budget_table("budget-b", 75)],
    )

    teams: Final = await _enrich_team_list_with_caller_membership(
        prisma_client,
        [
            _team_list_member("team-a", default_budget_id="budget-a"),
            _team_list_member("team-b", default_budget_id="budget-b"),
        ],
        _team_list_caller_identity(),
        datetime(2026, 10, 1, tzinfo=timezone.utc),
    )

    assert [team.caller_membership for team in teams] == [
        TeamListCallerMembership(spend=0.0, max_budget=50, budget_reset_at=None),
        TeamListCallerMembership(spend=0.0, max_budget=75, budget_reset_at=None),
    ]
    membership_query.assert_awaited_once()
    budget_query.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_team_v2_keys_count_skipped_for_empty_page():
    """
    When the page has no teams, the keys-count group_by must not be issued.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user_123",
    )

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client:
        mock_db = Mock()
        mock_prisma_client.db = mock_db

        mock_db.litellm_teamtable.find_many = AsyncMock(return_value=[])
        mock_db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])

        result = await list_team_v2(
            http_request=mock_request,
            user_id=None,
            user_api_key_dict=mock_user_api_key_dict_admin,
            page=1,
            page_size=10,
            status=None,
        )

        assert result.total == 0
        assert result.teams == []
        mock_db.litellm_verificationtoken.group_by.assert_not_called()


@pytest.mark.asyncio
async def test_list_team_v2_keys_count_skipped_for_deleted_status():
    """
    The deleted-table branch returns LiteLLM_DeletedTeamTable items, which do
    not carry keys_count — group_by must not be issued.
    """
    from unittest.mock import AsyncMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import list_team_v2

    mock_request = Mock(spec=Request)
    mock_user_api_key_dict_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user_123",
    )

    with patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client:
        mock_db = Mock()
        mock_prisma_client.db = mock_db

        mock_deleted = Mock()
        mock_deleted.team_id = "team_d"
        mock_deleted.model_dump = lambda: {
            "team_id": "team_d",
            "team_alias": "Deleted Team",
        }

        mock_db.litellm_deletedteamtable.find_many = AsyncMock(
            return_value=[mock_deleted]
        )
        mock_db.litellm_deletedteamtable.count = AsyncMock(return_value=1)
        mock_db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])

        result = await list_team_v2(
            http_request=mock_request,
            user_id=None,
            user_api_key_dict=mock_user_api_key_dict_admin,
            page=1,
            page_size=10,
            status="deleted",
        )

        assert result.total == 1
        mock_db.litellm_verificationtoken.group_by.assert_not_called()


@pytest.mark.asyncio
async def test_team_member_delete_cleans_membership(mock_db_client, mock_admin_auth):
    """
    Verify that /team/member_delete removes the corresponding LiteLLM_TeamMembership row
    so the same user can be re-added without unique constraint issues.
    """
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-123"
    test_user_id = "user@example.com"

    # Mock Team row with the user as a member
    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [
            {"user_id": test_user_id, "user_email": None, "role": "user"}
        ],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }

    # Configure DB mocks used by team_member_delete
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    # User row to allow removal from user's teams list
    mock_user_row = MagicMock()
    mock_user_row.user_id = test_user_id
    mock_user_row.teams = [test_team_id]
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[mock_user_row]
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    # Membership deletion should be called
    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    # Verification token deletion should be called
    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    _wire_member_delete_tx(mock_db_client)

    # Execute
    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id=test_team_id, user_id=test_user_id),
        user_api_key_dict=mock_admin_auth,
    )

    # Assert membership cleanup executed
    mock_db_client.db.litellm_teammembership.delete_many.assert_awaited_with(
        where={"team_id": test_team_id, "user_id": test_user_id}
    )


@pytest.mark.asyncio
async def test_team_member_delete_cleans_verification_tokens(
    mock_db_client, mock_admin_auth
):
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-tokens-123"
    test_user_id = "user-tokens@example.com"

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [
            {"user_id": test_user_id, "user_email": None, "role": "user"}
        ],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }

    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    mock_user_row = MagicMock()
    mock_user_row.user_id = test_user_id
    mock_user_row.teams = [test_team_id]
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[mock_user_row]
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    _wire_member_delete_tx(mock_db_client)

    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id=test_team_id, user_id=test_user_id),
        user_api_key_dict=mock_admin_auth,
    )

    mock_db_client.db.litellm_verificationtoken.delete_many.assert_awaited_once_with(
        where={
            "user_id": {"in": [test_user_id]},
            "team_id": test_team_id,
        }
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_team_member_delete_writes_deleted_audit_log_for_member_keys(
    mock_db_client, mock_admin_auth
):
    from litellm.proxy._types import (
        LiteLLM_VerificationToken,
        LitellmTableNames,
        TeamMemberDeleteRequest,
    )
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-audit-123"
    test_user_id = "user-audit@example.com"
    member_key = LiteLLM_VerificationToken(token="hashed-member-key", team_id=test_team_id, user_id=test_user_id)

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [
            {"user_id": test_user_id, "user_email": None, "role": "user"}
        ],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }

    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    mock_user_row = MagicMock()
    mock_user_row.user_id = test_user_id
    mock_user_row.teams = [test_team_id]
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[mock_user_row]
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[member_key])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        return_value=MagicMock()
    )
    mock_db_client.db.litellm_deletedverificationtoken = MagicMock()
    mock_db_client.db.litellm_deletedverificationtoken.create_many = AsyncMock(return_value=MagicMock())

    _wire_member_delete_tx(mock_db_client)

    captured: Final[list] = []

    async def _capture(rows):
        captured.extend(rows)

    with (
        patch("litellm.store_audit_logs", True),
        patch(
            "litellm.proxy.management_helpers.audit_logs.create_audit_logs_for_updates",
            new=_capture,
        ),
    ):
        await team_member_delete(
            data=TeamMemberDeleteRequest(team_id=test_team_id, user_id=test_user_id),
            user_api_key_dict=mock_admin_auth,
        )
        for _ in range(100):
            if captured:
                break
            await asyncio.sleep(0.01)

    key_rows: Final = [r for r in captured if r.table_name == LitellmTableNames.KEY_TABLE_NAME]
    assert len(key_rows) == 1
    audit_row: Final = key_rows[0]
    assert audit_row.action == "deleted"
    assert audit_row.object_id == member_key.token
    assert audit_row.changed_by
    assert json.loads(audit_row.before_value)["token"] == member_key.token


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_delete_team_writes_deleted_audit_log_for_team_keys(
    monkeypatch,
):
    from litellm.proxy._types import DeleteTeamRequest, LiteLLM_VerificationToken, LitellmTableNames
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    team = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[],
        metadata={},
        model_max_budget={},
        model_spend={},
    )
    team_key = LiteLLM_VerificationToken(token="hashed-doomed-key", team_id="team-doomed")

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_prisma_client.delete_data = AsyncMock(return_value={"deleted_teams": ["team-doomed"]})
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[team_key])
    mock_prisma_client.db.execute_raw = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()
    mock_prisma_client.get_data = AsyncMock(return_value=None)

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    caller = UserAPIKeyAuth(
        user_id="admin-user",
        api_key="sk-admin",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )
    captured: Final[list] = []

    async def _capture(rows):
        captured.extend(rows)

    monkeypatch.setattr("litellm.store_audit_logs", True)
    monkeypatch.setattr(
        "litellm.proxy.management_helpers.audit_logs.create_audit_logs_for_updates",
        _capture,
    )
    await delete_team(
        data=DeleteTeamRequest(team_ids=["team-doomed"]),
        http_request=MagicMock(),
        user_api_key_dict=caller,
        litellm_changed_by="admin-user",
    )
    for _ in range(100):
        if captured:
            break
        await asyncio.sleep(0.01)

    key_rows: Final = [r for r in captured if r.table_name == LitellmTableNames.KEY_TABLE_NAME]
    assert len(key_rows) == 1
    audit_row: Final = key_rows[0]
    assert audit_row.action == "deleted"
    assert audit_row.object_id == team_key.token
    assert audit_row.changed_by
    assert json.loads(audit_row.before_value)["token"] == team_key.token


@pytest.mark.asyncio
async def test_team_member_delete_reads_on_the_lock_holding_transaction(
    mock_db_client, mock_admin_auth
):
    """
    Regression pin against exhausting the connection pool with advisory-lock waiters.

    Every concurrent removal for one team holds a pooled connection while it waits on the
    team's advisory lock, and /team/delete fans its per-member removals out concurrently.
    A holder whose reads went to the regular client would need a second connection to
    finish, so enough waiters fill the pool and the holder can never release the lock.
    Both reads therefore have to run on the transaction that already owns the connection.
    """
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-pool-123"
    test_user_id = "user-del-pool-123"
    roster_entry = {"user_id": test_user_id, "user_email": None, "role": "user"}

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [roster_entry],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )

    user_row = MagicMock()
    user_row.user_id = test_user_id
    user_row.teams = [test_team_id]

    # Both are wired to answer, so the endpoint completes either way and the awaits below
    # are what tells which connection it read on.
    pooled_user_read = AsyncMock(return_value=[user_row])
    pooled_token_read = AsyncMock(return_value=[])
    mock_db_client.db.litellm_usertable.find_many = pooled_user_read
    mock_db_client.db.litellm_verificationtoken.find_many = pooled_token_read

    tx = MagicMock()
    tx.query_raw = AsyncMock(return_value=[{"members_with_roles": [roster_entry]}])
    tx.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)
    tx.litellm_usertable.find_many = AsyncMock(return_value=[user_row])
    tx.litellm_usertable.update = AsyncMock()
    tx.litellm_teammembership.delete_many = AsyncMock()
    tx.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    tx.litellm_verificationtoken.delete_many = AsyncMock()

    tx_cm = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=None)
    mock_db_client.tx = MagicMock(return_value=tx_cm)

    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id=test_team_id, user_id=test_user_id),
        user_api_key_dict=mock_admin_auth,
    )

    tx.litellm_usertable.find_many.assert_awaited_once_with(
        where={"user_id": {"in": [test_user_id]}}
    )
    tx.litellm_verificationtoken.find_many.assert_awaited_once_with(
        where={"user_id": {"in": [test_user_id]}, "team_id": test_team_id}
    )
    pooled_user_read.assert_not_awaited()
    pooled_token_read.assert_not_awaited()

    tx.litellm_usertable.update.assert_awaited_once_with(
        where={"user_id": test_user_id}, data={"teams": {"set": []}}
    )
    tx.litellm_teammembership.delete_many.assert_awaited_once_with(
        where={"team_id": test_team_id, "user_id": test_user_id}
    )


@pytest.mark.parametrize(
    "roster_email",
    ["Alice@Example.com", "alice-invited-as@example.com"],
    ids=["case_variant_of_the_row_email", "email_the_row_never_carried"],
)
@pytest.mark.parametrize("user_row_exists", [True, False])
@pytest.mark.asyncio
async def test_team_member_delete_by_email_the_user_row_does_not_carry(
    user_row_exists, roster_email, mock_db_client, mock_admin_auth
):
    """
    Removing a member addressed by user_email drove its user-row and membership cleanup off that raw
    email instead of off the user_id the roster entry already carries, so an email the user row does
    not literally hold matched nothing and both cleanups silently no-opped behind a 200.

    Both roster emails here are reachable over plain HTTP. /team/member_add resolves an email to a
    user case-insensitively but stores the caller's casing in members_with_roles, which produces the
    case variant; it also leaves an unmatched email on the entry when no user row carries it at all,
    which produces the second. Both converge on the same lookup, so they are parametrized inputs
    rather than separate paths, and each one has to detect the bug on its own.

    The user table below is case-sensitive like Postgres, so only a lookup driven by the resolved
    user_id finds the row. The user_row_exists=False leg pins the second half on its own: the
    membership row has to go even when no user row is left to resolve it from.
    """
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-email-case-123"
    test_user_id = "user-del-email-case-123"
    user_row_email = "alice@example.com"

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [
            {"user_id": test_user_id, "user_email": roster_email, "role": "user"}
        ],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }

    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    mock_user_row = MagicMock()
    mock_user_row.user_id = test_user_id
    mock_user_row.user_email = user_row_email
    mock_user_row.teams = [test_team_id]

    async def find_user_rows(where):
        if not user_row_exists:
            return []
        user_id_filter = where.get("user_id")
        if isinstance(user_id_filter, dict) and test_user_id in user_id_filter.get(
            "in", []
        ):
            return [mock_user_row]
        if where.get("user_email") == user_row_email:
            return [mock_user_row]
        return []

    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        side_effect=find_user_rows
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    _wire_member_delete_tx(mock_db_client)

    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id=test_team_id, user_email=roster_email),
        user_api_key_dict=mock_admin_auth,
    )

    if user_row_exists:
        mock_db_client.db.litellm_usertable.update.assert_awaited_once_with(
            where={"user_id": test_user_id},
            data={"teams": {"set": []}},
        )
    else:
        mock_db_client.db.litellm_usertable.update.assert_not_awaited()

    mock_db_client.db.litellm_teammembership.delete_many.assert_awaited_once_with(
        where={"team_id": test_team_id, "user_id": test_user_id}
    )


@pytest.mark.asyncio
async def test_team_member_delete_clears_team_left_on_the_user_row_without_a_roster_entry(
    mock_db_client, mock_admin_auth
):
    """
    A user row can keep a team (several times over, from older duplicate-prone adds) after the
    roster entry is gone, which leaves the team listed on the user, offered in the key creation
    dropdown, and rejected by key creation itself. Reporting "User not found in team" left that
    residue unremovable, so the delete now cleans every copy of the team off the user row.
    """
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-orphan-123"
    test_user_id = "user-del-orphan-123"

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    mock_user_row = MagicMock()
    mock_user_row.user_id = test_user_id
    mock_user_row.user_email = None
    mock_user_row.teams = [test_team_id, "other-team", test_team_id]
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[mock_user_row]
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    _wire_member_delete_tx(mock_db_client)

    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id=test_team_id, user_id=test_user_id),
        user_api_key_dict=mock_admin_auth,
    )

    mock_db_client.db.litellm_usertable.update.assert_awaited_once_with(
        where={"user_id": test_user_id},
        data={"teams": {"set": ["other-team"]}},
    )
    mock_db_client.db.litellm_teammembership.delete_many.assert_awaited_once_with(
        where={"team_id": test_team_id, "user_id": test_user_id}
    )


@pytest.mark.asyncio
async def test_team_member_delete_still_rejects_a_user_the_team_has_no_trace_of(
    mock_db_client, mock_admin_auth
):
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-absent-123"
    test_user_id = "user-del-absent-123"

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    mock_user_row = MagicMock()
    mock_user_row.user_id = test_user_id
    mock_user_row.user_email = None
    mock_user_row.teams = ["other-team"]
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[mock_user_row]
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    _wire_member_delete_tx(mock_db_client)

    with pytest.raises(HTTPException) as exc_info:
        await team_member_delete(
            data=TeamMemberDeleteRequest(team_id=test_team_id, user_id=test_user_id),
            user_api_key_dict=mock_admin_auth,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {"error": "User not found in team"}
    mock_db_client.db.litellm_usertable.update.assert_not_awaited()
    mock_db_client.db.litellm_teammembership.delete_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_member_delete_leaves_a_bystander_named_by_a_conflicting_user_id_alone(
    mock_db_client, mock_admin_auth
):
    """
    A request can carry a user_id and a user_email that point at two different people, and only the
    email matches a roster entry. Cleaning up both ids would strip the team, the membership row and
    the keys off the bystander the roster never listed, so the user_id only widens the cleanup when
    the roster came back empty.
    """
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-conflict-123"
    roster_user_id = "user-del-conflict-roster"
    bystander_user_id = "user-del-conflict-bystander"
    roster_email = "roster@example.com"

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [
            {"user_id": roster_user_id, "user_email": roster_email, "role": "user"}
        ],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    roster_user_row = MagicMock()
    roster_user_row.user_id = roster_user_id
    roster_user_row.user_email = roster_email
    roster_user_row.teams = [test_team_id]

    bystander_user_row = MagicMock()
    bystander_user_row.user_id = bystander_user_id
    bystander_user_row.user_email = "bystander@example.com"
    bystander_user_row.teams = [test_team_id]

    rows_by_user_id = {
        roster_user_id: roster_user_row,
        bystander_user_id: bystander_user_row,
    }

    async def find_user_rows(where):
        user_id_filter = where.get("user_id")
        if isinstance(user_id_filter, dict):
            return [
                rows_by_user_id[uid]
                for uid in user_id_filter.get("in", [])
                if uid in rows_by_user_id
            ]
        return [
            row
            for row in rows_by_user_id.values()
            if row.user_email == where.get("user_email")
        ]

    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        side_effect=find_user_rows
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    _wire_member_delete_tx(mock_db_client)

    await team_member_delete(
        data=TeamMemberDeleteRequest(
            team_id=test_team_id,
            user_id=bystander_user_id,
            user_email=roster_email,
        ),
        user_api_key_dict=mock_admin_auth,
    )

    mock_db_client.db.litellm_usertable.update.assert_awaited_once_with(
        where={"user_id": roster_user_id},
        data={"teams": {"set": []}},
    )
    mock_db_client.db.litellm_teammembership.delete_many.assert_awaited_once_with(
        where={"team_id": test_team_id, "user_id": roster_user_id}
    )
    mock_db_client.db.litellm_verificationtoken.delete_many.assert_awaited_once_with(
        where={"user_id": {"in": [roster_user_id]}, "team_id": test_team_id}
    )


@pytest.mark.asyncio
async def test_team_member_delete_by_email_only_touches_the_row_carrying_the_stale_team(
    mock_db_client, mock_admin_auth
):
    """
    user_email is not unique, so an email delete against an empty roster can match several user
    rows. Only the row that actually carries the team is stale; the namesake keeps its team, its
    membership row and its keys.
    """
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-shared-email-123"
    stale_user_id = "user-del-shared-email-stale"
    namesake_user_id = "user-del-shared-email-namesake"
    shared_email = "shared@example.com"

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    stale_user_row = MagicMock()
    stale_user_row.user_id = stale_user_id
    stale_user_row.user_email = shared_email
    stale_user_row.teams = [test_team_id]

    namesake_user_row = MagicMock()
    namesake_user_row.user_id = namesake_user_id
    namesake_user_row.user_email = shared_email
    namesake_user_row.teams = ["other-team"]

    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[stale_user_row, namesake_user_row]
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(
        return_value=MagicMock()
    )

    _wire_member_delete_tx(mock_db_client)

    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id=test_team_id, user_email=shared_email),
        user_api_key_dict=mock_admin_auth,
    )

    mock_db_client.db.litellm_usertable.update.assert_awaited_once_with(
        where={"user_id": stale_user_id},
        data={"teams": {"set": []}},
    )
    mock_db_client.db.litellm_teammembership.delete_many.assert_awaited_once_with(
        where={"team_id": test_team_id, "user_id": stale_user_id}
    )
    mock_db_client.db.litellm_verificationtoken.delete_many.assert_awaited_once_with(
        where={"user_id": {"in": [stale_user_id]}, "team_id": test_team_id}
    )


class _InjectedMemberDeleteFailure(Exception):
    pass


@pytest.mark.asyncio
async def test_team_member_delete_is_atomic_across_its_four_writes(
    mock_db_client, mock_admin_auth
):
    """
    /team/member_delete's four cleanups (team roster, user.teams, team
    membership, verification tokens) run as one transaction, so a failure
    partway through must not leave the removal half applied.

    Failing the second write (the user's ``teams`` update) pins two things a
    non-transactional implementation gets wrong: the roster write that already
    ran has to land on the SAME transaction client the failure raises on (so a
    real database rolls it back too), and the writes still queued behind the
    failure (membership delete, token delete) must never be attempted at all.
    """
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_delete

    test_team_id = "team-del-atomic-123"
    test_user_id = "user-atomic@example.com"

    mock_team_row = MagicMock()
    mock_team_row.model_dump.return_value = {
        "team_id": test_team_id,
        "members_with_roles": [
            {"user_id": test_user_id, "user_email": None, "role": "user"}
        ],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=mock_team_row
    )
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_team_row)

    mock_user_row = MagicMock()
    mock_user_row.user_id = test_user_id
    mock_user_row.teams = [test_team_id]
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[mock_user_row]
    )
    mock_db_client.db.litellm_usertable.update = AsyncMock(
        side_effect=_InjectedMemberDeleteFailure("boom between writes 1 and 2")
    )

    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock()

    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock()

    _wire_member_delete_tx(mock_db_client)

    with pytest.raises(_InjectedMemberDeleteFailure):
        await team_member_delete(
            data=TeamMemberDeleteRequest(team_id=test_team_id, user_id=test_user_id),
            user_api_key_dict=mock_admin_auth,
        )

    # The roster write ran, but on the transaction the injected failure also raised on.
    mock_db_client.db.litellm_teamtable.update.assert_awaited_once()
    mock_db_client.tx.assert_called_once()
    aexit_args = mock_db_client.tx.return_value.__aexit__.await_args.args
    assert aexit_args[0] is _InjectedMemberDeleteFailure

    # Writes queued behind the failure inside that same transaction never ran.
    mock_db_client.db.litellm_teammembership.delete_many.assert_not_awaited()
    mock_db_client.db.litellm_verificationtoken.delete_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_team_max_budget_exceeds_user_max_budget():
    """
    Test that /team/new raises ProxyException when max_budget exceeds user's end_user_max_budget.

    This validates the budget enforcement logic where non-admin users cannot create teams
    with budgets higher than their personal maximum budget limit.
    """
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, ProxyException, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create non-admin user with user_max_budget set to 100.0
    non_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non-admin-user-123",
        user_max_budget=100.0,
    )

    # Create team request with max_budget (200.0) exceeding user's limit (100.0)
    team_request = NewTeamRequest(
        team_alias="high-budget-team",
        max_budget=200.0,  # Exceeds user's user_max_budget
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        # Setup basic mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.get_data = AsyncMock(return_value=None)

        # Mock user cache to return a user object with max_budget=100.0
        from litellm.proxy._types import LiteLLM_UserTable

        mock_user_obj = LiteLLM_UserTable(
            user_id="non-admin-user-123",
            max_budget=100.0,
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)

        # Should raise ProxyException (HTTPException gets converted by handle_exception_on_proxy)
        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=non_admin_user,
            )

        # Verify exception details
        # ProxyException stores status_code in 'code' attribute
        assert exc_info.value.code == "400"
        assert "max budget higher than user max" in str(exc_info.value.message)
        assert "100.0" in str(
            exc_info.value.message
        )  # User's user_max_budget should be mentioned
        assert LitellmUserRoles.INTERNAL_USER.value in str(exc_info.value.message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("license_data", "team_rows", "expected_counts", "expected_code", "expected_message"),
    [
        (None, 10_000, 0, "400", "already exists"),
        ({}, 10_000, 0, "400", "already exists"),
        ({"max_users": 1}, 10_000, 0, "400", "already exists"),
        ({"max_teams": 10_000}, 10_000, 1, "400", "already exists"),
        ({"max_teams": 9_999}, 10_000, 1, "403", "License is over limit"),
        ({"max_teams": -1}, 0, 1, "400", "already exists"),
        ({"max_teams": -1}, 1, 1, "403", "License is over limit"),
    ],
)
async def test_new_team_counts_teams_only_when_the_license_sets_a_team_limit(
    license_data: dict[str, int] | None,
    team_rows: int,
    expected_counts: int,
    expected_code: str,
    expected_message: str,
) -> None:
    from litellm.proxy.auth.litellm_license import LicenseCheck

    license_check: Final = LicenseCheck()
    license_check.airgapped_license_data = license_data
    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server._license_check", license_check),
    ):
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=team_rows)
        mock_prisma.get_data = AsyncMock(return_value=MagicMock())

        with pytest.raises(ProxyException) as rejected:
            await new_team(
                data=NewTeamRequest(team_id="taken-team-id"),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
            )

        assert (rejected.value.code, expected_message in str(rejected.value.message)) == (expected_code, True)
        assert mock_prisma.db.litellm_teamtable.count.await_count == expected_counts


@pytest.mark.asyncio
async def test_new_team_max_budget_within_user_limit():
    """
    Test that /team/new succeeds when max_budget is within user's user_max_budget.

    This ensures that users can create teams with budgets at or below their personal limit.
    """
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create non-admin user with user_max_budget set to 100.0
    non_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non-admin-user-456",
        user_max_budget=100.0,
        models=[],  # Empty models list to bypass model validation
    )

    # Create team request with max_budget (50.0) within user's limit (100.0)
    team_request = NewTeamRequest(
        team_alias="within-budget-team",
        max_budget=50.0,  # Within user's user_max_budget
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        # Setup mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_prisma.get_data = AsyncMock(return_value=None)
        mock_prisma.update_data = AsyncMock()

        # Mock user cache to return a user object with max_budget=100.0
        from litellm.proxy._types import LiteLLM_UserTable

        mock_user_obj = LiteLLM_UserTable(
            user_id="non-admin-user-456",
            max_budget=100.0,
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)

        # Mock team creation
        mock_created_team = MagicMock()
        mock_created_team.team_id = "team-within-budget-789"
        mock_created_team.team_alias = "within-budget-team"
        mock_created_team.max_budget = 50.0
        mock_created_team.members_with_roles = []
        mock_created_team.metadata = None
        mock_created_team.default_team_member_models = None
        mock_created_team.model_dump.return_value = {
            "team_id": "team-within-budget-789",
            "team_alias": "within-budget-team",
            "max_budget": 50.0,
            "members_with_roles": [],
        }
        mock_prisma.db.litellm_teamtable.create = AsyncMock(
            return_value=mock_created_team
        )
        _wire_team_create_tx(mock_prisma)
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_created_team
        )

        # Mock model table
        mock_prisma.db.litellm_modeltable = MagicMock()
        mock_prisma.db.litellm_modeltable.create = AsyncMock(
            return_value=MagicMock(id="model123")
        )

        # Mock user table operations for adding the creator as a member
        mock_user = MagicMock()
        mock_user.user_id = "non-admin-user-456"
        mock_user.model_dump.return_value = {
            "user_id": "non-admin-user-456",
            "teams": ["team-within-budget-789"],
        }
        mock_prisma.db.litellm_usertable = MagicMock()
        mock_prisma.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user)
        mock_prisma.db.litellm_usertable.update_many = AsyncMock()
        mock_prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=mock_user)
        mock_prisma.db.litellm_usertable.update = AsyncMock(return_value=mock_user)

        # Mock team membership table
        mock_membership = MagicMock()
        mock_membership.model_dump.return_value = {
            "team_id": "team-within-budget-789",
            "user_id": "non-admin-user-456",
            "budget_id": None,
        }
        mock_prisma.db.litellm_teammembership = MagicMock()
        mock_prisma.db.litellm_teammembership.upsert = AsyncMock(
            return_value=mock_membership
        )

        # Should NOT raise an exception
        result = await new_team(
            data=team_request,
            http_request=dummy_request,
            user_api_key_dict=non_admin_user,
        )

        # Verify the team was created successfully
        assert result is not None
        assert result["team_id"] == "team-within-budget-789"
        assert result["max_budget"] == 50.0


@pytest.mark.asyncio
async def test_new_team_org_scoped_budget_bypasses_user_limit():
    """
    Test that /team/new with organization_id does NOT validate budget against user's personal max_budget.

    This is the bug fix for: When an org admin creates an org-scoped team, the team's budget should
    be validated against the organization's limits, not the user's personal limits.

    Scenario:
    - Organization has max_budget=$100
    - User (org admin) has personal max_budget=$3
    - Team is created with organization_id and max_budget=$50
    - Expected: Should succeed (within org's $100 limit)
    - Bug behavior: Would fail with "max budget higher than user max. User max budget=3.0"
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_UserTable,
        NewTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create non-admin user with very restrictive personal budget ($3)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-user-123",
        user_max_budget=3.0,  # Restrictive personal budget
        models=[],  # Empty models list to bypass model validation
    )

    # Create team request with budget ($50) that's within org's limit but exceeds user's personal limit
    team_request = NewTeamRequest(
        team_alias="org-scoped-team",
        max_budget=50.0,  # Within org's $100 limit, but exceeds user's $3 limit
        organization_id="test-org-123",  # This makes it an org-scoped team
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object"
        ) as mock_get_org,
    ):
        # Setup mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_prisma.get_data = AsyncMock(return_value=None)
        mock_prisma.update_data = AsyncMock()

        # Mock organization with $100 budget
        mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
        mock_org.organization_id = "test-org-123"
        mock_org.max_budget = 100.0
        mock_org.models = ["gpt-4", "gpt-3.5-turbo", "claude-3-opus"]
        mock_org.litellm_budget_table = None  # No budget table for this test
        mock_get_org.return_value = mock_org

        # Mock user cache to return user with restrictive personal budget
        mock_user_obj = LiteLLM_UserTable(
            user_id="org-admin-user-123",
            max_budget=3.0,  # Restrictive personal budget
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)

        # Mock team creation
        mock_created_team = MagicMock()
        mock_created_team.team_id = "team-org-scoped-789"
        mock_created_team.team_alias = "org-scoped-team"
        mock_created_team.max_budget = 50.0
        mock_created_team.organization_id = "test-org-123"
        mock_created_team.members_with_roles = []
        mock_created_team.metadata = None
        mock_created_team.default_team_member_models = None
        mock_created_team.model_dump.return_value = {
            "team_id": "team-org-scoped-789",
            "team_alias": "org-scoped-team",
            "max_budget": 50.0,
            "organization_id": "test-org-123",
            "members_with_roles": [],
        }
        mock_prisma.db.litellm_teamtable.create = AsyncMock(
            return_value=mock_created_team
        )
        _wire_team_create_tx(mock_prisma)
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_created_team
        )

        # Mock model table
        mock_prisma.db.litellm_modeltable = MagicMock()
        mock_prisma.db.litellm_modeltable.create = AsyncMock(
            return_value=MagicMock(id="model123")
        )

        # Mock user table operations
        mock_user = MagicMock()
        mock_user.user_id = "org-admin-user-123"
        mock_user.model_dump.return_value = {
            "user_id": "org-admin-user-123",
            "teams": ["team-org-scoped-789"],
        }
        mock_prisma.db.litellm_usertable = MagicMock()
        mock_prisma.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user)
        mock_prisma.db.litellm_usertable.update_many = AsyncMock()
        mock_prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=mock_user)
        mock_prisma.db.litellm_usertable.update = AsyncMock(return_value=mock_user)

        # Mock team membership table
        mock_membership = MagicMock()
        mock_membership.model_dump.return_value = {
            "team_id": "team-org-scoped-789",
            "user_id": "org-admin-user-123",
            "budget_id": None,
        }
        mock_prisma.db.litellm_teammembership = MagicMock()
        mock_prisma.db.litellm_teammembership.upsert = AsyncMock(
            return_value=mock_membership
        )

        # Should NOT raise an exception - the fix should bypass user budget validation for org-scoped teams
        result = await new_team(
            data=team_request,
            http_request=dummy_request,
            user_api_key_dict=org_admin_user,
        )

        # Verify the team was created successfully with the higher budget
        assert result is not None
        assert result["team_id"] == "team-org-scoped-789"
        assert result["max_budget"] == 50.0
        assert result["organization_id"] == "test-org-123"


@pytest.mark.asyncio
async def test_new_team_org_scoped_models_bypasses_user_limit():
    """
    Test that /team/new with organization_id does NOT validate models against user's personal models.

    This is the bug fix for: When an org admin creates an org-scoped team, the team's models should
    be validated against the organization's models, not the user's personal models.

    Scenario:
    - Organization has models=['gpt-4', 'gpt-3.5-turbo', 'claude-3-opus']
    - User (org admin) has personal models=['no-default-models']
    - Team is created with organization_id and models=['gpt-4']
    - Expected: Should succeed (within org's allowed models)
    - Bug behavior: Would fail with "Model not in allowed user models"
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_UserTable,
        NewTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create non-admin user with restrictive personal models
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-user-456",
        user_max_budget=None,  # No budget restriction for this test
        models=["no-default-models"],  # Restrictive personal models
    )

    # Create team request with models that are within org's allowed models but not user's
    team_request = NewTeamRequest(
        team_alias="org-scoped-models-team",
        models=[
            "gpt-4"
        ],  # Within org's allowed models, but not in user's personal models
        organization_id="test-org-456",  # This makes it an org-scoped team
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object"
        ) as mock_get_org,
    ):
        # Setup mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_prisma.get_data = AsyncMock(return_value=None)
        mock_prisma.update_data = AsyncMock()

        # Mock organization with allowed models
        mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
        mock_org.organization_id = "test-org-456"
        mock_org.max_budget = 100.0
        mock_org.models = ["gpt-4", "gpt-3.5-turbo", "claude-3-opus"]
        mock_org.litellm_budget_table = None
        mock_get_org.return_value = mock_org

        # Mock user cache
        mock_user_obj = LiteLLM_UserTable(
            user_id="org-admin-user-456",
            max_budget=None,
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)

        # Mock team creation
        mock_created_team = MagicMock()
        mock_created_team.team_id = "team-org-scoped-models-789"
        mock_created_team.team_alias = "org-scoped-models-team"
        mock_created_team.max_budget = None
        mock_created_team.organization_id = "test-org-456"
        mock_created_team.models = ["gpt-4"]
        mock_created_team.members_with_roles = []
        mock_created_team.metadata = None
        mock_created_team.default_team_member_models = None
        mock_created_team.model_dump.return_value = {
            "team_id": "team-org-scoped-models-789",
            "team_alias": "org-scoped-models-team",
            "max_budget": None,
            "organization_id": "test-org-456",
            "models": ["gpt-4"],
            "members_with_roles": [],
        }
        mock_prisma.db.litellm_teamtable.create = AsyncMock(
            return_value=mock_created_team
        )
        _wire_team_create_tx(mock_prisma)
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_created_team
        )

        # Mock model table
        mock_prisma.db.litellm_modeltable = MagicMock()
        mock_prisma.db.litellm_modeltable.create = AsyncMock(
            return_value=MagicMock(id="model123")
        )

        # Mock user table operations
        mock_user = MagicMock()
        mock_user.user_id = "org-admin-user-456"
        mock_user.model_dump.return_value = {
            "user_id": "org-admin-user-456",
            "teams": ["team-org-scoped-models-789"],
        }
        mock_prisma.db.litellm_usertable = MagicMock()
        mock_prisma.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user)
        mock_prisma.db.litellm_usertable.update_many = AsyncMock()
        mock_prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=mock_user)
        mock_prisma.db.litellm_usertable.update = AsyncMock(return_value=mock_user)

        # Mock team membership table
        mock_membership = MagicMock()
        mock_membership.model_dump.return_value = {
            "team_id": "team-org-scoped-models-789",
            "user_id": "org-admin-user-456",
            "budget_id": None,
        }
        mock_prisma.db.litellm_teammembership = MagicMock()
        mock_prisma.db.litellm_teammembership.upsert = AsyncMock(
            return_value=mock_membership
        )

        # Should NOT raise an exception - the fix should bypass user model validation for org-scoped teams
        result = await new_team(
            data=team_request,
            http_request=dummy_request,
            user_api_key_dict=org_admin_user,
        )

        # Verify the team was created successfully with the org's models
        assert result is not None
        assert result["team_id"] == "team-org-scoped-models-789"
        assert result["models"] == ["gpt-4"]
        assert result["organization_id"] == "test-org-456"


@pytest.mark.asyncio
async def test_new_team_standalone_validates_against_user_models(monkeypatch):
    """
    Test that /team/new WITHOUT organization_id still validates models against user's personal models.

    This ensures that standalone teams (not org-scoped) still use user-level validation.

    Scenario:
    - User has personal models=['no-default-models']
    - Team is created WITHOUT organization_id and models=['gpt-4']
    - Expected: Should fail with "Model not in allowed user models"
    """
    from fastapi import Request

    import litellm
    from litellm.proxy._types import NewTeamRequest, ProxyException, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Avoid injecting max_budget via global defaults; that path calls get_user_object and
    # needs cache/DB mocks — this test only covers model validation.
    monkeypatch.setattr(litellm, "default_team_settings", None)
    monkeypatch.setattr(litellm, "default_team_params", None)

    # Create non-admin user with restrictive personal models
    non_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non-admin-user-789",
        user_max_budget=None,
        models=["no-default-models"],  # Restrictive personal models
    )

    # Create standalone team request (no organization_id) with models not in user's list
    team_request = NewTeamRequest(
        team_alias="standalone-team",
        models=["gpt-4"],  # Not in user's allowed models
        # Note: No organization_id - this is a standalone team
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        # Setup basic mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.get_data = AsyncMock(return_value=None)

        # Should raise ProxyException because gpt-4 is not in user's allowed models
        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=non_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert "Model not in allowed user models" in str(exc_info.value.message)
        assert "no-default-models" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_new_team_standalone_validates_against_user_budget():
    """
    Test that /team/new WITHOUT organization_id still validates budget against user's personal max_budget.

    This ensures that standalone teams (not org-scoped) still use user-level validation.
    This is essentially the same as test_new_team_max_budget_exceeds_user_max_budget but
    explicitly showing the contrast with org-scoped teams.

    Scenario:
    - User has personal max_budget=$3
    - Team is created WITHOUT organization_id and max_budget=$50
    - Expected: Should fail with "max budget higher than user max"
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_UserTable,
        NewTeamRequest,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create non-admin user with restrictive personal budget
    non_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non-admin-user-budget-789",
        user_max_budget=100.0,  # This is for key auth, actual budget is from user object
        models=[],  # Empty models list to bypass model validation
    )

    # Create standalone team request (no organization_id) with budget exceeding user's limit
    team_request = NewTeamRequest(
        team_alias="standalone-budget-team",
        max_budget=50.0,  # Exceeds user's personal budget
        # Note: No organization_id - this is a standalone team
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        # Setup basic mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.get_data = AsyncMock(return_value=None)

        # Mock user cache to return user with restrictive personal budget ($3)
        mock_user_obj = LiteLLM_UserTable(
            user_id="non-admin-user-budget-789",
            max_budget=3.0,  # Restrictive personal budget
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)

        # Should raise ProxyException because budget exceeds user's max_budget
        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=non_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert "max budget higher than user max" in str(exc_info.value.message)
        assert "3.0" in str(
            exc_info.value.message
        )  # User's max_budget should be mentioned


@pytest.mark.asyncio
async def test_new_team_org_scoped_budget_exceeds_org_limit():
    """
    Test that /team/new with organization_id fails when team budget exceeds organization's max_budget.

    Scenario:
    - Organization has max_budget=$100
    - Team is created with organization_id and max_budget=$150
    - Expected: Should fail with error about exceeding org budget
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        NewTeamRequest,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create user (org admin)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-user-budget-test",
        models=[],
    )

    # Create team request with budget ($150) that exceeds org's limit ($100)
    team_request = NewTeamRequest(
        team_alias="org-team-exceeds-budget",
        max_budget=150.0,  # Exceeds org's $100 limit
        organization_id="test-org-budget-limit",
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object"
        ) as mock_get_org,
    ):
        # Setup mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.get_data = AsyncMock(return_value=None)

        # Mock organization with $100 budget limit
        mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
        mock_budget_table.max_budget = 100.0

        mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
        mock_org.organization_id = "test-org-budget-limit"
        mock_org.models = ["gpt-4", "gpt-3.5-turbo"]
        mock_org.litellm_budget_table = mock_budget_table
        mock_get_org.return_value = mock_org

        # Should raise ProxyException because team budget exceeds org budget
        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert (
            "exceeds organization" in str(exc_info.value.message).lower()
            or "organization" in str(exc_info.value.message).lower()
        )


@pytest.mark.asyncio
async def test_new_team_org_scoped_models_not_in_org_models():
    """
    Test that /team/new with organization_id fails when team models are not in organization's allowed models.

    Scenario:
    - Organization has models=['gpt-4', 'gpt-3.5-turbo']
    - Team is created with organization_id and models=['claude-3-opus']
    - Expected: Should fail with error about model not in org's allowed models
    """
    from fastapi import Request

    from litellm.proxy._types import (
        NewTeamRequest,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create user (org admin)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-user-models-test",
        models=[],
    )

    # Create team request with model not in org's allowed list
    team_request = NewTeamRequest(
        team_alias="org-team-invalid-model",
        models=["claude-3-opus"],  # Not in org's allowed models
        organization_id="test-org-models-limit",
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object"
        ) as mock_get_org,
    ):
        # Setup mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.get_data = AsyncMock(return_value=None)

        # Mock organization with specific allowed models (not including claude-3-opus)
        mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
        mock_org.organization_id = "test-org-models-limit"
        mock_org.models = ["gpt-4", "gpt-3.5-turbo"]  # claude-3-opus is NOT allowed
        mock_org.litellm_budget_table = None
        mock_get_org.return_value = mock_org

        # Should raise ProxyException because claude-3-opus is not in org's allowed models
        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert (
            "claude-3-opus" in str(exc_info.value.message)
            or "organization" in str(exc_info.value.message).lower()
        )


@pytest.mark.asyncio
async def test_update_team_standalone_budget_raise_blocked_for_team_admin():
    """
    Test that /team/update for a standalone team blocks a non-proxy-admin
    (team admin) from RAISING the team budget above the team's current value.

    Raising a team's spend ceiling is a budget-authority action reserved for
    proxy admins. The rejection is NOT based on the caller's personal budget.

    Scenario:
    - Team admin (internal_user) manages the team
    - Standalone team exists with current budget=$30
    - Admin tries to raise team budget to $100
    - Expected: 403 (only a proxy admin may raise the team budget)
    """
    from fastapi import Request

    from litellm.proxy._types import (
        ProxyException,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    team_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non-admin-update-test",
        models=[],
    )

    update_request = UpdateTeamRequest(
        team_id="standalone-team-123",
        max_budget=100.0,  # Raise above the team's current $30
    )

    dummy_request = MagicMock(spec=Request)

    with (
        _team_admin_may_edit("max_budget"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
    ):
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "standalone-team-123"
        mock_existing_team.organization_id = None  # Standalone team
        mock_existing_team.max_budget = 30.0
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "standalone-team-123",
            "organization_id": None,
            "max_budget": 30.0,
            "members_with_roles": [
                {"user_id": "non-admin-update-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_cache.async_get_cache = AsyncMock(return_value=None)

        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=update_request,
                http_request=dummy_request,
                user_api_key_dict=team_admin_user,
            )

        assert exc_info.value.code == "403"
        assert "proxy admin" in str(exc_info.value.message).lower()


@pytest.mark.asyncio
async def test_update_team_standalone_budget_raise_allowed_for_proxy_admin(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that a proxy admin CAN raise a standalone team's budget on /team/update.

    Scenario:
    - Caller is a proxy admin
    - Standalone team exists with current budget=$30
    - Proxy admin raises team budget to $100
    - Expected: Should succeed (proxy admin holds budget authority)
    """
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    proxy_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="proxy-admin-update-test",
        models=[],
    )

    update_request = UpdateTeamRequest(
        team_id="standalone-team-123",
        max_budget=100.0,  # Raise above the team's current $30
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
    ):
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "standalone-team-123"
        mock_existing_team.organization_id = None
        mock_existing_team.max_budget = 30.0
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "standalone-team-123",
            "organization_id": None,
            "max_budget": 30.0,
            "members_with_roles": [
                {"user_id": "proxy-admin-update-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()

        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "standalone-team-123"
        mock_updated_team.organization_id = None
        mock_updated_team.max_budget = 100.0
        mock_updated_team.litellm_model_table = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "standalone-team-123",
            "organization_id": None,
            "max_budget": 100.0,
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )

        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=proxy_admin,
        )

        assert result is not None
        assert result["data"].max_budget == 100.0


@pytest.mark.asyncio
async def test_update_team_standalone_budget_removal_blocked_for_team_admin():
    """
    A team admin must not be able to REMOVE a team's spend ceiling
    (max_budget=null), which is the strongest possible raise (finite -> unlimited).

    Scenario:
    - Team admin (internal_user) manages a team with current budget=$500
    - Admin explicitly sets max_budget=None to strip the cap
    - Expected: 403 (only a proxy admin can remove the team budget)
    """
    from fastapi import Request

    from litellm.proxy._types import (
        ProxyException,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    team_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="budget-removal-admin",
        models=[],
    )

    # Explicitly set max_budget=None so it lands in model_fields_set and would be
    # persisted by data.json(exclude_unset=True).
    update_request = UpdateTeamRequest(
        team_id="standalone-team-123",
        max_budget=None,
    )
    assert "max_budget" in update_request.model_fields_set

    dummy_request = MagicMock(spec=Request)

    with (
        _team_admin_may_edit("max_budget"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
    ):
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "standalone-team-123"
        mock_existing_team.organization_id = None
        mock_existing_team.max_budget = 500.0
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "standalone-team-123",
            "organization_id": None,
            "max_budget": 500.0,
            "members_with_roles": [
                {"user_id": "budget-removal-admin", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_cache.async_get_cache = AsyncMock(return_value=None)

        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=update_request,
                http_request=dummy_request,
                user_api_key_dict=team_admin_user,
            )

        assert exc_info.value.code == "403"
        assert "remove" in str(exc_info.value.message).lower()


@pytest.mark.asyncio
async def test_update_team_standalone_uncapped_team_admin_sets_finite_allowed(
    disable_audit_logging_for_mocked_team,
):
    """
    When a team currently has NO cap (max_budget=None / unlimited), a team admin
    setting a finite max_budget is a RESTRICTION, not a raise, and is
    intentionally allowed.

    Scenario:
    - Team admin manages a team with current max_budget=None (unlimited)
    - Admin sets max_budget=1000 (unlimited -> finite is more restrictive)
    - Expected: 200
    """
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    team_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="uncapped-team-admin",
        models=[],
    )

    update_request = UpdateTeamRequest(
        team_id="standalone-uncapped-123",
        max_budget=1000.0,
    )

    dummy_request = MagicMock(spec=Request)

    with (
        _team_admin_may_edit("max_budget"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
    ):
        _TeamRowStore(
            mock_prisma.db.litellm_teamtable,
            {
                "team_id": "standalone-uncapped-123",
                "max_budget": None,
                "members_with_roles": [{"user_id": "uncapped-team-admin", "role": "admin"}],
            },
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()

        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=team_admin_user,
        )

        assert result is not None
        assert result["data"].max_budget == 1000.0


@pytest.mark.asyncio
async def test_update_team_standalone_unchanged_budget_allowed(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update for a standalone team does NOT compare against the
    caller's personal max_budget when the budget is unchanged.

    This is the LiteLLM UI scenario: the UI sends the full team object on every
    update (including the unchanged max_budget). A team admin only changing
    tpm_limit should not be blocked by a budget the team already has.

    Scenario:
    - User (team admin) has personal max_budget=$100
    - Standalone team exists with current budget=$500
    - User updates tpm_limit and re-sends the unchanged max_budget=$500
    - Expected: Should succeed (budget unchanged, not an increase)
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_UserTable,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    team_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="standalone-unchanged-budget-admin",
        models=[],
    )

    # UI re-sends the unchanged max_budget alongside the tpm_limit change.
    update_request = UpdateTeamRequest(
        team_id="standalone-unchanged-budget-123",
        max_budget=500.0,  # Unchanged from the team's current budget
        tpm_limit=50000,
    )

    dummy_request = MagicMock(spec=Request)

    with (
        _team_admin_may_edit("max_budget", "tpm_limit"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        # Mock existing standalone team (no organization_id) with budget=$500
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "standalone-unchanged-budget-123"
        mock_existing_team.organization_id = None
        mock_existing_team.max_budget = 500.0
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "standalone-unchanged-budget-123",
            "organization_id": None,
            "max_budget": 500.0,
            "members_with_roles": [
                {"user_id": "standalone-unchanged-budget-admin", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data

        # User has a restrictive personal budget that is lower than the team's.
        mock_user_obj = LiteLLM_UserTable(
            user_id="standalone-unchanged-budget-admin",
            max_budget=100.0,
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)
        mock_cache.async_set_cache = AsyncMock()

        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "standalone-unchanged-budget-123"
        mock_updated_team.organization_id = None
        mock_updated_team.max_budget = 500.0
        mock_updated_team.litellm_model_table = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "standalone-unchanged-budget-123",
            "organization_id": None,
            "max_budget": 500.0,
            "tpm_limit": 50000,
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )

        # Should NOT raise - unchanged budget skips the personal-budget check.
        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=team_admin_user,
        )

        assert result is not None
        assert result["data"].max_budget == 500.0


@pytest.mark.asyncio
async def test_update_team_standalone_lower_budget_allowed(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update for a standalone team allows lowering the budget
    below the team's current value even when the new value still exceeds the
    caller's personal max_budget.

    Scenario:
    - User (team admin) has personal max_budget=$100
    - Standalone team exists with current budget=$500
    - User lowers team budget to $300 (a decrease, still above user's $100)
    - Expected: Should succeed (decrease is not an increase above team budget)
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_UserTable,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    team_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="standalone-lower-budget-admin",
        models=[],
    )

    update_request = UpdateTeamRequest(
        team_id="standalone-lower-budget-123",
        max_budget=300.0,  # Lower than current $500, still above user's $100
    )

    dummy_request = MagicMock(spec=Request)

    with (
        _team_admin_may_edit("max_budget"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        _TeamRowStore(
            mock_prisma.db.litellm_teamtable,
            {
                "team_id": "standalone-lower-budget-123",
                "max_budget": 500.0,
                "members_with_roles": [{"user_id": "standalone-lower-budget-admin", "role": "admin"}],
            },
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data

        mock_user_obj = LiteLLM_UserTable(
            user_id="standalone-lower-budget-admin",
            max_budget=100.0,
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)
        mock_cache.async_set_cache = AsyncMock()

        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=team_admin_user,
        )

        assert result is not None
        assert result["data"].max_budget == 300.0


@pytest.mark.asyncio
async def test_update_team_org_scoped_budget_exceeds_org_limit():
    """
    Test that /team/update for an org-scoped team fails when new budget exceeds organization's max_budget.

    Scenario:
    - Organization has max_budget=$100
    - Org-scoped team exists
    - User tries to update team budget to $150
    - Expected: Should fail with error about exceeding org budget
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        ProxyException,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user (org admin)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-update-test",
        models=[],
    )

    # Create update request with budget exceeding org's limit
    update_request = UpdateTeamRequest(
        team_id="org-team-456",
        max_budget=150.0,  # Exceeds org's $100 limit
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with $100 budget limit
    mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
    mock_budget_table.max_budget = 100.0

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-update"
    mock_org.models = ["gpt-4"]
    mock_org.litellm_budget_table = mock_budget_table

    with (
        _team_admin_may_edit("max_budget"),
        _not_org_admin(),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ) as mock_get_org,
    ):
        # Mock existing org-scoped team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "org-team-456"
        mock_existing_team.organization_id = "test-org-update"
        mock_existing_team.max_budget = 80.0
        mock_existing_team.model_dump.return_value = {
            "team_id": "org-team-456",
            "organization_id": "test-org-update",
            "max_budget": 80.0,
            "members_with_roles": [
                {"user_id": "org-admin-update-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )

        # Should raise ProxyException because new budget exceeds org's max_budget
        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=update_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert (
            "organization" in str(exc_info.value.message).lower()
            or "budget" in str(exc_info.value.message).lower()
        )


@pytest.mark.asyncio
async def test_update_team_standalone_models_not_gated_by_user_limit(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update for a standalone team does NOT gate the team's models
    by the caller's personal allowed models.

    A team admin authorized via TeamAccess.strongest_role() may set the team's models
    independently of their own personal model list on update.

    Scenario:
    - Team admin has personal models=['gpt-3.5-turbo']
    - Standalone team exists (no organization_id)
    - Admin updates team models to ['gpt-4'] (not in their personal list)
    - Expected: Should succeed (personal models are irrelevant on /team/update)
    """
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    team_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="non-admin-update-models-test",
        models=["gpt-3.5-turbo"],  # Restrictive personal model list
    )

    update_request = UpdateTeamRequest(
        team_id="standalone-team-models-123",
        models=["gpt-4"],  # Not in the admin's personal allowed models
    )

    dummy_request = MagicMock(spec=Request)

    with (
        _team_admin_may_edit("models"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        # Mock existing standalone team (no organization_id)
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "standalone-team-models-123"
        mock_existing_team.organization_id = None  # Standalone team
        mock_existing_team.models = ["gpt-3.5-turbo"]
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "standalone-team-models-123",
            "organization_id": None,
            "models": ["gpt-3.5-turbo"],
            "members_with_roles": [
                {"user_id": "non-admin-update-models-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()

        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "standalone-team-models-123"
        mock_updated_team.organization_id = None
        mock_updated_team.litellm_model_table = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "standalone-team-models-123",
            "organization_id": None,
            "models": ["gpt-4"],
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )

        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=team_admin_user,
        )

        assert result is not None


@pytest.mark.asyncio
async def test_update_team_org_scoped_budget_bypasses_user_limit(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update for an org-scoped team does NOT validate budget against user's personal max_budget.

    Scenario:
    - Organization has max_budget=$100
    - User (org admin) has personal max_budget=$3
    - Org-scoped team exists with current budget=$30
    - User tries to update team budget to $50 (within org limit, exceeds user limit)
    - Expected: Should succeed (validated against org, not user)
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_UserTable,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user with very restrictive personal budget ($3)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-update-budget-test",
        models=[],
    )

    # Create update request with budget within org limit but exceeding user limit
    update_request = UpdateTeamRequest(
        team_id="org-team-update-budget-123",
        max_budget=50.0,  # Within org's $100 limit, exceeds user's $3 limit
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with $100 budget limit
    mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
    mock_budget_table.max_budget = 100.0

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-update-budget"
    mock_org.models = ["gpt-4", "gpt-3.5-turbo"]
    mock_org.litellm_budget_table = mock_budget_table

    with (
        _org_admins(("org-admin-update-budget-test", "test-org-update-budget")),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ) as mock_get_org,
    ):
        # Mock existing org-scoped team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "org-team-update-budget-123"
        mock_existing_team.organization_id = "test-org-update-budget"
        mock_existing_team.max_budget = 30.0
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "org-team-update-budget-123",
            "organization_id": "test-org-update-budget",
            "max_budget": 30.0,
            "members_with_roles": [],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data

        # Mock user cache to return user with restrictive budget
        mock_user_obj = LiteLLM_UserTable(
            user_id="org-admin-update-budget-test",
            max_budget=3.0,  # Restrictive personal budget
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)
        mock_cache.async_set_cache = (
            AsyncMock()
        )  # Mock cache set for _cache_team_object

        # Mock team update
        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "org-team-update-budget-123"
        mock_updated_team.organization_id = "test-org-update-budget"
        mock_updated_team.max_budget = 50.0
        mock_updated_team.litellm_model_table = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "org-team-update-budget-123",
            "organization_id": "test-org-update-budget",
            "max_budget": 50.0,
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )

        # Should NOT raise an exception - bypass user budget validation for org-scoped teams
        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=org_admin_user,
        )

        # Verify the team was updated successfully with the higher budget
        assert result is not None
        assert result["data"].max_budget == 50.0


@pytest.mark.asyncio
async def test_update_team_org_scoped_models_bypasses_user_limit(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update for an org-scoped team does NOT validate models against user's personal models.

    Scenario:
    - Organization has models=['gpt-4', 'gpt-3.5-turbo', 'claude-3-opus']
    - User (org admin) has personal models=['no-default-models']
    - Org-scoped team exists
    - User tries to update team models to ['gpt-4'] (in org's allowed, not in user's)
    - Expected: Should succeed (validated against org, not user)
    """
    from fastapi import Request

    from litellm.proxy._types import (
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user with very restrictive personal models
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-update-models-test",
        models=["no-default-models"],  # Restrictive model list
    )

    # Create update request with models in org's allowed but not in user's
    update_request = UpdateTeamRequest(
        team_id="org-team-update-models-123",
        models=["gpt-4"],  # In org's allowed, not in user's
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with generous model list
    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-update-models"
    mock_org.models = ["gpt-4", "gpt-3.5-turbo", "claude-3-opus"]
    mock_org.litellm_budget_table = None

    with (
        _team_admin_may_edit("models"),
        _not_org_admin(),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ) as mock_get_org,
    ):
        # Mock existing org-scoped team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "org-team-update-models-123"
        mock_existing_team.organization_id = "test-org-update-models"
        mock_existing_team.models = ["gpt-3.5-turbo"]
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "org-team-update-models-123",
            "organization_id": "test-org-update-models",
            "models": ["gpt-3.5-turbo"],
            "members_with_roles": [
                {"user_id": "org-admin-update-models-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_set_cache = (
            AsyncMock()
        )  # Mock cache set for _cache_team_object

        # Mock team update
        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "org-team-update-models-123"
        mock_updated_team.organization_id = "test-org-update-models"
        mock_updated_team.models = ["gpt-4"]
        mock_updated_team.litellm_model_table = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "org-team-update-models-123",
            "organization_id": "test-org-update-models",
            "models": ["gpt-4"],
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )

        # Should NOT raise an exception - bypass user models validation for org-scoped teams
        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=org_admin_user,
        )

        # Verify the team was updated successfully with the new models
        assert result is not None
        assert result["data"].models == ["gpt-4"]


@pytest.mark.asyncio
async def test_update_team_org_scoped_models_not_in_org_models():
    """
    Test that /team/update for an org-scoped team fails when models are not in organization's allowed models.

    Scenario:
    - Organization has models=['gpt-4', 'gpt-3.5-turbo']
    - Org-scoped team exists
    - User tries to update team models to ['claude-3-opus'] (not in org's allowed models)
    - Expected: Should fail with error about model not in org's allowed models
    """
    from fastapi import Request

    from litellm.proxy._types import (
        ProxyException,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user (org admin)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-update-models-fail-test",
        models=[],
    )

    # Create update request with model not in org's allowed list
    update_request = UpdateTeamRequest(
        team_id="org-team-update-models-fail-123",
        models=["claude-3-opus"],  # Not in org's allowed models
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with restricted model list (no claude-3-opus)
    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-update-models-fail"
    mock_org.models = ["gpt-4", "gpt-3.5-turbo"]  # claude-3-opus is NOT allowed
    mock_org.litellm_budget_table = None

    with (
        _team_admin_may_edit("models"),
        _not_org_admin(),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ) as mock_get_org,
    ):
        # Mock existing org-scoped team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "org-team-update-models-fail-123"
        mock_existing_team.organization_id = "test-org-update-models-fail"
        mock_existing_team.models = ["gpt-4"]
        mock_existing_team.model_dump.return_value = {
            "team_id": "org-team-update-models-fail-123",
            "organization_id": "test-org-update-models-fail",
            "models": ["gpt-4"],
            "members_with_roles": [
                {"user_id": "org-admin-update-models-fail-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )

        # Should raise ProxyException because claude-3-opus is not in org's allowed models
        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=update_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert (
            "claude-3-opus" in str(exc_info.value.message)
            or "organization" in str(exc_info.value.message).lower()
        )


@pytest.mark.asyncio
async def test_update_team_org_scoped_models_with_all_proxy_models(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update for an org-scoped team succeeds when organization has 'all-proxy-models'.

    Scenario:
    - Organization has models=['all-proxy-models'] (catch-all for all models)
    - Org-scoped team exists
    - User tries to update team models to ['rerank-english-v3.0', 'text-embedding-3-small', 'gpt-4o-mini-test']
    - Expected: Should succeed because 'all-proxy-models' allows all models
    """
    from fastapi import Request

    from litellm.proxy._types import (
        SpecialModelNames,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user (org admin)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-all-proxy-models-test",
        models=[],
    )

    # Create update request with models that aren't explicitly in org's models list
    # but should be allowed because org has 'all-proxy-models'
    update_request = UpdateTeamRequest(
        team_id="org-team-all-proxy-models-123",
        models=["rerank-english-v3.0", "text-embedding-3-small", "gpt-4o-mini-test"],
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with 'all-proxy-models' (catch-all)
    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-all-proxy-models"
    mock_org.models = [SpecialModelNames.all_proxy_models.value]  # Allows all models
    mock_org.litellm_budget_table = None

    with (
        _team_admin_may_edit("models"),
        _not_org_admin(),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ) as mock_get_org,
    ):
        # Mock existing org-scoped team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "org-team-all-proxy-models-123"
        mock_existing_team.organization_id = "test-org-all-proxy-models"
        mock_existing_team.models = ["gpt-4"]
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "org-team-all-proxy-models-123",
            "organization_id": "test-org-all-proxy-models",
            "models": ["gpt-4"],
            "members_with_roles": [
                {"user_id": "org-admin-all-proxy-models-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_set_cache = (
            AsyncMock()
        )  # Mock cache set for _cache_team_object

        # Mock team update
        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "org-team-all-proxy-models-123"
        mock_updated_team.organization_id = "test-org-all-proxy-models"
        mock_updated_team.models = [
            "rerank-english-v3.0",
            "text-embedding-3-small",
            "gpt-4o-mini-test",
        ]
        mock_updated_team.litellm_model_table = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "org-team-all-proxy-models-123",
            "organization_id": "test-org-all-proxy-models",
            "models": [
                "rerank-english-v3.0",
                "text-embedding-3-small",
                "gpt-4o-mini-test",
            ],
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )

        # Should NOT raise an exception - 'all-proxy-models' allows all models
        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=org_admin_user,
        )

        # Verify the team was updated successfully with the new models
        assert result is not None
        assert result["data"].models == [
            "rerank-english-v3.0",
            "text-embedding-3-small",
            "gpt-4o-mini-test",
        ]


@pytest.mark.asyncio
async def test_update_team_tpm_limit_not_gated_by_user_limit(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update does NOT gate the team's tpm_limit by the caller's
    personal tpm_limit.

    A team admin authorized via TeamAccess.strongest_role() may raise the team's
    tpm_limit above their own personal tpm_limit on update.

    Scenario:
    - Team admin has personal tpm_limit=1000
    - Standalone team exists with tpm_limit=500
    - Admin updates team tpm_limit to 5000 (above their personal 1000)
    - Expected: Should succeed (personal tpm is irrelevant on /team/update)
    """
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    team_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="tpm-limit-user",
        models=[],
        tpm_limit=1000,  # Restrictive personal TPM limit
    )

    update_request = UpdateTeamRequest(
        team_id="team-tpm-test-123",
        tpm_limit=5000,  # Above the admin's personal 1000
    )

    dummy_request = MagicMock(spec=Request)

    with (
        _team_admin_may_edit("tpm_limit"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
    ):
        # Mock existing standalone team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "team-tpm-test-123"
        mock_existing_team.organization_id = None
        mock_existing_team.tpm_limit = 500
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "team-tpm-test-123",
            "organization_id": None,
            "tpm_limit": 500,
            "members_with_roles": [{"user_id": "tpm-limit-user", "role": "admin"}],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()

        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "team-tpm-test-123"
        mock_updated_team.organization_id = None
        mock_updated_team.litellm_model_table = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "team-tpm-test-123",
            "organization_id": None,
            "tpm_limit": 5000,
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )

        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=team_admin_user,
        )

        assert result is not None


@pytest.mark.asyncio
async def test_update_team_rpm_limit_not_gated_by_user_limit(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update does NOT gate the team's rpm_limit by the caller's
    personal rpm_limit.

    Scenario:
    - Team admin has personal rpm_limit=100
    - Standalone team exists with rpm_limit=50
    - Admin updates team rpm_limit to 500 (above their personal 100)
    - Expected: Should succeed (personal rpm is irrelevant on /team/update)
    """
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    team_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="rpm-limit-user",
        models=[],
        rpm_limit=100,  # Restrictive personal RPM limit
    )

    update_request = UpdateTeamRequest(
        team_id="team-rpm-test-123",
        rpm_limit=500,  # Above the admin's personal 100
    )

    dummy_request = MagicMock(spec=Request)

    with (
        _team_admin_may_edit("rpm_limit"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
    ):
        # Mock existing standalone team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "team-rpm-test-123"
        mock_existing_team.organization_id = None
        mock_existing_team.rpm_limit = 50
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "team-rpm-test-123",
            "organization_id": None,
            "rpm_limit": 50,
            "members_with_roles": [{"user_id": "rpm-limit-user", "role": "admin"}],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()

        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "team-rpm-test-123"
        mock_updated_team.organization_id = None
        mock_updated_team.litellm_model_table = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "team-rpm-test-123",
            "organization_id": None,
            "rpm_limit": 500,
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )

        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=team_admin_user,
        )

        assert result is not None


@pytest.mark.asyncio
async def test_update_team_persists_tpd_limit(disable_audit_logging_for_mocked_team):
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with (
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.prisma_client"
        ) as mock_prisma,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.user_api_key_cache"
        ) as mock_cache,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
        patch(  # test-quality-ok: stubs the audit write so the test observes only the team column written
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
    ):
        existing_team = MagicMock(team_id="team-tpd", organization_id=None, model_id=None, tpd_limit=None)
        existing_team.model_dump.return_value = {"team_id": "team-tpd", "organization_id": None}
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()
        updated_team = MagicMock(team_id="team-tpd", organization_id=None, litellm_model_table=None)
        updated_team.model_dump.return_value = {"team_id": "team-tpd", "organization_id": None, "tpd_limit": 250000}
        mock_prisma.db.litellm_teamtable.update = AsyncMock(return_value=updated_team)

        await update_team(
            data=UpdateTeamRequest(team_id="team-tpd", tpd_limit=250000),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

        written = mock_prisma.db.litellm_teamtable.update.call_args.kwargs["data"]
        assert written["tpd_limit"] == 250000
        assert "rpm_limit" not in written


@pytest.mark.asyncio
async def test_new_team_org_scoped_tpm_exceeds_org_limit():
    """
    Test that /team/new for an org-scoped team fails when TPM exceeds organization's TPM limit.

    Scenario:
    - Organization has tpm_limit=10000
    - User tries to create org-scoped team with tpm_limit=20000
    - Expected: Should fail with error about exceeding org TPM limit
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        NewTeamRequest,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create user (with restrictive personal TPM limit that should be bypassed)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-tpm-test",
        models=[],
        tpm_limit=1000,  # User's personal limit (should be bypassed for org teams)
    )

    # Create team request with TPM exceeding org's limit
    team_request = NewTeamRequest(
        team_alias="org-tpm-test-team",
        organization_id="test-org-tpm",
        tpm_limit=20000,  # Exceeds org's 10000 limit
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with TPM limit
    mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
    mock_budget_table.tpm_limit = 10000  # Org's TPM limit
    mock_budget_table.rpm_limit = None
    mock_budget_table.max_budget = None

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-tpm"
    mock_org.models = ["gpt-4"]
    mock_org.litellm_budget_table = mock_budget_table

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ),
    ):
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_prisma.get_data = AsyncMock(return_value=None)

        # Should raise ProxyException because TPM exceeds org limit
        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert "tpm" in str(exc_info.value.message).lower()


@pytest.mark.asyncio
async def test_new_team_org_scoped_rpm_exceeds_org_limit():
    """
    Test that /team/new for an org-scoped team fails when RPM exceeds organization's RPM limit.

    Scenario:
    - Organization has rpm_limit=1000
    - User tries to create org-scoped team with rpm_limit=2000
    - Expected: Should fail with error about exceeding org RPM limit
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        NewTeamRequest,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create user (with restrictive personal RPM limit that should be bypassed)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-rpm-test",
        models=[],
        rpm_limit=100,  # User's personal limit (should be bypassed for org teams)
    )

    # Create team request with RPM exceeding org's limit
    team_request = NewTeamRequest(
        team_alias="org-rpm-test-team",
        organization_id="test-org-rpm",
        rpm_limit=2000,  # Exceeds org's 1000 limit
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with RPM limit
    mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
    mock_budget_table.tpm_limit = None
    mock_budget_table.rpm_limit = 1000  # Org's RPM limit
    mock_budget_table.max_budget = None

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-rpm"
    mock_org.models = ["gpt-4"]
    mock_org.litellm_budget_table = mock_budget_table

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ),
    ):
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_prisma.get_data = AsyncMock(return_value=None)

        # Should raise ProxyException because RPM exceeds org limit
        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert "rpm" in str(exc_info.value.message).lower()


@pytest.mark.asyncio
async def test_new_team_org_scoped_tpm_rpm_bypasses_user_limit():
    """
    Test that /team/new for an org-scoped team bypasses user's TPM/RPM limits.

    Scenario:
    - User has tpm_limit=1000, rpm_limit=100
    - Organization has tpm_limit=50000, rpm_limit=5000
    - User creates org-scoped team with tpm_limit=10000, rpm_limit=1000
    - Expected: Should succeed (bypasses user limits, within org limits)
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_TeamTable,
        NewTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create user with restrictive personal limits
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-bypass-test",
        models=[],
        tpm_limit=1000,  # Restrictive user TPM limit
        rpm_limit=100,  # Restrictive user RPM limit
    )

    # Create team request exceeding user limits but within org limits
    team_request = NewTeamRequest(
        team_alias="org-bypass-test-team",
        organization_id="test-org-bypass",
        tpm_limit=10000,  # Exceeds user's 1000 but within org's 50000
        rpm_limit=1000,  # Exceeds user's 100 but within org's 5000
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with generous limits
    mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
    mock_budget_table.tpm_limit = 50000  # Generous org TPM limit
    mock_budget_table.rpm_limit = 5000  # Generous org RPM limit
    mock_budget_table.max_budget = None

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-bypass"
    mock_org.models = ["gpt-4"]
    mock_org.litellm_budget_table = mock_budget_table

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._add_team_members_to_team",
            new=AsyncMock(),
        ),
    ):
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_prisma.get_data = AsyncMock(return_value=None)

        # Mock team creation
        mock_created_team = MagicMock(spec=LiteLLM_TeamTable)
        mock_created_team.team_id = "new-bypass-team-id"
        mock_created_team.team_alias = "org-bypass-test-team"
        mock_created_team.tpm_limit = 10000
        mock_created_team.rpm_limit = 1000
        mock_created_team.metadata = None
        mock_created_team.members_with_roles = []
        mock_created_team.access_group_ids = None
        mock_created_team.model_dump.return_value = {
            "team_id": "new-bypass-team-id",
            "team_alias": "org-bypass-test-team",
            "tpm_limit": 10000,
            "rpm_limit": 1000,
            "metadata": None,
            "members_with_roles": [],
        }
        mock_prisma.db.litellm_teamtable.create = AsyncMock(
            return_value=mock_created_team
        )
        _wire_team_create_tx(mock_prisma)
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_created_team
        )
        mock_prisma.jsonify_team_object = MagicMock(side_effect=lambda db_data: db_data)

        # Should succeed - bypasses user limits since org-scoped
        result = await new_team(
            data=team_request,
            http_request=dummy_request,
            user_api_key_dict=org_admin_user,
        )

        # Verify team was created
        assert result["team_id"] == "new-bypass-team-id"


@pytest.mark.asyncio
async def test_update_team_org_scoped_tpm_exceeds_org_limit():
    """
    Test that /team/update for an org-scoped team fails when TPM exceeds organization's TPM limit.

    Scenario:
    - Organization has tpm_limit=10000
    - User tries to update org-scoped team with tpm_limit=20000
    - Expected: Should fail with error about exceeding org TPM limit
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        ProxyException,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user (with restrictive personal TPM limit that should be bypassed)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-update-tpm-test",
        models=[],
        tpm_limit=1000,  # User's personal limit (should be bypassed for org teams)
    )

    # Create update request with TPM exceeding org's limit
    update_request = UpdateTeamRequest(
        team_id="org-team-update-tpm-123",
        tpm_limit=20000,  # Exceeds org's 10000 limit
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with TPM limit
    mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
    mock_budget_table.tpm_limit = 10000  # Org's TPM limit
    mock_budget_table.rpm_limit = None
    mock_budget_table.max_budget = None

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-update-tpm"
    mock_org.models = ["gpt-4"]
    mock_org.litellm_budget_table = mock_budget_table

    with (
        _team_admin_may_edit("tpm_limit"),
        _not_org_admin(),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ),
    ):
        # Mock existing org-scoped team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "org-team-update-tpm-123"
        mock_existing_team.organization_id = "test-org-update-tpm"
        mock_existing_team.tpm_limit = 5000
        mock_existing_team.model_dump.return_value = {
            "team_id": "org-team-update-tpm-123",
            "organization_id": "test-org-update-tpm",
            "tpm_limit": 5000,
            "members_with_roles": [
                {"user_id": "org-admin-update-tpm-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )

        # Should raise ProxyException because TPM exceeds org limit
        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=update_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert "tpm" in str(exc_info.value.message).lower()


@pytest.mark.asyncio
async def test_update_team_org_scoped_rpm_exceeds_org_limit():
    """
    Test that /team/update for an org-scoped team fails when RPM exceeds organization's RPM limit.

    Scenario:
    - Organization has rpm_limit=1000
    - User tries to update org-scoped team with rpm_limit=2000
    - Expected: Should fail with error about exceeding org RPM limit
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        ProxyException,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user (with restrictive personal RPM limit that should be bypassed)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-update-rpm-test",
        models=[],
        rpm_limit=100,  # User's personal limit (should be bypassed for org teams)
    )

    # Create update request with RPM exceeding org's limit
    update_request = UpdateTeamRequest(
        team_id="org-team-update-rpm-123",
        rpm_limit=2000,  # Exceeds org's 1000 limit
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with RPM limit
    mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
    mock_budget_table.tpm_limit = None
    mock_budget_table.rpm_limit = 1000  # Org's RPM limit
    mock_budget_table.max_budget = None

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-update-rpm"
    mock_org.models = ["gpt-4"]
    mock_org.litellm_budget_table = mock_budget_table

    with (
        _team_admin_may_edit("rpm_limit"),
        _not_org_admin(),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ),
    ):
        # Mock existing org-scoped team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "org-team-update-rpm-123"
        mock_existing_team.organization_id = "test-org-update-rpm"
        mock_existing_team.rpm_limit = 500
        mock_existing_team.model_dump.return_value = {
            "team_id": "org-team-update-rpm-123",
            "organization_id": "test-org-update-rpm",
            "rpm_limit": 500,
            "members_with_roles": [
                {"user_id": "org-admin-update-rpm-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )

        # Should raise ProxyException because RPM exceeds org limit
        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=update_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

        # Verify exception details
        assert exc_info.value.code == "400"
        assert "rpm" in str(exc_info.value.message).lower()


@pytest.mark.asyncio
async def test_update_team_org_scoped_tpm_rpm_bypasses_user_limit(
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update for an org-scoped team bypasses user's TPM/RPM limits.

    Scenario:
    - User has tpm_limit=1000, rpm_limit=100
    - Organization has tpm_limit=50000, rpm_limit=5000
    - User updates org-scoped team with tpm_limit=10000, rpm_limit=1000
    - Expected: Should succeed (bypasses user limits, within org limits)
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_TeamTable,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user with restrictive personal limits
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-update-bypass-test",
        models=[],
        tpm_limit=1000,  # Restrictive user TPM limit
        rpm_limit=100,  # Restrictive user RPM limit
    )

    # Create update request exceeding user limits but within org limits
    update_request = UpdateTeamRequest(
        team_id="org-team-update-bypass-123",
        tpm_limit=10000,  # Exceeds user's 1000 but within org's 50000
        rpm_limit=1000,  # Exceeds user's 100 but within org's 5000
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with generous limits
    mock_budget_table = MagicMock(spec=LiteLLM_BudgetTable)
    mock_budget_table.tpm_limit = 50000  # Generous org TPM limit
    mock_budget_table.rpm_limit = 5000  # Generous org RPM limit
    mock_budget_table.max_budget = None

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-update-bypass"
    mock_org.models = ["gpt-4"]
    mock_org.litellm_budget_table = mock_budget_table

    with (
        _team_admin_may_edit("tpm_limit", "rpm_limit"),
        _not_org_admin(),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=mock_org),
        ),
    ):
        # Mock existing org-scoped team
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "org-team-update-bypass-123"
        mock_existing_team.organization_id = "test-org-update-bypass"
        mock_existing_team.tpm_limit = 5000
        mock_existing_team.rpm_limit = 500
        mock_existing_team.model_id = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "org-team-update-bypass-123",
            "organization_id": "test-org-update-bypass",
            "tpm_limit": 5000,
            "rpm_limit": 500,
            "members_with_roles": [
                {"user_id": "org-admin-update-bypass-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        mock_cache.async_set_cache = AsyncMock()
        mock_logging.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()

        # Mock team update
        mock_updated_team = MagicMock(spec=LiteLLM_TeamTable)
        mock_updated_team.team_id = "org-team-update-bypass-123"
        mock_updated_team.object_permission_id = None
        mock_updated_team.tpm_limit = 10000
        mock_updated_team.rpm_limit = 1000
        mock_updated_team.access_group_ids = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "org-team-update-bypass-123",
            "tpm_limit": 10000,
            "rpm_limit": 1000,
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )
        mock_prisma.jsonify_team_object = MagicMock(side_effect=lambda db_data: db_data)

        # Should succeed - bypasses user limits since org-scoped
        result = await update_team(
            data=update_request,
            http_request=dummy_request,
            user_api_key_dict=org_admin_user,
        )

        # Verify team was updated
        assert result["team_id"] == "org-team-update-bypass-123"


@pytest.mark.asyncio
async def test_update_team_guardrails_with_org_id(
    disable_audit_logging_for_mocked_team,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Test that updating team guardrails works when team has an organization_id.
    The fix ensures 'teams' field is included when fetching organization data.
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_TeamTable,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create user (org admin)
    org_admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="org-admin-guardrails-test",
        models=[],
    )

    # Update request to add guardrails to team
    update_request = UpdateTeamRequest(
        team_id="team-guardrails-123",
        guardrails=["aporia-pre-call", "aporia-post-call"],
        organization_id="test-org-guardrails",  # Changing org triggers fetch_and_validate_organization
    )

    dummy_request = MagicMock(spec=Request)

    # Mock organization with all required fields including teams (the fix)
    from datetime import datetime

    mock_org = MagicMock(spec=LiteLLM_OrganizationTable)
    mock_org.organization_id = "test-org-guardrails"
    mock_org.models = ["gpt-4", "gpt-3.5-turbo"]
    mock_org.budget_id = "budget-123"
    mock_org.created_by = "admin"
    mock_org.updated_by = "admin"
    mock_org.created_at = datetime(2024, 1, 1)
    mock_org.updated_at = datetime(2024, 1, 1)
    mock_org.litellm_budget_table = None
    mock_org_member = MagicMock()
    mock_org_member.user_id = "org-admin-guardrails-test"
    mock_org.members = [mock_org_member]
    mock_org.teams = []  # Must be a list, not None
    mock_org.model_dump.return_value = {
        "organization_id": "test-org-guardrails",
        "models": ["gpt-4", "gpt-3.5-turbo"],
        "budget_id": "budget-123",
        "created_by": "admin",
        "updated_by": "admin",
        "created_at": datetime(2024, 1, 1),
        "updated_at": datetime(2024, 1, 1),
        "litellm_budget_table": None,
        "members": [
            {
                "user_id": "org-admin-guardrails-test",
                "organization_id": "test-org-guardrails",
                "created_at": datetime(2024, 1, 1),
                "updated_at": datetime(2024, 1, 1),
            }
        ],
        "teams": [],
    }

    with (
        _team_admin_may_edit("guardrails", "organization_id"),
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ),
        patch(
            "litellm.proxy.proxy_server.premium_user",
            True,  # Required for guardrails feature
        ),
        patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
    ):
        # Mock existing team - must have compatible models with organization
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "team-guardrails-123"
        mock_existing_team.organization_id = None
        mock_existing_team.metadata = {}
        mock_existing_team.model_id = None
        mock_existing_team.models = ["gpt-4"]  # Subset of org models to pass validation
        mock_existing_team.max_budget = None
        mock_existing_team.tpm_limit = None
        mock_existing_team.rpm_limit = None
        mock_existing_team.model_dump.return_value = {
            "team_id": "team-guardrails-123",
            "organization_id": None,
            "metadata": {},
            "models": ["gpt-4"],
            "max_budget": None,
            "tpm_limit": None,
            "rpm_limit": None,
            "members_with_roles": [
                {"user_id": "org-admin-guardrails-test", "role": "admin"}
            ],
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )
        _wire_team_metadata_statement(mock_prisma)
        mock_prisma.writer_db.litellm_guardrailstable.find_many = AsyncMock(
            return_value=[
                SimpleNamespace(guardrail_name="aporia-pre-call"),
                SimpleNamespace(guardrail_name="aporia-post-call"),
            ]
        )
        mock_cache.async_set_cache = AsyncMock()

        # Mock organization fetch - this is where the bug occurred
        # The fix ensures 'teams: True' is in the include clause
        mock_prisma.db.litellm_organizationtable.find_unique = AsyncMock(
            return_value=mock_org
        )
        install_rust_auth_stores(
            monkeypatch,
            RustAuthStores(
                organization=FakeOrganizationStore(
                    rows={"test-org-guardrails": mock_org.model_dump.return_value}
                )
            ),
        )

        # Destination-org guard in update_team queries for the caller's
        # ORG_ADMIN membership on the destination org. Return a match so
        # the guardrails-update path (the subject under test) proceeds.
        mock_org_admin_membership = MagicMock()
        mock_org_admin_membership.user_id = "org-admin-guardrails-test"
        mock_org_admin_membership.organization_id = "test-org-guardrails"
        mock_prisma.db.litellm_organizationmembership.find_many = AsyncMock(
            return_value=[mock_org_admin_membership]
        )

        # Mock team update
        mock_updated_team = MagicMock(spec=LiteLLM_TeamTable)
        mock_updated_team.team_id = "team-guardrails-123"
        mock_updated_team.object_permission_id = None
        mock_updated_team.organization_id = "test-org-guardrails"
        mock_updated_team.metadata = {
            "guardrails": ["aporia-pre-call", "aporia-post-call"]
        }
        mock_updated_team.litellm_model_table = None
        mock_updated_team.access_group_ids = None
        mock_updated_team.model_dump.return_value = {
            "team_id": "team-guardrails-123",
            "organization_id": "test-org-guardrails",
            "metadata": {"guardrails": ["aporia-pre-call", "aporia-post-call"]},
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )
        mock_prisma.jsonify_team_object = MagicMock(side_effect=lambda db_data: db_data)
        # async_get_cache must be an AsyncMock so `await` in get_org_object works
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()

        # Mock llm_router
        mock_router = MagicMock()
        with patch("litellm.proxy.proxy_server.llm_router", mock_router):
            # This should succeed without Pydantic validation error
            result = await update_team(
                data=update_request,
                http_request=dummy_request,
                user_api_key_dict=org_admin_user,
            )

            # Verify the team was updated successfully with guardrails
            assert result is not None
            assert result["data"].organization_id == "test-org-guardrails"
            assert result["data"].metadata["guardrails"] == [
                "aporia-pre-call",
                "aporia-post-call",
            ]

            # Verify that organization fetch was called with proper include clause
            # The function is called twice: once by fetch_and_validate_organization (with include)
            # and once by get_org_object (without include). We verify the first call has 'teams'.
            assert mock_prisma.db.litellm_organizationtable.find_unique.call_count >= 1

            # Get the first call (from fetch_and_validate_organization)
            first_call_kwargs = (
                mock_prisma.db.litellm_organizationtable.find_unique.call_args_list[
                    0
                ].kwargs
            )

            # Verify that 'teams' is included in the fetch
            assert "include" in first_call_kwargs
            assert "teams" in first_call_kwargs["include"]
            assert first_call_kwargs["include"]["teams"] is True


def test_transform_teams_to_deleted_records():

    user_api_key_dict = UserAPIKeyAuth(
        user_id="user-123",
        api_key="sk-test",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )

    team1 = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="test-team-1",
        members_with_roles=[
            Member(user_id="user-1", role="admin"),
            Member(user_id="user-2", role="user"),
        ],
        metadata={"test": "value"},
        model_max_budget={},
        model_spend={},
    )

    team2 = LiteLLM_TeamTable(
        team_id="team-2",
        team_alias="test-team-2",
        members_with_roles=[],
        metadata=None,
        model_max_budget={"gpt-4": {"budget_limit": 100.0}},
        model_spend={},
    )

    records = _transform_teams_to_deleted_records(
        teams=[team1, team2],
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by="admin-user",
    )

    assert len(records) == 2
    assert all("deleted_at" in record for record in records)
    assert all("deleted_by" in record for record in records)
    assert all("deleted_by_api_key" in record for record in records)
    assert all("litellm_changed_by" in record for record in records)
    assert all(record["deleted_by"] == "user-123" for record in records)
    # UserAPIKeyAuth hashes the api_key, so we check against the hashed value
    assert all(
        record["deleted_by_api_key"] == user_api_key_dict.api_key for record in records
    )
    assert all(record["litellm_changed_by"] == "admin-user" for record in records)

    record1 = records[0]
    assert record1["team_id"] == "team-1"
    assert isinstance(record1["members_with_roles"], str)
    assert isinstance(record1["metadata"], str)
    assert "litellm_model_table" not in record1
    assert "object_permission" not in record1
    assert "id" not in record1

    record2 = records[1]
    assert record2["team_id"] == "team-2"
    # model_max_budget should be converted to JSON string if it exists
    if "model_max_budget" in record2:
        assert isinstance(record2["model_max_budget"], str)


def test_transform_teams_to_deleted_records_empty_list():
    user_api_key_dict = UserAPIKeyAuth(
        user_id="user-123",
        api_key="sk-test",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )

    records = _transform_teams_to_deleted_records(
        teams=[],
        user_api_key_dict=user_api_key_dict,
    )

    assert records == []


@pytest.mark.asyncio
async def test_save_deleted_team_records():
    mock_prisma_client = AsyncMock()
    mock_create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedteamtable.create_many = mock_create_many

    records = [
        {
            "team_id": "team-1",
            "team_alias": "test-team-1",
            "deleted_at": "2024-01-01T00:00:00Z",
            "deleted_by": "admin",
        },
        {
            "team_id": "team-2",
            "team_alias": "test-team-2",
            "deleted_at": "2024-01-01T00:00:00Z",
            "deleted_by": "admin",
        },
    ]

    await _save_deleted_team_records(records=records, deleted_teams=mock_prisma_client.db.litellm_deletedteamtable)

    mock_create_many.assert_called_once_with(data=records)


@pytest.mark.asyncio
async def test_save_deleted_team_records_empty_list():
    mock_prisma_client = AsyncMock()
    mock_create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedteamtable.create_many = mock_create_many

    await _save_deleted_team_records(records=[], deleted_teams=mock_prisma_client.db.litellm_deletedteamtable)

    mock_create_many.assert_not_called()


@pytest.mark.asyncio
async def test_persist_deleted_team_records():
    mock_prisma_client = AsyncMock()
    mock_create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedteamtable.create_many = mock_create_many

    user_api_key_dict = UserAPIKeyAuth(
        user_id="user-123",
        api_key="sk-test",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )

    team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="test-team",
        members_with_roles=[
            Member(user_id="user-1", role="admin"),
        ],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    await _persist_deleted_team_records(
        teams=[team],
        deleted_teams=mock_prisma_client.db.litellm_deletedteamtable,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by="admin-user",
    )

    mock_create_many.assert_called_once()
    call_args = mock_create_many.call_args
    assert "data" in call_args.kwargs
    records = call_args.kwargs["data"]
    assert len(records) == 1
    assert records[0]["team_id"] == "team-1"
    assert records[0]["deleted_by"] == "user-123"
    assert records[0]["litellm_changed_by"] == "admin-user"


@pytest.mark.asyncio
async def test_delete_team_persists_deleted_teams(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    from litellm.proxy._types import DeleteTeamRequest

    mock_prisma_client = AsyncMock()
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_id="admin-user",
        api_key="sk-admin",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )

    team1 = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="test-team-1",
        members_with_roles=[
            Member(user_id="user-1", role="admin"),
        ],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    mock_find_unique = AsyncMock(return_value=team1)
    mock_prisma_client.db.litellm_teamtable.find_unique = mock_find_unique

    mock_delete_data = AsyncMock(return_value={"deleted_teams": ["team-1"]})
    mock_prisma_client.delete_data = mock_delete_data

    mock_create_many_teams = AsyncMock()
    mock_prisma_client.db.litellm_deletedteamtable.create_many = mock_create_many_teams

    mock_create_many_keys = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = (
        mock_create_many_keys
    )

    mock_find_many_keys = AsyncMock(return_value=[])
    mock_prisma_client.db.litellm_verificationtoken.find_many = mock_find_many_keys

    # delete_team now deletes team BYOK models inside a transaction; this team has none.
    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client)

    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client",
        mock_prisma_client,
    )
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.create_audit_log_for_update",
        AsyncMock(),
    )
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.litellm_proxy_admin_name",
        "admin",
    )

    data = DeleteTeamRequest(team_ids=["team-1"])

    result = await delete_team(
        data=data,
        http_request=MagicMock(),
        user_api_key_dict=mock_user_api_key_dict,
        litellm_changed_by="admin-user",
    )

    mock_create_many_teams.assert_called_once()
    call_args = mock_create_many_teams.call_args
    assert "data" in call_args.kwargs
    records = call_args.kwargs["data"]
    assert len(records) == 1
    assert records[0]["team_id"] == "team-1"
    assert records[0]["deleted_by"] == "admin-user"
    assert records[0]["litellm_changed_by"] == "admin-user"


@pytest.mark.asyncio
async def test_delete_team_is_refused_while_the_team_holds_a_ptu_share(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    from litellm import Router
    from litellm.proxy._types import DeleteTeamRequest

    shared_router = Router(
        model_list=[
            {
                "model_name": "gpt-4.1-ptu",
                "litellm_params": {"model": "azure/gpt-4.1", "api_key": "sk-azure", "api_base": "https://x"},
                "model_info": {
                    "id": "shared-ptu",
                    "ptu_count": 50,
                    "cost_per_ptu_per_hour": 1.0,
                    "ptu_effective_from": "2026-01-01T00:00:00Z",
                    "ptu_shares": {"team-1": 30, "team-2": 20},
                },
            }
        ]
    )
    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(
        side_effect=lambda where: LiteLLM_TeamTable(team_id=where["team_id"], members_with_roles=[], metadata={})
    )
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", shared_router)
    admin = UserAPIKeyAuth(user_id="admin-user", api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN.value)

    with pytest.raises(HTTPException) as refused:
        await delete_team(
            data=DeleteTeamRequest(team_ids=["team-3", "team-2"]),
            http_request=MagicMock(),
            user_api_key_dict=admin,
            litellm_changed_by="admin-user",
        )

    assert refused.value.status_code == 400
    assert "team-2" in str(refused.value.detail) and "shared-ptu" in str(refused.value.detail)
    mock_prisma_client.db.litellm_deletedteamtable.create_many.assert_not_called()
    mock_prisma_client.delete_data.assert_not_called()


@pytest.mark.asyncio
async def test_delete_team_sweeps_references_outside_members_with_roles(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    Regression pin for LIT-5511: a deleted team stayed visible on user records.

    `delete_team` drove all of its cleanup off `team.members_with_roles`, so a user row that
    referenced the team by any other route (`/user/update`, SSO sync, a membership row written
    without a matching roster entry) kept the dangling team id forever and `/user/info` kept
    listing the deleted team. The roster here is deliberately EMPTY, so nothing the per-member
    `team_member_delete` path does can make this test pass.

    Both cache keys `_cache_team_object` writes are asserted in the same delete: the id key feeds
    `get_team_object` and the alias key feeds the JWT `team_alias_jwt_field` path, so either one
    surviving keeps the deleted team resolvable for auth until its TTL expires.
    """
    from litellm.proxy._types import DeleteTeamRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    doomed_team = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    cache_state_when_rows_deleted = {}

    async def record_cache_state_then_delete(*args, **kwargs):
        cache_state_when_rows_deleted["doomed_still_cached"] = (
            fresh_cache.get_cache(key=AuthObject.team("team-doomed")) is not None
        )
        return 1

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=doomed_team)
    mock_prisma_client.delete_data = AsyncMock(return_value={"deleted_keys": 0})
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])

    mock_execute_raw = AsyncMock()
    mock_prisma_client.db.execute_raw = mock_execute_raw
    mock_membership_delete_many = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = mock_membership_delete_many
    mock_prisma_client.db.litellm_teamtable.delete_many = AsyncMock(side_effect=record_cache_state_then_delete)

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)

    # The locked delete-and-sweep transaction /team/member_add serializes against, kept
    # separate from mock_tx above (the BYOK-model-cleanup transaction, unrelated to this lock).
    _wire_team_delete_tx(mock_prisma_client, locked_teams=(doomed_team,))
    mock_lock_tx = mock_prisma_client.tx.return_value.__aenter__.return_value

    fresh_cache = UserApiKeyCache()
    for cached_team_id, cached_alias in (
        ("team-doomed", "doomed-team"),
        ("team-kept", "kept-team"),
    ):
        cached_obj = LiteLLM_TeamTableCachedObj(team_id=cached_team_id, team_alias=cached_alias)
        fresh_cache.set_cache(key=AuthObject.team(cached_team_id), value=cached_obj)
        fresh_cache.set_cache(key=AuthObject.team_alias(cached_alias), value=cached_obj)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", fresh_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_team(
        data=DeleteTeamRequest(team_ids=["team-doomed"]),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user",
            api_key="sk-admin",
            user_role=LitellmUserRoles.PROXY_ADMIN.value,
        ),
        litellm_changed_by="admin-user",
    )

    assert mock_execute_raw.await_args_list == [], (
        "no sweep runs outside the lock: one there strips a member a concurrent roster write added "
        "after the caller read the team, before the locked sweep can report them"
    )

    # one pass for the membership rows, under the lock alongside the delete
    assert mock_membership_delete_many.await_args_list == [call(where={"team_id": {"in": ("team-doomed",)}})]

    assert mock_lock_tx.query_raw.await_args_list == [
        call(TEAM_ADVISORY_LOCK_SQL, "team-doomed"),
        call(_LOCK_DELETED_TEAM_MEMBERS_SQL, ["team-doomed"]),
    ], (
        "the advisory lock must be acquired before the team row is deleted, and the user sweep "
        "runs under it (the same lock member_add takes) so a member_add that wrote its "
        "reference just before losing the lock is still reaped"
    )
    assert mock_lock_tx.execute_raw.await_args_list == [call(_STRIP_DELETED_TEAMS_FROM_USERS_SQL, ["team-doomed"])]

    assert fresh_cache.get_cache(key=AuthObject.team("team-doomed")) is None
    assert fresh_cache.get_cache(key=AuthObject.team_alias("doomed-team")) is None
    assert fresh_cache.get_cache(key=AuthObject.team("team-kept")) is not None
    assert fresh_cache.get_cache(key=AuthObject.team_alias("kept-team")) is not None

    # Eviction must run AFTER the rows are gone: both writers of these keys hydrate from the db,
    # so evicting first lets a concurrent auth lookup re-cache the still-present team.
    assert cache_state_when_rows_deleted["doomed_still_cached"] is True


def test_delete_team_request_collapses_repeated_ids_in_order():
    """`[T, T, U]` deletes T once and U once: one tombstone, one audit row and one eviction per team."""
    from litellm.proxy._types import DeleteTeamRequest

    assert DeleteTeamRequest(team_ids=["team-a", "team-b", "team-a", "team-b", "team-c"]).team_ids == [
        "team-a",
        "team-b",
        "team-c",
    ]


@pytest.mark.asyncio
async def test_delete_team_evicts_member_caches_with_one_transaction(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    Regression pin for LIT-8533: `delete_team` used to fan out one
    `_team_member_delete` per roster entry via `asyncio.gather`, and each opened
    its own `prisma_client.tx()` and queued on the team's advisory lock, so a
    team larger than the Prisma pool exhausted it and the late transactions died
    on P2028. Every member-side db effect is already covered by the key delete
    and the locked sweep, so the only work left is evicting each member's cache
    entries, which needs no transaction at all.
    """
    from litellm.proxy._types import DeleteTeamRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    member_user_ids = tuple(f"member-{i}" for i in range(3))
    team = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[Member(user_id=user_id, role="user") for user_id in member_user_ids]
        + [
            Member(user_id=None, user_email="invitee@example.com", role="user"),
            Member(user_id=None, user_email="Second.Invitee@Example.com", role="user"),
        ],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_prisma_client.delete_data = AsyncMock(return_value={"deleted_keys": 0})
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_prisma_client.db.execute_raw = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[
            LiteLLM_UserTable(user_id="invited-user", user_email="invitee@example.com"),
            LiteLLM_UserTable(user_id="second-invited-user", user_email="second.invitee@example.com"),
        ]
    )

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client, locked_teams=(team,))

    fresh_cache = UserApiKeyCache()
    for user_id in member_user_ids:
        fresh_cache.set_cache(key=AuthObject.user(user_id), value=UserAPIKeyAuth(user_id=user_id))
    fresh_cache.set_cache(key=AuthObject.user("invited-user"), value=UserAPIKeyAuth(user_id="invited-user"))
    fresh_cache.set_cache(
        key=AuthObject.user("second-invited-user"), value=UserAPIKeyAuth(user_id="second-invited-user")
    )
    fresh_cache.set_cache(key=AuthObject.user("bystander-user"), value=UserAPIKeyAuth(user_id="bystander-user"))

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", fresh_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_team(
        data=DeleteTeamRequest(team_ids=["team-doomed"]),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user",
            api_key="sk-admin",
            user_role=LitellmUserRoles.PROXY_ADMIN.value,
        ),
        litellm_changed_by="admin-user",
    )

    assert mock_prisma_client.tx.call_count == 1, (
        f"delete_team must run a single locked transaction for the whole delete, not one per member; "
        f"prisma_client.tx() was entered {mock_prisma_client.tx.call_count} times for "
        f"{len(member_user_ids)} members"
    )
    for user_id in member_user_ids:
        assert fresh_cache.get_cache(key=AuthObject.user(user_id)) is None, (
            f"member {user_id}'s cached user object survived the team delete"
        )
    for user_id in ("invited-user", "second-invited-user"):
        assert fresh_cache.get_cache(key=AuthObject.user(user_id)) is None, (
            f"the email-only roster entry resolving to {user_id} must have its cached user object evicted too"
        )
    assert fresh_cache.get_cache(key=AuthObject.user("bystander-user")) is not None
    assert mock_prisma_client.db.litellm_usertable.find_many.await_count == 1, (
        "email-only roster entries must resolve in one lookup, not one query per email"
    )


@pytest.mark.asyncio
async def test_delete_validated_team_rows_records_the_roster_the_lock_read_and_writes_its_users_before_commit(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    A roster write that lands between the caller's read of the team and the locked delete adds
    a member the caller never saw, and a user row can reference the team without a roster entry.
    The deleted-team record and the caller's write, which runs on the delete's transaction before
    it commits, both take the roster read under the lock, so they name the late member and not the
    stray user, while both lose their cached user object.
    """
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    read_by_caller = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[Member(user_id="member-1", role="user")],
        metadata={},
        model_max_budget={},
        model_spend={},
    )
    read_under_lock = read_by_caller.model_copy(
        update={
            "members_with_roles": [
                Member(user_id="member-1", role="user"),
                Member(user_id="late-member", role="user"),
            ]
        }
    )

    mock_prisma_client = AsyncMock()
    mock_prisma_client.delete_data = AsyncMock(return_value={"deleted_keys": 0})
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_prisma_client.db.execute_raw = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    tx = _wire_team_delete_tx(mock_prisma_client, locked_teams=(read_under_lock,))
    tx.query_raw = AsyncMock(
        side_effect=[
            [],
            [
                {"user_id": "member-1", "teams": ["team-kept", "team-doomed"]},
                {"user_id": "late-member", "teams": ["team-doomed"]},
                {"user_id": "stray-user", "teams": ["team-doomed"]},
            ],
        ]
    )

    fresh_cache = UserApiKeyCache()
    for user_id in ("member-1", "late-member", "stray-user", "bystander-user"):
        fresh_cache.set_cache(key=AuthObject.user(user_id), value=UserAPIKeyAuth(user_id=user_id))

    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", fresh_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    async def write_before_commit(_tx: object, _user_ids: tuple[str, ...]) -> None:
        mock_prisma_client.tx.return_value.__aexit__.assert_not_awaited()

    before_commit = AsyncMock(side_effect=write_before_commit)

    deleted = await delete_validated_team_rows(
        teams=(read_by_caller,),
        prisma_client=mock_prisma_client,
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user",
            api_key="sk-admin",
            user_role=LitellmUserRoles.PROXY_ADMIN.value,
        ),
        litellm_changed_by="admin-user",
        before_commit=before_commit,
    )

    assert deleted == DeletedTeams(team_ids=("team-doomed",))
    before_commit.assert_awaited_once_with(tx, ("member-1", "late-member"))
    (written,) = mock_prisma_client.db.litellm_deletedteamtable.create_many.await_args_list
    (record,) = written.kwargs["data"]
    assert [member["user_id"] for member in json.loads(record["members_with_roles"])] == ["member-1", "late-member"]
    for user_id in ("member-1", "late-member", "stray-user"):
        assert fresh_cache.get_cache(key=AuthObject.user(user_id)) is None, user_id
    assert fresh_cache.get_cache(key=AuthObject.user("bystander-user")) is not None


@pytest.mark.asyncio
async def test_delete_validated_team_rows_deletes_only_the_keys_its_rostered_members_hold_on_the_team(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    The SCIM group delete removes the team the way a SCIM member removal removes each member:
    the keys rostered members hold on the team are tombstoned and deleted, and a key with no
    user or held by someone off the roster stays.
    """
    team = LiteLLM_TeamTable(
        team_id="team-doomed",
        members_with_roles=[Member(user_id="member-1", role="user")],
        metadata={},
        model_max_budget={},
        model_spend={},
    )
    team_keys = tuple(
        LiteLLM_VerificationToken(token=token, team_id="team-doomed", user_id=user_id)
        for token, user_id in (("hashed-member", "member-1"), ("hashed-service-account", None), ("hashed-outsider", "admin-made"))
    )
    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()
    mock_access_group_tx_cm = MagicMock()
    mock_access_group_tx_cm.__aenter__ = AsyncMock(return_value=AsyncMock())
    mock_access_group_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_access_group_tx_cm)
    tx = _wire_team_delete_tx(mock_prisma_client, locked_teams=(team,), team_keys=team_keys)
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_validated_team_rows(
        teams=(team,),
        prisma_client=mock_prisma_client,
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="hashed-scim-token"),
        litellm_changed_by=None,
    )

    (tombstones,) = tx.litellm_deletedverificationtoken.create_many.await_args_list
    assert [record["token"] for record in tombstones.kwargs["data"]] == ["hashed-member"]
    (deleted_keys,) = tx.litellm_verificationtoken.delete_many.await_args_list
    assert deleted_keys.kwargs["where"] == {"token": {"in": ["hashed-member"]}}


@pytest.mark.asyncio
async def test_delete_validated_team_rows_drops_the_committed_spend_of_the_teams_it_deleted(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

    spend: Final = FakeSpendCounters(
        redis=None, memory={"spend:committed:team:team-doomed": 7.0, "spend:committed:team:team-kept": 3.0}
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", spend.store())
    team = LiteLLM_TeamTable(team_id="team-doomed", members_with_roles=[], metadata={}, model_max_budget={}, model_spend={})
    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()
    mock_access_group_tx_cm = MagicMock()
    mock_access_group_tx_cm.__aenter__ = AsyncMock(return_value=AsyncMock())
    mock_access_group_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_access_group_tx_cm)
    _wire_team_delete_tx(mock_prisma_client, locked_teams=(team,), team_keys=())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_validated_team_rows(
        teams=(team,),
        prisma_client=mock_prisma_client,
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="hashed-admin"),
        litellm_changed_by=None,
    )

    assert spend.memory == {"spend:committed:team:team-kept": 3.0}


@pytest.mark.asyncio
async def test_delete_validated_teams_writes_the_deleted_audit_row_only_for_a_team_still_there_under_the_lock(
    monkeypatch: pytest.MonkeyPatch,
):
    """Two deletes racing on one team both read it before the lock, and only the one that still
    finds it under the lock deletes it, so only that one writes its deleted audit row."""
    audit_logger = _wire_audit_log_callback(monkeypatch)
    teams = tuple(
        LiteLLM_TeamTable(team_id=team_id, metadata={}, model_max_budget={}, model_spend={})
        for team_id in ("team-raced", "team-kept-for-us")
    )
    mock_prisma = AsyncMock()
    mock_prisma.delete_data = AsyncMock(return_value={"deleted_keys": 0})
    mock_prisma.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_auditlog.create = AsyncMock()
    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma, present_team_ids={"team-kept-for-us"})
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_validated_teams(
        teams=teams,
        prisma_client=mock_prisma,
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1", api_key="sk-a"),
        litellm_changed_by=None,
    )
    await _settle_audit_log_tasks()

    assert [
        (p["object_id"], p["action"])
        for p in audit_logger.payloads
        if p["table_name"] == LitellmTableNames.TEAM_TABLE_NAME
    ] == [("team-kept-for-us", "deleted")]


@pytest.mark.asyncio
async def test_delete_validated_teams_records_and_reports_only_the_teams_still_there_under_the_lock(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    A concurrent delete that removed one of the teams while this one waited on the lock
    already wrote that team's deleted-team record, so this delete writes records only for
    the teams it still finds under the lock and reports only those as deleted.
    """
    teams = tuple(
        LiteLLM_TeamTable(
            team_id=team_id,
            team_alias=team_id,
            members_with_roles=[],
            metadata={},
            model_max_budget={},
            model_spend={},
        )
        for team_id in ("team-raced", "team-kept-for-us")
    )
    mock_prisma_client = AsyncMock()
    mock_prisma_client.delete_data = AsyncMock(return_value={"deleted_keys": 0})
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_prisma_client.db.execute_raw = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()
    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client, present_team_ids={"team-kept-for-us"})
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    deleted = await delete_validated_teams(
        teams=teams,
        prisma_client=mock_prisma_client,
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user",
            api_key="sk-admin",
            user_role=LitellmUserRoles.PROXY_ADMIN.value,
        ),
        litellm_changed_by=None,
    )

    assert deleted.team_ids == ("team-kept-for-us",)
    (written,) = mock_prisma_client.db.litellm_deletedteamtable.create_many.await_args_list
    assert [record["team_id"] for record in written.kwargs["data"]] == ["team-kept-for-us"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_delete_team_evicts_the_auth_cache_of_the_keys_it_deletes(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    A virtual key scoped to the team is deleted from the db with the team, but auth resolves a
    cached key object without re-reading the team, so leaving the cache entry behind lets that key
    keep buying access until its TTL expires. Verified live: without this eviction the same key
    still returns HTTP 200 on /v1/chat/completions right after /team/delete.
    """
    from litellm.proxy._types import DeleteTeamRequest, LiteLLM_VerificationToken
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    team = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[],
        metadata={},
        model_max_budget={},
        model_spend={},
    )
    team_key = LiteLLM_VerificationToken(token="hashed-doomed-key", team_id="team-doomed")

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_prisma_client.delete_data = AsyncMock(return_value={"deleted_teams": ["team-doomed"]})
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[team_key])
    mock_prisma_client.db.execute_raw = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client)

    fresh_cache = UserApiKeyCache()
    fresh_cache.set_cache(
        key=AuthObject.virtual_key("hashed-doomed-key"),
        value=UserAPIKeyAuth(token="hashed-doomed-key", team_id="team-doomed"),
    )
    fresh_cache.set_cache(
        key=AuthObject.virtual_key("hashed-unrelated-key"), value=UserAPIKeyAuth(token="hashed-unrelated-key")
    )

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", fresh_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_team(
        data=DeleteTeamRequest(team_ids=["team-doomed"]),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user",
            api_key="sk-admin",
            user_role=LitellmUserRoles.PROXY_ADMIN.value,
        ),
        litellm_changed_by="admin-user",
    )

    assert fresh_cache.get_cache(key=AuthObject.virtual_key("hashed-doomed-key")) is None
    # a key that had nothing to do with the deleted team must survive
    assert fresh_cache.get_cache(key=AuthObject.virtual_key("hashed-unrelated-key")) is not None


@pytest.mark.asyncio
async def test_delete_team_failing_locked_sweep_rolls_back_the_delete_and_leaves_the_cache_alone(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    The team delete and its post-delete reconcile sweep run inside one transaction, under the
    team's advisory lock, so a sweep failure rolls the delete back with it rather than leaving
    the row gone with the sweep half done. Cache eviction only runs after that transaction
    commits, so a failure here must leave the team exactly as it was: still in the db, and
    still cached. Evicting a cache entry for a delete that never actually committed would be
    the same class of bug this PR exists to fix, just on the other side of the transaction.
    """
    from litellm.proxy._types import DeleteTeamRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    team = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_prisma_client.delete_data = AsyncMock(return_value={"deleted_teams": ["team-doomed"]})
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()
    mock_prisma_client.db.execute_raw = AsyncMock()

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client)
    # the advisory lock is taken, then the locked post-delete user sweep blows up
    mock_prisma_client.tx.return_value.__aenter__.return_value.query_raw = AsyncMock(
        side_effect=[[], ConnectionError("db went away")]
    )

    fresh_cache = UserApiKeyCache()
    cached_obj = LiteLLM_TeamTableCachedObj(team_id="team-doomed", team_alias="doomed-team")
    fresh_cache.set_cache(key=AuthObject.team("team-doomed"), value=cached_obj)
    fresh_cache.set_cache(key=AuthObject.team_alias("doomed-team"), value=cached_obj)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", fresh_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    with pytest.raises(ConnectionError):
        await delete_team(
            data=DeleteTeamRequest(team_ids=["team-doomed"]),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                user_id="admin-user",
                api_key="sk-admin",
                user_role=LitellmUserRoles.PROXY_ADMIN.value,
            ),
            litellm_changed_by="admin-user",
        )

    # the transaction that deletes the row and runs the locked sweep never committed, so
    # cache eviction (which only runs after that commit) must never have been reached
    assert fresh_cache.get_cache(key=AuthObject.team("team-doomed")) is not None
    assert fresh_cache.get_cache(key=AuthObject.team_alias("doomed-team")) is not None


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_delete_team_broadcasts_cache_invalidation_to_other_workers(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    Evicting locally only reaches the worker that handled the delete. Without the broadcast, every
    other worker keeps serving the deleted team, and the deleted team's keys, out of its own
    in-memory cache until the TTL, so both stay usable for auth cluster-wide.
    """
    from litellm.proxy._types import DeleteTeamRequest, LiteLLM_VerificationToken
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    team = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_prisma_client.delete_data = AsyncMock(return_value={"deleted_teams": ["team-doomed"]})
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(
        return_value=[LiteLLM_VerificationToken(token="hashed-doomed-key", team_id="team-doomed")]
    )
    mock_prisma_client.db.execute_raw = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client, locked_teams=(team,))

    cache: Final = UserApiKeyCache()
    peer_cache: Final = UserApiKeyCache()
    expected_objects: Final = (
        AuthObject.virtual_key("hashed-doomed-key"),
        AuthObject.customer_app_key_resource("hashed-doomed-key"),
        AuthObject.team("team-doomed"),
        AuthObject.team_alias("doomed-team"),
        AuthObject.customer_app("team", "team-doomed"),
    )
    unrelated: Final = AuthObject.customer_app("team", "team-other")
    for worker_cache in (cache, peer_cache):
        for obj in (*expected_objects, unrelated):
            worker_cache.set_cache(key=obj, value="cached")
    invalidation, fake = channel(Worker(peer_cache))
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_config.cache_invalidation", invalidation)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_team(
        data=DeleteTeamRequest(team_ids=["team-doomed"]),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user",
            api_key="sk-admin",
            user_role=LitellmUserRoles.PROXY_ADMIN.value,
        ),
        litellm_changed_by="admin-user",
    )

    assert [cache_key for cache_key, _, _ in fake.published] == [obj.key for obj in expected_objects]
    for worker_cache in (cache, peer_cache):
        assert tuple(worker_cache.get_cache(key=obj) for obj in expected_objects) == (None,) * len(expected_objects)
        assert worker_cache.get_cache(key=unrelated) == "cached"


@pytest.mark.asyncio
async def test_deleting_a_500_member_team_reaches_every_member_cache_on_other_workers(
    monkeypatch: pytest.MonkeyPatch,
):
    from itertools import chain

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.team_endpoints import _evict_deleted_team_member_cache

    invalidation, fake = channel()
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_config.cache_invalidation", invalidation)
    members: Final = tuple(f"member-{index:03d}" for index in range(500))

    await _evict_deleted_team_member_cache(
        team_id="team-large", member_user_ids=members, user_api_key_cache=UserApiKeyCache()
    )

    expected: Final = frozenset(
        chain.from_iterable(
            (
                AuthObject.user(member).key,
                AuthObject.team_membership(team_id="team-large", user_id=member).key,
                AuthObject.team_membership_reservation(user_id=member, team_id="team-large").key,
            )
            for member in members
        )
    )
    assert expected - frozenset(cache_key for cache_key, _, _ in fake.published) == frozenset()


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_delete_team_survives_a_failing_cache_backend(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
):
    """
    Cache eviction runs after the reference sweep has already committed, so a cache backend that
    is unreachable must not abort the delete. If it did, `/team/delete` would fail with the team
    row still present but its user references and membership rows already gone.
    """
    from litellm.proxy._types import DeleteTeamRequest, LiteLLM_VerificationToken
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    team = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_delete_data = AsyncMock(return_value={"deleted_teams": ["team-doomed"]})
    mock_prisma_client.delete_data = mock_delete_data
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = AsyncMock()
    # a key to evict: its eviction runs after the key rows are already deleted, so it must not
    # raise either
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(
        return_value=[LiteLLM_VerificationToken(token="hashed-doomed-key", team_id="team-doomed")]
    )
    mock_prisma_client.db.execute_raw = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client)

    exploding_logging_obj = MagicMock()
    exploding_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock(
        side_effect=ConnectionError("redis is down")
    )

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", exploding_logging_obj)
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    result = await delete_team(
        data=DeleteTeamRequest(team_ids=["team-doomed"]),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user",
            api_key="sk-admin",
            user_role=LitellmUserRoles.PROXY_ADMIN.value,
        ),
        litellm_changed_by="admin-user",
    )

    assert result == {"deleted_teams": ["team-doomed"]}
    mock_prisma_client.db.litellm_teamtable.delete_many.assert_any_await(where={"team_id": {"in": ["team-doomed"]}})
    assert exploding_logging_obj.internal_usage_cache.dual_cache.async_delete_cache.await_count > 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("rust_auth_stores")
async def test_team_member_delete_persists_deleted_keys(monkeypatch):
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.key_management_endpoints import (
        LiteLLM_VerificationToken,
    )

    mock_prisma_client = AsyncMock()
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_id="admin-user",
        api_key="sk-admin",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )

    team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="test-team",
        members_with_roles=[
            Member(user_id="user-123", role="admin"),
        ],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    key1 = LiteLLM_VerificationToken(
        token="hashed-token-1",
        user_id="user-123",
        team_id="team-1",
        key_alias="test-key-1",
        spend=100.0,
        max_budget=1000.0,
        models=["gpt-4"],
        aliases={},
        config={},
        permissions={},
        metadata={},
        model_max_budget={},
    )

    key2 = LiteLLM_VerificationToken(
        token="hashed-token-2",
        user_id="user-123",
        team_id="team-1",
        key_alias="test-key-2",
        spend=50.0,
        max_budget=500.0,
        models=["gpt-3.5-turbo"],
        aliases={},
        config={},
        permissions={},
        metadata={},
        model_max_budget={},
    )

    mock_find_unique_team = AsyncMock(return_value=team)
    mock_prisma_client.db.litellm_teamtable.find_unique = mock_find_unique_team

    mock_find_many_user = AsyncMock(
        return_value=[
            MagicMock(
                user_id="user-123",
                teams=["team-1"],
                model_dump=lambda: {"user_id": "user-123", "teams": ["team-1"]},
            )
        ]
    )
    mock_prisma_client.db.litellm_usertable.find_many = mock_find_many_user

    mock_update_team = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.update = mock_update_team

    mock_update_user = AsyncMock()
    mock_prisma_client.db.litellm_usertable.update = mock_update_user

    mock_delete_membership = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = mock_delete_membership

    mock_find_many_keys = AsyncMock(return_value=[key1, key2])
    mock_prisma_client.db.litellm_verificationtoken.find_many = mock_find_many_keys

    mock_delete_keys = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.delete_many = mock_delete_keys

    mock_create_many_keys = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = (
        mock_create_many_keys
    )

    _wire_member_delete_tx(mock_prisma_client)

    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client",
        mock_prisma_client,
    )

    cache: Final = UserApiKeyCache()
    revoked_cache_keys: Final = (
        AuthObject.team("team-1"),
        AuthObject.team_alias("test-team"),
        AuthObject.user("user-123"),
        AuthObject.virtual_key("hashed-token-1"),
        AuthObject.virtual_key("hashed-token-2"),
        AuthObject.team_membership(user_id="user-123", team_id="team-1"),
        AuthObject.team_membership_reservation(user_id="user-123", team_id="team-1"),
    )
    for cache_key in (*revoked_cache_keys, AuthObject.virtual_key("unrelated-key")):
        cache.set_cache(key=cache_key, value={"retained": True})
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)

    data = TeamMemberDeleteRequest(team_id="team-1", user_id="user-123")

    result = await team_member_delete(
        data=data,
        user_api_key_dict=mock_user_api_key_dict,
    )

    mock_create_many_keys.assert_called_once()
    call_args = mock_create_many_keys.call_args
    assert "data" in call_args.kwargs
    records = call_args.kwargs["data"]
    assert len(records) == 2
    assert all(record["deleted_by"] == "admin-user" for record in records)
    assert all(record["team_id"] == "team-1" for record in records)
    assert all(record["user_id"] == "user-123" for record in records)
    mock_delete_keys.assert_called_once()
    assert result.members_with_roles == []
    assert all(cache.get_cache(key=cache_key) is None for cache_key in revoked_cache_keys)
    assert cache.get_cache(key=AuthObject.virtual_key("unrelated-key")) == {"retained": True}


def _seed_jwt_mapping_cache(cache, mapping_rows):
    cache_keys = tuple(
        AuthObject.jwt_key_mapping(row.jwt_claim_name, row.jwt_claim_value, row.jwt_issuer) for row in mapping_rows
    )
    for cache_key, row in zip(cache_keys, mapping_rows):
        cache.set_cache(key=cache_key, value=row.token)
    return cache_keys


@pytest.mark.asyncio
async def test_team_member_delete_evicts_jwt_key_mapping_cache_of_the_keys_it_deletes(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    """The member's team keys are deleted in bulk here, not through /key/delete, so the
    jwt_key_mapping cache entries pointing at them must be evicted here too, or every JWT call
    from that identity resolves the deleted token hash and 401s until the mapping TTL expires.
    The FK cascade drops the mapping rows with the key rows, so the cache keys have to be read
    before the delete (LIT-5387)."""
    from litellm.proxy._types import TeamMemberDeleteRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.key_management_endpoints import LiteLLM_VerificationToken

    doomed_rows: Final = (
        JWTMappingRow("hashed-token-1", "sub", "user-123"),
        JWTMappingRow("hashed-token-1", "sub", "user-123", "https://issuer.example"),
    )
    kept_row: Final = JWTMappingRow("hashed-other-key", "sub", "user-999")
    jwt_table: Final = CascadingJWTMappingTable(rust_auth_stores.jwt_key_mapping, [*doomed_rows, kept_row])

    team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="test-team",
        members_with_roles=[Member(user_id="user-123", role="admin")],
        metadata={},
        model_max_budget={},
        model_spend={},
    )
    key1 = LiteLLM_VerificationToken(token="hashed-token-1", user_id="user-123", team_id="team-1")

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=[MagicMock(user_id="user-123", teams=["team-1"])]
    )
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[key1])

    async def cascading_delete_many(where):
        jwt_table.cascade(("hashed-token-1",))

    mock_prisma_client.db.litellm_verificationtoken.delete_many = AsyncMock(side_effect=cascading_delete_many)
    mock_prisma_client.db.litellm_jwtkeymapping = jwt_table
    _wire_member_delete_tx(mock_prisma_client)

    cache: Final = UserApiKeyCache()
    doomed_cache_keys: Final = _seed_jwt_mapping_cache(cache, doomed_rows)
    (kept_cache_key,) = _seed_jwt_mapping_cache(cache, (kept_row,))

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)

    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id="team-1", user_id="user-123"),
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user", api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN.value
        ),
    )

    assert all(cache.get_cache(key=cache_key) is None for cache_key in doomed_cache_keys)
    assert cache.get_cache(key=kept_cache_key) == "hashed-other-key"
    assert jwt_table.rows == (kept_row,)


@pytest.mark.asyncio
async def test_delete_team_evicts_jwt_key_mapping_cache_of_the_keys_it_deletes(
    monkeypatch,
    disable_audit_logging_for_mocked_team,
    rust_auth_stores: RustAuthStores,
):
    """Same contract as /team/member_delete for the bulk key delete in /team/delete: the
    jwt_key_mapping cache entries of the team's keys, issuer-scoped ones included, are gone
    after the delete while entries pointing at other keys survive (LIT-5387)."""
    from litellm.proxy._types import DeleteTeamRequest, LiteLLM_VerificationToken
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    doomed_rows: Final = (
        JWTMappingRow("hashed-doomed-key", "sub", "svc-account"),
        JWTMappingRow("hashed-doomed-key", "sub", "svc-account", "https://issuer.example"),
    )
    kept_row: Final = JWTMappingRow("hashed-unrelated-key", "sub", "svc-account", "https://other-issuer.example")
    jwt_table: Final = CascadingJWTMappingTable(rust_auth_stores.jwt_key_mapping, [*doomed_rows, kept_row])

    team = LiteLLM_TeamTable(
        team_id="team-doomed",
        team_alias="doomed-team",
        members_with_roles=[],
        metadata={},
        model_max_budget={},
        model_spend={},
    )

    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)

    async def cascading_delete_data(team_id_list, table_name):
        jwt_table.cascade(("hashed-doomed-key",))
        return {"deleted_keys": 1}

    mock_prisma_client.delete_data = AsyncMock(side_effect=cascading_delete_data)
    mock_prisma_client.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma_client.db.litellm_deletedverificationtoken.create_many = AsyncMock()
    mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(
        return_value=[LiteLLM_VerificationToken(token="hashed-doomed-key", team_id="team-doomed")]
    )
    mock_prisma_client.db.litellm_jwtkeymapping = jwt_table
    mock_prisma_client.db.execute_raw = AsyncMock()
    mock_prisma_client.db.litellm_teammembership.delete_many = AsyncMock()

    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma_client)

    cache: Final = UserApiKeyCache()
    doomed_cache_keys: Final = _seed_jwt_mapping_cache(cache, doomed_rows)
    (kept_cache_key,) = _seed_jwt_mapping_cache(cache, (kept_row,))

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.create_audit_log_for_update", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_team(
        data=DeleteTeamRequest(team_ids=["team-doomed"]),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(
            user_id="admin-user", api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN.value
        ),
        litellm_changed_by="admin-user",
    )

    assert all(cache.get_cache(key=cache_key) is None for cache_key in doomed_cache_keys)
    assert cache.get_cache(key=kept_cache_key) == "hashed-unrelated-key"
    assert jwt_table.rows == (kept_row,)


@pytest.mark.asyncio
async def test_new_team_negative_max_budget():
    """
    Test that NewTeamRequest model allows negative max_budget values.
    Validation is done at API level, not model level.

    This prevents GET requests from breaking when they receive data with negative budgets.
    """
    from litellm.proxy._types import NewTeamRequest

    # Should not raise any errors at model level
    request = NewTeamRequest(team_alias="test-team", max_budget=-7.0)
    assert request.max_budget == -7.0


@pytest.mark.asyncio
async def test_new_team_negative_team_member_budget():
    """
    Test that NewTeamRequest model allows negative team_member_budget values.
    Validation is done at API level, not model level.
    """
    from litellm.proxy._types import NewTeamRequest

    # Should not raise any errors at model level
    request = NewTeamRequest(team_alias="test-team", team_member_budget=-10.0)
    assert request.team_member_budget == -10.0


@pytest.mark.asyncio
async def test_update_team_negative_max_budget():
    """
    Test that UpdateTeamRequest model allows negative max_budget values.
    Validation is done at API level, not model level.
    """
    from litellm.proxy._types import UpdateTeamRequest

    # Should not raise any errors at model level
    request = UpdateTeamRequest(team_id="test-team-id", max_budget=-5.0)
    assert request.max_budget == -5.0


@pytest.mark.asyncio
async def test_update_team_negative_team_member_budget():
    """
    Test that UpdateTeamRequest model allows negative team_member_budget values.
    Validation is done at API level, not model level.
    """
    from litellm.proxy._types import UpdateTeamRequest

    # Should not raise any errors at model level
    request = UpdateTeamRequest(team_id="test-team-id", team_member_budget=-15.0)
    assert request.team_member_budget == -15.0


# Parametrized tests for soft_budget in create endpoint
@pytest.mark.parametrize(
    "soft_budget,max_budget,should_succeed,expected_soft_budget,expected_max_budget,error_message",
    [
        # Test 1: Soft budget only - success + soft budget set
        (50.0, None, True, 50.0, None, None),
        # Test 2: Soft budget with higher max budget, success with both set
        (50.0, 100.0, True, 50.0, 100.0, None),
        # Test 3: Soft budget with lower max budget, fail
        (
            100.0,
            50.0,
            False,
            None,
            None,
            "soft_budget (100.0) must be strictly lower than max_budget (50.0)",
        ),
        # Test 4: Soft budget equal to max budget, fail
        (
            100.0,
            100.0,
            False,
            None,
            None,
            "soft_budget (100.0) must be strictly lower than max_budget (100.0)",
        ),
    ],
)
@pytest.mark.asyncio
async def test_new_team_soft_budget_validation(
    soft_budget,
    max_budget,
    should_succeed,
    expected_soft_budget,
    expected_max_budget,
    error_message,
):
    """
    Test soft_budget validation in /team/new endpoint.

    Covers:
    - Soft budget only - success + soft budget set
    - Soft budget with higher max budget, success with both set
    - Soft budget with lower max budget, fail
    """
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, ProxyException, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Create admin user to bypass user budget checks
    admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin-user",
        models=[],
    )

    # Create team request with soft_budget and optionally max_budget
    team_request = NewTeamRequest(
        team_alias="test-soft-budget-team",
        soft_budget=soft_budget,
        max_budget=max_budget,
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        # Setup mocks
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_prisma.get_data = AsyncMock(return_value=None)
        mock_prisma.update_data = AsyncMock()

        # Mock user cache
        from litellm.proxy._types import LiteLLM_UserTable

        mock_user_obj = LiteLLM_UserTable(
            user_id="admin-user",
            max_budget=None,  # Admin has no budget limit
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)

        # Mock team creation
        mock_created_team = MagicMock()
        mock_created_team.team_id = "test-team-123"
        mock_created_team.team_alias = "test-soft-budget-team"
        mock_created_team.soft_budget = expected_soft_budget
        mock_created_team.max_budget = expected_max_budget
        mock_created_team.members_with_roles = []
        mock_created_team.metadata = None
        mock_created_team.default_team_member_models = None
        mock_created_team.model_dump.return_value = {
            "team_id": "test-team-123",
            "team_alias": "test-soft-budget-team",
            "soft_budget": expected_soft_budget,
            "max_budget": expected_max_budget,
            "members_with_roles": [],
        }
        mock_prisma.db.litellm_teamtable.create = AsyncMock(
            return_value=mock_created_team
        )
        _wire_team_create_tx(mock_prisma)
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_created_team
        )

        # Mock model table
        mock_prisma.db.litellm_modeltable = MagicMock()
        mock_prisma.db.litellm_modeltable.create = AsyncMock(
            return_value=MagicMock(id="model123")
        )

        # Mock user table operations
        mock_user = MagicMock()
        mock_user.user_id = "admin-user"
        mock_user.model_dump.return_value = {
            "user_id": "admin-user",
            "teams": ["test-team-123"],
        }
        mock_prisma.db.litellm_usertable = MagicMock()
        mock_prisma.db.litellm_usertable.upsert = AsyncMock(return_value=mock_user)
        mock_prisma.db.litellm_usertable.update_many = AsyncMock()
        mock_prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=mock_user)
        mock_prisma.db.litellm_usertable.update = AsyncMock(return_value=mock_user)

        # Mock team membership table
        mock_membership = MagicMock()
        mock_membership.model_dump.return_value = {
            "team_id": "test-team-123",
            "user_id": "admin-user",
            "budget_id": None,
        }
        mock_prisma.db.litellm_teammembership = MagicMock()
        mock_prisma.db.litellm_teammembership.upsert = AsyncMock(
            return_value=mock_membership
        )

        if should_succeed:
            # Should NOT raise an exception
            result = await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=admin_user,
            )

            # Verify the team was created successfully with correct values
            assert result is not None
            assert result["team_id"] == "test-team-123"
            if expected_soft_budget is not None:
                assert result["soft_budget"] == expected_soft_budget
            if expected_max_budget is not None:
                assert result["max_budget"] == expected_max_budget
        else:
            # Should raise ProxyException
            with pytest.raises(ProxyException) as exc_info:
                await new_team(
                    data=team_request,
                    http_request=dummy_request,
                    user_api_key_dict=admin_user,
                )

            # Verify exception details
            assert exc_info.value.code == "400"
            if error_message:
                assert error_message in str(exc_info.value.message)


# Parametrized tests for soft_budget in update endpoint
@pytest.mark.parametrize(
    "existing_soft_budget,existing_max_budget,update_soft_budget,update_max_budget,should_succeed,expected_soft_budget,expected_max_budget,error_message",
    [
        # Test 1: Soft budget only (no previous max_budget) - success with soft budget set
        (None, None, 50.0, None, True, 50.0, None, None),
        # Test 2: Soft budget with max budget - success if soft budget is strictly lower than max budget
        (None, None, 50.0, 100.0, True, 50.0, 100.0, None),
        # Test 3: Soft budget with max budget - fail if soft budget >= max budget
        (
            None,
            None,
            100.0,
            50.0,
            False,
            None,
            None,
            "soft_budget (100.0) must be strictly lower than max_budget (50.0)",
        ),
        # Test 4: Only max budget with existing soft_budget, success with max_budget strictly greater
        (50.0, None, None, 100.0, True, 50.0, 100.0, None),
        # Test 5: Only max budget with existing soft_budget, fail if max_budget <= soft_budget
        (
            50.0,
            None,
            None,
            50.0,
            False,
            None,
            None,
            "max_budget (50.0) must be strictly greater than soft_budget (50.0)",
        ),
        # Test 6: Update both soft_budget and max_budget - success if soft < max
        (30.0, 100.0, 40.0, 80.0, True, 40.0, 80.0, None),
        # Test 7: Update both soft_budget and max_budget - fail if soft >= max
        (
            30.0,
            100.0,
            80.0,
            40.0,
            False,
            None,
            None,
            "soft_budget (80.0) must be strictly lower than max_budget (40.0)",
        ),
    ],
)
@pytest.mark.asyncio
async def test_update_team_soft_budget_validation(
    existing_soft_budget,
    existing_max_budget,
    update_soft_budget,
    update_max_budget,
    should_succeed,
    expected_soft_budget,
    expected_max_budget,
    error_message,
    disable_audit_logging_for_mocked_team,
):
    """
    Test soft_budget validation in /team/update endpoint.

    Covers:
    - Soft budget only (no previous max_budget) - success with soft budget set
    - Soft budget with max budget - success if soft budget is strictly lower than max budget, fail otherwise
    - Only max budget with existing soft_budget, success with max_budget strictly greater, fail otherwise
    """
    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_UserTable,
        ProxyException,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Create admin user to bypass user budget checks
    admin_user = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin-user",
        models=[],
    )

    # Create update request
    update_request = UpdateTeamRequest(
        team_id="test-team-123",
        soft_budget=update_soft_budget,
        max_budget=update_max_budget,
    )

    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()
        ) as mock_audit,
    ):
        # Mock existing team with existing budgets
        mock_existing_team = MagicMock()
        mock_existing_team.team_id = "test-team-123"
        mock_existing_team.organization_id = None
        mock_existing_team.soft_budget = existing_soft_budget
        mock_existing_team.max_budget = existing_max_budget
        mock_existing_team.model_dump.return_value = {
            "team_id": "test-team-123",
            "organization_id": None,
            "soft_budget": existing_soft_budget,
            "max_budget": existing_max_budget,
        }
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )

        # Mock user cache
        mock_user_obj = LiteLLM_UserTable(
            user_id="admin-user",
            max_budget=None,  # Admin has no budget limit
        )
        mock_cache.async_get_cache = AsyncMock(return_value=mock_user_obj)

        # Mock updated team - preserve existing values if not being updated
        final_soft_budget = (
            update_soft_budget
            if update_soft_budget is not None
            else existing_soft_budget
        )
        final_max_budget = (
            update_max_budget if update_max_budget is not None else existing_max_budget
        )

        mock_updated_team = MagicMock()
        mock_updated_team.team_id = "test-team-123"
        mock_updated_team.organization_id = None
        mock_updated_team.soft_budget = final_soft_budget
        mock_updated_team.max_budget = final_max_budget
        mock_updated_team.model_dump.return_value = {
            "team_id": "test-team-123",
            "organization_id": None,
            "soft_budget": final_soft_budget,
            "max_budget": final_max_budget,
        }
        mock_prisma.db.litellm_teamtable.update = AsyncMock(
            return_value=mock_updated_team
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_set_cache = (
            AsyncMock()
        )  # Mock cache set for _cache_team_object

        if should_succeed:
            # Should NOT raise an exception
            result = await update_team(
                data=update_request,
                http_request=dummy_request,
                user_api_key_dict=admin_user,
            )

            # Verify the team was updated successfully with correct values
            assert result is not None
            assert result["data"].team_id == "test-team-123"
            # Verify soft_budget matches expected value (or final computed value if expected is None)
            if expected_soft_budget is not None:
                assert result["data"].soft_budget == expected_soft_budget
            else:
                assert result["data"].soft_budget == final_soft_budget
            # Verify max_budget matches expected value (or final computed value if expected is None)
            if expected_max_budget is not None:
                assert result["data"].max_budget == expected_max_budget
            else:
                assert result["data"].max_budget == final_max_budget
        else:
            # Should raise ProxyException
            with pytest.raises(ProxyException) as exc_info:
                await update_team(
                    data=update_request,
                    http_request=dummy_request,
                    user_api_key_dict=admin_user,
                )

            # Verify exception details
            assert exc_info.value.code == "400"
            if error_message:
                assert error_message in str(exc_info.value.message)


def _team_alert_row(existing_metadata: dict[str, object], existing_max_budget: float | None) -> MagicMock:
    row: Final = MagicMock()
    row.team_id = "test-team-123"
    row.organization_id = None
    row.soft_budget = None
    row.max_budget = existing_max_budget
    row.metadata = existing_metadata
    row.model_dump.return_value = {
        "team_id": "test-team-123",
        "organization_id": None,
        "soft_budget": None,
        "max_budget": existing_max_budget,
        "metadata": existing_metadata,
    }
    return row


async def _update_team_for_alert_validation(
    existing_metadata: dict[str, object], existing_max_budget: float | None, **update_fields: object
) -> Mapping[str, object]:
    from fastapi import Request

    from litellm.proxy._types import LiteLLM_UserTable, UpdateTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    existing_row: Final = _team_alert_row(existing_metadata, existing_max_budget)
    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()),
    ):
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_row)
        mock_prisma.db.litellm_teamtable.update = AsyncMock(return_value=existing_row)
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        _wire_team_metadata_statement(mock_prisma)
        mock_cache.async_get_cache = AsyncMock(
            return_value=LiteLLM_UserTable(user_id="admin-user", max_budget=None)
        )
        mock_cache.async_set_cache = AsyncMock()
        await update_team(
            data=UpdateTeamRequest(team_id="test-team-123", **update_fields),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user", models=[]
            ),
        )
        update: Final = mock_prisma.db.litellm_teamtable.update
        stored_metadata: Final = _metadata_after_team_write(update, mock_prisma.db.execute_raw, existing_metadata)
        written: Final = update.call_args.kwargs["data"]
        return written if stored_metadata is _ABSENT else {**written, "metadata": stored_metadata}


@pytest.mark.parametrize(
    "update_fields, existing_max_budget",
    [
        ({"metadata": {"max_budget_alert_emails": {"90": ["lead@co.com"]}}}, None),
        ({"metadata": {"max_budget_alert_emails": {"90": ["lead@co.com"]}}, "max_budget": 0}, 100.0),
        ({"metadata": {"max_budget_alert_emails": {"90": []}}}, 100.0),
        ({"metadata": {"max_budget_alert_emails": {"150": ["lead@co.com"]}}}, 100.0),
        ({"metadata": {"max_budget_alert_emails": ["lead@co.com"]}}, 100.0),
    ],
)
@pytest.mark.asyncio
async def test_update_team_rejects_new_budget_alert_config_that_could_never_send(
    update_fields: dict[str, object], existing_max_budget: float | None, disable_audit_logging_for_mocked_team: None
) -> None:
    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException) as exc_info:
        await _update_team_for_alert_validation({}, existing_max_budget, **update_fields)

    assert exc_info.value.code == "400"
    assert "max_budget_alert_emails" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_update_team_accepts_valid_budget_alert_config_against_the_stored_max_budget(
    disable_audit_logging_for_mocked_team: None,
) -> None:
    call: Final = await _update_team_for_alert_validation(
        {"cost_center": "eng"},
        100.0,
        metadata={"cost_center": "eng", "max_budget_alert_emails": {"50": ["a@co.com"], "90": "b@co.com"}},
    )

    assert call is not None


@pytest.mark.asyncio
async def test_update_team_leaves_stored_invalid_budget_alert_config_alone_on_unrelated_edits(
    disable_audit_logging_for_mocked_team: None,
) -> None:
    stored: Final = {"max_budget_alert_emails": {"150": []}, "cost_center": "eng"}

    call: Final = await _update_team_for_alert_validation(
        stored, None, metadata={**stored, "cost_center": "finance"}, team_alias="renamed"
    )

    assert call is not None


@pytest.mark.asyncio
async def test_update_team_can_clear_a_stored_budget_alert_config_even_when_it_is_invalid(
    disable_audit_logging_for_mocked_team: None,
) -> None:
    call: Final = await _update_team_for_alert_validation(
        {"max_budget_alert_emails": {"150": []}}, None, metadata={"cost_center": "eng"}
    )

    assert call is not None


STORED_ALERTS: Final = {"cost_center": "eng", "max_budget_alert_emails": {"90": ["lead@co.com"]}}


@pytest.mark.parametrize("update_fields", [{"max_budget": 0}, {"max_budget": None}])
@pytest.mark.asyncio
async def test_update_team_rejects_a_max_budget_change_that_would_silently_disable_stored_alerts(
    update_fields: dict[str, object], disable_audit_logging_for_mocked_team: None
) -> None:
    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException) as exc_info:
        await _update_team_for_alert_validation(STORED_ALERTS, 100.0, **update_fields)

    assert exc_info.value.code == "400"
    assert "max_budget_alert_emails" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_update_team_accepts_a_new_positive_max_budget_with_stored_alerts(
    disable_audit_logging_for_mocked_team: None,
) -> None:
    written: Final = await _update_team_for_alert_validation(STORED_ALERTS, 100.0, max_budget=250.0)

    assert written["max_budget"] == 250.0


@pytest.mark.asyncio
async def test_update_team_rejects_new_alerts_sent_with_an_explicit_null_max_budget_even_if_one_is_stored(
    disable_audit_logging_for_mocked_team: None,
) -> None:
    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException) as exc_info:
        await _update_team_for_alert_validation(
            {}, 100.0, max_budget=None, metadata={"max_budget_alert_emails": {"50": ["a@co.com"]}}
        )

    assert exc_info.value.code == "400"
    assert "max_budget_alert_emails" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_update_team_clears_alerts_together_with_the_max_budget(
    disable_audit_logging_for_mocked_team: None,
) -> None:
    written: Final = await _update_team_for_alert_validation(
        STORED_ALERTS, 100.0, max_budget=None, metadata={"cost_center": "eng"}
    )

    assert written["max_budget"] is None
    assert "max_budget_alert_emails" not in written["metadata"]
    assert written["metadata"]["cost_center"] == "eng"


@pytest.mark.asyncio
async def test_update_team_keeps_stored_invalid_alerts_through_unrelated_edits_that_leave_the_budget_alone(
    disable_audit_logging_for_mocked_team: None,
) -> None:
    stored: Final = {"max_budget_alert_emails": {"150": ["nobody"]}, "cost_center": "eng"}

    written: Final = await _update_team_for_alert_validation(
        stored, 100.0, max_budget=100.0, team_alias="renamed", metadata={**stored, "cost_center": "ops"}
    )

    assert written["metadata"]["max_budget_alert_emails"] == {"150": ["nobody"]}
    assert written["metadata"]["cost_center"] == "ops"


@pytest.mark.parametrize("recipient", ["", "   ", " , , "])
@pytest.mark.asyncio
async def test_update_team_rejects_empty_alert_recipients(
    recipient: str, disable_audit_logging_for_mocked_team: None
) -> None:
    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException) as exc_info:
        await _update_team_for_alert_validation(
            {}, 100.0, metadata={"max_budget_alert_emails": {"50": recipient}}
        )

    assert exc_info.value.code == "400"


@pytest.mark.parametrize(
    "max_budget, metadata",
    [
        (None, {"max_budget_alert_emails": {"90": ["lead@co.com"]}}),
        (100.0, {"max_budget_alert_emails": {"90": []}}),
        (100.0, {"max_budget_alert_emails": {"0": ["lead@co.com"]}}),
    ],
)
@pytest.mark.asyncio
async def test_new_team_rejects_budget_alert_config_that_could_never_send(
    max_budget: float | None, metadata: dict[str, object], mock_db_client: MagicMock, mock_admin_auth: UserAPIKeyAuth, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import Request

    import litellm
    from litellm.proxy._types import NewTeamRequest, ProxyException
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    monkeypatch.setattr(litellm, "default_team_params", None)
    monkeypatch.setattr(litellm, "default_team_settings", None)
    _wire_new_team_prisma(mock_db_client)
    with pytest.raises(ProxyException) as exc_info:
        await new_team(
            data=NewTeamRequest(team_alias="alerts", max_budget=max_budget, metadata=metadata),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    assert exc_info.value.code == "400"
    assert "max_budget_alert_emails" in str(exc_info.value.message)


@pytest.mark.parametrize("use_legacy_defaults", [False, True])
@pytest.mark.asyncio
async def test_new_team_percentage_alerts_use_inherited_budget(
    mock_db_client: MagicMock, mock_admin_auth: UserAPIKeyAuth, monkeypatch: pytest.MonkeyPatch, use_legacy_defaults: bool
) -> None:
    from fastapi import Request

    import litellm
    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    monkeypatch.setattr(litellm, "default_team_params", None if use_legacy_defaults else {"max_budget": 100.0})
    monkeypatch.setattr(litellm, "default_team_settings", [{"max_budget": 100.0}] if use_legacy_defaults else None)
    create: Final = _wire_new_team_prisma(mock_db_client)
    metadata: Final = {"max_budget_alert_emails": {"50": ["finance@example.com"]}}
    await new_team(
        data=NewTeamRequest(team_alias="inherited-alerts", metadata=metadata),
        http_request=MagicMock(spec=Request),
        user_api_key_dict=mock_admin_auth,
    )
    saved: Final = create.call_args.kwargs["data"]
    assert saved["max_budget"] == 100.0
    assert saved["metadata"]["max_budget_alert_emails"] == metadata["max_budget_alert_emails"]


@pytest.mark.asyncio
async def test_new_team_positive_budgets_accepted():
    """
    Test that NewTeamRequest accepts positive budget values.
    """
    from litellm.proxy._types import NewTeamRequest

    # Should not raise any errors
    request = NewTeamRequest(
        team_alias="test-team", max_budget=100.0, team_member_budget=50.0
    )
    assert request.max_budget == 100.0
    assert request.team_member_budget == 50.0


@pytest.mark.asyncio
async def test_new_team_with_router_settings(mock_db_client, mock_admin_auth):
    """
    Test that /team/new correctly handles router_settings by:
    1. Accepting router_settings as a dict parameter
    2. Serializing router_settings to JSON when saving to database
    3. Storing router_settings in the team record
    """
    # Configure mocked prisma client
    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.update_data = AsyncMock(return_value=MagicMock())
    mock_db_client.db = MagicMock()
    mock_db_client.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[
        SimpleNamespace(model_id="weighted-id", model_name="group", model_info={})
    ])

    # Mock model table creation
    mock_db_client.db.litellm_modeltable = MagicMock()
    mock_db_client.db.litellm_modeltable.create = AsyncMock(
        return_value=MagicMock(id="model123")
    )

    # Capture team table creation
    team_create_result = MagicMock(
        team_id="team-router-456",
    )
    team_create_result.model_dump.return_value = {
        "team_id": "team-router-456",
    }
    mock_team_create = AsyncMock(return_value=team_create_result)
    mock_team_count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.create = mock_team_create
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.count = mock_team_count
    mock_db_client.db.litellm_teamtable.update = AsyncMock(
        return_value=team_create_result
    )

    # Mock user table
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    # Test router_settings with sample data
    router_settings_data = {
        "weights": {"group": {"weighted-id": 1}},
        "routing_strategy": "usage-based",
        "num_retries": 3,
        "retry_policy": {"max_retries": 5},
    }

    # Build request with router_settings
    team_request = NewTeamRequest(
        team_alias="my-team-router",
        router_settings=router_settings_data,
    )

    dummy_request = MagicMock(spec=Request)

    # Execute the endpoint function
    await new_team(
        data=team_request,
        http_request=dummy_request,
        user_api_key_dict=mock_admin_auth,
    )

    # Verify team creation was called
    assert mock_team_create.call_count == 1
    created_team_kwargs = mock_team_create.call_args.kwargs
    team_data = created_team_kwargs["data"]

    # Verify router_settings is serialized to JSON string
    assert "router_settings" in team_data
    assert isinstance(team_data["router_settings"], str)

    # Verify router_settings can be deserialized and matches input
    deserialized_settings = json.loads(team_data["router_settings"])
    assert deserialized_settings == router_settings_data

    mock_team_create.reset_mock()
    team_request.router_settings = {"weights": {"group": {"unknown-id": 1}}}
    with pytest.raises(ProxyException, match="Unknown deployment ID"):
        await new_team(data=team_request, http_request=dummy_request, user_api_key_dict=mock_admin_auth)
    mock_team_create.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_team_daily_activity_member_with_permission_sees_all_spend(
    mock_db_client,
):
    """
    Test that non-admin team members with /team/daily/activity permission
    can see all team spend (no API key filtering), same as team admins.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        get_team_daily_activity,
    )

    # Create a non-admin user
    user_id = "test_user_with_perm_123"
    team_id = "test_team_789"
    user_api_key_dict = UserAPIKeyAuth(
        user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER
    )

    # Mock user info
    mock_user_info = LiteLLM_UserTable(
        user_id=user_id,
        teams=[team_id],
        max_budget=1000.0,
        spend=0.0,
        user_email="member@example.com",
        user_role="internal_user",
    )

    # Mock team with user as non-admin member AND /team/daily/activity permission
    mock_team_member = Member(user_id=user_id, role="user")
    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.team_id = team_id
    mock_team.team_alias = "Test Team"
    mock_team.members_with_roles = [mock_team_member]
    mock_team.team_member_permissions = ["/team/daily/activity"]
    mock_team.model_dump.return_value = {
        "team_id": team_id,
        "team_alias": "Test Team",
        "members_with_roles": [{"user_id": user_id, "role": "user"}],
        "team_member_permissions": ["/team/daily/activity"],
    }

    # Setup mocks
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[mock_team])

    # Mock get_user_object
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
        new_callable=AsyncMock,
    ) as mock_get_user_object:
        mock_get_user_object.return_value = mock_user_info

        # Mock get_daily_activity to capture the api_key parameter
        with patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_daily_activity",
            new_callable=AsyncMock,
        ) as mock_get_daily_activity:
            mock_get_daily_activity.return_value = MagicMock()

            # Call the endpoint
            await get_team_daily_activity(
                team_ids=team_id,
                start_date="2024-01-01",
                end_date="2024-01-02",
                model=None,
                api_key=None,
                page=1,
                page_size=10,
                exclude_team_ids=None,
                user_api_key_dict=user_api_key_dict,
            )

            # Verify get_daily_activity was called WITHOUT API key filtering
            mock_get_daily_activity.assert_called_once()
            call_kwargs = mock_get_daily_activity.call_args[1]
            assert call_kwargs["api_key"] is None
            assert call_kwargs["entity_id"] == [team_id]

            # Verify user's API keys were NOT fetched
            if (
                hasattr(mock_db_client.db.litellm_verificationtoken, "find_many")
                and mock_db_client.db.litellm_verificationtoken.find_many.called
            ):
                pytest.fail("API keys should not be fetched for members with /team/daily/activity permission")


@pytest.mark.asyncio
async def test_get_team_daily_activity_member_without_permission_filters_by_keys(
    mock_db_client,
):
    """
    Test that non-admin team members WITHOUT /team/daily/activity permission
    still have their results filtered by their own API keys.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        get_team_daily_activity,
    )

    # Create a non-admin user
    user_id = "test_user_no_perm_123"
    team_id = "test_team_789"
    user_api_key_dict = UserAPIKeyAuth(
        user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER
    )

    # Mock user info
    mock_user_info = LiteLLM_UserTable(
        user_id=user_id,
        teams=[team_id],
        max_budget=1000.0,
        spend=0.0,
        user_email="member@example.com",
        user_role="internal_user",
    )

    # Mock team with user as non-admin member and NO usage permission
    mock_team_member = Member(user_id=user_id, role="user")
    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.team_id = team_id
    mock_team.team_alias = "Test Team"
    mock_team.members_with_roles = [mock_team_member]
    mock_team.team_member_permissions = ["/key/info"]
    mock_team.model_dump.return_value = {
        "team_id": team_id,
        "team_alias": "Test Team",
        "members_with_roles": [{"user_id": user_id, "role": "user"}],
        "team_member_permissions": ["/key/info"],
    }

    # Mock user's API keys
    user_api_key_1 = MagicMock()
    user_api_key_1.token = "user_key_abc"
    user_api_key_2 = MagicMock()
    user_api_key_2.token = "user_key_def"

    # Setup mocks
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[mock_team])
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(
        return_value=[user_api_key_1, user_api_key_2]
    )

    # Mock get_user_object
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
        new_callable=AsyncMock,
    ) as mock_get_user_object:
        mock_get_user_object.return_value = mock_user_info

        # Mock get_daily_activity to capture the api_key parameter
        with patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_daily_activity",
            new_callable=AsyncMock,
        ) as mock_get_daily_activity:
            mock_get_daily_activity.return_value = MagicMock()

            # Call the endpoint
            await get_team_daily_activity(
                team_ids=team_id,
                start_date="2024-01-01",
                end_date="2024-01-02",
                model=None,
                api_key=None,
                page=1,
                page_size=10,
                exclude_team_ids=None,
                user_api_key_dict=user_api_key_dict,
            )

            # Verify get_daily_activity was called WITH API key filtering
            mock_get_daily_activity.assert_called_once()
            call_kwargs = mock_get_daily_activity.call_args[1]
            assert call_kwargs["api_key"] == ["user_key_abc", "user_key_def"]
            assert call_kwargs["entity_id"] == [team_id]

            # Verify user's API keys were fetched
            mock_db_client.db.litellm_verificationtoken.find_many.assert_called_once()


@pytest.mark.asyncio
async def test_update_team_with_router_settings(
    mock_db_client,
    mock_admin_auth,
    disable_audit_logging_for_mocked_team,
):
    """
    Test that /team/update correctly handles router_settings by:
    1. Accepting router_settings as a dict parameter
    2. Serializing router_settings to JSON when updating database
    3. Updating router_settings in the team record
    """
    # Configure mocked prisma client
    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.db = MagicMock()
    mock_db_client.db.litellm_proxymodeltable.find_many = AsyncMock(return_value=[
        SimpleNamespace(model_id="weighted-id", model_name="group", model_info={})
    ])

    # Mock existing team row
    existing_team_mock = MagicMock()
    existing_team_mock.team_id = "team-router-update-789"
    existing_team_mock.organization_id = None
    existing_team_mock.models = []
    existing_team_mock.members_with_roles = []
    existing_team_mock.model_dump.return_value = {
        "team_id": "team-router-update-789",
        "organization_id": None,
        "models": [],
        "members_with_roles": [],
    }

    # Mock team table find_unique and update
    updated_team_result = MagicMock(
        team_id="team-router-update-789",
    )
    updated_team_result.model_dump.return_value = {
        "team_id": "team-router-update-789",
    }
    mock_team_find_unique = AsyncMock(return_value=existing_team_mock)
    mock_team_update = AsyncMock(return_value=updated_team_result)
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.find_unique = mock_team_find_unique
    mock_db_client.db.litellm_teamtable.update = mock_team_update

    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    # Test router_settings with updated data
    router_settings_data = {
        "weights": {"group": {"weighted-id": 1}},
        "routing_strategy": "latency-based",
        "num_retries": 2,
    }

    # Build update request with router_settings
    team_update_request = UpdateTeamRequest(
        team_id="team-router-update-789",
        router_settings=router_settings_data,
    )

    dummy_request = MagicMock(spec=Request)

    # Execute the endpoint function
    await update_team(
        data=team_update_request,
        http_request=dummy_request,
        user_api_key_dict=mock_admin_auth,
    )

    # Verify team update was called
    assert mock_team_update.call_count == 1
    updated_team_kwargs = mock_team_update.call_args.kwargs
    team_data = updated_team_kwargs["data"]

    # Verify router_settings is serialized to JSON string
    assert "router_settings" in team_data
    assert isinstance(team_data["router_settings"], str)

    # Verify router_settings can be deserialized and matches input
    deserialized_settings = json.loads(team_data["router_settings"])
    assert deserialized_settings == router_settings_data

    mock_team_update.reset_mock()
    team_update_request.router_settings = {"weights": {"group": {"unknown-id": 1}}}
    with pytest.raises(ProxyException, match="Unknown deployment ID"):
        await update_team(data=team_update_request, http_request=dummy_request, user_api_key_dict=mock_admin_auth)
    mock_team_update.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_team_daily_activity_non_admin_filters_by_user_api_keys(
    mock_db_client,
):
    """
    Test that non-team-admin users only see their own spend (filtered by their API keys)
    when calling /team/daily/activity endpoint.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        get_team_daily_activity,
    )

    # Create a non-admin user
    user_id = "test_user_123"
    team_id = "test_team_456"
    user_api_key_dict = UserAPIKeyAuth(
        user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER
    )

    # Mock user info
    mock_user_info = LiteLLM_UserTable(
        user_id=user_id,
        teams=[team_id],
        max_budget=1000.0,
        spend=0.0,
        user_email="test@example.com",
        user_role="internal_user",
    )

    # Mock team with user as non-admin member
    mock_team_member = Member(user_id=user_id, role="user")
    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.team_id = team_id
    mock_team.team_alias = "Test Team"
    mock_team.members_with_roles = [mock_team_member]
    mock_team.model_dump.return_value = {
        "team_id": team_id,
        "team_alias": "Test Team",
        "members_with_roles": [{"user_id": user_id, "role": "user"}],
    }

    # Mock user's API keys
    user_api_key_1 = MagicMock()
    user_api_key_1.token = "user_key_1"
    user_api_key_2 = MagicMock()
    user_api_key_2.token = "user_key_2"

    # Setup mocks
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[mock_team])
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(
        return_value=[user_api_key_1, user_api_key_2]
    )

    # Mock get_user_object
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
        new_callable=AsyncMock,
    ) as mock_get_user_object:
        mock_get_user_object.return_value = mock_user_info

        # Mock get_daily_activity to capture the api_key parameter
        with patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_daily_activity",
            new_callable=AsyncMock,
        ) as mock_get_daily_activity:
            mock_get_daily_activity.return_value = MagicMock()

            # Call the endpoint
            await get_team_daily_activity(
                team_ids=team_id,
                start_date="2024-01-01",
                end_date="2024-01-02",
                model=None,
                api_key=None,
                page=1,
                page_size=10,
                exclude_team_ids=None,
                user_api_key_dict=user_api_key_dict,
            )

            # Verify get_daily_activity was called with user's API keys as filter
            mock_get_daily_activity.assert_called_once()
            call_kwargs = mock_get_daily_activity.call_args[1]
            assert call_kwargs["api_key"] == ["user_key_1", "user_key_2"]
            assert call_kwargs["entity_id"] == [team_id]

            # Verify user's API keys were fetched
            mock_db_client.db.litellm_verificationtoken.find_many.assert_called_once()
            api_key_call_kwargs = (
                mock_db_client.db.litellm_verificationtoken.find_many.call_args[1]
            )
            assert api_key_call_kwargs["where"] == {"user_id": user_id}


@pytest.mark.asyncio
async def test_get_team_daily_activity_team_admin_sees_all_spend(mock_db_client):
    """
    Test that team admin users see all team spend (no API key filtering)
    when calling /team/daily/activity endpoint.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        get_team_daily_activity,
    )

    # Create a team admin user
    user_id = "test_admin_123"
    team_id = "test_team_456"
    user_api_key_dict = UserAPIKeyAuth(
        user_id=user_id, user_role=LitellmUserRoles.INTERNAL_USER
    )

    # Mock user info
    mock_user_info = LiteLLM_UserTable(
        user_id=user_id,
        teams=[team_id],
        max_budget=1000.0,
        spend=0.0,
        user_email="admin@example.com",
        user_role="internal_user",
    )

    # Mock team with user as admin member
    mock_team_member = Member(user_id=user_id, role="admin")
    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.team_id = team_id
    mock_team.team_alias = "Test Team"
    mock_team.members_with_roles = [mock_team_member]
    mock_team.model_dump.return_value = {
        "team_id": team_id,
        "team_alias": "Test Team",
        "members_with_roles": [{"user_id": user_id, "role": "admin"}],
    }

    # Setup mocks
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[mock_team])

    # Mock get_user_object
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
        new_callable=AsyncMock,
    ) as mock_get_user_object:
        mock_get_user_object.return_value = mock_user_info

        # Mock get_daily_activity to capture the api_key parameter
        with patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_daily_activity",
            new_callable=AsyncMock,
        ) as mock_get_daily_activity:
            mock_get_daily_activity.return_value = MagicMock()

            # Call the endpoint
            await get_team_daily_activity(
                team_ids=team_id,
                start_date="2024-01-01",
                end_date="2024-01-02",
                model=None,
                api_key=None,
                page=1,
                page_size=10,
                exclude_team_ids=None,
                user_api_key_dict=user_api_key_dict,
            )

            # Verify get_daily_activity was called WITHOUT API key filtering
            mock_get_daily_activity.assert_called_once()
            call_kwargs = mock_get_daily_activity.call_args[1]
            assert call_kwargs["api_key"] is None
            assert call_kwargs["entity_id"] == [team_id]

            # Verify user's API keys were NOT fetched (since they're admin)
            if (
                hasattr(mock_db_client.db.litellm_verificationtoken, "find_many")
                and mock_db_client.db.litellm_verificationtoken.find_many.called
            ):
                # If it was called, that's unexpected for admin users
                pytest.fail("API keys should not be fetched for team admin users")


@pytest.mark.asyncio
async def test_validate_and_populate_member_user_info_both_provided_match():
    """
    Test _validate_and_populate_member_user_info when both user_email and user_id
    are provided and they match the same user in the database.
    """
    # Create member with both user_email and user_id
    member = Member(user_email="test@example.com", user_id="user-123", role="user")

    # Mock prisma client
    mock_prisma_client = MagicMock()

    # Mock user object that matches both email and user_id
    mock_user = MagicMock()
    mock_user.user_id = "user-123"
    mock_user.user_email = "test@example.com"

    # Mock get_data to return single user matching email
    mock_prisma_client.get_data = AsyncMock(return_value=[mock_user])

    # Call the function
    result = await _validate_and_populate_member_user_info(
        member=member,
        prisma_client=mock_prisma_client,
    )

    # Verify result matches input (both already provided and match)
    assert result.user_email == "test@example.com"
    assert result.user_id == "user-123"

    # Verify get_data was called with correct parameters
    mock_prisma_client.get_data.assert_called_once_with(
        key_val={"user_email": "test@example.com"},
        table_name="user",
        query_type="find_all",
    )


@pytest.mark.asyncio
async def test_validate_and_populate_member_user_info_only_email_provided():
    """
    Test _validate_and_populate_member_user_info when only user_email is provided.
    Should populate user_id from database.
    """
    # Create member with only user_email
    member = Member(user_email="test@example.com", user_id=None, role="user")

    # Mock prisma client
    mock_prisma_client = MagicMock()

    # Mock user object from find_first
    mock_user_find_first = MagicMock()
    mock_user_find_first.user_id = "user-456"
    mock_user_find_first.user_email = "test@example.com"

    # Mock find_first to return the user
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(
        return_value=mock_user_find_first
    )

    # Mock get_data to return single user (no duplicates)
    mock_prisma_client.get_data = AsyncMock(return_value=[mock_user_find_first])

    # Call the function
    result = await _validate_and_populate_member_user_info(
        member=member,
        prisma_client=mock_prisma_client,
    )

    # Verify user_id was populated
    assert result.user_email == "test@example.com"
    assert result.user_id == "user-456"

    # Verify find_first was called with correct parameters
    mock_prisma_client.db.litellm_usertable.find_first.assert_called_once_with(
        where={"user_email": {"equals": "test@example.com", "mode": "insensitive"}}
    )

    # Verify get_data was called to check for duplicates
    mock_prisma_client.get_data.assert_called_once_with(
        key_val={"user_email": "test@example.com"},
        table_name="user",
        query_type="find_all",
    )


@pytest.mark.asyncio
async def test_validate_and_populate_member_user_info_only_user_id_not_found():
    """
    Test _validate_and_populate_member_user_info when only user_id is provided
    but the user doesn't exist in the database. Should allow it to pass with
    user_email as None (will be upserted later).
    """
    # Create member with only user_id
    member = Member(user_email=None, user_id="nonexistent-user", role="user")

    # Mock prisma client
    mock_prisma_client = MagicMock()

    # Mock find_unique to return None (user not found)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)

    # Call the function - should NOT raise an exception
    result = await _validate_and_populate_member_user_info(
        member=member,
        prisma_client=mock_prisma_client,
    )

    # Verify the result - should return member with user_id set and user_email as None
    assert result.user_id == "nonexistent-user"
    assert result.user_email is None
    assert result.role == "user"

    # Verify find_unique was called with correct parameters
    mock_prisma_client.db.litellm_usertable.find_unique.assert_called_once_with(
        where={"user_id": "nonexistent-user"}
    )


@pytest.mark.asyncio
async def test_list_available_teams_returns_empty_list_when_none_configured():
    """
    Test that /team/available returns an empty list when no available teams
    are configured, instead of raising an exception.
    """
    import litellm

    mock_request = MagicMock()
    mock_user_key = UserAPIKeyAuth(user_id="test-user", token="fake-token")

    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client):
        # Case 1: default_internal_user_params is None
        original = litellm.default_internal_user_params
        litellm.default_internal_user_params = None
        result = await list_available_teams(
            http_request=mock_request,
            user_api_key_dict=mock_user_key,
        )
        assert result == []

        # Case 2: default_internal_user_params exists but has no "available_teams" key
        litellm.default_internal_user_params = {"some_other_param": "value"}
        result = await list_available_teams(
            http_request=mock_request,
            user_api_key_dict=mock_user_key,
        )
        assert result == []

        litellm.default_internal_user_params = original


@pytest.mark.asyncio
async def test_list_team_v1_batches_key_queries():
    """
    Test that list_team fetches all keys in a single batched query
    instead of issuing one query per team (N+1).
    """
    from unittest.mock import AsyncMock, MagicMock, Mock, patch

    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_TeamTable,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import list_team

    mock_request = Mock(spec=Request)

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        user_id="admin_user",
    )

    # Two teams
    team1 = LiteLLM_TeamTable(team_id="team-1", team_alias="Team One")
    team2 = LiteLLM_TeamTable(team_id="team-2", team_alias="Team Two")

    # Mock keys belonging to different teams
    key1 = MagicMock()
    key1.team_id = "team-1"
    key2 = MagicMock()
    key2.team_id = "team-1"
    key3 = MagicMock()
    key3.team_id = "team-2"

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._authorize_and_filter_teams",
            new_callable=AsyncMock,
            return_value=[team1, team2],
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_all_team_memberships",
            new_callable=AsyncMock,
            return_value=[],
        ),
    ):

        async def filtered_find_many(**kwargs):
            where = kwargs.get("where", {})
            tid = where.get("team_id")
            if tid == "team-1":
                return [key1, key2]
            elif tid == "team-2":
                return [key3]
            return [key1, key2, key3]

        mock_prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(
            side_effect=filtered_find_many
        )

        result = await list_team(
            http_request=mock_request,
            user_api_key_dict=mock_user_api_key_dict,
        )

        # Verify keys are correctly distributed
        assert len(result) == 2
        # Results are sorted by team_alias
        assert result[0].team_id == "team-1"
        assert result[0].keys == [key1, key2]
        assert result[1].team_id == "team-2"
        assert result[1].keys == [key3]


def test_new_team_request_accepts_team_member_budget_duration():
    """Test that NewTeamRequest does not silently drop team_member_budget_duration."""
    from litellm.proxy._types import NewTeamRequest

    request = NewTeamRequest(
        team_member_budget=20.0,
        team_member_budget_duration="30d",
    )
    assert request.team_member_budget == 20.0
    assert request.team_member_budget_duration == "30d"


@pytest.mark.asyncio
async def test_create_team_member_budget_table_with_duration():
    """Verify that create_team_member_budget_table passes budget_duration
    through to the new_budget call when team_member_budget_duration is provided."""
    from litellm.proxy._types import LitellmUserRoles, NewTeamRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_budget_response = MagicMock(budget_id="budget-abc")
    mock_admin = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)

    data = NewTeamRequest(
        team_alias="test-team",
        team_member_budget=20.0,
        team_member_budget_duration="30d",
        team_member_model_max_budget={"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}},
    )

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.new_budget",
        new_callable=AsyncMock,
        return_value=mock_budget_response,
    ) as mock_new_budget:
        result = await TeamMemberBudgetHandler.create_team_member_budget_table(
            data=data,
            new_team_data_json={"metadata": None},
            user_api_key_dict=mock_admin,
            team_member_budget=20.0,
            team_member_budget_duration="30d",
            team_member_model_max_budget=data.team_member_model_max_budget,
        )

        mock_new_budget.assert_awaited_once()
        budget_request = mock_new_budget.call_args.kwargs["budget_obj"]
        assert budget_request.budget_duration == "30d"
        assert budget_request.max_budget == 20.0
        assert budget_request.model_max_budget == data.team_member_model_max_budget
        assert result["metadata"]["team_member_budget_id"] == "budget-abc"


@pytest.mark.asyncio
async def test_upsert_team_member_model_max_budget_updates_default_budget_and_evicts_cache():
    from litellm.proxy.management_endpoints.team_endpoints import TeamMemberBudgetHandler

    model_budget: Final = {"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}}
    team_table: Final = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "member-budget-1"},
        members_with_roles=[],
    )
    cache: Final = MagicMock()
    cache.async_delete_cache = AsyncMock()
    budget_cache: Final = MagicMock()
    budget_cache.async_delete_cache = AsyncMock()
    prisma: Final = MagicMock()
    prisma.tx.return_value.__aenter__.return_value = prisma.db
    prisma.db.query_raw = AsyncMock(return_value=[])
    prisma.db.litellm_customermembertable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_customerteamtable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_budgettable.update = AsyncMock(return_value=MagicMock(budget_id="member-budget-1"))

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", budget_cache),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        result: Final = await TeamMemberBudgetHandler.upsert_team_member_budget_table(
            team_table=team_table,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
            updated_kv={"team_id": "test-team", "team_member_model_max_budget": model_budget},
            team_member_model_max_budget=model_budget,
            user_api_key_cache=cache,
            explicitly_set_fields={"team_member_model_max_budget"},
        )

    budget_update: Final = prisma.db.litellm_budgettable.update.call_args.kwargs
    assert budget_update["where"]["budget_id"] == "member-budget-1"
    assert budget_update["data"]["budget_id"] == "member-budget-1"
    assert json.loads(budget_update["data"]["model_max_budget"]) == model_budget
    assert result["metadata"]["team_member_budget_id"] == "member-budget-1"
    assert "team_member_model_max_budget" not in result
    cache.async_delete_cache.assert_awaited_once_with(key="team_member_default_budget:member-budget-1")
    assert budget_cache.async_delete_cache.await_args_list == [
        call(key="customer_app_budget:member-budget-1"),
        call(key="team_member_default_budget:member-budget-1"),
    ]


@pytest.mark.asyncio
async def test_update_team_clears_explicitly_null_member_model_budget_and_evicts_cache(
    disable_audit_logging_for_mocked_team,
):
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    existing: Final = _existing_team_with_model_caps({})
    existing.metadata = {"team_member_budget_id": "member-budget-1"}
    existing.members_with_roles = []
    existing.model_dump.return_value["metadata"] = existing.metadata
    existing.model_dump.return_value["members_with_roles"] = []
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    cache.async_delete_cache = AsyncMock()
    updated: Final = _existing_team_with_model_caps({})
    updated.metadata = {"team_member_budget_id": "member-budget-1"}
    updated.model_dump.return_value.update({"metadata": updated.metadata, "members_with_roles": []})
    updated.litellm_model_table = None
    update_budget_response: Final = MagicMock(budget_id="member-budget-1")
    prisma: Final = MagicMock()
    prisma.tx.return_value.__aenter__.return_value = prisma.db
    prisma.db.query_raw = AsyncMock(return_value=[])
    prisma.db.litellm_customermembertable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_customerteamtable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)
        prisma.jsonify_team_object = lambda db_data: db_data
        prisma.db.litellm_teamtable.update = AsyncMock(return_value=updated)
        _wire_team_metadata_statement(prisma)
        prisma.db.litellm_budgettable.update = AsyncMock(return_value=update_budget_response)

        request_data: Final = UpdateTeamRequest(team_id="standalone-team-123", team_member_model_max_budget=None)
        await update_team(
            data=request_data,
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    budget_update: Final = prisma.db.litellm_budgettable.update.call_args.kwargs
    assert budget_update["where"]["budget_id"] == "member-budget-1"
    assert budget_update["data"]["budget_id"] == "member-budget-1"
    assert budget_update["data"]["model_max_budget"] == "{}"
    assert "team_member_model_max_budget" in request_data.model_fields_set
    assert "model_max_budget" in budget_update["data"]
    assert cache.async_delete_cache.await_args_list == [
        call(key="customer_app_budget:member-budget-1"),
        call(key="team_member_default_budget:member-budget-1"),
        call(key="team_member_default_budget:member-budget-1"),
    ]


@pytest.mark.asyncio
async def test_update_team_alias_rename_evicts_the_old_alias(disable_audit_logging_for_mocked_team):
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team
    from litellm.redis.stores.auth_cache import AuthObject
    from tests.unit.redis.stores.auth_cache_double import shared_cache

    existing: Final = _existing_team_with_model_caps({})
    existing.team_alias = "old-alias"
    existing.metadata = {}
    existing.members_with_roles = []
    existing.model_dump.return_value.update({"team_alias": "old-alias", "metadata": {}, "members_with_roles": []})
    updated: Final = _existing_team_with_model_caps({})
    updated.team_alias = "new-alias"
    updated.metadata = {}
    updated.model_dump.return_value.update({"team_alias": "new-alias", "metadata": {}, "members_with_roles": []})
    updated.litellm_model_table = None
    cache, _fake = shared_cache()
    old_alias: Final = AuthObject.team_alias("old-alias")
    await cache.async_set_cache(key=old_alias, value=LiteLLM_TeamTable(team_id="standalone-team-123"))
    prisma: Final = MagicMock()
    prisma.tx.return_value.__aenter__.return_value = prisma.db
    prisma.db.query_raw = AsyncMock(return_value=[])
    prisma.db.litellm_customermembertable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_customerteamtable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)
        prisma.db.litellm_teamtable.find_first = AsyncMock(return_value=None)
        prisma.jsonify_team_object = lambda db_data: db_data
        prisma.db.litellm_teamtable.update = AsyncMock(return_value=updated)

        await update_team(
            data=UpdateTeamRequest(team_id="standalone-team-123", team_alias="new-alias"),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    assert cache.get_cache(old_alias) is None


@pytest.mark.asyncio
async def test_update_team_persists_member_model_budget_to_default_budget_row(
    disable_audit_logging_for_mocked_team,
):
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    member_caps: Final = {"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}}
    existing: Final = _existing_team_with_model_caps({})
    existing.metadata = {"team_member_budget_id": "member-budget-1"}
    existing.members_with_roles = []
    existing.model_dump.return_value["metadata"] = existing.metadata
    existing.model_dump.return_value["members_with_roles"] = []
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    cache.async_delete_cache = AsyncMock()
    updated: Final = _existing_team_with_model_caps({})
    updated.metadata = {"team_member_budget_id": "member-budget-1"}
    updated.model_dump.return_value.update({"metadata": updated.metadata, "members_with_roles": []})
    updated.litellm_model_table = None
    update_budget_response: Final = MagicMock(budget_id="member-budget-1")
    prisma: Final = MagicMock()
    prisma.tx.return_value.__aenter__.return_value = prisma.db
    prisma.db.query_raw = AsyncMock(return_value=[])
    prisma.db.litellm_customermembertable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_customerteamtable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_customerorganizationtable.find_many = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)
        prisma.jsonify_team_object = lambda db_data: db_data
        prisma.db.litellm_teamtable.update = AsyncMock(return_value=updated)
        _wire_team_metadata_statement(prisma)
        prisma.db.litellm_budgettable.update = AsyncMock(return_value=update_budget_response)

        await update_team(
            data=UpdateTeamRequest(team_id="standalone-team-123", team_member_model_max_budget=member_caps),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    budget_update: Final = prisma.db.litellm_budgettable.update.call_args.kwargs
    assert budget_update["where"]["budget_id"] == "member-budget-1"
    assert budget_update["data"]["budget_id"] == "member-budget-1"
    stored_member_model_caps: Final = json.loads(budget_update["data"]["model_max_budget"])
    assert {
        model: {
            **budget,
            "tpm_limit": budget.get("tpm_limit"),
            "rpm_limit": budget.get("rpm_limit"),
        }
        for model, budget in stored_member_model_caps.items()
    } == {
        "gpt-4o": {
            "max_budget": 5.0,
            "budget_duration": "1d",
            "tpm_limit": None,
            "rpm_limit": None,
        }
    }
    assert cache.async_delete_cache.await_args_list == [
        call(key="customer_app_budget:member-budget-1"),
        call(key="team_member_default_budget:member-budget-1"),
        call(key="team_member_default_budget:member-budget-1"),
    ]


# ---------------------------------------------------------------------------
# Tests for _batch_resolve_access_group_resources
# ---------------------------------------------------------------------------


class TestBatchResolveAccessGroupResources:
    """Tests for the batch access group resource resolution helper."""

    @pytest.mark.asyncio
    async def test_returns_empty_when_no_ids(self):
        """Empty list should return empty dict."""
        from litellm.proxy.management_endpoints.team_endpoints import (
            _batch_resolve_access_group_resources,
        )

        assert await _batch_resolve_access_group_resources([]) == {}

    @pytest.mark.asyncio
    async def test_single_access_group(self):
        """Single access group should return its resources."""
        from litellm.proxy.management_endpoints.team_endpoints import (
            _batch_resolve_access_group_resources,
        )

        fake_row = MagicMock()
        fake_row.access_group_id = "ag-1"
        fake_row.access_model_names = ["gpt-4", "claude-3"]
        fake_row.access_mcp_server_ids = ["mcp-1"]
        fake_row.access_agent_ids = ["agent-1", "agent-2"]

        fake_prisma = MagicMock()
        fake_prisma.db.litellm_accessgrouptable.find_many = AsyncMock(
            return_value=[fake_row]
        )

        with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma):
            result = await _batch_resolve_access_group_resources(["ag-1"])

        assert sorted(result["ag-1"].access_model_names) == ["claude-3", "gpt-4"]
        assert result["ag-1"].access_mcp_server_ids == ["mcp-1"]
        assert sorted(result["ag-1"].access_agent_ids) == ["agent-1", "agent-2"]

    @pytest.mark.asyncio
    async def test_multiple_access_groups(self):
        """Multiple access groups returned in a single query."""
        from litellm.proxy.management_endpoints.team_endpoints import (
            _batch_resolve_access_group_resources,
        )

        row1 = MagicMock()
        row1.access_group_id = "ag-1"
        row1.access_model_names = ["gpt-4"]
        row1.access_mcp_server_ids = ["mcp-1"]
        row1.access_agent_ids = ["agent-1"]

        row2 = MagicMock()
        row2.access_group_id = "ag-2"
        row2.access_model_names = ["gemini"]
        row2.access_mcp_server_ids = ["mcp-2"]
        row2.access_agent_ids = ["agent-2"]

        fake_prisma = MagicMock()
        fake_prisma.db.litellm_accessgrouptable.find_many = AsyncMock(
            return_value=[row1, row2]
        )

        with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma):
            result = await _batch_resolve_access_group_resources(["ag-1", "ag-2"])

        assert result["ag-1"].access_model_names == ["gpt-4"]
        assert result["ag-2"].access_model_names == ["gemini"]

    @pytest.mark.asyncio
    async def test_missing_access_group_omitted(self):
        """If an access group doesn't exist in DB, it's simply not in the result."""
        from litellm.proxy.management_endpoints.team_endpoints import (
            _batch_resolve_access_group_resources,
        )

        row1 = MagicMock()
        row1.access_group_id = "ag-1"
        row1.access_model_names = ["gpt-4"]
        row1.access_mcp_server_ids = []
        row1.access_agent_ids = []

        fake_prisma = MagicMock()
        fake_prisma.db.litellm_accessgrouptable.find_many = AsyncMock(
            return_value=[row1]
        )

        with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma):
            result = await _batch_resolve_access_group_resources(["ag-1", "ag-missing"])

        assert "ag-1" in result
        assert "ag-missing" not in result

    @pytest.mark.asyncio
    async def test_returns_empty_when_prisma_unavailable(self):
        """If prisma_client is None, should return empty dict."""
        from litellm.proxy.management_endpoints.team_endpoints import (
            _batch_resolve_access_group_resources,
        )

        with patch("litellm.proxy.proxy_server.prisma_client", None):
            result = await _batch_resolve_access_group_resources(["ag-1"])

        assert result == {}

    @pytest.mark.asyncio
    async def test_deduplicates_input_ids(self):
        """Duplicate IDs in input should result in a single DB lookup."""
        from litellm.proxy.management_endpoints.team_endpoints import (
            _batch_resolve_access_group_resources,
        )

        row1 = MagicMock()
        row1.access_group_id = "ag-1"
        row1.access_model_names = ["gpt-4"]
        row1.access_mcp_server_ids = []
        row1.access_agent_ids = []

        fake_find_many = AsyncMock(return_value=[row1])
        fake_prisma = MagicMock()
        fake_prisma.db.litellm_accessgrouptable.find_many = fake_find_many

        with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma):
            result = await _batch_resolve_access_group_resources(
                ["ag-1", "ag-1", "ag-1"]
            )

        # Should have been called with deduplicated list
        call_args = fake_find_many.call_args
        assert len(call_args.kwargs["where"]["access_group_id"]["in"]) == 1
        assert "ag-1" in result


class TestResolveTeamAccessGroupResources:
    """Tests for the per-team access group resolution on /team/info."""

    @pytest.mark.asyncio
    async def test_populates_flat_lists_and_per_group_details(self):
        """access_group_details must attribute each model to the group granting it,
        so the UI can show provenance on hover; flat lists stay for back-compat.
        Duplicated ids must collapse to one entry (response amplification), and the
        input object must stay untouched (resolution returns a copy)."""
        from litellm.proxy._types import TeamInfoResponseObjectTeamTable
        from litellm.proxy.management_endpoints.team_endpoints import (
            _resolve_team_access_group_resources,
        )

        row1 = MagicMock()
        row1.access_group_id = "ag-1"
        row1.access_group_name = "shared-models"
        row1.access_model_names = ["gpt-4", "claude-3"]
        row1.access_mcp_server_ids = ["mcp-1"]
        row1.access_agent_ids = []
        row1.access_skill_names = ["private-plugin", "shared-plugin"]
        row1.access_vector_store_ids = ["store-a", "store-b"]

        row2 = MagicMock()
        row2.access_group_id = "ag-2"
        row2.access_group_name = "extra-models"
        row2.access_model_names = ["claude-3", "gemini"]
        row2.access_mcp_server_ids = []
        row2.access_agent_ids = ["agent-1"]
        row2.access_skill_names = ["shared-plugin"]
        row2.access_vector_store_ids = ["store-b", "store-c"]

        fake_prisma = MagicMock()
        fake_prisma.db.litellm_accessgrouptable.find_many = AsyncMock(
            return_value=[row1, row2]
        )

        team_info = TeamInfoResponseObjectTeamTable(
            team_id="team-1", access_group_ids=["ag-1", "ag-2", "ag-1", "ag-missing"]
        )
        with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma):
            resolved = await _resolve_team_access_group_resources(team_info)

        assert team_info.access_group_details is None
        assert sorted(resolved.access_group_models or []) == [
            "claude-3",
            "gemini",
            "gpt-4",
        ]
        assert resolved.access_group_mcp_server_ids == ["mcp-1"]
        assert resolved.access_group_agent_ids == ["agent-1"]
        assert resolved.access_group_skill_names == ()
        assert resolved.unresolved_access_group_ids == ("ag-missing",)
        assert [
            (d.access_group_id, d.access_group_name, d.models, d.mcp_server_ids, d.agent_ids, d.skill_names)
            for d in (resolved.access_group_details or [])
        ] == [
            ("ag-1", "shared-models", ("gpt-4", "claude-3"), ("mcp-1",), (), ("private-plugin", "shared-plugin")),
            ("ag-2", "extra-models", ("claude-3", "gemini"), (), ("agent-1",), ("shared-plugin",)),
        ]
        assert resolved.access_group_vector_store_ids == ("store-a", "store-b", "store-c")
        assert [d.vector_store_ids for d in (resolved.access_group_details or [])] == [
            ("store-a", "store-b"),
            ("store-b", "store-c"),
        ]

    @pytest.mark.asyncio
    async def test_skill_names_resolve_when_every_listed_group_exists(self):
        """The flat skill list is the effective grant: names from every group when all rows
        exist, nothing while any listed id has no row, since the skill check then clamps
        the team's keys to public plugins."""
        from litellm.proxy._types import TeamInfoResponseObjectTeamTable
        from litellm.proxy.management_endpoints.team_endpoints import (
            _resolve_team_access_group_resources,
        )

        row = MagicMock()
        row.access_group_id = "ag-1"
        row.access_group_name = "skills-group"
        row.access_model_names = []
        row.access_mcp_server_ids = []
        row.access_agent_ids = []
        row.access_skill_names = ["private-plugin"]
        fake_prisma = MagicMock()
        fake_prisma.db.litellm_accessgrouptable.find_many = AsyncMock(return_value=[row])

        with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma):
            resolved = await _resolve_team_access_group_resources(
                TeamInfoResponseObjectTeamTable(team_id="team-1", access_group_ids=["ag-1"])
            )

        assert resolved.access_group_skill_names == ("private-plugin",)
        assert resolved.unresolved_access_group_ids == ()

    @pytest.mark.asyncio
    async def test_no_access_groups_leaves_details_unset(self):
        from litellm.proxy._types import TeamInfoResponseObjectTeamTable
        from litellm.proxy.management_endpoints.team_endpoints import (
            _resolve_team_access_group_resources,
        )

        team_info = TeamInfoResponseObjectTeamTable(team_id="team-1", access_group_ids=[])
        resolved = await _resolve_team_access_group_resources(team_info)

        assert resolved.access_group_details is None
        assert resolved.access_group_models is None
        assert resolved.access_group_vector_store_ids is None

    @pytest.mark.asyncio
    async def test_groups_without_vector_stores_resolve_to_an_empty_list(self) -> None:
        """Empty means the groups add no vector stores; None means no group was looked up."""
        from litellm.proxy._types import TeamInfoResponseObjectTeamTable
        from litellm.proxy.management_endpoints.team_endpoints import (
            _resolve_team_access_group_resources,
        )

        row = MagicMock()
        row.access_group_id = "ag-1"
        row.access_group_name = "models-only"
        row.access_model_names = ["gpt-4"]
        row.access_mcp_server_ids = []
        row.access_agent_ids = []
        row.access_skill_names = []
        row.access_vector_store_ids = None
        fake_prisma = MagicMock()
        fake_prisma.db.litellm_accessgrouptable.find_many = AsyncMock(return_value=[row])

        with patch("litellm.proxy.proxy_server.prisma_client", fake_prisma):
            resolved = await _resolve_team_access_group_resources(
                TeamInfoResponseObjectTeamTable(team_id="team-1", access_group_ids=["ag-1"])
            )

        assert resolved.access_group_vector_store_ids == ()
        assert [d.vector_store_ids for d in (resolved.access_group_details or [])] == [()]


@pytest.mark.asyncio
async def test_update_team_rejects_unauthorized_caller():
    """
    Test that /team/update returns 403 when the caller is not a proxy admin,
    not a team admin, and not an org admin — exercising the TeamAccess.strongest_role
    guard added to the update_team endpoint.
    """
    from unittest.mock import Mock

    from fastapi import Request

    mock_request = Mock(spec=Request)
    caller = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="unauthorized_user",
    )

    from litellm.proxy._types import UpdateTeamRequest

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma_client,
        patch("litellm.proxy.proxy_server.llm_router"),
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        _not_org_admin(),
    ):
        mock_existing_team = MagicMock()
        mock_existing_team.model_dump.return_value = {
            "team_id": "team-123",
            "team_alias": "test-team",
            "members_with_roles": [
                {"role": "admin", "user_id": "other_admin_user"},
            ],
            "organization_id": "org-456",
        }
        mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=mock_existing_team
        )

        update_request = UpdateTeamRequest(
            team_id="team-123",
            team_alias="updated-alias",
        )

        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=update_request,
                http_request=mock_request,
                user_api_key_dict=caller,
            )
        assert exc_info.value.code == "403"


# ----- /team/{team_id}/members/me -----


def _build_team_for_me(team_id, members):
    """Real LiteLLM_TeamTableCachedObj as get_team_object would return."""
    return LiteLLM_TeamTableCachedObj(
        team_id=team_id,
        team_alias="team-vec",
        members_with_roles=[Member(**m) for m in members],
        metadata={},
        models=[],
        spend=0.0,
    )


def _build_membership_for_me(user_id, team_id, *, spend=12.34, max_budget=100.0):
    """Real LiteLLM_TeamMembership as get_team_membership would return."""
    return LiteLLM_TeamMembership(
        user_id=user_id,
        team_id=team_id,
        budget_id="b-1",
        spend=spend,
        total_spend=spend,
        litellm_budget_table=LiteLLM_BudgetTableFull(
            budget_id="b-1",
            max_budget=max_budget,
            soft_budget=None,
            tpm_limit=500,
            rpm_limit=50,
            model_max_budget=None,
            budget_duration="30d",
            budget_reset_at=datetime(2026, 5, 1, tzinfo=timezone.utc),
            allowed_models=None,
            created_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        ),
    )


def _patch_member_me_helpers(*, team, membership=None, user=None):
    """Patch the three auth helpers used by team_member_me with AsyncMocks."""
    return (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
            AsyncMock(return_value=team),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_team_membership",
            AsyncMock(return_value=membership),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_user_object",
            AsyncMock(return_value=user),
        ),
    )


@pytest.mark.asyncio
async def test_team_member_me_returns_caller_membership(mock_db_client):
    """A team member receives their own membership row, not other members'."""
    from fastapi import Request

    from litellm.proxy.management_endpoints.team_endpoints import team_member_me

    team_id = "team-me-1"
    caller_id = "alice@example.com"
    other_id = "bob@example.com"
    caller_auth = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, user_id=caller_id
    )

    team = _build_team_for_me(
        team_id,
        [
            {"user_id": caller_id, "user_email": None, "role": "user"},
            {"user_id": other_id, "user_email": None, "role": "admin"},
        ],
    )
    membership = _build_membership_for_me(caller_id, team_id, spend=42.0)
    user = LiteLLM_UserTable(user_id=caller_id, user_email=caller_id, max_budget=None)

    p_team, p_membership, p_user = _patch_member_me_helpers(
        team=team, membership=membership, user=user
    )
    with p_team, p_membership as mock_get_membership, p_user:
        response = await team_member_me(
            http_request=MagicMock(spec=Request),
            team_id=team_id,
            user_api_key_dict=caller_auth,
        )

    assert response.user_id == caller_id
    assert response.team_id == team_id
    assert response.role == "user"
    assert response.spend == 42.0
    assert response.team_alias == "team-vec"
    assert response.litellm_budget_table is not None
    assert response.litellm_budget_table.max_budget == 100.0
    # budget_reset_at must survive end-to-end — proves the BudgetTableFull
    # variant of the Union is selected (created_at is present), not the base
    # LiteLLM_BudgetTable which would silently strip this field.
    assert response.litellm_budget_table.budget_reset_at == datetime(
        2026, 5, 1, tzinfo=timezone.utc
    )

    # Membership lookup must scope to caller_id, not just team_id — proves the
    # endpoint cannot return another member's row.
    call_kwargs = mock_get_membership.call_args.kwargs
    assert call_kwargs["user_id"] == caller_id
    assert call_kwargs["team_id"] == team_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spend, stored_total, reported_total",
    [(612.4, 148.1, 612.4), (12.25, 97.8, 97.8)],
    ids=["legacy_row_floors_to_cycle_spend", "healthy_row_keeps_its_total"],
)
async def test_team_member_me_reports_total_spend_no_lower_than_cycle_spend(
    mock_db_client, spend, stored_total, reported_total
):
    from fastapi import Request

    from litellm.proxy.management_endpoints.team_endpoints import team_member_me

    team_id = "team-me-floor"
    caller_id = "alice@example.com"
    team = _build_team_for_me(team_id, [{"user_id": caller_id, "user_email": None, "role": "user"}])
    membership = _build_membership_for_me(caller_id, team_id, spend=spend).model_copy(
        update={"total_spend": stored_total}
    )
    p_team, p_membership, p_user = _patch_member_me_helpers(team=team, membership=membership, user=None)
    with p_team, p_membership, p_user:
        response = await team_member_me(
            http_request=MagicMock(spec=Request),
            team_id=team_id,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id=caller_id),
        )

    assert (response.spend, response.total_spend) == (spend, reported_total)


@pytest.mark.asyncio
async def test_team_member_me_matches_email_only_member(mock_db_client):
    """
    Members onboarded by email may have user_id=None on the stored entry —
    the lookup must fall back to email matching against the caller, otherwise
    a valid team member gets a false 404.
    """
    from fastapi import Request

    from litellm.proxy.management_endpoints.team_endpoints import team_member_me

    team_id = "team-me-email"
    caller_id = "u-123"
    caller_email = "alice@example.com"
    caller_auth = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id=caller_id,
        user_email=caller_email,
    )

    # Member entry with user_id=None and email matching the caller's email.
    team = _build_team_for_me(
        team_id,
        [{"user_id": None, "user_email": caller_email, "role": "user"}],
    )
    membership = _build_membership_for_me(caller_id, team_id, spend=7.0)
    user = LiteLLM_UserTable(
        user_id=caller_id, user_email=caller_email, max_budget=None
    )

    p_team, p_membership, p_user = _patch_member_me_helpers(
        team=team, membership=membership, user=user
    )
    with p_team, p_membership, p_user:
        response = await team_member_me(
            http_request=MagicMock(spec=Request),
            team_id=team_id,
            user_api_key_dict=caller_auth,
        )

    assert response.user_id == caller_id
    assert response.role == "user"
    assert response.spend == 7.0


@pytest.mark.asyncio
async def test_team_member_me_returns_404_for_non_member(mock_db_client):
    """A user who is not a member of the team gets 404, regardless of role."""
    from fastapi import HTTPException, Request

    from litellm.proxy.management_endpoints.team_endpoints import team_member_me

    team_id = "team-me-2"
    caller_id = "outsider@example.com"
    caller_auth = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, user_id=caller_id
    )

    team = _build_team_for_me(
        team_id,
        [{"user_id": "someone_else", "user_email": None, "role": "user"}],
    )

    p_team, p_membership, p_user = _patch_member_me_helpers(team=team)
    with p_team, p_membership, p_user:
        with pytest.raises(HTTPException) as exc_info:
            await team_member_me(
                http_request=MagicMock(spec=Request),
                team_id=team_id,
                user_api_key_dict=caller_auth,
            )
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_team_member_me_returns_404_for_proxy_admin_not_in_team(
    mock_db_client, mock_admin_auth
):
    """
    Proxy admins get 404 if they are not actually a member of the team.
    `me` only resolves for actual team members; admins use /team/info instead.
    """
    from fastapi import HTTPException, Request

    from litellm.proxy.management_endpoints.team_endpoints import team_member_me

    team_id = "team-me-3"
    mock_admin_auth.user_id = "admin_user_999"

    team = _build_team_for_me(
        team_id,
        [{"user_id": "someone_else", "user_email": None, "role": "user"}],
    )

    p_team, p_membership, p_user = _patch_member_me_helpers(team=team)
    with p_team, p_membership, p_user:
        with pytest.raises(HTTPException) as exc_info:
            await team_member_me(
                http_request=MagicMock(spec=Request),
                team_id=team_id,
                user_api_key_dict=mock_admin_auth,
            )
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_team_member_me_returns_defaults_when_no_membership_row(mock_db_client):
    """
    Caller is in members_with_roles but has no LiteLLM_TeamMembership row yet
    (no per-member budget configured) — return defaults rather than 404.
    """
    from fastapi import Request

    from litellm.proxy.management_endpoints.team_endpoints import team_member_me

    team_id = "team-me-4"
    caller_id = "newmember@example.com"
    caller_auth = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, user_id=caller_id
    )

    team = _build_team_for_me(
        team_id,
        [{"user_id": caller_id, "user_email": None, "role": "user"}],
    )

    p_team, p_membership, p_user = _patch_member_me_helpers(team=team)
    with p_team, p_membership, p_user:
        response = await team_member_me(
            http_request=MagicMock(spec=Request),
            team_id=team_id,
            user_api_key_dict=caller_auth,
        )

    assert response.user_id == caller_id
    assert response.role == "user"
    assert response.spend == 0.0
    assert response.litellm_budget_table is None


@pytest.mark.asyncio
async def test_team_member_me_rejects_team_key_without_user_id(mock_db_client):
    """A team key with no user_id can't resolve 'me' — must return 400."""
    from fastapi import HTTPException, Request

    from litellm.proxy.management_endpoints.team_endpoints import team_member_me

    team_key_auth = UserAPIKeyAuth(team_id="team-me-5", user_id=None)

    with pytest.raises(HTTPException) as exc_info:
        await team_member_me(
            http_request=MagicMock(spec=Request),
            team_id="team-me-5",
            user_api_key_dict=team_key_auth,
        )
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_team_member_me_returns_404_for_unknown_team(mock_db_client):
    """Unknown team_id returns 404 — propagated from get_team_object."""
    from fastapi import HTTPException, Request

    from litellm.proxy.management_endpoints.team_endpoints import team_member_me

    caller_auth = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, user_id="alice@example.com"
    )

    # get_team_object raises 404 directly when the team is missing.
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(
            side_effect=HTTPException(
                status_code=404, detail={"error": "Team doesn't exist in db."}
            )
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await team_member_me(
                http_request=MagicMock(spec=Request),
                team_id="does-not-exist",
                user_api_key_dict=caller_auth,
            )
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_new_team_encrypts_callback_vars(
    mock_db_client, mock_admin_auth, monkeypatch
):
    """/team/new must encrypt callback_vars values before they reach the DB."""
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.common_utils.callback_utils import decrypt_callback_vars
    from litellm.proxy.management_endpoints.team_endpoints import new_team
    from litellm.proxy.utils import PrismaClient

    monkeypatch.setenv("LITELLM_SALT_KEY", "test-salt-32-bytes-aaaaaaaaaaaaaa")

    # Use the real jsonify helpers so the encrypted dict goes through the
    # actual JSON serialization production uses (catches non-serializable
    # ciphertext, missing fields, etc.).
    mock_db_client.jsonify_object = PrismaClient.jsonify_object.__get__(mock_db_client)
    mock_db_client.jsonify_team_object = PrismaClient.jsonify_team_object.__get__(
        mock_db_client
    )
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.db = MagicMock()
    mock_db_client.db.litellm_teamtable = MagicMock()
    team_create_result = MagicMock(team_id="team-456", object_permission_id=None)
    team_create_result.model_dump.return_value = {"team_id": "team-456"}
    mock_team_create = AsyncMock(return_value=team_create_result)
    mock_db_client.db.litellm_teamtable.create = mock_team_create
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable.update = AsyncMock(
        return_value=team_create_result
    )
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    team_request = NewTeamRequest(
        team_alias="my-team",
        metadata={
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success",
                    "callback_vars": {
                        "langfuse_public_key": "pk-real",
                        "langfuse_secret_key": "sk-real",
                    },
                }
            ]
        },
    )

    await new_team(
        data=team_request,
        http_request=MagicMock(spec=Request),
        user_api_key_dict=mock_admin_auth,
    )

    written = mock_team_create.call_args.kwargs["data"]
    # jsonify_team_object serializes the metadata dict to a JSON string before
    # the DB write, so we round-trip through json.loads to inspect it.
    metadata = json.loads(written["metadata"])
    cv = metadata["logging"][0]["callback_vars"]
    assert cv["langfuse_secret_key"] != "sk-real"
    recovered = decrypt_callback_vars(metadata)["logging"][0]["callback_vars"]
    assert recovered["langfuse_secret_key"] == "sk-real"


def _non_admin_auth():
    return UserAPIKeyAuth(
        user_id="u-team-admin", user_role=LitellmUserRoles.INTERNAL_USER
    )


def test_check_passthrough_routes_caller_permission_team():
    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.common_utils import (
        check_passthrough_routes_caller_permission,
    )

    admin = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    non_admin = _non_admin_auth()

    check_passthrough_routes_caller_permission(
        NewTeamRequest(allowed_passthrough_routes=["/foo/*"]), admin, entity="team"
    )

    check_passthrough_routes_caller_permission(
        NewTeamRequest(), non_admin, entity="team"
    )
    check_passthrough_routes_caller_permission(
        NewTeamRequest(allowed_passthrough_routes=[]), non_admin, entity="team"
    )

    with pytest.raises(HTTPException) as exc:
        check_passthrough_routes_caller_permission(
            NewTeamRequest(allowed_passthrough_routes=["/admin/*"]),
            non_admin,
            entity="team",
        )
    assert exc.value.status_code == 403
    assert "allowed_passthrough_routes" in str(exc.value.detail)
    assert "team" in str(exc.value.detail)

    with pytest.raises(HTTPException) as exc:
        check_passthrough_routes_caller_permission(
            NewTeamRequest(metadata={"allowed_passthrough_routes": ["/admin/*"]}),
            non_admin,
            entity="team",
        )
    assert exc.value.status_code == 403
    assert "metadata.allowed_passthrough_routes" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_new_team_blocks_non_admin_passthrough_routes(mock_db_client):
    """A non-proxy-admin cannot self-grant pass-through routes via /team/new."""
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, ProxyException
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints._check_user_team_limits",
        AsyncMock(return_value=None),
    ):
        with pytest.raises(ProxyException) as exc:
            await new_team(
                data=NewTeamRequest(
                    team_alias="t", allowed_passthrough_routes=["/admin/*"]
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )
    assert str(exc.value.code) == "403"
    assert "allowed_passthrough_routes" in str(exc.value.message)


@pytest.mark.asyncio
async def test_update_team_blocks_non_admin_passthrough_routes(mock_db_client):
    """Even a team manager (non-proxy-admin) cannot set pass-through routes via
    /team/update — the gate runs after TeamAccess.strongest_role."""
    from fastapi import Request

    from litellm.proxy._types import ProxyException, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    existing = MagicMock()
    existing.model_dump.return_value = {"team_id": "t1", "organization_id": "org-1"}
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)

    with _org_admins(("u-team-admin", "org-1")):
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(
                    team_id="t1", allowed_passthrough_routes=["/admin/*"]
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )
    assert str(exc.value.code) == "403"
    assert "allowed_passthrough_routes" in str(exc.value.message)


def test_check_disable_global_guardrails_caller_permission_team():
    from litellm.proxy.management_endpoints.common_utils import (
        check_disable_global_guardrails_caller_permission,
    )

    admin = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    non_admin = _non_admin_auth()

    check_disable_global_guardrails_caller_permission(True, {"disable_global_guardrails": True}, admin, entity="team")
    check_disable_global_guardrails_caller_permission(None, None, non_admin, entity="team")
    check_disable_global_guardrails_caller_permission(False, None, non_admin, entity="team")

    with pytest.raises(HTTPException) as exc:
        check_disable_global_guardrails_caller_permission(True, None, non_admin, entity="team")
    assert exc.value.status_code == 403
    assert "disable_global_guardrails" in str(exc.value.detail)
    assert "team" in str(exc.value.detail)

    with pytest.raises(HTTPException) as exc:
        check_disable_global_guardrails_caller_permission(
            None, {"disable_global_guardrails": True}, non_admin, entity="team"
        )
    assert exc.value.status_code == 403
    assert "disable_global_guardrails" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_new_team_blocks_non_admin_disable_global_guardrails(mock_db_client):
    """A non-proxy-admin cannot opt a team out of global guardrails via /team/new."""
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, ProxyException
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints._check_user_team_limits",
        AsyncMock(return_value=None),
    ):
        with pytest.raises(ProxyException) as exc:
            await new_team(
                data=NewTeamRequest(team_alias="t", disable_global_guardrails=True),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )
    assert str(exc.value.code) == "403"
    assert "disable_global_guardrails" in str(exc.value.message)


@pytest.mark.asyncio
async def test_update_team_blocks_non_admin_disable_global_guardrails(mock_db_client):
    """Even a team manager (non-proxy-admin) cannot set
    disable_global_guardrails via /team/update."""
    from fastapi import Request

    from litellm.proxy._types import ProxyException, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    existing = MagicMock()
    existing.model_dump.return_value = {"team_id": "t1", "organization_id": "org-1"}
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)

    with _org_admins(("u-team-admin", "org-1")):
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="t1", disable_global_guardrails=True),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )
    assert str(exc.value.code) == "403"
    assert "disable_global_guardrails" in str(exc.value.message)


def _wire_org_admin_dashboard_save(stack: ExitStack, stored: Mapping[str, object]) -> MagicMock:
    prisma: Final = _wire_update_team(stack, dict(stored))
    prisma.db.litellm_teamtable.find_unique.return_value.model_dump.return_value = {
        "team_id": "test_team_id",
        "team_alias": "test_team",
        "metadata": dict(stored),
        "organization_id": "org-1",
        "members_with_roles": [],
    }
    stack.enter_context(_org_admins(("team-admin", "org-1")))
    return prisma


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "sent", "refused"),
    [
        pytest.param({"disable_global_guardrails": True}, ["pii-mask"], True, id="kill-switch-with-new-opt-out"),
        pytest.param(
            {"disable_global_guardrails": True, "opted_out_global_guardrails": ["pii-mask"]},
            ["pii-mask", "toxicity"],
            True,
            id="kill-switch-with-added-opt-out",
        ),
        pytest.param(
            {"disable_global_guardrails": True, "opted_out_global_guardrails": ["pii-mask"]},
            ["pii-mask"],
            False,
            id="kill-switch-with-unchanged-opt-out",
        ),
    ],
)
async def test_org_admin_dashboard_save_of_a_kill_switched_team_enforces_opt_outs(
    stored: Mapping[str, object], sent: Sequence[str], refused: bool
) -> None:
    from litellm.proxy._types import ProxyException, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with ExitStack() as stack:
        prisma: Final = _wire_org_admin_dashboard_save(stack, stored)
        call: Final = update_team(
            data=UpdateTeamRequest(
                team_id="test_team_id",
                team_alias="renamed",
                metadata={
                    "guardrails": [],
                    "disable_global_guardrails": True,
                    "opted_out_global_guardrails": list(sent),
                },
            ),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )
        if refused:
            with pytest.raises((HTTPException, ProxyException)) as exc:
                await call
            prisma.db.litellm_teamtable.update.assert_not_awaited()
            assert "Only proxy admins can set `opted_out_global_guardrails` on a team." in str(
                exc.value.detail if isinstance(exc.value, HTTPException) else exc.value.message
            )
            return
        await call

    prisma.db.litellm_teamtable.update.assert_awaited()


@pytest.mark.asyncio
async def test_org_admin_cannot_add_an_opt_out_to_a_team_without_a_stored_kill_switch() -> None:
    from litellm.proxy._types import ProxyException, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with ExitStack() as stack:
        prisma: Final = _wire_org_admin_dashboard_save(stack, {})
        with pytest.raises((HTTPException, ProxyException)) as exc:
            await update_team(
                data=UpdateTeamRequest(
                    team_id="test_team_id",
                    team_alias="renamed",
                    metadata={"disable_global_guardrails": False, "opted_out_global_guardrails": ["pii-mask"]},
                ),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    prisma.db.litellm_teamtable.update.assert_not_awaited()
    assert "Only proxy admins can set `opted_out_global_guardrails` on a team." in str(
        exc.value.detail if isinstance(exc.value, HTTPException) else exc.value.message
    )


@pytest.mark.asyncio
async def test_new_team_blocks_org_admin_require_trace_id(mock_db_client: MagicMock) -> None:
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)

    with (
        _org_admins(("u-team-admin", "org-1")),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._should_auto_add_team_creator",
            return_value=False,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=MagicMock()),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._check_org_team_limits",
            new=AsyncMock(return_value=None),
        ),
    ):
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await new_team(
                data=NewTeamRequest(
                    team_alias="t",
                    organization_id="org-1",
                    require_trace_id=True,
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )

    assert str(exc.value.code) == "403"
    assert "Only proxy admins can set `require_trace_id` on a team." in str(exc.value.message)


@pytest.mark.asyncio
async def test_update_team_blocks_org_admin_require_trace_id_change(mock_db_client: MagicMock) -> None:
    existing: Final[MagicMock] = MagicMock()
    existing.metadata = {"require_trace_id": True}
    existing.model_dump.return_value = {
        "team_id": "t1",
        "organization_id": "org-1",
        "metadata": {"require_trace_id": True},
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)

    with _org_admins(("u-team-admin", "org-1")):
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="t1", require_trace_id=False),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )

    assert str(exc.value.code) == "403"
    assert "Only proxy admins can set `require_trace_id` on a team." in str(exc.value.message)


@pytest.mark.asyncio
async def test_new_team_blocks_org_admin_granting_s3_buckets(mock_db_client: MagicMock) -> None:
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)

    with (
        _org_admins(("u-team-admin", "org-1")),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._should_auto_add_team_creator",
            return_value=False,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=MagicMock()),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._check_org_team_limits",
            new=AsyncMock(return_value=None),
        ),
    ):
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await new_team(
                data=NewTeamRequest(
                    team_alias="t",
                    organization_id="org-1",
                    metadata={"allowed_s3_buckets": ["another-orgs-bucket"]},
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )

    assert str(exc.value.code) == "403"
    assert "Only proxy admins can set allowed_s3_buckets on a team." in str(exc.value.message)


@pytest.mark.asyncio
async def test_update_team_blocks_org_admin_widening_s3_buckets(mock_db_client: MagicMock) -> None:
    existing: Final[MagicMock] = MagicMock()
    existing.metadata = {"allowed_s3_buckets": ["team-a-bucket"]}
    existing.model_dump.return_value = {
        "team_id": "t1",
        "organization_id": "org-1",
        "metadata": {"allowed_s3_buckets": ["team-a-bucket"]},
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)

    with _org_admins(("u-team-admin", "org-1")):
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(
                    team_id="t1", metadata={"allowed_s3_buckets": ["team-a-bucket", "another-orgs-bucket"]}
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )

    assert str(exc.value.code) == "403"
    assert "Only proxy admins can set allowed_s3_buckets on a team." in str(exc.value.message)


@pytest.mark.asyncio
async def test_update_team_blocks_org_admin_null_metadata_clear_require_trace_id(
    mock_db_client: MagicMock,
) -> None:
    existing: Final[MagicMock] = MagicMock()
    existing.metadata = {"require_trace_id": True}
    existing.model_dump.return_value = {
        "team_id": "t1",
        "organization_id": "org-1",
        "metadata": {"require_trace_id": True},
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)

    with _org_admins(("u-team-admin", "org-1")):
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="t1", metadata=None),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )

    assert str(exc.value.code) == "403"
    assert "Only proxy admins can set `require_trace_id` on a team." in str(exc.value.message)


@pytest.mark.asyncio
async def test_update_team_ignores_explicit_null_require_trace_id_and_preserves_metadata(
    mock_db_client: MagicMock,
    mock_admin_auth: UserAPIKeyAuth,
    disable_audit_logging_for_mocked_team: None,
) -> None:
    mock_cache: Final[MagicMock]
    with (
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()),
    ):
        existing_team: Final[MagicMock] = MagicMock(
            team_id="trace-null-team",
            organization_id=None,
            model_id=None,
            metadata={"require_trace_id": True},
            members_with_roles=[],
            models=[],
        )
        existing_team.model_dump.return_value = {
            "team_id": "trace-null-team",
            "organization_id": None,
            "metadata": {"require_trace_id": True},
            "members_with_roles": [],
            "models": [],
        }
        mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
        mock_db_client.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()
        updated_team: Final[MagicMock] = MagicMock(
            team_id="trace-null-team",
            organization_id=None,
            litellm_model_table=None,
            metadata={"require_trace_id": True},
        )
        updated_team.model_dump.return_value = {
            "team_id": "trace-null-team",
            "organization_id": None,
            "metadata": {"require_trace_id": True},
        }
        mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=updated_team)

        await update_team(
            data=UpdateTeamRequest(team_id="trace-null-team", require_trace_id=None),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    written: Final = mock_db_client.db.litellm_teamtable.update.call_args.kwargs["data"]
    assert "require_trace_id" not in written
    assert written.get("metadata", existing_team.metadata)["require_trace_id"] is True
    assert updated_team.metadata["require_trace_id"] is True


def test_set_budget_reset_at_clears_when_budget_duration_null():
    """
    When budget_duration is explicitly set to null, _set_budget_reset_at
    should set budget_reset_at=None in updated_kv so Prisma clears it in the DB.
    """
    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import _set_budget_reset_at

    data = UpdateTeamRequest(team_id="test-team", budget_duration=None)
    updated_kv = {"team_id": "test-team", "budget_duration": None}

    _set_budget_reset_at(data, updated_kv, LiteLLM_TeamTable(team_id="test-team"))

    assert "budget_reset_at" in updated_kv
    assert updated_kv["budget_reset_at"] is None


def test_set_budget_reset_at_noop_when_budget_duration_not_sent():
    """
    When budget_duration is NOT sent (unset), _set_budget_reset_at should
    not add budget_reset_at to updated_kv.
    """
    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import _set_budget_reset_at

    data = UpdateTeamRequest(team_id="test-team")
    updated_kv = {"team_id": "test-team"}

    _set_budget_reset_at(data, updated_kv, LiteLLM_TeamTable(team_id="test-team"))

    assert "budget_reset_at" not in updated_kv


@pytest.mark.parametrize("saved_start", (None, "2026-07-15T12:00:00+00:00"))
def test_team_cap_edit_preserves_legacy_and_saved_window_boundaries(saved_start: str | None) -> None:
    from litellm.proxy._types import BudgetLimitEntry, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import _set_budget_reset_at
    from litellm.proxy.spend_tracking.budget_reservation import get_budget_window_start

    stored: Final = BudgetLimitEntry(
        budget_duration="30d", max_budget=10,
        reset_at=datetime(2026, 8, 14, 12, tzinfo=timezone.utc),
        window_start=datetime.fromisoformat(saved_start) if saved_start is not None else None,
    )
    request: Final = UpdateTeamRequest(
        team_id="test-team",
        budget_limits=[BudgetLimitEntry(
            budget_duration="30d", max_budget=20,
            reset_at=datetime(2099, 1, 1, tzinfo=timezone.utc),
            window_start=datetime(2098, 12, 1, tzinfo=timezone.utc),
        )],
    )
    updated: Final[dict[str, object]] = {}
    _set_budget_reset_at(request, updated, LiteLLM_TeamTable(team_id="test-team", budget_limits=[stored]))
    windows: Final = json.loads(str(updated["budget_limits"]))

    assert windows[0]["max_budget"] == 20
    assert windows[0]["reset_at"] == stored.reset_at.isoformat()
    assert windows[0].get("window_start") == saved_start
    assert get_budget_window_start(windows[0]) == get_budget_window_start(stored.model_dump())


def test_set_budget_reset_at_sets_value_when_budget_duration_provided():
    """
    When budget_duration is set to a valid string, _set_budget_reset_at
    should compute and set budget_reset_at.
    """
    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import _set_budget_reset_at

    data = UpdateTeamRequest(team_id="test-team", budget_duration="30d")
    updated_kv = {"team_id": "test-team", "budget_duration": "30d"}

    _set_budget_reset_at(data, updated_kv, LiteLLM_TeamTable(team_id="test-team"))

    assert "budget_reset_at" in updated_kv
    assert updated_kv["budget_reset_at"] is not None


@pytest.mark.parametrize(
    ("stored_duration", "stored_reset_at", "moves_reset"),
    [
        ("30d", datetime(2020, 1, 1, tzinfo=timezone.utc), False),
        ("30d", datetime(2020, 1, 1), False),
        ("30d", datetime(2099, 1, 1, tzinfo=timezone.utc), False),
        ("7d", datetime(2020, 1, 1, tzinfo=timezone.utc), True),
        ("30d", None, True),
    ],
)
def test_set_budget_reset_at_keeps_existing_reset_when_the_duration_is_resent(
    stored_duration: str, stored_reset_at: datetime | None, moves_reset: bool
) -> None:
    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import _set_budget_reset_at

    updated_kv: Final[dict[str, object]] = {"team_id": "test-team", "budget_duration": "30d"}

    _set_budget_reset_at(
        UpdateTeamRequest(team_id="test-team", budget_duration="30d"),
        updated_kv,
        LiteLLM_TeamTable(team_id="test-team", budget_duration=stored_duration, budget_reset_at=stored_reset_at),
    )

    reset_at: Final = updated_kv.get("budget_reset_at")
    assert (isinstance(reset_at, datetime) and reset_at > datetime.now(timezone.utc)) is moves_reset
    assert ("budget_reset_at" in updated_kv) is moves_reset


@pytest.mark.asyncio
async def test_clear_team_member_budget_duration_calls_update_budget():
    """
    When team_member_budget_duration is explicitly null and a budget row
    exists, clear_team_member_budget_fields should call update_budget
    with budget_duration=None and budget_reset_at=None.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key=MASTER_KEY,
        user_id="admin-user",
    )

    team_table = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-123"},
        members_with_roles=[],
    )

    updated_kv = {
        "team_id": "test-team",
        "team_member_budget_duration": None,
    }

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.update_budget",
        new_callable=AsyncMock,
    ) as mock_update_budget:
        result = await TeamMemberBudgetHandler.clear_team_member_budget_fields(
            team_table=team_table,
            user_api_key_dict=mock_user_api_key_dict,
            updated_kv=updated_kv,
            explicitly_set_fields={"team_member_budget_duration"},
        )

    mock_update_budget.assert_awaited_once()
    budget_request = mock_update_budget.call_args.kwargs["budget_obj"]
    assert budget_request.budget_id == "budget-123"
    assert "budget_duration" in budget_request.model_fields_set
    assert budget_request.budget_duration is None
    assert "budget_reset_at" in budget_request.model_fields_set
    assert budget_request.budget_reset_at is None
    assert "team_member_budget_duration" not in result


@pytest.mark.asyncio
async def test_clear_team_member_budget_clears_max_budget():
    """
    When team_member_budget is explicitly null, clear_team_member_budget_fields
    should call update_budget with max_budget=None.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key=MASTER_KEY,
        user_id="admin-user",
    )

    team_table = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-456"},
        members_with_roles=[],
    )

    updated_kv = {
        "team_id": "test-team",
        "team_member_budget": None,
    }

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.update_budget",
        new_callable=AsyncMock,
    ) as mock_update_budget:
        result = await TeamMemberBudgetHandler.clear_team_member_budget_fields(
            team_table=team_table,
            user_api_key_dict=mock_user_api_key_dict,
            updated_kv=updated_kv,
            explicitly_set_fields={"team_member_budget"},
        )

    mock_update_budget.assert_awaited_once()
    budget_request = mock_update_budget.call_args.kwargs["budget_obj"]
    assert budget_request.budget_id == "budget-456"
    assert "max_budget" in budget_request.model_fields_set
    assert budget_request.max_budget is None
    assert "team_member_budget" not in result


@pytest.mark.asyncio
async def test_clear_team_member_rpm_tpm_limits():
    """
    When team_member_rpm_limit and team_member_tpm_limit are explicitly null,
    clear_team_member_budget_fields should clear both on the budget row.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key=MASTER_KEY,
        user_id="admin-user",
    )

    team_table = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-789"},
        members_with_roles=[],
    )

    updated_kv = {
        "team_id": "test-team",
        "team_member_rpm_limit": None,
        "team_member_tpm_limit": None,
    }

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.update_budget",
        new_callable=AsyncMock,
    ) as mock_update_budget:
        result = await TeamMemberBudgetHandler.clear_team_member_budget_fields(
            team_table=team_table,
            user_api_key_dict=mock_user_api_key_dict,
            updated_kv=updated_kv,
            explicitly_set_fields={"team_member_rpm_limit", "team_member_tpm_limit"},
        )

    mock_update_budget.assert_awaited_once()
    budget_request = mock_update_budget.call_args.kwargs["budget_obj"]
    assert budget_request.budget_id == "budget-789"
    assert "rpm_limit" in budget_request.model_fields_set
    assert budget_request.rpm_limit is None
    assert "tpm_limit" in budget_request.model_fields_set
    assert budget_request.tpm_limit is None
    assert "team_member_rpm_limit" not in result
    assert "team_member_tpm_limit" not in result


@pytest.mark.asyncio
async def test_clear_all_team_member_fields_at_once():
    """
    When all team_member fields are explicitly null, all corresponding
    budget row fields should be cleared in a single update.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key=MASTER_KEY,
        user_id="admin-user",
    )

    team_table = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-all"},
        members_with_roles=[],
    )

    updated_kv = {
        "team_id": "test-team",
        "team_member_budget": None,
        "team_member_budget_duration": None,
        "team_member_rpm_limit": None,
        "team_member_tpm_limit": None,
    }

    all_fields = {
        "team_member_budget",
        "team_member_budget_duration",
        "team_member_rpm_limit",
        "team_member_tpm_limit",
    }

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.update_budget",
        new_callable=AsyncMock,
    ) as mock_update_budget:
        result = await TeamMemberBudgetHandler.clear_team_member_budget_fields(
            team_table=team_table,
            user_api_key_dict=mock_user_api_key_dict,
            updated_kv=updated_kv,
            explicitly_set_fields=all_fields,
        )

    mock_update_budget.assert_awaited_once()
    budget_request = mock_update_budget.call_args.kwargs["budget_obj"]
    assert budget_request.budget_id == "budget-all"
    assert budget_request.max_budget is None
    assert budget_request.budget_duration is None
    assert budget_request.budget_reset_at is None
    assert budget_request.rpm_limit is None
    assert budget_request.tpm_limit is None
    for field in all_fields:
        assert field not in result


@pytest.mark.asyncio
async def test_team_member_budget_duration_not_sent_does_not_update():
    """
    When team_member_budget_duration is NOT sent in the request, no budget
    update should occur and the field should not appear in updated_kv.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    updated_kv = {"team_id": "test-team", "max_budget": 200}

    _team_member_fields_in_request = {
        field
        for field in [
            "team_member_budget",
            "team_member_rpm_limit",
            "team_member_tpm_limit",
            "team_member_budget_duration",
        ]
        if field in updated_kv
    }

    assert len(_team_member_fields_in_request) == 0

    TeamMemberBudgetHandler._clean_team_member_fields(updated_kv)

    assert "team_member_budget_duration" not in updated_kv
    assert "team_member_budget" not in updated_kv


@pytest.mark.asyncio
async def test_clear_team_member_budget_fields_no_budget_row_skips_update():
    from litellm.proxy.management_endpoints.team_endpoints import (
        TeamMemberBudgetHandler,
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key=MASTER_KEY,
        user_id="admin-user",
    )

    team_table = LiteLLM_TeamTable(
        team_id="test-team",
        metadata=None,
        members_with_roles=[],
    )

    updated_kv = {
        "team_id": "test-team",
        "team_member_budget": None,
        "team_member_rpm_limit": None,
    }

    with patch(
        "litellm.proxy.management_endpoints.budget_management_endpoints.update_budget",
        new_callable=AsyncMock,
    ) as mock_update_budget:
        result = await TeamMemberBudgetHandler.clear_team_member_budget_fields(
            team_table=team_table,
            user_api_key_dict=mock_user_api_key_dict,
            updated_kv=updated_kv,
            explicitly_set_fields={"team_member_budget", "team_member_rpm_limit"},
        )

    mock_update_budget.assert_not_awaited()
    assert "team_member_budget" not in result
    assert "team_member_rpm_limit" not in result


@pytest.mark.asyncio
async def test_team_info_forwards_key_limit_to_get_data():
    """/team/info must thread its ``key_limit`` query param into the key
    lookup so the database caps how many keys are returned for the team.
    """
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=LiteLLM_TeamTable(team_id="team-1")
    )
    mock_prisma.get_data = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch.object(
            team_endpoints, "get_all_team_memberships", AsyncMock(return_value=[])
        ),
    ):
        await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-1",
            key_limit=7,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert mock_prisma.get_data.await_args.kwargs["limit"] == 7


@pytest.mark.asyncio
async def test_team_info_returns_model_aliases():
    """/team/info must join LiteLLM_ModelTable so the response exposes the team's
    current model aliases; without the ``litellm_model_table`` include the field
    comes back null and the Admin UI can never display them.
    """
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    team_row = LiteLLM_TeamTable(
        team_id="team-1",
        litellm_model_table=LiteLLM_ModelTable(
            id=1,
            model_aliases={"gpt-4o": "gpt-4o-team-1"},
            created_by="admin",
            updated_by="admin",
        ),
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.get_data = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch.object(
            team_endpoints, "get_all_team_memberships", AsyncMock(return_value=[])
        ),
    ):
        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-1",
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    include = mock_prisma.db.litellm_teamtable.find_unique.await_args.kwargs["include"]
    assert include["litellm_model_table"] is True

    litellm_model_table = response["team_info"].litellm_model_table
    assert litellm_model_table is not None
    assert litellm_model_table.model_aliases == {"gpt-4o": "gpt-4o-team-1"}


@pytest.mark.asyncio
async def test_team_info_hydrates_member_names_and_emails_from_the_user_table():
    """/team/info must attach each member's display name and fill in emails missing
    from the members_with_roles snapshot.

    members_with_roles is written at add-time, so it never carries user_alias and a
    member added by user_id alone carries user_email=None forever. Without this join
    the Admin UI's member table can only show emails. A stored email is left exactly
    as-is.
    """
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    team_row = LiteLLM_TeamTable(
        team_id="team-1",
        members_with_roles=[
            Member(user_id="no-email-on-roster", role="admin"),
            Member(user_id="already-stored", user_email="stored@example.com", role="user"),
        ],
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.get_data = AsyncMock(return_value=[])

    find_many = AsyncMock(
        return_value=[
            _user_row("no-email-on-roster", "real@example.com", "Real Person"),
            _user_row("already-stored", "current@example.com", "Stored Person"),
        ]
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch.object(team_endpoints, "get_all_team_memberships", AsyncMock(return_value=[])),
        patch.object(team_endpoints, "UserRepository") as repo,
    ):
        repo.return_value.table.find_many = find_many

        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-1",
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    members = response["team_info"].members_with_roles
    assert [(m.user_id, m.user_email, m.user_alias) for m in members] == [
        ("no-email-on-roster", "real@example.com", "Real Person"),
        ("already-stored", "stored@example.com", "Stored Person"),
    ]
    find_many.assert_awaited_once()
    assert find_many.await_args.kwargs["where"] == {"user_id": {"in": ["already-stored", "no-email-on-roster"]}}


@pytest.mark.asyncio
async def test_update_model_table_clears_aliases_with_empty_map():
    """``model_aliases={}`` on /team/update must persist an empty map (json.dumps({}))
    so existing aliases are cleared, while ``model_aliases=None`` must be a no-op that
    leaves the model table untouched.
    """
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_modeltable.create = AsyncMock()
    mock_prisma.db.litellm_modeltable.upsert = AsyncMock(
        return_value=MagicMock(id="model-123")
    )
    user_api_key_dict = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"
    )

    returned_model_id = await _update_model_table(
        data=UpdateTeamRequest(team_id="team-1", model_aliases={}),
        model_id="model-123",
        prisma_client=mock_prisma,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name="default_user_id",
    )

    mock_prisma.db.litellm_modeltable.upsert.assert_awaited_once()
    upsert_kwargs = mock_prisma.db.litellm_modeltable.upsert.await_args.kwargs
    assert upsert_kwargs["where"] == {"id": "model-123"}
    assert upsert_kwargs["data"]["update"]["model_aliases"] == json.dumps({})
    assert upsert_kwargs["data"]["create"]["model_aliases"] == json.dumps({})
    assert returned_model_id == "model-123"

    mock_prisma.db.litellm_modeltable.create.reset_mock()
    mock_prisma.db.litellm_modeltable.upsert.reset_mock()

    noop_model_id = await _update_model_table(
        data=UpdateTeamRequest(team_id="team-1", model_aliases=None),
        model_id="model-123",
        prisma_client=mock_prisma,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name="default_user_id",
    )

    mock_prisma.db.litellm_modeltable.create.assert_not_called()
    mock_prisma.db.litellm_modeltable.upsert.assert_not_called()
    assert noop_model_id == "model-123"


class TestEmitTeamMembersMetric:
    """The _emit_team_members_metric seam between the team handlers and Prometheus."""

    @pytest.fixture
    def restore_callbacks(self):
        import litellm

        original = litellm.callbacks
        yield
        litellm.callbacks = original

    def _team(self, member_count):
        return LiteLLM_TeamTable(
            team_id="team-x",
            team_alias="X",
            members_with_roles=[
                Member(user_id=f"u{i}", role="user") for i in range(member_count)
            ],
        )

    def test_emits_with_team_when_logger_registered(self, restore_callbacks):
        import litellm
        from litellm.integrations.prometheus import PrometheusLogger
        from litellm.proxy.management_endpoints.team_endpoints import (
            _emit_team_members_metric,
        )

        fake_logger = MagicMock(spec=PrometheusLogger)
        litellm.callbacks = [fake_logger]

        team = self._team(3)
        _emit_team_members_metric(team)

        fake_logger.set_team_members_metric.assert_called_once_with(team)

    def test_noop_when_no_logger_registered(self, restore_callbacks):
        import litellm
        from litellm.proxy.management_endpoints.team_endpoints import (
            _emit_team_members_metric,
        )

        litellm.callbacks = []
        # Must not raise when Prometheus is not enabled.
        _emit_team_members_metric(self._team(2))

    def test_metric_failure_does_not_break_request(self, restore_callbacks):
        import litellm
        from litellm.integrations.prometheus import PrometheusLogger
        from litellm.proxy.management_endpoints.team_endpoints import (
            _emit_team_members_metric,
        )

        fake_logger = MagicMock(spec=PrometheusLogger)
        fake_logger.set_team_members_metric.side_effect = Exception("boom")
        litellm.callbacks = [fake_logger]

        # A metric failure must be swallowed, not propagated to the handler.
        _emit_team_members_metric(self._team(1))
        fake_logger.set_team_members_metric.assert_called_once()


@pytest.mark.asyncio
async def test_new_team_rejects_reserved_ui_session_team_id():
    """
    /team/new must reject team_id "litellm-dashboard" (UI_TEAM_ID): it is the
    virtual team stamped on every UI dashboard session token, so a real DB row
    with that id would bind its budget and permissions to every UI session.
    """
    from fastapi import Request

    from litellm.proxy._types import UI_TEAM_ID, NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    team_request = NewTeamRequest(
        team_alias="dashboard-clone",
        team_id=UI_TEAM_ID,
    )
    dummy_request = MagicMock(spec=Request)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
    ):
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_license.is_team_count_over_limit.return_value = False
        mock_prisma.get_data = AsyncMock(return_value=None)

        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=team_request,
                http_request=dummy_request,
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN
                ),
            )

        assert exc_info.value.code == "400"
        assert "reserved" in str(exc_info.value.message)
        mock_prisma.get_data.assert_not_called()


@pytest.mark.parametrize("team_id", ["", "   "])
def test_new_team_request_blank_team_id_is_unset(team_id: str) -> None:
    from litellm.proxy._types import NewTeamRequest

    assert NewTeamRequest(team_alias="t", team_id=team_id).team_id is None
    assert NewTeamRequest(team_id="custom").team_id == "custom"


# ---------------------------------------------------------------------------
# PATCH /team/{team_id} — RFC 7386 JSON Merge Patch
#
# The new PATCH endpoint delegates to the same write path as POST /team/update;
# the single intended divergence is metadata. POST replaces the metadata column
# wholesale, PATCH merges it per RFC 7386 (omit preserves, null deletes, value
# overwrites, recursing into nested objects). Every other field must behave
# identically. Each test drives BOTH endpoints against an identical mocked team
# and asserts on the exact dict handed to litellm_teamtable.update.
# ---------------------------------------------------------------------------

_PATCH_TEAM_ID = "team-merge-patch-test"
_ABSENT = object()


async def _drive_team_write(
    kind,
    *,
    existing_metadata=None,
    existing_kwargs=None,
    payload=None,
    raw_body=None,
    user=None,
    find_returns_none=False,
    mock_sink=None,
):
    """Drive POST ``update_team`` or PATCH ``patch_team`` against a mocked team.

    Returns ``(endpoint_result, update_mock)``; propagates whatever the endpoint
    raises. Inspect ``update_mock.call_args.kwargs["data"]`` for the DB write.
    Pass a dict as ``mock_sink`` to receive the update mock even when the
    endpoint raises.
    """
    from unittest.mock import AsyncMock, MagicMock, Mock
    from unittest.mock import patch as _patch

    from fastapi import Request

    from litellm.proxy._types import (
        LiteLLM_TeamTable,
        LitellmUserRoles,
        PatchTeamRequest,
        UpdateTeamRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.team_endpoints import (
        patch_team,
        update_team,
    )

    existing = LiteLLM_TeamTable(
        team_id=_PATCH_TEAM_ID,
        team_alias="t",
        metadata=existing_metadata,
        organization_id=None,
        **(existing_kwargs or {}),
    )
    auth = user or UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="u")
    user_api_key_cache: Final = MagicMock()
    user_api_key_cache.async_delete_cache = AsyncMock()

    with (
        _patch("litellm.proxy.proxy_server.prisma_client") as pc,
        _patch("litellm.proxy.proxy_server.llm_router", None),
        _patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache),
        _patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
        _patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        _patch(
            "litellm.proxy.management_endpoints.team_endpoints.refresh_cached_team",
            new=AsyncMock(),
        ),
    ):
        pc.db.litellm_budgettable.find_unique = AsyncMock(return_value=None)
        pc.db.litellm_teammembership.find_many = AsyncMock(return_value=[])
        pc.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=None if find_returns_none else existing
        )
        pc.db.litellm_teamtable.update = AsyncMock(
            return_value=LiteLLM_TeamTable(team_id=_PATCH_TEAM_ID, team_alias="t")
        )
        pc.jsonify_team_object = MagicMock(side_effect=lambda db_data: db_data)
        _wire_team_metadata_statement(pc)
        if mock_sink is not None:
            mock_sink["update"] = pc.db.litellm_teamtable.update
            mock_sink["execute_raw"] = pc.db.execute_raw

        req = Mock(spec=Request)
        if kind == "post":
            result = await update_team(
                data=UpdateTeamRequest(team_id=_PATCH_TEAM_ID, **(payload or {})),
                http_request=req,
                user_api_key_dict=auth,
                litellm_changed_by=None,
            )
        else:
            body = raw_body if raw_body is not None else dict(payload or {})
            result = await patch_team(
                team_id=_PATCH_TEAM_ID,
                data=PatchTeamRequest.model_validate(body),
                http_request=req,
                user_api_key_dict=auth,
                litellm_changed_by=None,
            )
        return result, pc.db.litellm_teamtable.update


def _wire_team_metadata_statement(prisma: MagicMock) -> None:
    prisma.db.execute_raw = AsyncMock(return_value=1)
    prisma.db.batch_ = lambda: QueuedBatch(prisma.db)
    prisma.writer_db.litellm_teamtable.find_unique = AsyncMock(
        side_effect=lambda **_: prisma.db.litellm_teamtable.update.return_value
    )


def _metadata_after_team_write(update: AsyncMock, execute_raw: AsyncMock, row_metadata: object) -> object:
    statement: Final = execute_raw.await_args
    if statement is None or statement.args[0] != _WRITE_TEAM_METADATA_KEEPING_TOOL_BLOCK_SQL:
        written: Final = update.call_args.kwargs["data"]
        return written["metadata"] if "metadata" in written else _ABSENT
    sent_json, key, _ = statement.args[1:]
    sent: Final = None if sent_json is None else json.loads(sent_json)
    stored_block: Final = row_metadata.get(key) if isinstance(row_metadata, Mapping) else None
    kept: Final = [entry for entry in stored_block if isinstance(entry, str)] if isinstance(stored_block, list) else []
    return {**(sent or {}), key: kept} if kept else sent


async def _written_metadata(kind, existing_metadata, body):
    sink: Final[dict[str, AsyncMock]] = {}
    await _drive_team_write(kind, existing_metadata=existing_metadata, payload=body, mock_sink=sink)
    return _metadata_after_team_write(sink["update"], sink["execute_raw"], existing_metadata)


# (label, existing_metadata, merge_patch_body, expected_POST_metadata, expected_PATCH_metadata)
_METADATA_MAPPING = [
    (
        "omit-metadata-preserves-in-both",
        {"cost_center": "1234"},
        {"tpm_limit": 5},
        _ABSENT,  # POST: metadata column left untouched
        _ABSENT,  # PATCH: metadata column left untouched
    ),
    (
        "add-key-POST-wipes-others-PATCH-preserves",
        {"cost_center": "1234", "foo": "bar"},
        {"metadata": {"foo": "baz"}},
        {"foo": "baz"},  # POST replaces wholesale -> cost_center wiped
        {"cost_center": "1234", "foo": "baz"},  # PATCH merges -> cost_center kept
    ),
    (
        "overwrite-plus-null-delete-plus-add",
        {"cost_center": "1234", "foo": "bar"},
        {"metadata": {"cost_center": "9999", "foo": None, "new": "x"}},
        {"cost_center": "9999", "foo": None, "new": "x"},  # POST stores the literal null
        {"cost_center": "9999", "new": "x"},  # PATCH deletes foo via null
    ),
    (
        "null-delete-one-key",
        {"a": 1, "b": 2},
        {"metadata": {"b": None}},
        {"b": None},  # POST wholesale replace -> only b:null survives
        {"a": 1},  # PATCH deletes b, preserves a
    ),
    (
        "nested-object-deep-merge",
        {"settings": {"x": 1, "y": 2}},
        {"metadata": {"settings": {"y": 3, "z": 4}}},
        {"settings": {"y": 3, "z": 4}},  # POST replaces the nested object wholesale
        {"settings": {"x": 1, "y": 3, "z": 4}},  # PATCH deep-merges the nested object
    ),
    (
        "nested-object-null-delete",
        {"settings": {"x": 1, "y": 2}},
        {"metadata": {"settings": {"x": None}}},
        {"settings": {"x": None}},  # POST wholesale
        {"settings": {"y": 2}},  # PATCH deletes nested key, keeps sibling
    ),
    (
        "empty-object-POST-clears-PATCH-noops",
        {"a": 1},
        {"metadata": {}},
        {},  # POST replaces with an empty object
        {"a": 1},  # PATCH: an empty patch is a no-op
    ),
    (
        "metadata-null-clears-in-both",
        {"a": 1},
        {"metadata": None},
        None,  # POST clears the column
        {},  # PATCH: an RFC 7386 null patch clears every key, as an empty object since the column is not nullable
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "label, existing_metadata, body, expected_post, expected_patch",
    _METADATA_MAPPING,
    ids=[row[0] for row in _METADATA_MAPPING],
)
async def test_post_vs_patch_metadata_write_mapping(
    label, existing_metadata, body, expected_post, expected_patch
):
    """Exhaustive map: POST replaces metadata wholesale, PATCH merges per RFC 7386."""
    post_meta = await _written_metadata("post", existing_metadata, body)
    patch_meta = await _written_metadata("patch", existing_metadata, body)

    assert post_meta == expected_post, f"POST metadata mismatch for '{label}'"
    assert patch_meta == expected_patch, f"PATCH metadata mismatch for '{label}'"


@pytest.mark.asyncio
async def test_patch_preserves_required_metadata_key_that_post_would_wipe():
    """The reason PATCH exists: editing one metadata key must not silently drop
    the others, which POST /team/update does because it replaces wholesale."""
    existing = {"cost_center": "FINOPS-1", "team_notes": "keep me"}
    body = {"metadata": {"team_notes": "edited"}}

    post_meta = await _written_metadata("post", existing, body)
    patch_meta = await _written_metadata("patch", existing, body)

    assert post_meta == {"team_notes": "edited"}
    assert "cost_center" not in post_meta  # wiped by POST
    assert patch_meta == {"cost_center": "FINOPS-1", "team_notes": "edited"}  # preserved by PATCH


_STORED_METADATA_WITH_BUDGET: Final = {
    "team_member_budget_id": "budget-existing-123",
    "team_member_key_duration": "30d",
    "logging": [{"callback_name": "langfuse", "callback_type": "success"}],
    "cost_center": "cc-1234",
}


async def _written_metadata_with_budget(kind, body, stored=_STORED_METADATA_WITH_BUDGET):
    """Like ``_written_metadata`` but the team already owns a member budget row."""
    from litellm.proxy._types import LiteLLM_BudgetTable

    with (
        patch("litellm.proxy.proxy_server.premium_user", True),  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch(  # test-quality-ok: update_team imports update_budget at call time; the module attribute is its only seam
            "litellm.proxy.management_endpoints.budget_management_endpoints.update_budget",
            AsyncMock(return_value=LiteLLM_BudgetTable(budget_id="budget-existing-123")),
        ),
    ):
        return await _written_metadata(kind, dict(stored), body)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["post", "patch"])
@pytest.mark.parametrize(
    "body",
    [
        {"team_member_budget": 50.0},
        {"team_member_budget_duration": "1d"},
        {"team_member_tpm_limit": 500},
        {"team_member_rpm_limit": 5},
    ],
    ids=lambda body: next(iter(body)),
)
async def test_team_member_budget_only_update_preserves_stored_metadata(kind, body):
    """LIT-5150: a budget-only update that omits ``metadata`` must not replace the
    stored metadata JSON with just ``{"team_member_budget_id": ...}``."""
    assert await _written_metadata_with_budget(kind, body) == _STORED_METADATA_WITH_BUDGET


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["post", "patch"])
async def test_team_member_key_duration_only_update_preserves_stored_metadata(kind):
    """LIT-5150: a metadata-backed field sent alone is merged into the stored
    metadata instead of becoming the whole metadata JSON."""
    written = await _written_metadata_with_budget(kind, {"team_member_key_duration": "7d"})

    assert written == {**_STORED_METADATA_WITH_BUDGET, "team_member_key_duration": "7d"}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["post", "patch"])
async def test_explicit_null_metadata_with_budget_field_still_clears_metadata(kind):
    """``metadata: null`` is an explicit clear, so only the server-owned budget link survives."""
    written = await _written_metadata_with_budget(kind, {"metadata": None, "team_member_budget": 7.0})

    assert written == {"team_member_budget_id": "budget-existing-123"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_block", [{}, {"blocked_ai_tools": ["copilot"]}], ids=["unblocked", "blocked"])
async def test_patch_metadata_null_keeps_only_the_member_budget_link(stored_block: dict[str, object]) -> None:
    written = await _written_metadata_with_budget(
        "patch", {"metadata": None}, {**_STORED_METADATA_WITH_BUDGET, **stored_block}
    )

    assert written == {"team_member_budget_id": "budget-existing-123"}


@pytest.mark.asyncio
async def test_metadata_only_update_keeps_team_member_budget_link():
    """LIT-5150: rewriting metadata without any team member field must not drop the
    server-owned ``team_member_budget_id``, or the member budget silently resets."""
    body = {"metadata": {"cost_center": "cc-9999"}}

    post_meta = await _written_metadata_with_budget("post", body)
    patch_meta = await _written_metadata_with_budget("patch", body)

    assert post_meta == {"cost_center": "cc-9999", "team_member_budget_id": "budget-existing-123"}
    assert patch_meta == {**_STORED_METADATA_WITH_BUDGET, "cost_center": "cc-9999"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, field, expected",
    [
        ({"tpm_limit": 50}, "tpm_limit", 50),
        ({"tpm_limit": None}, "tpm_limit", None),
        ({"models": ["gpt-4", "claude-3"]}, "models", ["gpt-4", "claude-3"]),
        ({"blocked": True}, "blocked", True),
        ({"max_budget": 10.0}, "max_budget", 10.0),
    ],
)
async def test_top_level_fields_identical_post_and_patch(body, field, expected):
    """Non-metadata fields are unaffected by merge semantics: value overwrites in both,
    and neither touches metadata when the patch omits it."""
    _, post_update = await _drive_team_write("post", existing_metadata={"k": "v"}, payload=body)
    _, patch_update = await _drive_team_write("patch", existing_metadata={"k": "v"}, payload=body)
    post_written = post_update.call_args.kwargs["data"]
    patch_written = patch_update.call_args.kwargs["data"]

    assert post_written[field] == expected
    assert patch_written[field] == expected
    assert "metadata" not in post_written
    assert "metadata" not in patch_written


@pytest.mark.asyncio
async def test_patch_strips_system_managed_metadata_key_like_post():
    """A caller cannot inject/overwrite server-owned keys via PATCH any more than
    via POST: the stored team_member_budget_id wins over the caller's value in both."""
    existing = {"team_member_budget_id": "budget-123", "cost_center": "1234"}
    body = {"metadata": {"team_member_budget_id": "HACKED", "cost_center": "9999"}}

    post_meta = await _written_metadata("post", existing, body)
    patch_meta = await _written_metadata("patch", existing, body)

    assert post_meta == {"cost_center": "9999", "team_member_budget_id": "budget-123"}
    assert patch_meta == {"cost_center": "9999", "team_member_budget_id": "budget-123"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"json": ["not", "an", "object"]},
        {"json": "a-string"},
        {"json": 42},
        {"content": b"{not json"},
        {"json": {"tpm_limit": "not-an-int"}},
    ],
    ids=["list", "string", "number", "malformed-json", "wrong-field-type"],
)
def test_patch_rejects_a_malformed_body_with_422(kwargs):
    """The body is a declared parameter, so FastAPI rejects a malformed one before the
    handler runs. This is the same 422 POST /team/update already returns; the route
    previously answered 400 here and 500 for a wrongly typed field, reporting a caller
    mistake as a server fault."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from litellm.proxy._types import PatchTeamRequest

    app = FastAPI()

    @app.patch("/team/{team_id}")
    async def _route(team_id: str, data: PatchTeamRequest):  # pragma: no cover - schema only
        return {}

    response = TestClient(app).patch("/team/abc", **kwargs)

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_patch_rejects_team_id_mismatch_between_path_and_body():
    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException) as exc:
        await _drive_team_write(
            "patch",
            existing_metadata={"a": 1},
            raw_body={"team_id": "some-other-team", "tpm_limit": 5},
        )
    assert exc.value.code == "400" or exc.value.code == 400


@pytest.mark.asyncio
async def test_patch_accepts_matching_team_id_in_body():
    """A body team_id equal to the path is tolerated and does not leak into the write."""
    _, update_mock = await _drive_team_write(
        "patch",
        existing_metadata={"a": 1},
        raw_body={"team_id": _PATCH_TEAM_ID, "tpm_limit": 7},
    )
    written = update_mock.call_args.kwargs["data"]
    assert written["tpm_limit"] == 7


@pytest.mark.asyncio
async def test_patch_team_not_found_returns_404():
    from litellm.proxy._types import ProxyException

    # metadata present -> patch_team does its own existence check
    with pytest.raises(ProxyException) as exc:
        await _drive_team_write(
            "patch", raw_body={"metadata": {"cost_center": "1"}}, find_returns_none=True
        )
    assert exc.value.code == "404" or exc.value.code == 404

    # metadata absent -> existence check happens in the delegated update_team
    with pytest.raises(ProxyException) as exc2:
        await _drive_team_write("patch", raw_body={"tpm_limit": 5}, find_returns_none=True)
    assert exc2.value.code == "404" or exc2.value.code == 404


@pytest.mark.asyncio
async def test_patch_enforces_team_access_via_delegation():
    """PATCH inherits POST's team-level RBAC: a caller who is neither proxy admin,
    team admin, nor org admin of the team is rejected."""
    from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth

    outsider = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="outsider")
    with pytest.raises(ProxyException) as exc:
        await _drive_team_write(
            "patch", raw_body={"tpm_limit": 5}, user=outsider
        )
    assert exc.value.code == "403" or exc.value.code == 403


@pytest.mark.asyncio
async def test_patch_returns_full_team_object_not_wrapper():
    """Per REST convention the PATCH response is the full team, not POST's
    {"team_id", "data"} envelope."""
    from litellm.proxy._types import LiteLLM_TeamTable

    result, _ = await _drive_team_write(
        "patch", existing_metadata={"a": 1}, raw_body={"metadata": {"b": 2}}
    )
    assert isinstance(result, LiteLLM_TeamTable)
    assert result.team_id == _PATCH_TEAM_ID


# ---------------------------------------------------------------------------
# custom_team_metadata_validate wiring: the configured validator must gate
# every team write path (POST /team/new, POST /team/update, PATCH /team/{id})
# and must see the metadata that will actually be written.
# ---------------------------------------------------------------------------

from contextlib import contextmanager

from litellm.proxy.management_helpers.team_metadata_validation import (
    TEAM_METADATA_VALIDATOR_REGISTRY,
    TeamMetadataValidationResult,
)


@contextmanager
def _configured_team_metadata_validator(validator):
    TEAM_METADATA_VALIDATOR_REGISTRY.set(validator)
    try:
        with (
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.proxy.proxy_server.general_settings", {}),
        ):
            yield
    finally:
        TEAM_METADATA_VALIDATOR_REGISTRY.set(None)


def _recording_validator(recorded, valid=True, error_message=None):
    async def validator(payload):
        recorded.append(payload)
        return TeamMetadataValidationResult(valid=valid, error_message=error_message)

    return validator


@pytest.mark.asyncio
async def test_update_validator_sees_replacement_on_post_and_merged_on_patch():
    """POST hands the validator the wholesale replacement; PATCH hands it the
    RFC 7386 merged result including preserved keys."""
    existing = {"cost_center": "OLD", "keep": 1}
    body = {"metadata": {"cost_center": "NEW"}}

    recorded_post = []
    with _configured_team_metadata_validator(_recording_validator(recorded_post)):
        await _drive_team_write("post", existing_metadata=existing, payload=body)

    recorded_patch = []
    with _configured_team_metadata_validator(_recording_validator(recorded_patch)):
        await _drive_team_write("patch", existing_metadata=existing, payload=body)

    assert len(recorded_post) == 1
    assert recorded_post[0].operation == "update"
    assert recorded_post[0].metadata == {"cost_center": "NEW"}
    assert recorded_post[0].existing_metadata == existing

    assert len(recorded_patch) == 1
    assert recorded_patch[0].operation == "update"
    assert recorded_patch[0].metadata == {"cost_center": "NEW", "keep": 1}
    assert recorded_patch[0].existing_metadata == existing


@pytest.mark.asyncio
async def test_patch_null_delete_removes_key_from_validated_metadata():
    """Deleting a key via PATCH null must be visible to the validator as the
    key's absence in the resulting metadata, so a required key cannot be
    silently dropped."""
    recorded = []
    with _configured_team_metadata_validator(_recording_validator(recorded)):
        await _drive_team_write(
            "patch",
            existing_metadata={"cost_center": "OLD", "keep": 1},
            payload={"metadata": {"cost_center": None}},
        )

    assert len(recorded) == 1
    assert recorded[0].metadata == {"keep": 1}
    assert recorded[0].existing_metadata == {"cost_center": "OLD", "keep": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["post", "patch"])
async def test_update_without_metadata_skips_validator(kind):
    recorded = []
    with _configured_team_metadata_validator(_recording_validator(recorded)):
        await _drive_team_write(kind, existing_metadata={"k": "v"}, payload={"tpm_limit": 5})

    assert recorded == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["post", "patch"])
async def test_update_validator_rejection_blocks_db_write(kind):
    recorded = []
    validator = _recording_validator(recorded, valid=False, error_message="cost center rejected, contact FinOps")
    sink = {}

    with _configured_team_metadata_validator(validator):
        with pytest.raises(ProxyException) as exc_info:
            await _drive_team_write(
                kind,
                existing_metadata={"cost_center": "OLD"},
                payload={"metadata": {"cost_center": "BAD"}},
                mock_sink=sink,
            )

    assert str(exc_info.value.code) == "400"
    assert "cost center rejected, contact FinOps" in str(exc_info.value.message)
    assert len(recorded) == 1
    sink["update"].assert_not_awaited()


@pytest.mark.asyncio
async def test_new_team_validator_runs_without_metadata_and_rejection_blocks_create():
    """Create always validates, even when the request carries no metadata, so a
    required-key policy can reject a team created without one."""
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    recorded = []
    validator = _recording_validator(recorded, valid=False, error_message="cost_center is required")

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        _configured_team_metadata_validator(validator),
    ):
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_prisma.db.litellm_teamtable.create = AsyncMock()
        _wire_team_create_tx(mock_prisma)
        mock_license.is_team_count_over_limit.return_value = False

        with pytest.raises(ProxyException) as exc_info:
            await new_team(
                data=NewTeamRequest(team_alias="no-metadata-team"),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1"),
            )

        assert str(exc_info.value.code) == "400"
        assert "cost_center is required" in str(exc_info.value.message)
        assert len(recorded) == 1
        assert recorded[0].operation == "create"
        assert recorded[0].metadata == {}
        assert recorded[0].existing_metadata is None
        mock_prisma.db.litellm_teamtable.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_team_validator_accept_proceeds_to_create(mock_db_client, mock_admin_auth):
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.update_data = AsyncMock(return_value=MagicMock())
    mock_db_client.db = MagicMock()

    team_create_result = MagicMock(team_id="team-accept-1")
    team_create_result.model_dump.return_value = {"team_id": "team-accept-1"}
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.create = AsyncMock(return_value=team_create_result)
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=team_create_result)
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    recorded = []
    with _configured_team_metadata_validator(_recording_validator(recorded)):
        await new_team(
            data=NewTeamRequest(team_alias="accepted-team", metadata={"cost_center": "CC-1001"}),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    assert len(recorded) == 1
    assert recorded[0].operation == "create"
    assert recorded[0].metadata == {"cost_center": "CC-1001"}
    mock_db_client.db.litellm_teamtable.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_team_rejection_precedes_model_alias_write():
    """A rejected create must not leave an orphaned LiteLLM_ModelTable row:
    validation runs before the model_aliases insert."""
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    validator = _recording_validator([], valid=False, error_message="cost_center is required")

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch("litellm.proxy.proxy_server._license_check") as mock_license,
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        _configured_team_metadata_validator(validator),
    ):
        mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        mock_prisma.db.litellm_teamtable.create = AsyncMock()
        _wire_team_create_tx(mock_prisma)
        mock_prisma.db.litellm_modeltable.create = AsyncMock(return_value=MagicMock(id="model-1"))
        mock_license.is_team_count_over_limit.return_value = False

        with pytest.raises(ProxyException):
            await new_team(
                data=NewTeamRequest(
                    team_alias="alias-orphan-check",
                    model_aliases={"alias-model": "gpt-4o"},
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1"),
            )

        mock_prisma.db.litellm_modeltable.create.assert_not_awaited()
        mock_prisma.db.litellm_teamtable.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["post", "patch"])
async def test_update_existing_metadata_excludes_system_managed_keys(kind):
    """The validator's existing_metadata must be symmetric with metadata:
    server-owned keys (team_member_budget_id) are stripped from both, so a
    key-preservation validator never sees them 'disappear'."""
    recorded = []
    stored = {"cost_center": "CC-1001", "team_member_budget_id": "budget-abc"}

    with _configured_team_metadata_validator(_recording_validator(recorded)):
        await _drive_team_write(
            kind,
            existing_metadata=dict(stored),
            payload={"metadata": {"notes": "x"}},
        )

    assert len(recorded) == 1
    assert recorded[0].existing_metadata == {"cost_center": "CC-1001"}
    assert "team_member_budget_id" not in recorded[0].metadata


# ---------------------------------------------------------------------------
# PATCH body is validated through PatchTeamRequest before it is handed to
# update_team. The write below must stay byte-identical to what the untyped
# **body construction produced, or a partial update starts writing columns the
# caller never mentioned.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_patch_writes_only_the_keys_the_caller_sent():
    """An omitted field must not reach the DB write at all. If validation ever
    materialises defaults, every unmentioned column gets overwritten with null."""
    _, update_mock = await _drive_team_write("patch", raw_body={"tpm_limit": 5})
    written = update_mock.call_args.kwargs["data"]

    assert written["tpm_limit"] == 5
    for untouched in ("rpm_limit", "max_budget", "models", "blocked", "budget_duration"):
        assert untouched not in written, f"{untouched} was written despite not being sent"


@pytest.mark.asyncio
async def test_patch_preserves_explicit_null_as_a_clear():
    """null is a clear, not an omission: it has to survive validation and reach the write."""
    _, update_mock = await _drive_team_write("patch", raw_body={"max_budget": None})
    written = update_mock.call_args.kwargs["data"]

    assert "max_budget" in written
    assert written["max_budget"] is None


def _patch_body_to_update_request(body: dict):
    """The exact reshaping patch_team performs between the raw body and update_team."""
    from litellm.proxy._types import PatchTeamRequest, UpdateTeamRequest

    parsed = PatchTeamRequest.model_validate(body)
    return UpdateTeamRequest(
        team_id=_PATCH_TEAM_ID,
        **parsed.model_dump(exclude_unset=True, exclude={"team_id"}),
    )


@pytest.mark.parametrize(
    "body",
    [
        {"tpm_limit": 5},
        {"max_budget": None},
        {"object_permission": {"vector_stores": []}},
        {"metadata": {"a": 1, "b": None}},
        {"models": ["gpt-4"], "blocked": False},
    ],
    ids=["scalar", "explicit-null", "partial-nested", "metadata-with-null", "list-and-false"],
)
def test_patch_body_reshaping_adds_no_keys_the_caller_did_not_send(body):
    """Validating through PatchTeamRequest must be shape-preserving. If it ever
    materialises defaults, a partial update silently overwrites untouched columns,
    and for the merge-only object_permission it would wipe sibling sub-keys."""
    reshaped = _patch_body_to_update_request(body)
    dumped = reshaped.model_dump(exclude_unset=True, exclude={"team_id"})

    assert dumped == body
    assert reshaped.model_fields_set == set(body) | {"team_id"}


@pytest.mark.asyncio
async def test_patch_ignores_unknown_body_keys():
    """Unknown keys were silently dropped by the previous construction; keep that."""
    _, update_mock = await _drive_team_write(
        "patch", raw_body={"tpm_limit": 5, "not_a_team_field": "x"}
    )
    written = update_mock.call_args.kwargs["data"]

    assert written["tpm_limit"] == 5
    assert "not_a_team_field" not in written


def test_patch_team_request_makes_team_id_optional():
    """PATCH takes team_id from the path, so the body model must not require it,
    while still inheriting every UpdateTeamRequest field."""
    from litellm.proxy._types import PatchTeamRequest, UpdateTeamRequest

    parsed = PatchTeamRequest.model_validate({"tpm_limit": 5})

    assert parsed.team_id is None
    assert parsed.model_fields_set == {"tpm_limit"}
    assert set(UpdateTeamRequest.model_fields).issubset(set(PatchTeamRequest.model_fields))


def test_patch_team_route_publishes_its_request_body_schema():
    """The dashboard's generated client types this call off the OpenAPI spec, which
    FastAPI can only emit because the body is a declared parameter."""
    from litellm.proxy.proxy_server import app

    operation = app.openapi()["paths"]["/team/{team_id}"]["patch"]
    schema = operation["requestBody"]["content"]["application/json"]["schema"]

    assert schema == {"$ref": "#/components/schemas/PatchTeamRequest"}
    properties = app.openapi()["components"]["schemas"]["PatchTeamRequest"]["properties"]
    assert "tpm_limit" in properties and "metadata" in properties


@pytest.mark.asyncio
async def test_get_all_team_memberships_validates_rows():
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.management_endpoints.team_endpoints import (
        get_all_team_memberships,
    )

    membership_row = MagicMock()
    membership_row.model_dump = lambda: {
        "user_id": "member-1",
        "team_id": "team-1",
        "spend": 2.5,
    }

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_teammembership.find_many = AsyncMock(return_value=[membership_row])

    result = await get_all_team_memberships(mock_prisma_client, ["team-1"], user_id="member-1")

    assert len(result) == 1
    assert isinstance(result[0], LiteLLM_TeamMembership)
    assert result[0].user_id == "member-1"
    assert result[0].team_id == "team-1"
    assert result[0].spend == 2.5
    find_many_kwargs = mock_prisma_client.db.litellm_teammembership.find_many.call_args.kwargs
    assert find_many_kwargs["where"] == {"team_id": {"in": ["team-1"]}, "user_id": {"in": ["member-1"]}}


@pytest.mark.asyncio
async def test_list_available_teams_filters_joined_and_validates_rows(monkeypatch):
    from fastapi import Request

    import litellm
    from litellm.proxy.management_endpoints.team_endpoints import list_available_teams

    monkeypatch.setattr(
        litellm,
        "default_internal_user_params",
        {"available_teams": ["team-open", "team-joined"]},
    )

    user_row = MagicMock()
    user_row.model_dump = lambda: {"user_id": "u-1", "teams": ["team-joined"]}

    open_team_row = MagicMock()
    open_team_row.model_dump = lambda: {"team_id": "team-open", "team_alias": "open team"}

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=user_row)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[open_team_row])

    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client):
        result = await list_available_teams(
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_id="u-1"),
        )

    assert len(result) == 1
    assert isinstance(result[0], LiteLLM_TeamTable)
    assert result[0].team_id == "team-open"
    assert result[0].team_alias == "open team"
    find_many_kwargs = mock_prisma_client.db.litellm_teamtable.find_many.call_args.kwargs
    assert find_many_kwargs["where"] == {"team_id": {"in": ["team-open"]}}


@pytest.mark.asyncio
async def test_list_available_teams_hides_secret_manager_credentials(monkeypatch):
    from fastapi import Request

    import litellm
    from litellm.proxy.management_endpoints.team_endpoints import list_available_teams

    monkeypatch.setattr(litellm, "default_internal_user_params", {"available_teams": ["team-open"]})
    user_row: Final = MagicMock()
    user_row.model_dump = lambda: {"user_id": "u-1", "teams": []}
    open_team_row: Final = MagicMock()
    open_team_row.model_dump = lambda: {
        "team_id": "team-open",
        "metadata": {"secret_manager_settings": {"aws_secret_access_key": "stored-secret", "aws_region_name": "us-gov-west-1"}},
    }
    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=user_row)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[open_team_row])

    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client):  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        result: Final = await list_available_teams(
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_id="u-1"),
        )

    assert [team.metadata for team in result] == [
        {"secret_manager_settings": {"aws_secret_access_key": "***REDACTED***", "aws_region_name": "us-gov-west-1"}}
    ]


@pytest.mark.asyncio
async def test_get_team_metadata_schema_returns_configured_fields():
    from litellm.proxy.management_endpoints.team_endpoints import get_team_metadata_schema
    from litellm.proxy.management_helpers.team_metadata_validation import (
        TEAM_METADATA_SCHEMA_REGISTRY,
        parse_team_metadata_schema,
    )

    TEAM_METADATA_SCHEMA_REGISTRY.set(
        parse_team_metadata_schema(
            [
                {"key": "cost_center", "label": "Cost Center"},
                {"key": "app_name", "label": "Application Name"},
            ]
        )
    )
    try:
        result = await get_team_metadata_schema()
    finally:
        TEAM_METADATA_SCHEMA_REGISTRY.set(())

    assert [field.key for field in result.fields] == ["cost_center", "app_name"]
    assert result.fields[0].label == "Cost Center"
    assert result.fields[1].label == "Application Name"


@pytest.mark.asyncio
async def test_get_team_metadata_schema_empty_when_unconfigured():
    from litellm.proxy.management_endpoints.team_endpoints import get_team_metadata_schema
    from litellm.proxy.management_helpers.team_metadata_validation import (
        TEAM_METADATA_SCHEMA_REGISTRY,
    )

    TEAM_METADATA_SCHEMA_REGISTRY.set(())
    result = await get_team_metadata_schema()

    assert result.fields == ()


def test_get_team_metadata_schema_route_requires_auth():
    from litellm.proxy.management_helpers.team_metadata_validation import (
        TEAM_METADATA_SCHEMA_REGISTRY,
        parse_team_metadata_schema,
    )

    with patch("litellm.proxy.proxy_server.master_key", MASTER_KEY):
        response = client.get("/team/metadata_schema")
    assert response.status_code == 401

    TEAM_METADATA_SCHEMA_REGISTRY.set(parse_team_metadata_schema([{"key": "cost_center", "label": "Cost Center"}]))
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1"
    )
    try:
        authed = client.get("/team/metadata_schema")
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)
        TEAM_METADATA_SCHEMA_REGISTRY.set(())

    assert authed.status_code == 200
    assert authed.json() == {"fields": [{"key": "cost_center", "label": "Cost Center"}]}


def test_team_metadata_schema_route_is_readable_by_non_admins():
    from litellm.proxy._types import LiteLLMRoutes

    assert "/team/metadata_schema" in LiteLLMRoutes.info_routes.value
    assert "/team/metadata_schema" in LiteLLMRoutes.management_routes.value


def _provisioning_caller(role: LitellmUserRoles) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id="caller-1", user_role=role)


def test_validate_member_user_id_provisioning_allows_proxy_admin():
    """Proxy admins may add a user_id that has no user row yet."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_member_user_id_provisioning,
    )

    _validate_member_user_id_provisioning(
        members=[Member(user_id="brand-new", role="user")],
        existing_user_ids=frozenset(),
        user_api_key_dict=_provisioning_caller(LitellmUserRoles.PROXY_ADMIN),
    )


def test_validate_member_user_id_provisioning_rejects_unknown_user_id_for_non_proxy_admin():
    """A non-proxy-admin cannot add a user_id that has no user row yet."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_member_user_id_provisioning,
    )

    with pytest.raises(HTTPException) as exc_info:
        _validate_member_user_id_provisioning(
            members=[Member(user_id="brand-new", role="user")],
            existing_user_ids=frozenset(),
            user_api_key_dict=_provisioning_caller(LitellmUserRoles.INTERNAL_USER),
        )

    assert exc_info.value.status_code == 403
    assert "brand-new" in str(exc_info.value.detail)


def test_validate_member_user_id_provisioning_allows_existing_user_id_for_non_proxy_admin():
    """A non-proxy-admin may still add a user that already exists."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_member_user_id_provisioning,
    )

    _validate_member_user_id_provisioning(
        members=[Member(user_id="already-here", role="user")],
        existing_user_ids=frozenset({"already-here"}),
        user_api_key_dict=_provisioning_caller(LitellmUserRoles.INTERNAL_USER),
    )


def test_validate_member_user_id_provisioning_allows_email_only_member_for_non_proxy_admin():
    """Inviting by user_email stays open to non-proxy-admins; the user_id is server-allocated."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_member_user_id_provisioning,
    )

    _validate_member_user_id_provisioning(
        members=[Member(user_email="invitee@example.com", role="user")],
        existing_user_ids=frozenset(),
        user_api_key_dict=_provisioning_caller(LitellmUserRoles.INTERNAL_USER),
    )


def test_validate_member_user_id_provisioning_rejects_unknown_user_id_paired_with_email():
    """Supplying a user_email alongside an unknown user_id does not lift the restriction."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_member_user_id_provisioning,
    )

    with pytest.raises(HTTPException) as exc_info:
        _validate_member_user_id_provisioning(
            members=[Member(user_id="chosen-id", user_email="invitee@example.com", role="user")],
            existing_user_ids=frozenset(),
            user_api_key_dict=_provisioning_caller(LitellmUserRoles.INTERNAL_USER),
        )

    assert exc_info.value.status_code == 403


def test_validate_member_user_id_provisioning_reports_every_unknown_member():
    """A bulk add names each unknown user_id rather than only the first."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _validate_member_user_id_provisioning,
    )

    with pytest.raises(HTTPException) as exc_info:
        _validate_member_user_id_provisioning(
            members=[
                Member(user_id="known", role="user"),
                Member(user_id="unknown-a", role="user"),
                Member(user_id="unknown-b", role="user"),
            ],
            existing_user_ids=frozenset({"known"}),
            user_api_key_dict=_provisioning_caller(LitellmUserRoles.INTERNAL_USER),
        )

    detail = str(exc_info.value.detail)
    assert "unknown-a" in detail
    assert "unknown-b" in detail


@pytest.mark.asyncio
async def test_resolve_existing_member_user_ids_matches_caller_supplied_user_ids():
    """Caller-supplied user_ids resolve in one query; unknown ones resolve to nothing."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _resolve_existing_member_user_ids,
    )

    prisma_client = MagicMock()
    find_many = AsyncMock(
        return_value=[LiteLLM_UserTable(user_id="by-id", max_budget=None, spend=0.0, user_email=None, models=[])]
    )

    with patch("litellm.proxy.management_endpoints.team_endpoints.UserRepository") as repo:
        repo.return_value.table.find_many = find_many

        resolved = await _resolve_existing_member_user_ids(
            members=[
                Member(user_id="by-id", role="user"),
                Member(user_id="missing", role="user"),
                Member(user_email="someone@example.com", role="user"),
            ],
            prisma_client=prisma_client,
        )

    assert resolved == frozenset({"by-id"})
    # one round-trip, and email-only members contribute no id to look up
    find_many.assert_awaited_once()
    assert find_many.await_args.kwargs["where"] == {"user_id": {"in": ["by-id", "missing"]}}


@pytest.mark.asyncio
async def test_resolve_existing_member_user_ids_skips_the_query_when_no_user_ids():
    """An all-email payload must not hit the database at all."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _resolve_existing_member_user_ids,
    )

    with patch("litellm.proxy.management_endpoints.team_endpoints.UserRepository") as repo:
        repo.return_value.table.find_many = AsyncMock()

        resolved = await _resolve_existing_member_user_ids(
            members=[Member(user_email="a@example.com", role="user")],
            prisma_client=MagicMock(),
        )

    assert resolved == frozenset()
    repo.return_value.table.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_info_without_members_returns_an_empty_roster_and_reads_neither_memberships_nor_users():
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    team_row = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Platform",
        members_with_roles=[Member(user_id="member-1", role="admin"), Member(user_id="member-2", role="user")],
    )
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.get_data = AsyncMock(return_value=[])
    memberships = AsyncMock(return_value=[])
    find_many = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch.object(team_endpoints, "get_all_team_memberships", memberships),
        patch.object(team_endpoints, "UserRepository") as repo,
    ):
        repo.return_value.table.find_many = find_many
        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-1",
            include_members=False,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert response["team_info"].members_with_roles == ()
    assert list(response["team_memberships"]) == []
    assert response["team_info"].team_alias == "Platform"
    memberships.assert_not_awaited()
    find_many.assert_not_awaited()


@pytest.mark.parametrize(
    ("email", "user_rows", "expected", "user_lookups"),
    [
        pytest.param("stored@example.com", [], ("on-roster",), 1, id="roster email"),
        pytest.param(
            "row@example.com",
            [("outsider", "row@example.com"), ("no-email-on-roster", "row@example.com")],
            ("no-email-on-roster",),
            1,
            id="user-row email resolves the roster member, not an outsider sharing it",
        ),
        pytest.param(
            "current@example.com",
            [("on-roster", "current@example.com")],
            (),
            1,
            id="a stored roster email hides the user row's",
        ),
        pytest.param("nobody@example.com", [], (), 1, id="unknown email"),
        pytest.param(None, [], (), 0, id="no email"),
        pytest.param("", [("blank-email-on-roster", None)], (), 0, id="a blank email is no email"),
    ],
)
@pytest.mark.asyncio
async def test_roster_user_ids_for_email_match_what_team_info_shows(email, user_rows, expected, user_lookups):
    from litellm.proxy.management_endpoints import team_endpoints

    roster = (
        Member(user_id="on-roster", user_email="stored@example.com", role="user"),
        Member(user_id="no-email-on-roster", role="user"),
        Member(user_id="blank-email-on-roster", user_email="", role="user"),
    )
    find_many = AsyncMock(return_value=[_user_row(user_id, user_email) for user_id, user_email in user_rows])

    with patch.object(team_endpoints, "UserRepository") as repo:
        repo.return_value.table.find_many = find_many
        resolved = await team_endpoints._roster_user_ids_for_email(MagicMock(), roster, email)

    assert resolved == expected
    assert find_many.await_count == user_lookups
    if user_lookups:
        assert find_many.await_args.kwargs["where"] == {
            "AND": ({"user_email": email}, {"user_id": {"in": ["no-email-on-roster", "blank-email-on-roster"]}})
        }


@pytest.mark.asyncio
async def test_roster_user_ids_for_email_skips_the_user_table_when_every_roster_entry_has_an_email():
    from litellm.proxy.management_endpoints import team_endpoints

    roster = (
        Member(user_id="member", user_email="member@example.com", role="user"),
        Member(user_id="other", user_email="other@example.com", role="user"),
    )
    find_many = AsyncMock(return_value=[])

    with patch.object(team_endpoints, "UserRepository") as repo:
        repo.return_value.table.find_many = find_many
        resolved = await team_endpoints._roster_user_ids_for_email(MagicMock(), roster, "member@example.com")

    assert resolved == ("member",)
    find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_roster_user_ids_for_email_returns_every_roster_entry_showing_that_email_in_roster_order():
    from litellm.proxy.management_endpoints import team_endpoints

    roster = (
        Member(user_id="earlier-email-on-user-row", role="user"),
        Member(user_id="later-email-on-roster", user_email="shared@example.com", role="user"),
    )
    find_many = AsyncMock(return_value=[_user_row("earlier-email-on-user-row", "shared@example.com")])

    with patch.object(team_endpoints, "UserRepository") as repo:
        repo.return_value.table.find_many = find_many
        resolved = await team_endpoints._roster_user_ids_for_email(MagicMock(), roster, "shared@example.com")

    assert resolved == ("earlier-email-on-user-row", "later-email-on-roster")


def _user_row(user_id: str, user_email: str | None, user_alias: str | None = None) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(
        user_id=user_id, user_email=user_email, user_alias=user_alias, max_budget=None, spend=0.0, models=[]
    )


@pytest.mark.asyncio
async def test_hydrate_member_user_details_attaches_alias_and_fills_in_missing_email():
    """The stored roster never carries a display name, and a member added by user_id
    alone has user_email=None. /team/info has to fill both in from the user row so the
    UI can show and search by a human-readable name instead of only an email.
    """
    from litellm.proxy.management_endpoints.team_endpoints import _hydrate_member_user_details

    find_many = AsyncMock(return_value=[_user_row("by-id", "found@example.com", "Found Person")])

    with patch("litellm.proxy.management_endpoints.team_endpoints.UserRepository") as repo:
        repo.return_value.table.find_many = find_many

        hydrated = await _hydrate_member_user_details(
            prisma_client=MagicMock(),
            members=[Member(user_id="by-id", role="admin")],
        )

    assert [(m.user_id, m.user_email, m.user_alias, m.role) for m in hydrated] == [
        ("by-id", "found@example.com", "Found Person", "admin")
    ]
    find_many.assert_awaited_once()
    assert find_many.await_args.kwargs["where"] == {"user_id": {"in": ["by-id"]}}


@pytest.mark.asyncio
async def test_hydrate_member_user_details_never_overwrites_a_stored_email():
    """The snapshot wins wherever it has a value - hydration only fills blanks."""
    from litellm.proxy.management_endpoints.team_endpoints import _hydrate_member_user_details

    with patch("litellm.proxy.management_endpoints.team_endpoints.UserRepository") as repo:
        repo.return_value.table.find_many = AsyncMock(
            return_value=[_user_row("has-email", "current@example.com", "Current Name")]
        )

        hydrated = await _hydrate_member_user_details(
            prisma_client=MagicMock(),
            members=[Member(user_id="has-email", user_email="stored@example.com", role="user")],
        )

    assert (hydrated[0].user_email, hydrated[0].user_alias) == ("stored@example.com", "Current Name")


@pytest.mark.asyncio
async def test_hydrate_member_user_details_leaves_blanks_when_the_user_row_is_bare_or_missing():
    """A user row with no email or alias, or no user row at all, must not invent values."""
    from litellm.proxy.management_endpoints.team_endpoints import _hydrate_member_user_details

    with patch("litellm.proxy.management_endpoints.team_endpoints.UserRepository") as repo:
        repo.return_value.table.find_many = AsyncMock(return_value=[_user_row("bare", None)])

        hydrated = await _hydrate_member_user_details(
            prisma_client=MagicMock(),
            members=[
                Member(user_id="bare", role="user"),
                Member(user_id="deleted", user_email="gone@example.com", role="user"),
                Member(user_email="e@example.com", role="user"),
            ],
        )

    assert [(m.user_id, m.user_email, m.user_alias) for m in hydrated] == [
        ("bare", None, None),
        ("deleted", "gone@example.com", None),
        (None, "e@example.com", None),
    ]


@pytest.mark.asyncio
async def test_hydrate_member_user_details_skips_the_query_when_no_member_has_a_user_id():
    """Email-only roster entries give nothing to look up, so /team/info pays for no query."""
    from litellm.proxy.management_endpoints.team_endpoints import _hydrate_member_user_details

    with patch("litellm.proxy.management_endpoints.team_endpoints.UserRepository") as repo:
        repo.return_value.table.find_many = AsyncMock()

        hydrated = await _hydrate_member_user_details(
            prisma_client=MagicMock(),
            members=[Member(user_email="a@example.com", role="user")],
        )

    assert [(m.user_email, m.user_alias) for m in hydrated] == [("a@example.com", None)]
    repo.return_value.table.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_team_members_list_stamps_email_for_a_member_added_by_user_id():
    """Identity resolution runs both ways, so new roster entries stop being born blank.

    Previously only user_id was backfilled (from email); a member added by user_id
    was written with user_email=None forever.
    """
    from litellm.proxy.management_endpoints.team_endpoints import (
        _update_team_members_list,
    )

    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.members_with_roles = []

    await _update_team_members_list(
        data=TeamMemberAddRequest(team_id="test-team-123", member=Member(user_id="new-user-123", role="user")),
        complete_team_data=mock_team,
        updated_users=[_user_row("new-user-123", "new@example.com")],
    )

    assert len(mock_team.members_with_roles) == 1
    assert mock_team.members_with_roles[0].user_email == "new@example.com"


@pytest.mark.asyncio
async def test_update_team_members_list_stamps_email_for_each_member_in_a_bulk_add():
    """Same both-ways resolution for the list branch."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _update_team_members_list,
    )

    mock_team = MagicMock(spec=LiteLLM_TeamTable)
    mock_team.members_with_roles = []

    await _update_team_members_list(
        data=TeamMemberAddRequest(
            team_id="test-team-123",
            member=[Member(user_id="u1", role="user"), Member(user_email="u2@example.com", role="admin")],
        ),
        complete_team_data=mock_team,
        updated_users=[_user_row("u1", "u1@example.com"), _user_row("u2", "u2@example.com")],
    )

    assert [(m.user_id, m.user_email) for m in mock_team.members_with_roles] == [
        ("u1", "u1@example.com"),
        ("u2", "u2@example.com"),
    ]


def test_pre_existing_user_ids_counts_ids_filled_in_by_member_resolution():
    """An id the member-resolution step filled in came from a matched row, so it pre-existed.

    This is what keeps a case-variant email invite of an existing user from being
    recorded as a newly created user.
    """
    from litellm.proxy.management_endpoints.team_endpoints import _pre_existing_user_ids

    # member arrived email-only; resolution matched an existing row and filled in the id
    resolved_member = Member(user_id="matched-existing", user_email="Someone@Example.com", role="user")

    assert _pre_existing_user_ids(
        members=[resolved_member],
        caller_supplied_user_ids=frozenset(),
        existing_user_ids=frozenset(),
    ) == frozenset({"matched-existing"})


def test_pre_existing_user_ids_excludes_caller_supplied_ids_that_do_not_exist():
    """A caller-supplied id that resolved to nothing is genuinely new, so it stays out."""
    from litellm.proxy.management_endpoints.team_endpoints import _pre_existing_user_ids

    assert _pre_existing_user_ids(
        members=[Member(user_id="brand-new", role="user"), Member(user_id="already-here", role="user")],
        caller_supplied_user_ids=frozenset({"brand-new", "already-here"}),
        existing_user_ids=frozenset({"already-here"}),
    ) == frozenset({"already-here"})


def test_members_audit_value_serializes_to_a_json_object():
    """The audit-log columns hold a JSON object; a top-level array is rejected by the DB."""
    from litellm.proxy.management_endpoints.team_endpoints import _members_audit_value

    payload = json.loads(
        _members_audit_value("my-team", [Member(user_id="u1", role="admin"), Member(user_id="u2", role="user")])
    )

    assert isinstance(payload, dict)
    assert payload["team_alias"] == "my-team"
    assert [m["user_id"] for m in payload["members_with_roles"]] == ["u1", "u2"]


@pytest.mark.asyncio
async def test_team_member_add_audits_a_user_created_from_a_list_payload(monkeypatch):
    """A user created by a list payload must still be reported as newly created.

    For a list payload the member-list reconciliation back-fills the caller's own
    Member objects with the ids of users this request just created. The set of
    pre-existing ids therefore has to be captured before that runs, otherwise a
    freshly created user looks like it was already there and no creation is recorded.
    """
    from litellm.proxy._types import TeamMemberAddRequest
    from litellm.proxy.management_endpoints.team_endpoints import team_member_add

    team_id = "team-list-audit"
    created_user_id = "generated-uuid-for-new-invitee"
    member = Member(user_email="invitee@example.com", role="user")

    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "default_user_id")

    team_row = LiteLLM_TeamTable(team_id=team_id, team_alias="list-audit", members_with_roles=[])
    created_user = LiteLLM_UserTable(
        user_id=created_user_id, user_email="invitee@example.com", max_budget=None, spend=0.0, models=[]
    )
    updated_team = MagicMock()
    updated_team.model_dump.return_value = {"team_id": team_id, "members_with_roles": []}

    async def fake_add_team_members_to_team(**kwargs):
        # mirrors _update_team_members_list: the list branch mutates the caller's Member in place
        member.user_id = created_user_id
        return updated_team, [created_user], []

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
            new_callable=AsyncMock,
            return_value=team_row,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._validate_team_member_add_permissions",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._validate_and_populate_member_user_info",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._resolve_existing_member_user_ids",
            new_callable=AsyncMock,
            return_value=frozenset(),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._add_team_members_to_team",
            side_effect=fake_add_team_members_to_team,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._schedule_team_member_add_audit_logs",
        ) as mock_audit,
    ):
        await team_member_add(
            data=TeamMemberAddRequest(team_id=team_id, member=[member]),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1"),
        )

    mock_audit.assert_called_once()
    assert created_user_id not in mock_audit.call_args.kwargs["existing_user_ids"]
    assert mock_audit.call_args.kwargs["team_alias"] == "list-audit"


@pytest.mark.asyncio
async def test_team_member_add_evicts_the_cached_team_roster(monkeypatch):
    """Roster checks read the team through get_team_object, so a cached pre-add roster must be dropped."""
    from litellm.proxy._types import TeamMemberAddRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.team_endpoints import team_member_add

    team_id = "team-roster-evict"
    team_row = LiteLLM_TeamTable(team_id=team_id, team_alias="roster-evict", members_with_roles=[])
    cache = UserApiKeyCache()
    cache.set_cache(key=AuthObject.team(team_id), value=team_row)
    cache.set_cache(key=AuthObject.team_alias("roster-evict"), value=team_row)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "default_user_id")

    joined_user = LiteLLM_UserTable(user_id="joiner", max_budget=None, spend=0.0, models=[])
    updated_team = MagicMock()
    updated_team.model_dump.return_value = {"team_id": team_id, "members_with_roles": []}

    with (
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
            new_callable=AsyncMock,
            return_value=team_row,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._validate_team_member_add_permissions",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._validate_and_populate_member_user_info",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._resolve_existing_member_user_ids",
            new_callable=AsyncMock,
            return_value=frozenset(),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._add_team_members_to_team",
            new_callable=AsyncMock,
            return_value=(updated_team, [joined_user], []),
        ),
        patch("litellm.proxy.management_endpoints.team_endpoints._schedule_team_member_add_audit_logs"),
    ):
        await team_member_add(
            data=TeamMemberAddRequest(team_id=team_id, member=Member(user_id="joiner", role="user")),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1"),
        )

    assert cache.get_cache(key=AuthObject.team(team_id)) is None
    assert cache.get_cache(key=AuthObject.team_alias("roster-evict")) is None


class _RecordingAuditLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payloads: list[StandardAuditLogPayload] = []

    async def async_log_audit_log_event(self, audit_log_payload: StandardAuditLogPayload) -> None:
        self.payloads.append(audit_log_payload)


def _wire_audit_log_callback(monkeypatch: pytest.MonkeyPatch) -> _RecordingAuditLogger:
    audit_logger = _RecordingAuditLogger()
    monkeypatch.setattr("litellm.store_audit_logs", True)
    monkeypatch.setattr("litellm.audit_log_callbacks", [audit_logger])
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    return audit_logger


async def _settle_audit_log_tasks() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def _team_roster_events(audit_logger: _RecordingAuditLogger, action: str) -> list[StandardAuditLogPayload]:
    return [
        p
        for p in audit_logger.payloads
        if p["table_name"] == LitellmTableNames.TEAM_TABLE_NAME and p["action"] == action
    ]


def _roster_user_roles(members_json: str | None) -> dict[str, str]:
    assert members_json is not None
    return {m["user_id"]: m["role"] for m in json.loads(members_json)["members_with_roles"]}


def _roster_team_alias(members_json: str | None) -> str | None:
    assert members_json is not None
    return json.loads(members_json)["team_alias"]


@pytest.mark.asyncio
async def test_new_team_created_audit_event_carries_the_final_roster(monkeypatch):
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    audit_logger = _wire_audit_log_callback(monkeypatch)

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_prisma.jsonify_team_object = lambda db_data: db_data
    mock_prisma.get_data = AsyncMock(return_value=None)
    mock_prisma.update_data = AsyncMock()
    created_team = MagicMock()
    created_team.team_id = "team-audit-roster"
    created_team.members_with_roles = []
    created_team.metadata = None
    created_team.default_team_member_models = None
    created_team.model_dump.return_value = {"team_id": "team-audit-roster", "members_with_roles": []}
    mock_prisma.db.litellm_teamtable.create = AsyncMock(return_value=created_team)
    mock_prisma.db.litellm_teamtable.update = AsyncMock(return_value=created_team)
    mock_prisma.db.litellm_modeltable.create = AsyncMock(return_value=MagicMock(id="model-1"))
    user_row = MagicMock()
    user_row.user_id = "alice"
    user_row.model_dump.return_value = {"user_id": "alice", "teams": ["team-audit-roster"]}
    mock_prisma.db.litellm_usertable.upsert = AsyncMock(return_value=user_row)
    mock_prisma.db.litellm_usertable.update_many = AsyncMock()
    mock_prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=user_row)
    mock_prisma.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_usertable.update = AsyncMock(return_value=user_row)
    membership_row = MagicMock()
    membership_row.model_dump.return_value = {"team_id": "team-audit-roster", "user_id": "alice", "budget_id": None}
    mock_prisma.db.litellm_teammembership.upsert = AsyncMock(return_value=membership_row)
    mock_prisma.db.litellm_auditlog.create = AsyncMock()
    _wire_team_create_tx(mock_prisma)

    mock_license = MagicMock()
    mock_license.is_team_count_over_limit.return_value = False
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server._license_check", mock_license)
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await new_team(
        data=NewTeamRequest(
            team_id="team-audit-roster",
            team_alias="audit-roster",
            members_with_roles=[Member(user_id="alice", role="admin"), Member(user_id="bob", role="user")],
        ),
        http_request=MagicMock(spec=Request),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1", api_key="sk-a"),
    )
    await _settle_audit_log_tasks()

    created_events = _team_roster_events(audit_logger, "created")
    assert [e["object_id"] for e in created_events] == ["team-audit-roster"]
    assert _roster_user_roles(created_events[0]["updated_values"]) == {
        "admin-1": "admin",
        "alice": "admin",
        "bob": "user",
    }


@pytest.mark.asyncio
async def test_team_member_delete_emits_a_roster_audit_event(monkeypatch, mock_db_client, mock_admin_auth):
    from litellm.proxy._types import TeamMemberDeleteRequest

    audit_logger = _wire_audit_log_callback(monkeypatch)

    team_row = MagicMock()
    team_row.model_dump.return_value = {
        "team_id": "team-del-audit",
        "team_alias": "del-audit",
        "members_with_roles": [
            {"user_id": "alice", "user_email": None, "role": "admin"},
            {"user_id": "bob", "user_email": None, "role": "user"},
        ],
        "team_member_permissions": [],
        "metadata": {},
        "models": [],
        "spend": 0.0,
    }
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=team_row)
    user_row = MagicMock()
    user_row.user_id = "bob"
    user_row.teams = ["team-del-audit"]
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(return_value=[user_row])
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())
    mock_db_client.db.litellm_teammembership = MagicMock()
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(return_value=MagicMock())
    mock_db_client.db.litellm_verificationtoken = MagicMock()
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(return_value=MagicMock())
    _wire_member_delete_tx(mock_db_client)

    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id="team-del-audit", user_id="bob"),
        user_api_key_dict=mock_admin_auth,
    )
    await _settle_audit_log_tasks()

    updated_events = _team_roster_events(audit_logger, "updated")
    assert [e["object_id"] for e in updated_events] == ["team-del-audit"]
    assert _roster_user_roles(updated_events[0]["before_value"]) == {"alice": "admin", "bob": "user"}
    assert _roster_user_roles(updated_events[0]["updated_values"]) == {"alice": "admin"}
    assert _roster_team_alias(updated_events[0]["before_value"]) == "del-audit"
    assert _roster_team_alias(updated_events[0]["updated_values"]) == "del-audit"

    stale_user_row = MagicMock()
    stale_user_row.user_id = "carol"
    stale_user_row.teams = ["team-del-audit"]
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(return_value=[stale_user_row])

    await team_member_delete(
        data=TeamMemberDeleteRequest(team_id="team-del-audit", user_id="carol"),
        user_api_key_dict=mock_admin_auth,
    )
    await _settle_audit_log_tasks()

    assert len(_team_roster_events(audit_logger, "updated")) == 1, (
        "scrubbing a stale team reference off a user row leaves the roster as it was, so no roster event"
    )


@pytest.mark.asyncio
async def test_team_member_update_role_change_emits_a_roster_audit_event(monkeypatch):
    audit_logger = _wire_audit_log_callback(monkeypatch)

    mock_prisma_client = MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    team_row = LiteLLM_TeamTable(
        team_id="team-role-audit",
        team_alias="role-audit",
        metadata={},
        members_with_roles=[Member(user_id="alice", role="admin"), Member(user_id="bob", role="user")],
    )

    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(side_effect=_roster_writer(team_row))
    mock_prisma_client.db.litellm_auditlog.create = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    _wire_member_delete_tx(mock_prisma_client)

    with (
        patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
            "litellm.proxy.management_endpoints.team_endpoints.upsert_budget_and_membership",
            AsyncMock(),
        ),
    ):
        await team_member_update(
            data=TeamMemberUpdateRequest(team_id="team-role-audit", user_id="bob", role="admin"),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )
        await _settle_audit_log_tasks()

        updated_events = _team_roster_events(audit_logger, "updated")
        assert [e["object_id"] for e in updated_events] == ["team-role-audit"]
        assert _roster_user_roles(updated_events[0]["before_value"]) == {"alice": "admin", "bob": "user"}
        assert _roster_user_roles(updated_events[0]["updated_values"]) == {"alice": "admin", "bob": "admin"}
        assert _roster_team_alias(updated_events[0]["updated_values"]) == "role-audit"

        await team_member_update(
            data=TeamMemberUpdateRequest(team_id="team-role-audit", user_id="bob", role="admin"),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )
    await _settle_audit_log_tasks()

    assert len(_team_roster_events(audit_logger, "updated")) == 1, (
        "re-sending the role a member already holds leaves the roster as it was, so no roster event"
    )


def _roster_writer(team_row: LiteLLM_TeamTable):
    """An `update` side effect that lands `members_with_roles` on the team row later reads see."""

    async def _update(where, data):
        team_row.members_with_roles = [Member(**m) for m in json.loads(data["members_with_roles"])]
        return team_row

    return _update


def _upsert_budget_patch():
    return patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.upsert_budget_and_membership",
        AsyncMock(),
    )


def _roster_team_client(monkeypatch) -> MagicMock:
    team_row = LiteLLM_TeamTable(
        team_id="team-roster",
        metadata={},
        members_with_roles=[
            Member(user_id="member", user_email="member@example.com", role="user"),
            Member(user_id="other-member", user_email="other@example.com", role="user"),
            Member(user_id="twin", user_email="member@example.com", role="user"),
        ],
    )
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_prisma_client.writer_db = mock_prisma_client.db
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    return mock_prisma_client


@pytest.mark.parametrize(
    ("user_id", "user_email", "role", "status"),
    [
        pytest.param("outsider", "member@example.com", None, 404, id="user id off the roster"),
        pytest.param("nobody@example.com", None, None, 404, id="unknown user id"),
        pytest.param("other-member", "member@example.com", None, 400, id="user id and email of different members"),
        pytest.param("other-member", "member@example.com", "user", 400, id="mismatch with a role"),
    ],
)
@pytest.mark.asyncio
async def test_team_member_update_refuses_a_user_id_that_is_not_the_roster_member_named(
    monkeypatch, user_id, user_email, role, status
):
    mock_prisma_client = _roster_team_client(monkeypatch)

    with _upsert_budget_patch() as upsert_budget, pytest.raises(HTTPException) as exc_info:
        await team_member_update(
            data=TeamMemberUpdateRequest(
                team_id="team-roster", user_id=user_id, user_email=user_email, role=role, max_budget_in_team=150.0
            ),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"),
        )

    assert exc_info.value.status_code == status
    assert user_id in str(exc_info.value.detail)
    upsert_budget.assert_not_awaited()
    mock_prisma_client.tx.assert_not_called()


@pytest.mark.parametrize(
    ("user_id", "user_email", "updated"),
    [
        pytest.param("member", "member@example.com", "member", id="user id and its own email"),
        pytest.param("twin", "member@example.com", "twin", id="second roster entry showing the email"),
        pytest.param(None, "member@example.com", "member", id="email only resolves the first roster entry"),
        pytest.param("other-member", "stale@example.com", "other-member", id="email no roster entry shows"),
    ],
)
@pytest.mark.asyncio
async def test_team_member_update_writes_the_budget_for_the_roster_member_named(
    monkeypatch, user_id, user_email, updated
):
    mock_prisma_client = _roster_team_client(monkeypatch)
    _wire_member_delete_tx(mock_prisma_client)

    with _upsert_budget_patch() as upsert_budget:
        response = await team_member_update(
            data=TeamMemberUpdateRequest(
                team_id="team-roster", user_id=user_id, user_email=user_email, max_budget_in_team=150.0
            ),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"),
        )

    assert response.user_id == updated
    upsert_budget.assert_awaited_once()
    assert upsert_budget.await_args.kwargs["user_id"] == updated


@pytest.mark.asyncio
async def test_team_member_update_refuses_another_members_email_the_read_replica_has_not_seen_yet(monkeypatch):
    mock_prisma_client = _roster_team_client(monkeypatch)
    mock_prisma_client.writer_db = MagicMock()
    mock_prisma_client.writer_db.litellm_teamtable.find_unique = AsyncMock(
        return_value=LiteLLM_TeamTable(
            team_id="team-roster",
            metadata={},
            members_with_roles=[
                Member(user_id="member", user_email="member@example.com", role="user"),
                Member(user_id="no-roster-email", role="user"),
            ],
        )
    )
    mock_prisma_client.writer_db.litellm_usertable.find_many = AsyncMock(
        return_value=[MagicMock(user_id="no-roster-email")]
    )

    with _upsert_budget_patch() as upsert_budget, pytest.raises(HTTPException) as exc_info:
        await team_member_update(
            data=TeamMemberUpdateRequest(
                team_id="team-roster", user_id="member", user_email="changed@example.com", max_budget_in_team=150.0
            ),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"),
        )

    assert exc_info.value.status_code == 400
    upsert_budget.assert_not_awaited()


def _writer_with_members_without_roster_emails(
    mock_prisma_client: MagicMock, own_email_on_writer: str, *members: Member
) -> MagicMock:
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(
        return_value=LiteLLM_TeamTable(
            team_id="team-roster",
            metadata={},
            members_with_roles=[
                *members,
                Member(user_id="no-roster-email-1", role="user"),
                Member(user_id="no-roster-email-2", role="user"),
            ],
        )
    )
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=_user_row("member", "before-the-email-change@example.com")
    )
    writer = MagicMock()
    writer.litellm_teamtable = mock_prisma_client.db.litellm_teamtable
    writer.litellm_teammembership = mock_prisma_client.db.litellm_teammembership
    writer.litellm_usertable.find_unique = AsyncMock(return_value=_user_row("member", own_email_on_writer))
    writer.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_prisma_client.writer_db = writer
    return writer


@pytest.mark.parametrize(
    "roster_email",
    [
        pytest.param("member@example.com", id="roster email"),
        pytest.param(None, id="user row email"),
    ],
)
@pytest.mark.asyncio
async def test_team_member_update_skips_the_team_wide_email_search_when_the_email_is_the_members_own(
    monkeypatch, roster_email
):
    mock_prisma_client = _roster_team_client(monkeypatch)
    writer = _writer_with_members_without_roster_emails(
        mock_prisma_client, "member@example.com", Member(user_id="member", user_email=roster_email, role="user")
    )
    _wire_member_delete_tx(mock_prisma_client)

    with _upsert_budget_patch() as upsert_budget:
        response = await team_member_update(
            data=TeamMemberUpdateRequest(
                team_id="team-roster", user_id="member", user_email="member@example.com", max_budget_in_team=150.0
            ),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"),
        )

    assert response.user_id == "member"
    assert upsert_budget.await_args.kwargs["user_id"] == "member"
    writer.litellm_usertable.find_many.assert_not_awaited()
    mock_prisma_client.db.litellm_usertable.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_member_update_refuses_another_members_email_for_a_member_without_a_roster_email(monkeypatch):
    mock_prisma_client = _roster_team_client(monkeypatch)
    writer = _writer_with_members_without_roster_emails(
        mock_prisma_client, "member@example.com", Member(user_id="member", role="user")
    )
    writer.litellm_usertable.find_many = AsyncMock(return_value=[_user_row("no-roster-email-2", "other@example.com")])

    with _upsert_budget_patch() as upsert_budget, pytest.raises(HTTPException) as exc_info:
        await team_member_update(
            data=TeamMemberUpdateRequest(
                team_id="team-roster", user_id="member", user_email="other@example.com", max_budget_in_team=150.0
            ),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"),
        )

    assert exc_info.value.status_code == 400
    upsert_budget.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_member_update_finds_a_member_and_budget_the_read_replica_has_not_seen_yet(monkeypatch):
    mock_prisma_client = _roster_team_client(monkeypatch)
    mock_prisma_client.writer_db = MagicMock()
    mock_prisma_client.writer_db.litellm_teamtable.find_unique = AsyncMock(
        return_value=LiteLLM_TeamTable(
            team_id="team-roster", metadata={}, members_with_roles=[Member(user_id="just-added", role="user")]
        )
    )
    mock_prisma_client.writer_db.litellm_teammembership.find_unique = AsyncMock(
        return_value=MagicMock(budget_id="budget-from-member-add")
    )
    _wire_member_delete_tx(mock_prisma_client)

    with _upsert_budget_patch() as upsert_budget:
        response = await team_member_update(
            data=TeamMemberUpdateRequest(team_id="team-roster", user_id="just-added", tpm_limit=100),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"),
        )

    assert response.user_id == "just-added"
    assert upsert_budget.await_args.kwargs["user_id"] == "just-added"
    assert upsert_budget.await_args.kwargs["existing_budget_id"] == "budget-from-member-add"


@pytest.mark.asyncio
async def test_team_member_update_role_change_rewrites_the_roster_it_read_under_the_lock(monkeypatch):
    """Regression: a member added between /team/member_update's permission checks and its write
    was dropped, because the new roster was built from the pre-check snapshot."""
    audit_logger = _wire_audit_log_callback(monkeypatch)

    stale_snapshot = LiteLLM_TeamTable(
        team_id="team-race",
        team_alias="race",
        metadata={},
        members_with_roles=[Member(user_id="alice", role="admin"), Member(user_id="bob", role="user")],
    )
    team_row = LiteLLM_TeamTable(
        **{
            **stale_snapshot.model_dump(),
            "members_with_roles": [*stale_snapshot.members_with_roles, Member(user_id="carol", role="user")],
        }
    )

    mock_prisma_client = MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(side_effect=_roster_writer(team_row))
    mock_prisma_client.db.litellm_auditlog.create = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    tx = _wire_member_delete_tx(mock_prisma_client)

    with _upsert_budget_patch():
        response = await team_member_update(
            data=TeamMemberUpdateRequest(team_id="team-race", user_id="bob", role="admin"),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )
    await _settle_audit_log_tasks()

    assert {m.user_id: m.role for m in team_row.members_with_roles} == {
        "alice": "admin",
        "bob": "admin",
        "carol": "user",
    }
    assert response.team_id == "team-race" and response.user_id == "bob"
    assert tx.query_raw.await_args_list[0].args == (TEAM_ADVISORY_LOCK_SQL, "team-race"), (
        "the roster must be read only after the team advisory lock is held"
    )

    [event] = _team_roster_events(audit_logger, "updated")
    assert _roster_user_roles(event["before_value"]) == {"alice": "admin", "bob": "user", "carol": "user"}
    assert _roster_user_roles(event["updated_values"]) == {"alice": "admin", "bob": "admin", "carol": "user"}
    assert _roster_team_alias(event["updated_values"]) == "race"


@pytest.mark.asyncio
async def test_team_member_update_role_change_404s_when_the_team_is_gone_under_the_lock(monkeypatch):
    _wire_audit_log_callback(monkeypatch)
    snapshot = LiteLLM_TeamTable(
        team_id="team-gone-race",
        team_alias="gone-race",
        metadata={},
        members_with_roles=[Member(user_id="bob", role="user")],
    )
    mock_prisma_client = MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(side_effect=[snapshot, None])
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    _wire_member_delete_tx(mock_prisma_client)

    with _upsert_budget_patch(), pytest.raises(HTTPException) as exc_info:
        await team_member_update(
            data=TeamMemberUpdateRequest(team_id="team-gone-race", user_id="bob", role="admin"),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )

    assert exc_info.value.status_code == 404
    mock_prisma_client.db.litellm_teamtable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_member_update_role_change_404s_when_the_member_left_before_the_locked_read(monkeypatch):
    """Regression: a member removed between the pre-lock read and the locked read was reported as updated."""
    audit_logger = _wire_audit_log_callback(monkeypatch)
    snapshot = LiteLLM_TeamTable(
        team_id="team-member-gone-race",
        team_alias="member-gone-race",
        metadata={},
        members_with_roles=[Member(user_id="alice", role="admin"), Member(user_id="bob", role="user")],
    )
    locked_row = LiteLLM_TeamTable(
        team_id="team-member-gone-race",
        team_alias="member-gone-race",
        metadata={},
        members_with_roles=[Member(user_id="alice", role="admin")],
    )
    mock_prisma_client = MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(side_effect=[snapshot, locked_row])
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    _wire_member_delete_tx(mock_prisma_client)

    with _upsert_budget_patch() as upsert_budget, pytest.raises(HTTPException) as exc_info:
        await team_member_update(
            data=TeamMemberUpdateRequest(
                team_id="team-member-gone-race", user_id="bob", role="admin", max_budget_in_team=5.0
            ),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )

    assert exc_info.value.status_code == 404
    assert "bob" in str(exc_info.value.detail)
    mock_prisma_client.db.litellm_teamtable.update.assert_not_awaited()
    upsert_budget.assert_not_awaited()
    await _settle_audit_log_tasks()
    assert audit_logger.payloads == []


@pytest.mark.asyncio
async def test_team_member_delete_response_does_not_wait_for_the_audit_insert(
    monkeypatch, mock_db_client, mock_admin_auth
):
    """Regression: the roster audit row was awaited on the request path, so a slow audit table
    held every /team/member_delete response."""
    from litellm.proxy._types import TeamMemberDeleteRequest

    audit_logger = _wire_audit_log_callback(monkeypatch)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)

    team_row = LiteLLM_TeamTable(
        team_id="team-slow-audit",
        team_alias="slow-audit",
        metadata={},
        members_with_roles=[Member(user_id="alice", role="admin"), Member(user_id="bob", role="user")],
    )
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=team_row)
    mock_db_client.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_teammembership.delete_many = AsyncMock(return_value=MagicMock())
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_db_client.db.litellm_verificationtoken.delete_many = AsyncMock(return_value=MagicMock())
    _wire_member_delete_tx(mock_db_client)

    audit_table_answers = asyncio.Event()
    audit_rows = []

    async def _blocked_create(data):
        await audit_table_answers.wait()
        audit_rows.append(data)

    mock_db_client.db.litellm_auditlog.create = AsyncMock(side_effect=_blocked_create)

    await asyncio.wait_for(
        team_member_delete(
            data=TeamMemberDeleteRequest(team_id="team-slow-audit", user_id="bob"),
            user_api_key_dict=mock_admin_auth,
        ),
        timeout=1,
    )
    assert audit_rows == [], "the response returned while the audit table was still blocked"

    audit_table_answers.set()
    await _settle_audit_log_tasks()

    assert [row["object_id"] for row in audit_rows] == ["team-slow-audit"]
    [event] = _team_roster_events(audit_logger, "updated")
    assert _roster_user_roles(event["before_value"]) == {"alice": "admin", "bob": "user"}
    assert _roster_user_roles(event["updated_values"]) == {"alice": "admin"}


class _UntouchableRoster(Sequence[Member]):
    """A roster that fails the test the moment anything reads it."""

    def __getitem__(self, index):
        raise AssertionError("the roster was read while audit logging is off")

    def __len__(self) -> int:
        raise AssertionError("the roster was read while audit logging is off")


class _UntouchableUsers(Sequence[LiteLLM_UserTable]):
    def __getitem__(self, index):
        raise AssertionError("the created users were read while audit logging is off")

    def __len__(self) -> int:
        raise AssertionError("the created users were read while audit logging is off")


def _schedule_membership_audit_with_untouchable_roster() -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _schedule_team_membership_audit_log

    _schedule_team_membership_audit_log(
        team_id="team-quiet",
        team_alias="quiet",
        before_members=_UntouchableRoster(),
        after_members=_UntouchableRoster(),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"),
        litellm_proxy_admin_name="admin",
    )


def _schedule_member_add_audit_with_untouchable_roster() -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _schedule_team_member_add_audit_logs

    _schedule_team_member_add_audit_logs(
        team_id="team-quiet",
        team_alias="quiet",
        updated_users=_UntouchableUsers(),
        existing_user_ids=frozenset(),
        before_members=_UntouchableRoster(),
        after_members=_UntouchableRoster(),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"),
        litellm_proxy_admin_name="admin",
    )


@pytest.mark.parametrize(
    "schedule",
    [_schedule_membership_audit_with_untouchable_roster, _schedule_member_add_audit_with_untouchable_roster],
)
def test_membership_audit_scheduling_skips_the_roster_entirely_when_audit_logging_is_off(monkeypatch, schedule):
    """Regression: the before/after rosters were serialized on every membership change, even
    when audit logs are not stored."""
    monkeypatch.setattr("litellm.store_audit_logs", False)

    schedule()


@pytest.mark.asyncio
async def test_member_add_audit_reports_only_the_users_it_created_plus_the_roster_change(monkeypatch):
    from litellm.proxy.management_endpoints.team_endpoints import _schedule_team_member_add_audit_logs

    audit_logger = _wire_audit_log_callback(monkeypatch)
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_auditlog.create = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    before = (Member(user_id="alice", role="admin"),)
    after = (*before, Member(user_id="bob", role="user"), Member(user_id="carol", role="user"))

    _schedule_team_member_add_audit_logs(
        team_id="team-add-audit",
        team_alias="add-audit",
        updated_users=[
            LiteLLM_UserTable(user_id="bob", user_email="bob@example.com", teams=["team-add-audit"]),
            LiteLLM_UserTable(user_id="carol", teams=["team-add-audit"]),
        ],
        existing_user_ids=frozenset({"bob"}),
        before_members=before,
        after_members=after,
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-1"),
        litellm_proxy_admin_name="admin",
    )
    await _settle_audit_log_tasks()

    created_users = [
        p
        for p in audit_logger.payloads
        if p["table_name"] == LitellmTableNames.USER_TABLE_NAME and p["action"] == "created"
    ]
    assert [p["object_id"] for p in created_users] == ["carol"], "only the user this request created is audited"
    assert json.loads(created_users[0]["updated_values"])["teams"] == ["team-add-audit"]

    [roster_event] = _team_roster_events(audit_logger, "updated")
    assert roster_event["object_id"] == "team-add-audit"
    assert _roster_user_roles(roster_event["before_value"]) == {"alice": "admin"}
    assert _roster_user_roles(roster_event["updated_values"]) == {"alice": "admin", "bob": "user", "carol": "user"}
    assert _roster_team_alias(roster_event["updated_values"]) == "add-audit"


@pytest.mark.asyncio
async def test_delete_team_emits_only_the_deleted_audit_event(monkeypatch):
    from litellm.proxy._types import DeleteTeamRequest

    audit_logger = _wire_audit_log_callback(monkeypatch)

    members = (Member(user_id="alice", role="admin"), Member(user_id="bob", role="user"))
    team = LiteLLM_TeamTable(
        team_id="team-gone",
        team_alias="gone",
        members_with_roles=list(members),
        metadata={},
        model_max_budget={},
        model_spend={},
    )
    mock_prisma = AsyncMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_prisma.get_data = AsyncMock(
        return_value=SimpleNamespace(json=lambda **_kwargs: team.model_dump_json(exclude_none=True))
    )
    mock_prisma.delete_data = AsyncMock(return_value={"deleted_keys": 0})
    mock_prisma.db.litellm_deletedteamtable.create_many = AsyncMock()
    mock_prisma.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_auditlog.create = AsyncMock()
    mock_tx = AsyncMock()
    mock_tx.litellm_proxymodeltable.find_many = AsyncMock(return_value=[])
    mock_tx_cm = MagicMock()
    mock_tx_cm.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx_cm.__aexit__ = AsyncMock(return_value=False)
    mock_prisma.db.tx = MagicMock(return_value=mock_tx_cm)
    _wire_team_delete_tx(mock_prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")

    await delete_team(
        data=DeleteTeamRequest(team_ids=["team-gone"]),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1", api_key="sk-a"),
        litellm_changed_by=None,
    )
    await _settle_audit_log_tasks()

    team_events = [
        (p["object_id"], p["action"]) for p in audit_logger.payloads if p["table_name"] == "LiteLLM_TeamTable"
    ]
    assert team_events == [("team-gone", "deleted")]


@pytest.mark.asyncio
async def test_team_member_add_evicts_the_new_members_cached_user_row_on_every_worker(monkeypatch):
    """Auth admits a team-bound credential off the teams list of the cached user row. The add wrote the
    new team to the database row only, so a worker still holding the old row refused the member's
    credential with 403 until the management-object TTL expired. The add now evicts the row here and
    broadcasts the eviction to the other workers, the way /team/member_delete already does."""
    from litellm.proxy._types import TeamMemberAddRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.team_endpoints import team_member_add

    team_id = "team-b"
    user_id = "dev-1"
    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user(user_id),
        value=LiteLLM_UserTable(user_id=user_id, teams=["team-a"]),
        model_type=LiteLLM_UserTable,
    )
    broadcast = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", AsyncMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "default_user_id")
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr(
        "litellm.proxy.common_utils.cache_invalidation_pubsub.publish_cache_invalidation", broadcast
    )

    updated_team = MagicMock()
    updated_team.model_dump.return_value = {
        "team_id": team_id,
        "members_with_roles": [{"user_id": user_id, "role": "user"}],
    }

    async def fake_add_team_members_to_team(**kwargs):
        return updated_team, [LiteLLM_UserTable(user_id=user_id, teams=["team-a", team_id])], []

    with (
        patch(  # test-quality-ok: team_member_add has no injection seam for its prisma-backed helpers
            "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
            new_callable=AsyncMock,
            return_value=LiteLLM_TeamTable(team_id=team_id, members_with_roles=[]),
        ),
        patch(  # test-quality-ok: team_member_add has no injection seam for its prisma-backed helpers
            "litellm.proxy.management_endpoints.team_endpoints._validate_team_member_add_permissions",
            new_callable=AsyncMock,
        ),
        patch(  # test-quality-ok: team_member_add has no injection seam for its prisma-backed helpers
            "litellm.proxy.management_endpoints.team_endpoints._validate_and_populate_member_user_info",
            new_callable=AsyncMock,
        ),
        patch(  # test-quality-ok: team_member_add has no injection seam for its prisma-backed helpers
            "litellm.proxy.management_endpoints.team_endpoints._resolve_existing_member_user_ids",
            new_callable=AsyncMock,
            return_value=frozenset({user_id}),
        ),
        patch(  # test-quality-ok: team_member_add has no injection seam for its prisma-backed helpers
            "litellm.proxy.management_endpoints.team_endpoints._add_team_members_to_team",
            side_effect=fake_add_team_members_to_team,
        ),
        patch(  # test-quality-ok: team_member_add has no injection seam for its prisma-backed helpers
            "litellm.proxy.management_endpoints.team_endpoints._schedule_team_member_add_audit_logs",
        ),
    ):
        await team_member_add(
            data=TeamMemberAddRequest(team_id=team_id, member=Member(user_id=user_id, role="user")),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1"),
        )

    assert await cache.async_get_cache(key=AuthObject.user(user_id), model_type=LiteLLM_UserTable) is None
    broadcast.assert_awaited_once_with(cache_key=user_id)


def test_validate_member_user_id_provisioning_caps_the_ids_it_echoes_back():
    """A large member list must not echo every id back in the error body."""
    from litellm.proxy.management_endpoints.team_endpoints import (
        _MAX_REPORTED_UNKNOWN_USER_IDS,
        _validate_member_user_id_provisioning,
    )

    members = [Member(user_id=f"u{i}", role="user") for i in range(500)]

    with pytest.raises(HTTPException) as exc_info:
        _validate_member_user_id_provisioning(
            members=members,
            existing_user_ids=frozenset(),
            user_api_key_dict=_provisioning_caller(LitellmUserRoles.INTERNAL_USER),
        )

    detail = str(exc_info.value.detail)
    assert "u0" in detail
    assert f"u{_MAX_REPORTED_UNKNOWN_USER_IDS}" not in detail
    assert f"and {500 - _MAX_REPORTED_UNKNOWN_USER_IDS} more" in detail
    assert len(detail) < 1000


_TEAM_ESTIMATE = "default_estimated_output_tokens"
_TEAM_ESTIMATE_PER_MODEL = "default_estimated_output_tokens_per_model"


@pytest.mark.parametrize(
    "label, request_body, existing_metadata, allowed",
    [
        ("nothing declared", {}, None, True),
        ("declared top-level with none stored", {_TEAM_ESTIMATE: 1}, None, False),
        ("declared inside metadata with none stored", {"metadata": {_TEAM_ESTIMATE: 1}}, None, False),
        (
            "per-model map declared inside metadata",
            {"metadata": {_TEAM_ESTIMATE_PER_MODEL: {"gpt-4": 1}}},
            None,
            False,
        ),
        ("unrelated edit, metadata omitted", {"tpm_limit": 99}, {_TEAM_ESTIMATE: 2000}, True),
        ("stored value resent unchanged", {_TEAM_ESTIMATE: 2000}, {_TEAM_ESTIMATE: 2000}, True),
        ("stored value lowered", {_TEAM_ESTIMATE: 1}, {_TEAM_ESTIMATE: 2000}, False),
        ("stored value raised", {_TEAM_ESTIMATE: 9000}, {_TEAM_ESTIMATE: 2000}, False),
        (
            "stored value cleared by sending a metadata blob without it",
            {"metadata": {"other": "keep"}},
            {_TEAM_ESTIMATE: 2000, "other": "keep"},
            False,
        ),
        (
            "stored value resent inside the metadata blob",
            {"metadata": {_TEAM_ESTIMATE: 2000, "other": "keep"}},
            {_TEAM_ESTIMATE: 2000, "other": "keep"},
            True,
        ),
        (
            "per-model map resent unchanged",
            {_TEAM_ESTIMATE_PER_MODEL: {"gpt-4": 4096}},
            {_TEAM_ESTIMATE_PER_MODEL: {"gpt-4": 4096}},
            True,
        ),
        (
            "one model in the per-model map lowered",
            {_TEAM_ESTIMATE_PER_MODEL: {"gpt-4": 1}},
            {_TEAM_ESTIMATE_PER_MODEL: {"gpt-4": 4096}},
            False,
        ),
    ],
)
def test_team_output_token_estimate_admin_gate_matrix(label, request_body, existing_metadata, allowed):
    """A team admin may only leave a team's stored output-token estimate exactly as it is.

    A team admin can write team metadata, and every key on the team inherits the
    team declaration, so without this a team admin could shrink the reservation
    for the whole team and under-reserve against an organization TPM window the
    organization set above them. Same value-transition rule as the key gate,
    including the raw-metadata route and clearing by omission.
    """
    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.auth.auth_utils import (
        enforce_output_token_estimates_are_admin_only,
    )

    def _call(caller):
        enforce_output_token_estimates_are_admin_only(
            data=UpdateTeamRequest(team_id="t", **request_body),
            existing_metadata=existing_metadata,
            user_api_key_dict=caller,
            entity="team",
        )

    team_admin = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        api_key="sk-team-admin",
        user_id="team-admin",
    )
    if allowed:
        _call(team_admin)
    else:
        with pytest.raises(HTTPException) as exc:
            _call(team_admin)
        assert exc.value.status_code == 403
        assert "on a team" in str(exc.value.detail)

    _call(
        UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN,
            api_key="sk-admin",
            user_id="admin",
        )
    )


def _wire_update_team(stack, existing_metadata):
    """Mock just enough of update_team to reach (or pass) the estimate gate."""
    from unittest.mock import AsyncMock, MagicMock, patch

    mock_prisma_client = stack.enter_context(patch("litellm.proxy.proxy_server.prisma_client"))
    stack.enter_context(patch("litellm.proxy.proxy_server.llm_router"))
    stack.enter_context(patch("litellm.proxy.proxy_server.user_api_key_cache"))
    stack.enter_context(patch("litellm.proxy.proxy_server.proxy_logging_obj"))
    stack.enter_context(patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"))
    stack.enter_context(
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.cache_team_object",
            new_callable=AsyncMock,
        )
    )

    existing_team = MagicMock()
    existing_team.metadata = existing_metadata
    existing_team.model_dump.return_value = {
        "team_id": "test_team_id",
        "team_alias": "test_team",
        "metadata": existing_metadata,
        "members_with_roles": [{"user_id": "team-admin", "role": "admin"}],
    }
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)

    updated_team = MagicMock()
    updated_team.team_id = "test_team_id"
    updated_team.model_dump.return_value = {"team_id": "test_team_id"}
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=updated_team)
    mock_prisma_client.jsonify_team_object = MagicMock(side_effect=lambda db_data: db_data)
    _wire_team_metadata_statement(mock_prisma_client)
    return mock_prisma_client


@pytest.mark.asyncio
async def test_update_team_output_token_estimate_lowered_rejected_for_team_admin():
    """End-to-end wiring: TeamAccess.strongest_role admits a team admin, so the gate
    has to fire inside update_team itself."""
    import contextlib
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with contextlib.ExitStack() as stack:
        _wire_update_team(stack, {_TEAM_ESTIMATE: 4000})
        stack.enter_context(_team_admin_may_edit("default_estimated_output_tokens"))
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", default_estimated_output_tokens=1),
                http_request=Mock(spec=Request),
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.INTERNAL_USER,
                    api_key="sk-team-admin",
                    user_id="team-admin",
                ),
            )

    assert str(exc.value.code) == "403"
    assert "on a team" in str(exc.value.message)


@pytest.mark.asyncio
async def test_update_team_output_token_estimate_unchanged_allows_team_admin_edit(
    disable_audit_logging_for_mocked_team,
):
    """The team settings form resends every field it renders, so gating on
    presence would break a team admin editing an unrelated setting."""
    import contextlib
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {_TEAM_ESTIMATE: 4000})
        stack.enter_context(_team_admin_may_edit("team_alias"))
        await update_team(
            data=UpdateTeamRequest(
                team_id="test_team_id",
                team_alias="renamed",
                default_estimated_output_tokens=4000,
            ),
            http_request=Mock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.INTERNAL_USER,
                api_key="sk-team-admin",
                user_id="team-admin",
            ),
        )

    assert prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_new_team_output_token_estimate_rejected_for_non_admin():
    """/team/new is the other write path into the same stored declaration."""
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    with pytest.raises(ProxyException) as exc:
        await new_team(
            data=NewTeamRequest(team_alias="t", default_estimated_output_tokens=1),
            http_request=Mock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.INTERNAL_USER,
                api_key="sk-alice",
                user_id="alice",
            ),
        )

    assert str(exc.value.code) == "403"
    assert "on a team" in str(exc.value.message)


_TEAM_BATCH_LIMIT = "batch_enqueued_token_limit"


@pytest.mark.asyncio
async def test_update_team_batch_enqueued_token_limit_raised_rejected_for_team_admin():
    """TeamAccess.strongest_role admits a team admin, so the gate has to fire inside
    update_team itself to keep the team's batch quota admin-owned."""
    import contextlib
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with contextlib.ExitStack() as stack:
        _wire_update_team(stack, {_TEAM_BATCH_LIMIT: 100000})
        stack.enter_context(_team_admin_may_edit("metadata", _TEAM_BATCH_LIMIT))
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", metadata={_TEAM_BATCH_LIMIT: 10**12}),
                http_request=Mock(spec=Request),
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.INTERNAL_USER,
                    api_key="sk-team-admin",
                    user_id="team-admin",
                ),
            )

    assert str(exc.value.code) == "403"
    assert "on a team" in str(exc.value.message)


@pytest.mark.asyncio
async def test_new_team_batch_enqueued_token_limit_rejected_for_non_admin():
    """/team/new is the other write path into the same stored metadata."""
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    with pytest.raises(ProxyException) as exc:
        await new_team(
            data=NewTeamRequest(team_alias="t", metadata={_TEAM_BATCH_LIMIT: 100000}),
            http_request=Mock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.INTERNAL_USER,
                api_key="sk-alice",
                user_id="alice",
            ),
        )

    assert str(exc.value.code) == "403"
    assert "on a team" in str(exc.value.message)


_TEAM_ALLOCATION: Final = "model_batch_enqueued_token_limit"


def _wire_pooled_team_update(stack: ExitStack, stored_allocation: dict[str, int] | None) -> MagicMock:
    from litellm import Router

    prisma: Final = _wire_update_team(stack, {} if stored_allocation is None else {_TEAM_ALLOCATION: stored_allocation})
    stack.enter_context(
        patch(
            "litellm.proxy.proxy_server.llm_router",
            Router(
                model_list=[
                    {
                        "model_name": "gpt-5.5",
                        "litellm_params": {"model": "openai/gpt-5.5", "api_key": "sk-fake"},
                        "model_info": {"id": "pooled-gpt-5.5", "batch_enqueued_token_limit": 2000},
                    }
                ]
            ),
        )
    )
    prisma.writer_db.query_raw = AsyncMock(
        return_value=[{"allocations": json.dumps({"gpt-5.5": 1000})}, {"allocations": json.dumps({"gpt-5.5": 500})}]
    )
    return prisma


async def _update_team_allocation(allocation: object) -> None:
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    await update_team(
        data=UpdateTeamRequest(team_id="test_team_id", metadata={_TEAM_ALLOCATION: allocation}),
        http_request=Mock(spec=Request),
        user_api_key_dict=UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-proxy-admin", user_id="admin"
        ),
    )


@pytest.mark.asyncio
async def test_update_team_refuses_an_allocation_that_would_overcommit_the_models_pool(
    disable_audit_logging_for_mocked_team: None,
) -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_pooled_team_update(stack, None)
        with pytest.raises(ProxyException) as exc:
            await _update_team_allocation({"gpt-5.5": 1000})

    assert str(exc.value.code) == "400"
    assert str(exc.value.message).startswith(
        "Team allocations in model_batch_enqueued_token_limit for model gpt-5.5 would add up to 2500 enqueued tokens"
    )
    assert "pool of 2000" in str(exc.value.message)
    assert prisma.writer_db.query_raw.await_args.args[1:] == (_TEAM_ALLOCATION, "test_team_id")
    assert not prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_allocation", "requested_allocation"),
    [(None, {"gpt-5.5": 500}), ({"gpt-5.5": 1000}, {"gpt-5.5": 800})],
    ids=["fills the pool exactly", "lowers an already overcommitted allocation"],
)
async def test_update_team_saves_an_allocation_the_models_pool_allows(
    disable_audit_logging_for_mocked_team: None,
    stored_allocation: dict[str, int] | None,
    requested_allocation: dict[str, int],
) -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_pooled_team_update(stack, stored_allocation)
        await _update_team_allocation(requested_allocation)

    assert prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allocation",
    [{"gpt-5.5": 0}, {"gpt-5.5": "lots"}, [1000], 1000],
    ids=["zero", "non-numeric", "a list", "a scalar"],
)
async def test_update_team_refuses_an_allocation_map_it_cannot_enforce(
    disable_audit_logging_for_mocked_team: None, allocation: object
) -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_pooled_team_update(stack, None)
        with pytest.raises(ProxyException) as exc:
            await _update_team_allocation(allocation)

    assert str(exc.value.code) == "400"
    assert "model_batch_enqueued_token_limit must map each model name to a positive integer" in str(exc.value.message)
    assert not prisma.db.litellm_teamtable.update.called


def _wire_new_team_prisma(mock_db_client):
    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.db = MagicMock()

    created_team = MagicMock(team_id="team-defaults")
    created_team.model_dump.return_value = {"team_id": "team-defaults"}

    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable.create = AsyncMock(return_value=created_team)
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=created_team)
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    return mock_db_client.db.litellm_teamtable.create


@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.asyncio
@pytest.mark.parametrize("required", ["X-Tenant-ID", ["Bad Header"], [123]])
async def test_team_update_rejects_malformed_required_customer_headers(
    mock_db_client: MagicMock, mock_admin_auth: UserAPIKeyAuth, required: object, operation: str
) -> None:
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=LiteLLM_TeamTable(team_id="team"))
    with pytest.raises(ProxyException) as error:
        await (new_team if operation == "create" else update_team)(
            data=(NewTeamRequest if operation == "create" else UpdateTeamRequest)(
                team_id="team", metadata={"required_customer_headers": required}
            ),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )
    assert error.value.code == "400"
    assert "metadata.required_customer_headers must be a list of valid HTTP header names." in error.value.message


@pytest.mark.parametrize("fields,expected", [
    ({"require_trace_id": True}, {"require_trace_id": True}),
    *[({"metadata": {"required_customer_headers": value}}, {"required_customer_headers": value})
      for value in ([], ["X-Tenant-ID"], ["X-Tenant-ID", "X-User-ID"])],
])
@pytest.mark.asyncio
async def test_new_team_persists_require_trace_id_in_metadata(
    mock_db_client: MagicMock,
    mock_admin_auth: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, object], expected: dict[str, object],
) -> None:
    monkeypatch.setattr(litellm, "default_team_settings", None)
    monkeypatch.setattr(litellm, "default_team_params", {})
    mock_team_create: Final = _wire_new_team_prisma(mock_db_client)

    await new_team(
        data=NewTeamRequest.model_validate({"team_alias": "metadata-team", **fields}),
        http_request=MagicMock(spec=Request),
        user_api_key_dict=mock_admin_auth,
    )

    team_data: Final = mock_team_create.call_args.kwargs["data"]
    assert team_data["metadata"] == expected


_NEW_TEAM_BLOCKS: Final = pytest.mark.parametrize(
    "fields",
    [
        {"metadata": {"region": "us"}, "blocked_ai_tools": ["copilot", "user-agent:curl"]},
        {"metadata": {"region": "us", "blocked_ai_tools": ["copilot", "user-agent:curl"]}},
    ],
    ids=["field", "metadata"],
)


@_NEW_TEAM_BLOCKS
@pytest.mark.asyncio
async def test_new_team_stores_blocked_ai_tools_in_metadata(
    mock_db_client: MagicMock,
    mock_admin_auth: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, object],
) -> None:
    monkeypatch.setattr(litellm, "default_team_settings", None)
    monkeypatch.setattr(litellm, "default_team_params", {})
    mock_team_create: Final = _wire_new_team_prisma(mock_db_client)

    await new_team(
        data=NewTeamRequest.model_validate({"team_alias": "no-copilot", **fields}),
        http_request=MagicMock(spec=Request),
        user_api_key_dict=mock_admin_auth,
    )

    assert mock_team_create.call_args.kwargs["data"]["metadata"] == {
        "region": "us",
        "blocked_ai_tools": ["copilot", "user-agent:curl"],
    }


@_NEW_TEAM_BLOCKS
@pytest.mark.asyncio
async def test_org_admin_cannot_create_a_team_with_blocked_ai_tools(
    mock_db_client: MagicMock, fields: dict[str, object]
) -> None:
    mock_team_create: Final = _wire_new_team_prisma(mock_db_client)

    with (
        _org_admins(("u-team-admin", "org-1")),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._should_auto_add_team_creator",
            return_value=False,
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            new=AsyncMock(return_value=MagicMock()),
        ),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints._check_org_team_limits",
            new=AsyncMock(return_value=None),
        ),
    ):
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await new_team(
                data=NewTeamRequest.model_validate({"team_alias": "no-copilot", "organization_id": "org-1", **fields}),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_non_admin_auth(),
            )

    assert str(exc.value.code) == "403"
    assert "Only proxy admins can set blocked_ai_tools on a team." in str(exc.value.message)
    mock_team_create.assert_not_awaited()


@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize(
    "fields",
    [{"blocked_ai_tools": ["Copilot"]}, {"metadata": {"blocked_ai_tools": ["user-agent:curl/8.7.1"]}}],
    ids=["wrong-case", "unnormalized-in-metadata"],
)
@pytest.mark.asyncio
async def test_team_write_rejects_a_blocked_ai_tool_no_user_agent_can_name(
    mock_db_client: MagicMock, mock_admin_auth: UserAPIKeyAuth, fields: dict[str, object], operation: str
) -> None:
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=LiteLLM_TeamTable(team_id="team"))
    mock_db_client.db.litellm_teamtable.update = AsyncMock()
    with pytest.raises(ProxyException) as error:
        await (new_team if operation == "create" else update_team)(
            data=(NewTeamRequest if operation == "create" else UpdateTeamRequest).model_validate(
                {"team_id": "team", **fields}
            ),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )
    assert error.value.code == "400"
    assert "blocked_ai_tools has unknown AI tool ids" in error.value.message
    assert not mock_db_client.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_new_team_explicit_null_budget_duration_beats_configured_default(
    mock_db_client, mock_admin_auth, monkeypatch
):
    """An explicit `"budget_duration": null` asks for a lifetime budget that never resets.

    Gating on the value alone made that indistinguishable from omitting the field,
    so the default overrode the opt-out and budget_reset_at got stamped.
    """
    from fastapi import Request

    import litellm
    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    monkeypatch.setattr(litellm, "default_team_settings", None)
    monkeypatch.setattr(litellm, "default_team_params", {"budget_duration": "30d"})
    mock_team_create = _wire_new_team_prisma(mock_db_client)

    await new_team(
        data=NewTeamRequest(team_alias="lifetime-budget-team", budget_duration=None),
        http_request=MagicMock(spec=Request),
        user_api_key_dict=mock_admin_auth,
    )

    team_data = mock_team_create.call_args.kwargs["data"]
    assert team_data.get("budget_duration") is None
    assert team_data.get("budget_reset_at") is None


@pytest.mark.asyncio
async def test_new_team_omitted_budget_duration_still_takes_configured_default(
    mock_db_client, mock_admin_auth, monkeypatch
):
    """Omitting the field keeps applying the default, the behavior the explicit-null fix must not break."""
    from fastapi import Request

    import litellm
    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    monkeypatch.setattr(litellm, "default_team_settings", None)
    monkeypatch.setattr(litellm, "default_team_params", {"budget_duration": "30d"})
    mock_team_create = _wire_new_team_prisma(mock_db_client)

    await new_team(
        data=NewTeamRequest(team_alias="default-budget-team"),
        http_request=MagicMock(spec=Request),
        user_api_key_dict=mock_admin_auth,
    )

    team_data = mock_team_create.call_args.kwargs["data"]
    assert team_data.get("budget_duration") == "30d"
    assert team_data.get("budget_reset_at") is not None


@pytest.mark.asyncio
async def test_new_team_explicit_null_max_budget_still_takes_configured_default(
    mock_db_client, mock_admin_auth, monkeypatch
):
    """The explicit-null opt-out is budget_duration-only: nulling limit fields
    (max_budget, tpm/rpm) must not skip configured defaults, or any team creator
    could mint uncapped teams (veria finding on PR #36699)."""
    from fastapi import Request

    import litellm
    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    monkeypatch.setattr(litellm, "default_team_settings", None)
    monkeypatch.setattr(litellm, "default_team_params", {"max_budget": 100.0})
    mock_team_create = _wire_new_team_prisma(mock_db_client)

    await new_team(
        data=NewTeamRequest(team_alias="unlimited-budget-team", max_budget=None),
        http_request=MagicMock(spec=Request),
        user_api_key_dict=mock_admin_auth,
    )

    team_data = mock_team_create.call_args.kwargs["data"]
    assert team_data.get("max_budget") == 100.0


class _FakeMirrorDb:
    """Stands in for prisma inside the access-group mirror.

    Dispatches on the statement so a change to the SQL's shape is visible here, but it
    cannot validate the SQL itself: it reimplements the array semantics in Python, so it
    passes whatever the statement says. Correctness of the SQL is pinned against a real
    Postgres in tests/proxy_admin_ui_tests/test_access_group_team_sync.py.
    """

    def __init__(self, access_groups, teams, plain_lists=False):
        self._access_groups = access_groups
        self._teams = teams
        self._plain_lists = plain_lists

    def _team_ids(self, group_id):
        stored = self._access_groups[group_id]
        return stored if self._plain_lists else stored["assigned_team_ids"]

    async def _query_raw(self, sql, *args):
        assert self._open, "mirror statement ran outside a transaction"
        if "pg_advisory_xact_lock" in sql:
            return [{"locked": False}]
        if "LiteLLM_TeamTable" in sql:
            team_id = args[0]
            if team_id not in self._teams:
                return []
            return [{"access_group_ids": list(self._teams[team_id])}]

        if "FOR UPDATE" in sql:
            (changed_groups,) = args
            return [{"access_group_id": group_id} for group_id in changed_groups]

        team_id, desired = args
        if sql.lstrip().startswith("SELECT"):
            affected = [g for g in self._access_groups if g in desired or team_id in self._team_ids(g)]
            return [
                {"access_group_id": group_id, "attached": team_id in self._team_ids(group_id)}
                for group_id in affected
            ]

        if "array_append" in sql:
            changed = [
                g for g in desired if g in self._access_groups and team_id not in self._team_ids(g)
            ]
            for group_id in changed:
                self._team_ids(group_id).append(team_id)
        else:
            changed = [
                g for g in desired if team_id in self._team_ids(g)
            ]
            for group_id in changed:
                self._team_ids(group_id).remove(team_id)
        return [{"access_group_id": group_id} for group_id in changed]

    async def _create_team(self, data, include=None):
        assert self._open, "team creation ran outside a transaction"
        team_id = data["team_id"]
        self._teams[team_id] = list(data.get("access_group_ids") or ())
        return SimpleNamespace(
            team_id=team_id,
            access_group_ids=list(self._teams[team_id]),
            model_dump=lambda: {"team_id": team_id},
        )

    def tx(self, *_args, **_kwargs):
        outer = self

        class _Tx:
            async def __aenter__(self):
                outer._open = True
                return SimpleNamespace(
                    query_raw=outer._query_raw,
                    litellm_teamtable=SimpleNamespace(create=outer._create_team),
                )

            async def __aexit__(self, *_exc_info):
                outer._open = False

        return _Tx()

    _open = False


@pytest.mark.asyncio
async def test_update_team_syncs_access_group_assigned_team_ids_in_both_directions(
    disable_audit_logging_for_mocked_team,
):
    """
    A team-side edit of `access_group_ids` must be mirrored onto every affected access
    group's `assigned_team_ids`, in one transaction, in both directions.

    `assigned_team_ids` is not display-only. `get_authorized_resources_from_key_access_groups`
    reads it as an authorization input, so a group the team dropped must stop granting its
    resources to keys on that team, and a group the team added must start granting them.
    A single-direction assertion would pass against a fix that only ever removes (or only
    ever adds), so this covers add, remove, untouched, and the authorization consequence.
    """
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import (
        get_authorized_resources_from_key_access_groups,
    )

    access_groups = {
        "ag-drop": {"assigned_team_ids": ["team-a"], "access_model_names": ["dropped-model"]},
        "ag-keep": {"assigned_team_ids": ["team-a"], "access_model_names": ["kept-model"]},
        "ag-add": {"assigned_team_ids": [], "access_model_names": ["added-model"]},
        "ag-other-team": {"assigned_team_ids": ["team-b"], "access_model_names": ["other-model"]},
    }
    committed_team_groups = ["ag-keep", "ag-add"]
    fake_db = _FakeMirrorDb(access_groups, {"team-a": committed_team_groups})

    existing_team = MagicMock()
    existing_team.access_group_ids = ["ag-drop", "ag-keep"]
    existing_team.metadata = {}
    existing_team.max_budget = None
    existing_team.organization_id = None
    existing_team.team_alias = "team-a"
    existing_team.model_dump.return_value = {"team_id": "team-a", "team_alias": "team-a"}

    updated_team = MagicMock()
    updated_team.team_id = "team-a"
    updated_team.access_group_ids = committed_team_groups
    updated_team.model_dump.return_value = {"team_id": "team-a"}

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as prisma,
        patch("litellm.proxy.proxy_server.llm_router"),
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.refresh_cached_team",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.management_helpers.access_group_team_sync.invalidate_access_group_caches",
            new_callable=AsyncMock,
        ) as invalidate_caches,
    ):
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
        prisma.db.litellm_teamtable.update = AsyncMock(return_value=updated_team)
        prisma.db.tx = fake_db.tx
        prisma.jsonify_team_object = MagicMock(side_effect=lambda db_data: db_data)

        await update_team(
            data=UpdateTeamRequest(team_id="team-a", access_group_ids=committed_team_groups),
            http_request=Mock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    assert access_groups["ag-drop"]["assigned_team_ids"] == []
    assert access_groups["ag-add"]["assigned_team_ids"] == ["team-a"]
    assert access_groups["ag-keep"]["assigned_team_ids"] == ["team-a"]
    assert access_groups["ag-other-team"]["assigned_team_ids"] == ["team-b"]

    assert sorted(invalidate_caches.await_args.args[0]) == ["ag-add", "ag-drop", "ag-keep"]

    async def _get_access_object(*, access_group_id, **_kwargs):
        stored = access_groups[access_group_id]
        return LiteLLM_AccessGroupTable(
            access_group_id=access_group_id,
            access_group_name=access_group_id,
            access_model_names=list(stored["access_model_names"]),
            assigned_team_ids=list(stored["assigned_team_ids"]),
            assigned_key_ids=[],
        )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
        patch(
            "litellm.proxy.auth.auth_checks.get_access_object",
            new_callable=AsyncMock,
            side_effect=_get_access_object,
        ),
    ):
        authorized_models = await get_authorized_resources_from_key_access_groups(
            valid_token=UserAPIKeyAuth(
                token="sk-hash",
                models=[],
                team_id="team-a",
                access_group_ids=["ag-drop", "ag-keep", "ag-add"],
            ),
            team_object=LiteLLM_TeamTable(team_id="team-a", models=[]),
            resource_field="access_model_names",
        )

    assert sorted(authorized_models) == ["added-model", "kept-model"]


@pytest.mark.asyncio
async def test_sync_reads_the_committed_team_row_rather_than_the_callers_snapshot():
    """
    The mirror takes no desired-state argument on purpose. It locks the team and reads
    the row as committed, so two concurrent writers for one team converge on the row the
    last one committed instead of each replaying its own stale snapshot. Reconciling also
    means a retry heals a half-applied sync, where a before/after delta computes nothing.

    The same holds for the cache step: the groups to drop come from the reconciled set,
    not from the rows this attempt happened to change, so a retry after an unreachable
    cache still drops the entries even though its statements are now no-ops.

    A team with no row at all is deletion, and must detach from every group.
    """
    from litellm.proxy.management_helpers.access_group_team_sync import (
        sync_team_access_group_membership,
    )

    access_groups = {"ag-1": ["team-a", "team-b"], "ag-2": ["team-a"], "ag-3": []}
    teams = {"team-a": ["ag-2", "ag-3"]}
    fake_db = _FakeMirrorDb(access_groups, teams, plain_lists=True)
    prisma_client = SimpleNamespace(db=SimpleNamespace(tx=fake_db.tx))

    with patch(
        "litellm.proxy.management_helpers.access_group_team_sync.invalidate_access_group_caches",
        new_callable=AsyncMock,
        side_effect=[ConnectionError("redis unreachable"), None, None],
    ) as invalidate_caches:
        with pytest.raises(ConnectionError):
            await sync_team_access_group_membership(prisma_client=prisma_client, team_id="team-a")
        assert access_groups == {"ag-1": ["team-b"], "ag-2": ["team-a"], "ag-3": ["team-a"]}
        assert sorted(invalidate_caches.await_args.args[0]) == ["ag-1", "ag-2", "ag-3"]

        await sync_team_access_group_membership(prisma_client=prisma_client, team_id="team-a")
        assert access_groups == {"ag-1": ["team-b"], "ag-2": ["team-a"], "ag-3": ["team-a"]}
        assert sorted(invalidate_caches.await_args.args[0]) == ["ag-2", "ag-3"]

        del teams["team-a"]
        await sync_team_access_group_membership(prisma_client=prisma_client, team_id="team-a")
        assert access_groups == {"ag-1": ["team-b"], "ag-2": [], "ag-3": []}
        assert sorted(invalidate_caches.await_args.args[0]) == ["ag-2", "ag-3"]



@pytest.mark.asyncio
async def test_new_team_and_delete_team_both_drive_the_mirror(
    disable_audit_logging_for_mocked_team,
):
    """Every writer of `team.access_group_ids` has to reach the mirror, not just update.
    These pin the wiring on the other two paths; the mirror's own behavior is covered above.

    Creation has to insert the team row and mirror it in one transaction. With the mirror
    in a transaction of its own, a sync that fails leaves a committed team whose groups
    never learned about it, and the retry is rejected as a duplicate team id."""
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import DeleteTeamRequest, NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import delete_team, new_team

    access_groups = {"ag-1": [], "ag-2": []}
    fake_db = _FakeMirrorDb(access_groups, {}, plain_lists=True)

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as prisma,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server.user_api_key_cache"),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
        patch("litellm.proxy.management_endpoints.team_endpoints._add_team_members_to_team", new_callable=AsyncMock),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.invalidate_access_group_caches",
            new_callable=AsyncMock,
        ) as invalidate_caches,
    ):
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
        prisma.db.litellm_teamtable.count = AsyncMock(return_value=0)
        prisma.db.tx = fake_db.tx
        prisma.jsonify_team_object = MagicMock(side_effect=lambda db_data: db_data)
        prisma.get_data = AsyncMock(return_value=None)

        await new_team(
            data=NewTeamRequest(team_id="team-new", team_alias="new", access_group_ids=["ag-1"]),
            http_request=Mock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    assert access_groups == {"ag-1": ["team-new"], "ag-2": []}
    assert list(invalidate_caches.await_args.args[0]) == ["ag-1"]

    team_row = LiteLLM_TeamTable(team_id="team-gone", models=[], access_group_ids=["ag-1"])

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as prisma,
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),
        patch("litellm.proxy.proxy_server.llm_router", None),
        patch("litellm.proxy.management_endpoints.team_endpoints._persist_deleted_team_records", new_callable=AsyncMock),
        patch(
            "litellm.proxy.management_endpoints.team_endpoints.sync_team_access_group_membership",
            new_callable=AsyncMock,
        ) as sync,
    ):
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
        prisma.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
        prisma.delete_data = AsyncMock(return_value=[team_row])
        prisma.db.execute_raw = AsyncMock(return_value=0)
        prisma.db.litellm_teammembership.delete_many = AsyncMock(return_value=0)
        prisma.db.litellm_teamtable.delete_many = AsyncMock(return_value=1)
        _wire_team_delete_tx(prisma, locked_teams=(team_row,))

        await delete_team(
            data=DeleteTeamRequest(team_ids=["team-gone"]),
            http_request=Mock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    assert sync.await_args_list[0].kwargs["team_id"] == "team-gone"




def test_validate_team_member_reset_spend_value_rejects_non_numeric():
    with pytest.raises(HTTPException) as exc:
        _validate_team_member_reset_spend_value(
            reset_to="not-a-number",
            membership=LiteLLM_TeamMembership(user_id="u1", team_id="t1", spend=10.0),
        )
    assert exc.value.status_code == 400


def test_validate_team_member_reset_spend_value_rejects_negative():
    with pytest.raises(HTTPException) as exc:
        _validate_team_member_reset_spend_value(
            reset_to=-1.0,
            membership=LiteLLM_TeamMembership(user_id="u1", team_id="t1", spend=10.0),
        )
    assert exc.value.status_code == 400


@pytest.mark.parametrize("reset_to", [float("nan"), float("inf"), float("-inf")])
def test_validate_team_member_reset_spend_value_rejects_non_finite(reset_to):
    """NaN and +/-inf are instances of float and compare False against every bound
    below (`nan < 0`, `nan > current_spend` are both False), so an isinstance-and-range
    check alone lets them through to persist as the member's spend and silently
    disable every later budget comparison against it."""
    with pytest.raises(HTTPException) as exc:
        _validate_team_member_reset_spend_value(
            reset_to=reset_to,
            membership=LiteLLM_TeamMembership(user_id="u1", team_id="t1", spend=10.0),
        )
    assert exc.value.status_code == 400


@pytest.mark.parametrize("reset_to", [True, False])
def test_reset_spend_request_rejects_bool_reset_to(reset_to):
    """bool is a subclass of int, so pydantic silently coerces True/False into 1.0/0.0 for a
    ``float`` field: {"reset_to": true} would otherwise reach _validate_team_member_reset_spend_value
    as an indistinguishable 1.0 and reset the member's spend instead of failing the request."""
    with pytest.raises(ValidationError):
        ResetSpendRequest(reset_to=reset_to)


def test_validate_team_member_reset_spend_value_rejects_above_current_spend():
    with pytest.raises(HTTPException) as exc:
        _validate_team_member_reset_spend_value(
            reset_to=20.0,
            membership=LiteLLM_TeamMembership(user_id="u1", team_id="t1", spend=10.0),
        )
    assert exc.value.status_code == 400


def test_validate_team_member_reset_spend_value_rejects_above_max_budget():
    with pytest.raises(HTTPException) as exc:
        _validate_team_member_reset_spend_value(
            reset_to=10.0,
            membership=LiteLLM_TeamMembership(
                user_id="u1",
                team_id="t1",
                spend=10.0,
                litellm_budget_table=LiteLLM_BudgetTable(budget_id="b1", max_budget=5.0),
            ),
        )
    assert exc.value.status_code == 400


def test_validate_team_member_reset_spend_value_accepts_valid_reset():
    result = _validate_team_member_reset_spend_value(
        reset_to=0.0,
        membership=LiteLLM_TeamMembership(user_id="u1", team_id="t1", spend=10.0),
    )
    assert result == 0.0


@pytest.mark.asyncio
async def test_reset_team_member_spend_fn_success(monkeypatch):
    """A proxy admin resetting a stuck team member's spend must write the DB
    row to reset_to AND invalidate the cached spend/membership state, or the
    429 the endpoint exists to clear keeps firing off the stale cache.
    Asserted against real cache reads, not mock call args, so a change that
    keeps the call but drops its effect still fails."""
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    mock_prisma_client = MagicMock()
    mock_proxy_logging_obj = MagicMock()
    real_cache = UserApiKeyCache()
    await real_cache.async_set_cache(
        key=AuthObject.team_membership(team_id="team-1", user_id="member-1"), value="stale-membership"
    )
    await real_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"), value="stale-membership"
    )
    real_spend_counter_cache = DualCache()
    real_spend_counter_store = SpendCounterStore(connect(None).spend_counters())
    real_spend_counter_store.set_local("spend:team_member:member-1:team-1", 999.0)

    membership_row = LiteLLM_TeamMembership(
        user_id="member-1",
        team_id="team-1",
        spend=10.0,
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="b1", max_budget=50.0),
    )
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=membership_row)
    mock_prisma_client.db.execute_raw = AsyncMock(return_value=1)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", real_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging_obj)
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_cache", real_spend_counter_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", real_spend_counter_store)

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=LiteLLM_TeamTable(team_id="team-1")),
    ):
        response = await reset_team_member_spend_fn(
            team_id="team-1",
            user_id="member-1",
            data=ResetSpendRequest(reset_to=0.0),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )

    assert response["spend"] == 0.0
    assert response["previous_spend"] == 10.0
    assert response["max_budget"] == 50.0
    statement, reset_user_id, reset_team_id, reset_to = mock_prisma_client.db.execute_raw.await_args.args
    assert (reset_user_id, reset_team_id, reset_to) == ("member-1", "team-1", 0.0)
    assert "total_spend = GREATEST(total_spend, spend)" in statement
    assert "spend >= $3" in statement
    assert (
        await real_cache.async_get_cache(key=AuthObject.team_membership(team_id="team-1", user_id="member-1")) is None
    )
    assert (
        await real_cache.async_get_cache(
            key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1")
        )
        is None
    )
    assert real_spend_counter_store.get_local("spend:team_member:member-1:team-1") == 0.0


@pytest.mark.asyncio
async def test_reset_team_member_spend_fn_stale_spend_returns_409_and_keeps_caches(monkeypatch):
    """The reset validates reset_to against a spend it read a moment ago. If the row moved
    underneath it (a flush landed, another admin reset first) the guarded UPDATE matches no
    row, and the endpoint must say so instead of reporting a reset that never happened."""
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    mock_prisma_client = MagicMock()
    real_cache = UserApiKeyCache()
    await real_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"), value="cached-membership"
    )
    real_spend_counter_cache = DualCache()
    real_spend_counter_store = SpendCounterStore(connect(None).spend_counters())
    real_spend_counter_store.set_local("spend:team_member:member-1:team-1", 999.0)

    membership_row = LiteLLM_TeamMembership(user_id="member-1", team_id="team-1", spend=10.0)
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=membership_row)
    mock_prisma_client.db.execute_raw = AsyncMock(return_value=0)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", real_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_cache", real_spend_counter_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", real_spend_counter_store)

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=LiteLLM_TeamTable(team_id="team-1")),
    ), pytest.raises(HTTPException) as exc_info:
        await reset_team_member_spend_fn(
            team_id="team-1",
            user_id="member-1",
            data=ResetSpendRequest(reset_to=5.0),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )

    assert exc_info.value.status_code == 409
    assert (
        await real_cache.async_get_cache(
            key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1")
        )
        == "cached-membership"
    )
    assert real_spend_counter_store.get_local("spend:team_member:member-1:team-1") == 999.0


@pytest.mark.asyncio
async def test_get_all_team_memberships_floors_total_spend_at_current_cycle_spend():
    """Rows written before total_spend existed carry their history only in spend. /team/info
    and /team/list both read through this helper, so a legacy row reports its lifetime spend
    as at least the current cycle, while a healthy row keeps its own total."""
    from litellm.proxy.management_endpoints.team_endpoints import get_all_team_memberships

    legacy_row = MagicMock()
    legacy_row.model_dump = lambda: {"user_id": "legacy", "team_id": "team-1", "spend": 612.4, "total_spend": 148.1}
    healthy_row = MagicMock()
    healthy_row.model_dump = lambda: {"user_id": "healthy", "team_id": "team-1", "spend": 12.25, "total_spend": 97.8}
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_teammembership.find_many = AsyncMock(return_value=[legacy_row, healthy_row])

    legacy, healthy = await get_all_team_memberships(mock_prisma_client, ["team-1"])

    assert (legacy.spend, legacy.total_spend) == (612.4, 612.4)
    assert (healthy.spend, healthy.total_spend) == (12.25, 97.8)


@pytest.mark.asyncio
async def test_reset_team_member_spend_fn_membership_not_found(monkeypatch):
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=LiteLLM_TeamTable(team_id="team-1")),
    ):
        with pytest.raises(HTTPException) as exc:
            await reset_team_member_spend_fn(
                team_id="team-1",
                user_id="ghost-user",
                data=ResetSpendRequest(reset_to=0.0),
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
                ),
            )
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_reset_team_member_spend_fn_team_not_found(monkeypatch):
    mock_prisma_client = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(side_effect=HTTPException(status_code=404, detail={"error": "Team doesn't exist in db."})),
    ):
        with pytest.raises(HTTPException) as exc:
            await reset_team_member_spend_fn(
                team_id="ghost-team",
                user_id="member-1",
                data=ResetSpendRequest(reset_to=0.0),
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
                ),
            )
    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_reset_team_member_spend_fn_forbidden_for_non_admin(monkeypatch):
    """A caller who is neither proxy admin, org admin, nor this team's admin must be refused,
    matching every other team-mutating endpoint's authorization."""
    mock_prisma_client = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=LiteLLM_TeamTable(team_id="team-1", members_with_roles=[])),
    ):
        with pytest.raises(HTTPException) as exc:
            await reset_team_member_spend_fn(
                team_id="team-1",
                user_id="member-1",
                data=ResetSpendRequest(reset_to=0.0),
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-user", user_id="plain-user"
                ),
            )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_reset_team_member_spend_fn_team_admin_cannot_reset_own_spend(monkeypatch):
    """TeamAccess.allows authorizes a team admin over their own team with no check that the
    target differs from the caller. Unchecked, that admin could target their own membership row
    and repeatedly zero it right before it crosses their per-member cap, consuming the shared
    team budget without the configured limit ever binding (Veria finding on PR #37971)."""
    mock_prisma_client = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    team_admin = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-admin", user_id="team-admin-1")
    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(
            return_value=LiteLLM_TeamTable(
                team_id="team-1",
                members_with_roles=[Member(user_id="team-admin-1", role="admin")],
            )
        ),
    ):
        with pytest.raises(HTTPException) as exc:
            await reset_team_member_spend_fn(
                team_id="team-1",
                user_id="team-admin-1",
                data=ResetSpendRequest(reset_to=0.0),
                user_api_key_dict=team_admin,
            )
    assert exc.value.status_code == 403
    mock_prisma_client.db.litellm_teammembership.update.assert_not_called()


@pytest.mark.asyncio
async def test_reset_team_member_spend_fn_proxy_admin_can_reset_own_spend(monkeypatch):
    """The self-reset guard is scoped to non-proxy-admin roles: a proxy admin resetting their
    own membership spend is the platform-wide trust boundary, not a team-scoped one."""
    mock_prisma_client = MagicMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    membership_row = LiteLLM_TeamMembership(user_id="admin-user", team_id="team-1", spend=10.0)
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=membership_row)
    mock_prisma_client.db.execute_raw = AsyncMock(return_value=1)

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=LiteLLM_TeamTable(team_id="team-1")),
    ):
        response = await reset_team_member_spend_fn(
            team_id="team-1",
            user_id="admin-user",
            data=ResetSpendRequest(reset_to=0.0),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )
    assert response["spend"] == 0.0


def _reset_budget_admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user")


def _team_with_default_budget(team_id: str, budget_id: str) -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(team_id=team_id, metadata={"team_member_budget_id": budget_id})


@pytest.mark.asyncio
async def test_reset_team_member_budget_fn_relinks_custom_member_to_team_default(monkeypatch):
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    mock_prisma_client = MagicMock()
    real_cache = UserApiKeyCache()
    await real_cache.async_set_cache(
        key=AuthObject.team_membership(team_id="team-1", user_id="member-1"), value="stale-membership"
    )
    await real_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"), value="stale-membership"
    )

    membership_row = LiteLLM_TeamMembership(user_id="member-1", team_id="team-1", spend=10.0, budget_id="custom-b1")
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=membership_row)
    mock_prisma_client.db.litellm_teammembership.update = AsyncMock(return_value=membership_row)
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(
        return_value=LiteLLM_BudgetTable(budget_id="team-default-b", max_budget=100.0)
    )
    mock_prisma_client.db.litellm_budgettable.update = AsyncMock()

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", real_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=_team_with_default_budget("team-1", "team-default-b")),
    ):
        response = await reset_team_member_budget_fn(
            team_id="team-1", user_id="member-1", user_api_key_dict=_reset_budget_admin()
        )

    assert response.budget_id == "team-default-b"
    assert response.previous_budget_id == "custom-b1"
    assert response.budget_source == "team_default"
    mock_prisma_client.db.litellm_teammembership.update.assert_awaited_once_with(
        where={"user_id_team_id": {"user_id": "member-1", "team_id": "team-1"}},
        data={"litellm_budget_table": {"connect": {"budget_id": "team-default-b"}}, "rollover_credit": None},
    )
    mock_prisma_client.db.litellm_budgettable.update.assert_not_awaited()
    assert (
        await real_cache.async_get_cache(key=AuthObject.team_membership(team_id="team-1", user_id="member-1")) is None
    )
    assert (
        await real_cache.async_get_cache(
            key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1")
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_obj, default_row",
    [
        (LiteLLM_TeamTable(team_id="team-1"), None),
        (_team_with_default_budget("team-1", "gone-b"), None),
    ],
    ids=["no_default_configured", "configured_default_row_missing"],
)
async def test_reset_team_member_budget_fn_detaches_member_when_team_has_no_usable_default(
    monkeypatch, team_obj, default_row
):
    mock_prisma_client = MagicMock()
    membership_row = LiteLLM_TeamMembership(user_id="member-1", team_id="team-1", budget_id="custom-b1")
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=membership_row)
    mock_prisma_client.db.litellm_teammembership.update = AsyncMock(return_value=membership_row)
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=default_row)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=team_obj),
    ):
        response = await reset_team_member_budget_fn(
            team_id="team-1", user_id="member-1", user_api_key_dict=_reset_budget_admin()
        )

    assert response.budget_id is None
    assert response.previous_budget_id == "custom-b1"
    assert response.budget_source == "none"
    mock_prisma_client.db.litellm_teammembership.update.assert_awaited_once_with(
        where={"user_id_team_id": {"user_id": "member-1", "team_id": "team-1"}},
        data={"litellm_budget_table": {"disconnect": True}, "rollover_credit": None},
    )


@pytest.mark.asyncio
async def test_reset_team_member_budget_fn_membership_not_found(monkeypatch):
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teammembership.update = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=_team_with_default_budget("team-1", "team-default-b")),
    ):
        with pytest.raises(HTTPException) as exc:
            await reset_team_member_budget_fn(
                team_id="team-1", user_id="ghost-user", user_api_key_dict=_reset_budget_admin()
            )
    assert exc.value.status_code == 404
    mock_prisma_client.db.litellm_teammembership.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_reset_team_member_budget_fn_forbidden_for_non_admin(monkeypatch):
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_teammembership.update = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock())

    with patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        AsyncMock(return_value=LiteLLM_TeamTable(team_id="team-1", members_with_roles=[])),
    ):
        with pytest.raises(HTTPException) as exc:
            await reset_team_member_budget_fn(
                team_id="team-1",
                user_id="member-1",
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-user", user_id="plain-user"
                ),
            )
    assert exc.value.status_code == 403
    mock_prisma_client.db.litellm_teammembership.update.assert_not_awaited()


async def _team_info_budget_sources(
    team_row: LiteLLM_TeamTable,
    memberships: list[LiteLLM_TeamMembership],
    default_budget_row: LiteLLM_BudgetTable | None,
) -> dict[str, str]:
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.db.litellm_budgettable.find_unique = AsyncMock(return_value=default_budget_row)
    mock_prisma.get_data = AsyncMock(return_value=[])

    with (
        patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
            "litellm.proxy.proxy_server.prisma_client", mock_prisma
        ),
        patch.object(  # test-quality-ok: membership lookup is a module-level DB query with no injection point
            team_endpoints, "get_all_team_memberships", AsyncMock(return_value=memberships)
        ),
    ):
        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id=team_row.team_id,
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    return {tm.user_id: tm.budget_source for tm in response["team_memberships"]}


@pytest.mark.asyncio
async def test_team_info_reports_whether_each_member_follows_the_team_default_budget():
    sources = await _team_info_budget_sources(
        team_row=_team_with_default_budget("team-1", "team-default-b"),
        memberships=[
            LiteLLM_TeamMembership(user_id="inherits", team_id="team-1", budget_id="team-default-b"),
            LiteLLM_TeamMembership(user_id="customized", team_id="team-1", budget_id="own-b"),
            LiteLLM_TeamMembership(user_id="unlinked", team_id="team-1", budget_id=None),
        ],
        default_budget_row=LiteLLM_BudgetTable(budget_id="team-default-b", max_budget=100.0),
    )

    assert sources == {
        "inherits": "team_default",
        "customized": "custom",
        "unlinked": "team_default",
    }


@pytest.mark.asyncio
async def test_team_info_reports_no_budget_source_when_team_has_no_default():
    sources = await _team_info_budget_sources(
        team_row=LiteLLM_TeamTable(team_id="team-1"),
        memberships=[
            LiteLLM_TeamMembership(user_id="customized", team_id="team-1", budget_id="own-b"),
            LiteLLM_TeamMembership(user_id="unlinked", team_id="team-1", budget_id=None),
        ],
        default_budget_row=None,
    )

    assert sources == {
        "customized": "custom",
        "unlinked": "none",
    }


@pytest.mark.asyncio
async def test_team_info_reports_no_budget_source_when_team_default_row_was_deleted():
    sources = await _team_info_budget_sources(
        team_row=_team_with_default_budget("team-1", "deleted-b"),
        memberships=[
            LiteLLM_TeamMembership(user_id="customized", team_id="team-1", budget_id="own-b"),
            LiteLLM_TeamMembership(user_id="unlinked", team_id="team-1", budget_id=None),
        ],
        default_budget_row=None,
    )

    assert sources == {
        "customized": "custom",
        "unlinked": "none",
    }


@pytest.mark.asyncio
async def test_team_member_update_invalidates_team_member_spend_state_when_budget_patch_applied(monkeypatch):
    """Raising a stuck member's max_budget_in_team via the documented /team/member_update
    endpoint must invalidate the cached membership state, or the raised cap never reaches the
    admission check and the member stays 429ing. The live spend counter itself must be left
    untouched: only the cap changed, and deleting the counter would force a reseed from the
    DB's own spend column, which lags the live counter via periodic batch writes, briefly
    UNDER-enforcing the raised cap against a spend value lower than what was actually tracked.
    Asserted against real cache reads, not mock call args, so a change that keeps the call but
    drops its effect still fails."""
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    mock_prisma_client = MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    real_cache = UserApiKeyCache()
    await real_cache.async_set_cache(
        key=AuthObject.team_membership(team_id="team-1", user_id="member-1"), value="stale-membership"
    )
    await real_cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1"), value="stale-membership"
    )
    real_spend_counter_cache = DualCache()
    real_spend_counter_store = SpendCounterStore(connect(None).spend_counters())
    real_spend_counter_store.set_local("spend:team_member:member-1:team-1", 999.0)

    team_row = LiteLLM_TeamTable(
        team_id="team-1", metadata={}, members_with_roles=[Member(user_id="member-1", role="user")]
    )
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", real_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_cache", real_spend_counter_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", real_spend_counter_store)

    mock_tx = AsyncMock()
    mock_prisma_client.tx.return_value.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_prisma_client.tx.return_value.__aexit__ = AsyncMock(return_value=None)

    with (
        patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
            "litellm.proxy.management_endpoints.team_endpoints.upsert_budget_and_membership",
            AsyncMock(),
        ),
    ):
        await team_member_update(
            data=TeamMemberUpdateRequest(team_id="team-1", user_id="member-1", max_budget_in_team=999999.0),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )

    assert (
        await real_cache.async_get_cache(key=AuthObject.team_membership(team_id="team-1", user_id="member-1")) is None
    )
    assert (
        await real_cache.async_get_cache(
            key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-1")
        )
        is None
    )
    assert real_spend_counter_store.get_local("spend:team_member:member-1:team-1") == 999.0


@pytest.mark.asyncio
async def test_team_member_update_skips_invalidation_when_no_budget_fields_sent(monkeypatch):
    """A role-only update carries an empty budget_patch and touches no budget state,
    so the member's cached spend/membership state must be left untouched."""
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    mock_prisma_client = MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    real_cache = UserApiKeyCache()
    await real_cache.async_set_cache(
        key=AuthObject.team_membership(team_id="team-1", user_id="member-1"), value="still-fresh-membership"
    )
    real_spend_counter_cache = DualCache()
    real_spend_counter_store = SpendCounterStore(connect(None).spend_counters())
    real_spend_counter_store.set_local("spend:team_member:member-1:team-1", 1.5)

    team_row = LiteLLM_TeamTable(
        team_id="team-1", metadata={}, members_with_roles=[Member(user_id="member-1", role="user")]
    )
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma_client.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", real_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_cache", real_spend_counter_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", real_spend_counter_store)

    mock_tx = AsyncMock()
    mock_prisma_client.tx.return_value.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_prisma_client.tx.return_value.__aexit__ = AsyncMock(return_value=None)

    with (
        patch(  # test-quality-ok: no live DB here; matches this file's established convention for endpoint-logic unit tests
            "litellm.proxy.management_endpoints.team_endpoints.upsert_budget_and_membership",
            AsyncMock(),
        ),
    ):
        await team_member_update(
            data=TeamMemberUpdateRequest(team_id="team-1", user_id="member-1"),
            http_request=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin-user"
            ),
        )

    assert (
        await real_cache.async_get_cache(key=AuthObject.team_membership(team_id="team-1", user_id="member-1"))
        == "still-fresh-membership"
    )
    assert real_spend_counter_store.get_local("spend:team_member:member-1:team-1") == 1.5


@pytest.mark.asyncio
async def test_evict_created_membership_caches_drops_the_negative_sentinel():
    """
    Regression: a membership-create path (/team/member_add, the /team/update budget backfill) must
    evict any cached "no membership" sentinel a prior session-token read left, so a per-member budget
    attached at create time is enforced on the next request instead of after the membership cache TTL.
    Uses a real cache so the assertion is that the sentinel is actually gone, not that a mock was called.
    """
    from litellm.proxy.common_utils.user_api_key_cache import NO_TEAM_MEMBERSHIP_SENTINEL, UserApiKeyCache
    from litellm.proxy.management_endpoints.team_endpoints import _evict_created_membership_caches

    cache = UserApiKeyCache()
    kept_key = AuthObject.team_membership_reservation(user_id="carol", team_id="team-eviction")
    evicted_key = AuthObject.team_membership_reservation(user_id="bob", team_id="team-eviction")
    await cache.async_set_cache(key=kept_key, value=NO_TEAM_MEMBERSHIP_SENTINEL)
    await cache.async_set_cache(key=evicted_key, value=NO_TEAM_MEMBERSHIP_SENTINEL)

    await _evict_created_membership_caches(user_ids=("bob",), team_id="team-eviction", user_api_key_cache=cache)

    assert await cache.async_get_cache(key=evicted_key) is None
    assert await cache.async_get_cache(key=kept_key) == NO_TEAM_MEMBERSHIP_SENTINEL


def test_member_user_ids_keeps_only_string_user_ids():
    """
    The /team/update backfill feeds Prisma-deserialized member dicts here; a row can be missing
    user_id or carry a non-string value. Only real string ids may reach invalidate_team_member_spend_state,
    so those get eviction and the malformed rows are dropped rather than crashing the update.
    """
    from litellm.proxy.management_endpoints.team_endpoints import _member_user_ids

    members = [
        {"user_id": "alice", "role": "admin"},
        {"role": "user"},
        {"user_id": None, "role": "user"},
        {"user_id": 123, "role": "user"},
        {"user_id": "bob", "role": "user"},
    ]

    assert _member_user_ids(members) == ("alice", "bob")


def _team_spend_by_user_team(team_id: str, team_alias: str, member: Member, permissions: list[str]) -> MagicMock:
    team = MagicMock(spec=LiteLLM_TeamTable)
    team.team_id = team_id
    team.team_alias = team_alias
    team.members_with_roles = [member]
    team.team_member_permissions = permissions
    team.model_dump.return_value = {
        "team_id": team_id,
        "team_alias": team_alias,
        "members_with_roles": [{"user_id": member.user_id, "role": member.role}],
        "team_member_permissions": permissions,
    }
    return team


def _team_spend_by_user_caller(user_id: str, teams: list[str]) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(
        user_id=user_id, user_email=f"{user_id}@example.com", teams=teams, user_role="internal_user"
    )


def _team_spend_reads(api_keys: list[str], spend_rows: list[dict] | Exception) -> AsyncMock:
    """Raw reads inside the statement-timeout transaction: the key lookup, then the spend log aggregate."""

    async def read(sql: str, *params: object) -> list[dict]:
        if 'FROM "LiteLLM_DailyTeamSpend"' in sql:
            return [{"api_key": api_key} for api_key in api_keys]
        if isinstance(spend_rows, Exception):
            raise spend_rows
        return spend_rows

    return AsyncMock(side_effect=read)


def _team_spend_by_user_db_row(team_id: str, user_id: str, spend: float, requests: int) -> dict:
    return {
        "team_id": team_id,
        "user_id": user_id,
        "user_email": f"{user_id}@example.com",
        "user_alias": None,
        "spend": spend,
        "prompt_tokens": 10 * requests,
        "completion_tokens": 5 * requests,
        "total_tokens": 15 * requests,
        "api_requests": requests,
        "successful_requests": requests - 1,
        "failed_requests": 1,
    }


@pytest.mark.asyncio
async def test_get_team_spend_by_user_admin_groups_spend_logs_by_team_and_user(mock_db_client):
    from litellm.proxy.management_endpoints.team_endpoints import get_team_spend_by_user

    admin = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    alpha = _team_spend_by_user_team("team-alpha", "Team Alpha", Member(user_id="alice", role="admin"), [])
    beta = _team_spend_by_user_team("team-beta", "Team Beta", Member(user_id="alice", role="user"), [])
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[alpha, beta])
    transaction = statement_timeout_reads(
        mock_db_client,
        _team_spend_reads(
            ["sk-alpha", "sk-beta"],
            [
                _team_spend_by_user_db_row("team-alpha", "alice", 0.5, 3),
                _team_spend_by_user_db_row("team-alpha", "bob", 0.25, 2),
                _team_spend_by_user_db_row("team-beta", "alice", 0.1, 1),
            ],
        ),
    )

    response = await get_team_spend_by_user(
        user_api_key_dict=admin,
        team_ids="team-alpha,team-beta",
        start_date="2026-09-01",
        end_date="2026-09-04",
    )

    assert any("statement_timeout = 30000" in statement for statement in transaction.statements)
    mock_db_client.db.tx.assert_not_called()
    sql, *params = transaction.query_raw.call_args.args
    assert params == ["2026-09-01", "2026-09-04", "team-alpha", "team-beta", ["sk-alpha", "sk-beta", ""]]
    assert 'FROM "LiteLLM_SpendLogs" sl' in sql
    assert 'sl."startTime" >= $1::timestamp' in sql
    assert "sl.\"startTime\" < $2::timestamp + INTERVAL '1 day'" in sql
    assert "sl.team_id IN ($3, $4)" in sql
    assert "sl.api_key = ANY($5::text[])" in sql
    lookup_sql, *lookup_params = transaction.query_raw.call_args_list[0].args
    assert 'FROM "LiteLLM_DailyTeamSpend"' in lookup_sql and 'FROM "LiteLLM_VerificationToken"' in lookup_sql
    assert lookup_params == [["team-alpha", "team-beta"], "2026-08-31", "2026-09-05", 5001]
    assert 'GROUP BY sl.team_id, sl."user"' in sql
    assert 'sl."user" = $' not in sql

    assert response.start_date == "2026-09-01"
    assert response.end_date == "2026-09-04"
    assert [(r.team_id, r.team_alias, r.user_id, r.user_email, r.spend, r.api_requests) for r in response.results] == [
        ("team-alpha", "Team Alpha", "alice", "alice@example.com", 0.5, 3),
        ("team-alpha", "Team Alpha", "bob", "bob@example.com", 0.25, 2),
        ("team-beta", "Team Beta", "alice", "alice@example.com", 0.1, 1),
    ]
    assert (response.results[0].successful_requests, response.results[0].failed_requests) == (2, 1)
    assert (response.results[0].prompt_tokens, response.results[0].completion_tokens) == (30, 15)


@pytest.mark.asyncio
async def test_get_team_spend_by_user_team_admin_sees_every_member(mock_db_client, rust_auth_stores: RustAuthStores):
    from litellm.proxy.management_endpoints.team_endpoints import get_team_spend_by_user

    caller = UserAPIKeyAuth(user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER)
    alpha = _team_spend_by_user_team("team-alpha", "Team Alpha", Member(user_id="alice", role="admin"), [])
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[alpha])
    transaction = statement_timeout_reads(mock_db_client, _team_spend_reads(["sk-alpha"], []))
    rust_auth_stores.user.writer = {"alice": _team_spend_by_user_caller("alice", ["team-alpha"]).model_dump()}

    await get_team_spend_by_user(
        user_api_key_dict=caller, team_ids="team-alpha", start_date="2026-09-01", end_date="2026-09-04"
    )

    sql, *params = transaction.query_raw.call_args.args
    assert params == ["2026-09-01", "2026-09-04", "team-alpha", ["sk-alpha", ""]]
    assert 'sl."user" = $' not in sql
    assert "sl.api_key = ANY($4::text[])" in sql


@pytest.mark.asyncio
async def test_get_team_spend_by_user_plain_member_only_sees_own_row(mock_db_client, rust_auth_stores: RustAuthStores):
    from litellm.proxy.management_endpoints.team_endpoints import get_team_spend_by_user

    caller = UserAPIKeyAuth(user_id="bob", user_role=LitellmUserRoles.INTERNAL_USER)
    alpha = _team_spend_by_user_team("team-alpha", "Team Alpha", Member(user_id="bob", role="user"), ["/key/info"])
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[alpha])
    mock_db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    transaction = statement_timeout_reads(
        mock_db_client, _team_spend_reads(["sk-bob"], [_team_spend_by_user_db_row("team-alpha", "bob", 0.25, 2)])
    )
    rust_auth_stores.user.writer = {"bob": _team_spend_by_user_caller("bob", ["team-alpha"]).model_dump()}

    response = await get_team_spend_by_user(
        user_api_key_dict=caller, team_ids="team-alpha", start_date="2026-09-01", end_date="2026-09-04"
    )

    sql, *params = transaction.query_raw.call_args.args
    assert params == ["2026-09-01", "2026-09-04", "team-alpha", "bob", ["sk-bob", ""]]
    assert "sl.team_id IN ($3)" in sql
    assert 'AND sl."user" = $4' in sql
    assert "sl.api_key = ANY($5::text[])" in sql
    assert [(r.user_id, r.spend) for r in response.results] == [("bob", 0.25)]


@pytest.mark.asyncio
async def test_get_team_spend_by_user_member_of_other_team_gets_404(mock_db_client, rust_auth_stores: RustAuthStores):
    from litellm.proxy.management_endpoints.team_endpoints import get_team_spend_by_user

    caller = UserAPIKeyAuth(user_id="bob", user_role=LitellmUserRoles.INTERNAL_USER)
    transaction = statement_timeout_reads(mock_db_client, AsyncMock(return_value=[]))
    rust_auth_stores.user.writer = {"bob": _team_spend_by_user_caller("bob", ["team-alpha"]).model_dump()}

    with pytest.raises(HTTPException) as exc_info:
        await get_team_spend_by_user(
            user_api_key_dict=caller, team_ids="team-beta", start_date="2026-09-01", end_date="2026-09-04"
        )

    assert exc_info.value.status_code == 404
    transaction.query_raw.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_ids,start_date,end_date,expected_error",
    [
        (None, "2026-09-01", "2026-09-04", "team_ids"),
        ("", "2026-09-01", "2026-09-04", "team_ids"),
        ("team-alpha", None, "2026-09-04", "start_date and end_date"),
        ("team-alpha", "2026-09-04", "2026-09-01", "on or after"),
        ("team-alpha", "2020-01-01", "2026-12-31", "at most 400 days"),
        ("team-alpha", "nope", "2026-09-04", "valid YYYY-MM-DD"),
    ],
)
async def test_get_team_spend_by_user_rejects_bad_input(mock_db_client, team_ids, start_date, end_date, expected_error):
    from litellm.proxy.management_endpoints.team_endpoints import get_team_spend_by_user

    transaction = statement_timeout_reads(mock_db_client, AsyncMock(return_value=[]))
    admin = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)

    with pytest.raises(HTTPException) as exc_info:
        await get_team_spend_by_user(
            user_api_key_dict=admin, team_ids=team_ids, start_date=start_date, end_date=end_date
        )

    assert exc_info.value.status_code == 400
    assert expected_error in str(exc_info.value.detail)
    transaction.query_raw.assert_not_called()


@pytest.mark.asyncio
async def test_get_team_spend_by_user_statement_timeout_returns_503(mock_db_client):
    from litellm.proxy.management_endpoints.team_endpoints import get_team_spend_by_user

    admin = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    alpha = _team_spend_by_user_team("team-alpha", "Team Alpha", Member(user_id="alice", role="admin"), [])
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[alpha])
    statement_timeout_reads(mock_db_client, _team_spend_reads(["sk-alpha"], statement_timeout_error()))

    with pytest.raises(HTTPException) as exc_info:
        await get_team_spend_by_user(
            user_api_key_dict=admin,
            team_ids="team-alpha",
            start_date="2026-09-01",
            end_date="2026-09-04",
        )

    assert exc_info.value.status_code == 503
    assert "longer than 30s" in str(exc_info.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("known_key_count", [0, 5001])
async def test_get_team_spend_by_user_without_a_usable_key_list_keeps_the_plain_team_filter(
    mock_db_client, known_key_count: int
):
    from litellm.proxy.management_endpoints.team_endpoints import get_team_spend_by_user

    admin = UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    alpha = _team_spend_by_user_team("team-alpha", "Team Alpha", Member(user_id="alice", role="admin"), [])
    mock_db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[alpha])
    transaction = statement_timeout_reads(
        mock_db_client, _team_spend_reads([f"sk-{i}" for i in range(known_key_count)], [])
    )

    await get_team_spend_by_user(
        user_api_key_dict=admin, team_ids="team-alpha", start_date="2026-09-01", end_date="2026-09-04"
    )

    sql, *params = transaction.query_raw.call_args.args
    assert params == ["2026-09-01", "2026-09-04", "team-alpha"]
    assert "sl.team_id IN ($3)" in sql
    assert "sl.api_key = ANY(" not in sql


class _TeamRowWithOrganization(LiteLLM_TeamTable):
    litellm_organization_table: LiteLLM_OrganizationTable | None = None


@pytest.mark.parametrize(
    "organization, expected_models",
    [
        (
            LiteLLM_OrganizationTable(
                organization_id="org-1",
                budget_id="budget-1",
                models=["all-proxy-models"],
                created_by="admin",
                updated_by="admin",
            ),
            ["all-proxy-models"],
        ),
        (
            LiteLLM_OrganizationTable(
                organization_id="org-1",
                budget_id="budget-1",
                models=["gpt-4o"],
                created_by="admin",
                updated_by="admin",
            ),
            ["gpt-4o"],
        ),
        (None, None),
    ],
)
@pytest.mark.asyncio
async def test_team_info_returns_parent_organization_models(organization, expected_models):
    """/team/info must report the parent org's model ceiling.

    A team admin who is not an org admin gets a 403 from /organization/info, so this
    is the only read that can tell the Admin UI whether the org allows all proxy
    models. Without it the team edit form hides the "All Proxy Models" option and a
    team admin cannot grant their team everything on the proxy.
    """
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    team_row = _TeamRowWithOrganization(
        team_id="team-1",
        organization_id="org-1" if organization is not None else None,
        litellm_organization_table=organization,
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.get_data = AsyncMock(return_value=[])

    memberships = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),  # test-quality-ok: no seam on team_info
        patch.object(team_endpoints, "get_all_team_memberships", memberships),  # test-quality-ok: no seam on team_info
    ):
        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-1",
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert response["team_info"].organization_models == expected_models


@pytest.mark.parametrize(
    "caller, expected_models",
    [
        (UserAPIKeyAuth(user_id="admin-1", user_role=LitellmUserRoles.INTERNAL_USER), ["gpt-4o"]),
        (UserAPIKeyAuth(user_id="member-1", user_role=LitellmUserRoles.INTERNAL_USER), None),
        (UserAPIKeyAuth(team_id="team-1"), None),
    ],
)
@pytest.mark.asyncio
async def test_team_info_reports_parent_organization_models_only_to_team_managers(caller, expected_models):
    """Plain members and team keys can read their team, but not the org's wider allow-list."""
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    team_row = _TeamRowWithOrganization(
        team_id="team-1",
        organization_id="org-1",
        members_with_roles=[
            Member(user_id="admin-1", role="admin"),
            Member(user_id="member-1", role="user"),
        ],
        litellm_organization_table=LiteLLM_OrganizationTable(
            organization_id="org-1",
            budget_id="budget-1",
            models=["gpt-4o"],
            created_by="admin",
            updated_by="admin",
        ),
    )

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_prisma.get_data = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),  # test-quality-ok: no seam on team_info
        patch.object(team_endpoints, "get_all_team_memberships", AsyncMock(return_value=[])),  # test-quality-ok: no seam on team_info
        _not_org_admin(),
    ):
        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-1",
            user_api_key_dict=caller,
        )

    assert response["team_info"].organization_models == expected_models


_EXISTING_TEAM_MODEL_CAPS: Final = {
    "gpt-4o": {"max_budget": 10.0, "budget_duration": "1d"},
    "claude-sonnet-4-6": {"max_budget": 5.0, "budget_duration": "7d"},
}


@pytest.mark.parametrize(
    "requested",
    [
        {**_EXISTING_TEAM_MODEL_CAPS, "gpt-4o": {"max_budget": 20.0, "budget_duration": "1d"}},
        {**_EXISTING_TEAM_MODEL_CAPS, "gpt-4o": {"max_budget": 10.0, "budget_duration": "30d"}},
        {**_EXISTING_TEAM_MODEL_CAPS, "gpt-4o": {"budget_duration": "1d"}},
        {"claude-sonnet-4-6": _EXISTING_TEAM_MODEL_CAPS["claude-sonnet-4-6"]},
        {},
        None,
        {**_EXISTING_TEAM_MODEL_CAPS, "openai/gpt-4o": {"max_budget": 1000.0, "budget_duration": "1d"}},
        {**_EXISTING_TEAM_MODEL_CAPS, "openai/gpt-4o": {"max_budget": 10.0, "budget_duration": "30d"}},
        {**_EXISTING_TEAM_MODEL_CAPS, "anthropic/claude-sonnet-4-6": {"budget_duration": "7d"}},
    ],
    ids=[
        "raise",
        "change_duration",
        "drop_cap_value",
        "remove_model",
        "clear_all",
        "clear_with_null",
        "raise_via_provider_alias",
        "rewindow_via_provider_alias",
        "uncap_via_provider_alias",
    ],
)
def test_team_admin_cannot_loosen_team_model_caps(requested) -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _check_team_model_budget_update_authority

    with pytest.raises(HTTPException) as exc:
        _check_team_model_budget_update_authority(
            data=UpdateTeamRequest(team_id="t1", model_max_budget=requested),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-admin"),
            existing_model_max_budget=_EXISTING_TEAM_MODEL_CAPS,
        )
    assert exc.value.status_code == 403
    assert "proxy admin" in exc.value.detail["error"]


def test_team_cap_refusal_names_the_entry_holding_the_cap() -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _check_team_model_budget_update_authority

    with pytest.raises(HTTPException) as exc:
        _check_team_model_budget_update_authority(
            data=UpdateTeamRequest(
                team_id="t1",
                model_max_budget={
                    **_EXISTING_TEAM_MODEL_CAPS,
                    "openai/gpt-4o": {"max_budget": 1000.0, "budget_duration": "1d"},
                },
            ),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-admin"),
            existing_model_max_budget=_EXISTING_TEAM_MODEL_CAPS,
        )
    assert exc.value.status_code == 403
    assert "for 'openai/gpt-4o'" in exc.value.detail["error"]
    assert "(entry 'gpt-4o')" in exc.value.detail["error"]


@pytest.mark.parametrize(
    "requested",
    [
        {**_EXISTING_TEAM_MODEL_CAPS, "gpt-4o": {"max_budget": 2.0, "budget_duration": "1d"}},
        {**_EXISTING_TEAM_MODEL_CAPS, "gpt-4o-mini": {"max_budget": 1.0, "budget_duration": "1d"}},
        dict(_EXISTING_TEAM_MODEL_CAPS),
        {**_EXISTING_TEAM_MODEL_CAPS, "openai/gpt-4o": {"max_budget": 2.0, "budget_duration": "1d"}},
    ],
    ids=["lower", "add_model", "unchanged", "tighten_via_provider_alias"],
)
def test_team_admin_can_tighten_or_keep_team_model_caps(requested) -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _check_team_model_budget_update_authority

    assert (
        _check_team_model_budget_update_authority(
            data=UpdateTeamRequest(team_id="t1", model_max_budget=requested),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-admin"),
            existing_model_max_budget=_EXISTING_TEAM_MODEL_CAPS,
        )
        is None
    )


_TEAM_OPUS_FAMILY_CAP: Final = MappingProxyType({"claude-opus*": {"max_budget": 10.0, "budget_duration": "1d"}})
_TEAM_OPUS_GROUP_CAP: Final = MappingProxyType({"z-opus-group": {"max_budget": 10.0, "budget_duration": "1d"}})
_TEAM_ROUTED_MODELS: Final = RoutedModels(
    served_names=frozenset(
        {"claude-opus-4-8", "claude-opus-5-5", "gemini-3-pro", "gpt-4o", "my-team/gpt-4o", "team-route/*"}
    ),
    group_members=MappingProxyType(
        {
            "opus-group": frozenset({"claude-opus-4-8"}),
            "z-opus-group": frozenset({"claude-opus-4-8"}),
            "a-opus-group": frozenset({"claude-opus-4-8", "claude-opus-5-5"}),
            "zz-opus-group": frozenset({"claude-opus-4-8"}),
            "a-gemini-group": frozenset({"gemini-3-pro"}),
            "z-anthropic-group": frozenset({"anthropic/*"}),
        }
    ),
)


def _first_bedrock_anthropic_model(model_cost: Mapping[str, Mapping[str, object]]) -> str:
    return next(
        model.removeprefix("anthropic.")
        for model, cost in model_cost.items()
        if model.startswith("anthropic.") and str(cost.get("litellm_provider", "")).startswith("bedrock")
    )


_BEDROCK_ANTHROPIC_MODEL: Final = _first_bedrock_anthropic_model(litellm.model_cost)
_TEAM_BEDROCK_VENDOR_CAP: Final = MappingProxyType({"anthropic.*": {"max_budget": 10.0, "budget_duration": "1d"}})
_BEDROCK_ROUTE_ADDED_ENTRIES: Final = (_BEDROCK_ANTHROPIC_MODEL, f"{_BEDROCK_ANTHROPIC_MODEL[:12]}*")


def _check_team_admin_model_caps(
    existing: Mapping[str, object],
    requested: Mapping[str, object],
    routed_models: RoutedModels = _TEAM_ROUTED_MODELS,
) -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _check_team_model_budget_update_authority

    _check_team_model_budget_update_authority(
        data=UpdateTeamRequest(team_id="t1", model_max_budget=dict(requested)),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-admin"),
        existing_model_max_budget=existing,
        routed_models_source=lambda _team_id: routed_models,
    )


@pytest.mark.parametrize(
    ("existing", "added"),
    [
        (_TEAM_OPUS_FAMILY_CAP, {"opus-group": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_FAMILY_CAP, {"opus-group": {"max_budget": 10.0, "budget_duration": "1h"}}),
        (_TEAM_OPUS_FAMILY_CAP, {"*laude-opus-4-8": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_GROUP_CAP, {"a-opus-group": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_GROUP_CAP, {"claude-opus-4-8": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (
            {"z-anthropic-group": {"max_budget": 10.0, "budget_duration": "1d"}},
            {"claude-opus-4-8": {"max_budget": 1000.0, "budget_duration": "1d"}},
        ),
        (_TEAM_OPUS_FAMILY_CAP, {"claude-opus-4-8": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (
            {"anthropic/*": {"max_budget": 10.0, "budget_duration": "1d"}},
            {"claude-opus-4-8": {"max_budget": 1000.0, "budget_duration": "1d"}},
        ),
        (
            {"my-team/*": {"max_budget": 10.0, "budget_duration": "1d"}},
            {"gpt-4o": {"max_budget": 1000.0, "budget_duration": "1d"}},
        ),
        (
            {"team-route/*": {"max_budget": 10.0, "budget_duration": "1d"}},
            {"gpt-4o": {"max_budget": 1000.0, "budget_duration": "1d"}},
        ),
        (_TEAM_OPUS_FAMILY_CAP, {"claude-opus-4-8": {"max_budget": 10.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_FAMILY_CAP, {"claude-opus-4*": {"max_budget": 10.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_FAMILY_CAP, {"opus-group": {"max_budget": 5.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_FAMILY_CAP, {"opus-group": {"max_budget": 10.0, "budget_duration": "2d"}}),
        (_TEAM_OPUS_FAMILY_CAP, {"opus-group": {"max_budget": 0.01, "budget_duration": "1h"}}),
        (_TEAM_OPUS_FAMILY_CAP, {"claude-opus-4-8": {"rpm_limit": 10}}),
    ],
    ids=[
        "group_over_pattern",
        "group_with_a_faster_window",
        "more_specific_pattern",
        "earlier_group_sharing_a_model",
        "model_inside_group",
        "model_under_wildcard_group",
        "model_matching_pattern",
        "model_under_provider_pattern",
        "model_under_served_prefix",
        "model_under_wildcard_route",
        "model_carved_out_at_the_same_cap",
        "pattern_carved_out_at_the_same_cap",
        "tighter_group",
        "group_with_a_slower_window",
        "group_with_a_faster_window_within_the_cap",
        "uncapped_model",
    ],
)
def test_team_admin_cannot_add_an_entry_that_takes_precedence_over_a_cap(
    existing: Mapping[str, object], added: Mapping[str, object]
) -> None:
    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(existing=existing, requested={**existing, **added})
    assert exc.value.status_code == 403
    assert "proxy admin" in exc.value.detail["error"]
    assert repr(next(iter(existing))) in exc.value.detail["error"]


@pytest.mark.parametrize(
    ("existing", "requested"),
    [
        (_TEAM_OPUS_FAMILY_CAP, {**_TEAM_OPUS_FAMILY_CAP, "claude*": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_GROUP_CAP, {**_TEAM_OPUS_GROUP_CAP, "a-gemini-group": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_GROUP_CAP, {**_TEAM_OPUS_GROUP_CAP, "zz-opus-group": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_GROUP_CAP, {**_TEAM_OPUS_GROUP_CAP, "gpt-4o": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (_TEAM_OPUS_FAMILY_CAP, {**_TEAM_OPUS_FAMILY_CAP, "gpt-4o": {"max_budget": 1000.0, "budget_duration": "1d"}}),
        (
            _TEAM_OPUS_FAMILY_CAP,
            {**_TEAM_OPUS_FAMILY_CAP, "a-gemini-group": {"max_budget": 1000.0, "budget_duration": "1d"}},
        ),
        (
            {**_TEAM_OPUS_FAMILY_CAP, "opus-group": {"max_budget": 100.0, "budget_duration": "1d"}},
            {**_TEAM_OPUS_FAMILY_CAP, "opus-group": {"max_budget": 100.0, "budget_duration": "1d"}},
        ),
        (
            {**_TEAM_OPUS_FAMILY_CAP, "opus-group": {"max_budget": 100.0, "budget_duration": "1d"}},
            {**_TEAM_OPUS_FAMILY_CAP, "opus-group": {"max_budget": 50.0, "budget_duration": "1d"}},
        ),
        (
            {**_TEAM_OPUS_FAMILY_CAP, "opus-group": {"rpm_limit": 10}},
            {**_TEAM_OPUS_FAMILY_CAP, "opus-group": {"rpm_limit": 20}},
        ),
        (
            {**_TEAM_OPUS_FAMILY_CAP, "claude-opus-4-8": {"rpm_limit": 10, "budget_duration": "1d"}},
            {**_TEAM_OPUS_FAMILY_CAP, "claude-opus-4-8": {"max_budget": 1000.0, "budget_duration": "1d"}},
        ),
        (
            _TEAM_OPUS_FAMILY_CAP,
            {**_TEAM_OPUS_FAMILY_CAP, "gemini-3-pro*": {"max_budget": 1000.0, "budget_duration": "1d"}},
        ),
        (
            {**_TEAM_OPUS_FAMILY_CAP, "gpt-4o": {"max_budget": 10.0}},
            {**_TEAM_OPUS_FAMILY_CAP, "gpt-4o": {"max_budget": 10.0, "budget_duration": "1d"}},
        ),
        (
            {"z-anthropic-group": {"max_budget": 10.0}},
            {"z-anthropic-group": {"max_budget": 10.0, "budget_duration": "1d"}},
        ),
    ],
    ids=[
        "less_specific_pattern",
        "group_without_shared_models",
        "later_group_sharing_a_model",
        "model_outside_group",
        "model_outside_pattern",
        "group_outside_pattern",
        "unchanged_looser_entry",
        "tightened_looser_entry",
        "uncapped_entry_edited",
        "enforced_uncapped_entry_capped",
        "pattern_sharing_only_a_wildcard_route",
        "unenforced_capped_model_given_a_duration",
        "unenforced_capped_wildcard_group_given_a_duration",
    ],
)
def test_team_admin_can_keep_or_tighten_entries_and_add_ones_that_outrank_no_cap(
    existing: Mapping[str, object], requested: Mapping[str, object]
) -> None:
    assert _check_team_admin_model_caps(existing=existing, requested=requested) is None


def test_team_admin_cannot_make_an_unenforced_entry_take_precedence_over_a_cap() -> None:
    existing: Final = {**_TEAM_OPUS_FAMILY_CAP, "claude-opus-4-8": {"rpm_limit": 10}}

    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing=existing,
            requested={**existing, "claude-opus-4-8": {"max_budget": 1000.0, "budget_duration": "1d"}},
        )
    assert exc.value.status_code == 403
    assert "'claude-opus*'" in exc.value.detail["error"]


def test_team_admin_cannot_raise_an_unenforced_cap_while_enforcing_it() -> None:
    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing={"gpt-4o": {"max_budget": 10.0}},
            requested={"gpt-4o": {"max_budget": 20.0, "budget_duration": "1d"}},
        )
    assert exc.value.status_code == 403
    assert "(entry 'gpt-4o')" in exc.value.detail["error"]


@pytest.mark.parametrize("added_entry", _BEDROCK_ROUTE_ADDED_ENTRIES, ids=["model", "pattern"])
def test_team_admin_cannot_lift_a_bedrock_vendor_cap_through_a_bedrock_wildcard_route(added_entry: str) -> None:
    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing=_TEAM_BEDROCK_VENDOR_CAP,
            requested={**_TEAM_BEDROCK_VENDOR_CAP, added_entry: {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=RoutedModels(
                served_names=frozenset({"bedrock/*", "gpt-4o"}), group_members=MappingProxyType({})
            ),
        )
    assert exc.value.status_code == 403
    assert "'anthropic.*'" in exc.value.detail["error"]


def test_team_admin_cannot_lift_a_region_cap_off_a_bedrock_model_priced_only_by_region() -> None:
    region_cap: Final = {"in.*": {"max_budget": 10.0, "budget_duration": "1d"}}
    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing=region_cap,
            requested={**region_cap, "openai.gpt-5.6-luna": {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=RoutedModels(served_names=frozenset({"bedrock/*"}), group_members=MappingProxyType({})),
        )
    assert exc.value.status_code == 403
    assert "'in.*'" in exc.value.detail["error"]


def test_team_admin_cannot_lift_a_cap_on_routing_prefixed_names_with_a_bedrock_model_id_entry() -> None:
    prefixed_cap: Final = {"*/in.anthropic.claude-haiku-5-5": {"max_budget": 10.0, "budget_duration": "1d"}}
    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing=prefixed_cap,
            requested={**prefixed_cap, "anthropic.claude-haiku-5-5": {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=RoutedModels(served_names=frozenset({"bedrock/*"}), group_members=MappingProxyType({})),
        )
    assert exc.value.status_code == 403
    assert "'*/in.anthropic.claude-haiku-5-5'" in exc.value.detail["error"]


@pytest.mark.parametrize(
    ("cap", "added_entry"),
    [
        ("in.*haiku-5-5", "in.*haiku-5-5[1m]"),
        ("in.*haiku-4-5*v1:0", "in.*haiku-4-5*v1:0:*k"),
        ("*haiku-5-5[*]", "in.anthropic.claude-haiku-5-5"),
        ("global.*[200k]*", "anthropic.claude-haiku-5-5"),
        ("global.anthropic.claude-haiku-5-5[2*", "claude-haiku-5-5"),
        ("global.anthropic.claude-haiku-4-5-20251001-v1:0:5*", "anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("global.anthropic.claude-haiku-5-5*200k*", "anthropic.claude-haiku-5-5"),
        ("global.anthropic.claude-haiku-5-5*2*", "claude-haiku-5-5"),
        ("global.anthropic.claude-haiku-4-5-20251001-v1*51*", "anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("global.*200k*", "anthropic.claude-haiku-5-5"),
    ],
    ids=[
        "context_pattern_under_profile_pattern",
        "throughput_pattern_under_profile_pattern",
        "profile_id_under_context_pattern",
        "model_id_under_a_context_window_followed_by_a_star",
        "family_name_under_a_partial_context_window",
        "model_id_under_a_partial_throughput",
        "model_id_under_a_context_window_value_between_stars",
        "family_name_under_one_character_of_a_context_window",
        "model_id_under_a_throughput_value_between_stars",
        "model_id_under_a_region_wide_context_window_value",
    ],
)
def test_team_admin_cannot_lift_a_profile_cap_off_suffixed_names_through_a_bedrock_wildcard_route(
    cap: str, added_entry: str
) -> None:
    existing: Final = {cap: {"max_budget": 10.0, "budget_duration": "1d"}}
    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing=existing,
            requested={**existing, added_entry: {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=RoutedModels(served_names=frozenset({"bedrock/*"}), group_members=MappingProxyType({})),
        )
    assert exc.value.status_code == 403
    assert f"'{cap}'" in exc.value.detail["error"]


@pytest.mark.parametrize(
    ("cap", "added_entry"),
    [
        ("us.*", "in.anthropic.claude-haiku-5-5"),
        ("eu.*", "openai.gpt-5.5"),
        ("*claude-haiku-5-5[1m]", "global.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("*gpt-5.6-luna[1m]", "global.anthropic.claude-haiku-5-5"),
        ("*claude-haiku-4-5-20251001-v1:0:28k", "global.anthropic.claude-sonnet-4-5-20250929-v1:0"),
        ("*claude-haiku-5-5:*k", "global.anthropic.claude-haiku-5-5"),
        ("global.anthropic.claude-haiku-5-5*200k*", "global.anthropic.claude-haiku-4-5-20251001-v1:0"),
    ],
    ids=[
        "another_region",
        "region_the_model_is_not_priced_in",
        "another_models_context_window",
        "another_vendors_context_window",
        "another_models_throughput",
        "throughput_on_a_model_without_a_version",
        "another_models_context_window_value",
    ],
)
def test_team_admin_can_add_a_profile_entry_beside_a_cap_it_never_governs_through_a_bedrock_wildcard_route(
    cap: str, added_entry: str
) -> None:
    existing: Final = {cap: {"max_budget": 10.0, "budget_duration": "1d"}}
    assert (
        _check_team_admin_model_caps(
            existing=existing,
            requested={**existing, added_entry: {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=RoutedModels(served_names=frozenset({"bedrock/*"}), group_members=MappingProxyType({})),
        )
        is None
    )


@pytest.mark.parametrize(
    ("cap", "added_entry"), [("gpt-5.5", "openai.gpt-5.5"), ("gpt-5.6-luna", "openai.gpt-5.6-luna")]
)
def test_team_admin_cannot_lift_a_model_cap_with_a_bedrock_model_id_entry(cap: str, added_entry: str) -> None:
    existing: Final = {cap: {"max_budget": 10.0, "budget_duration": "1d"}}
    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing=existing,
            requested={**existing, added_entry: {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=RoutedModels(served_names=frozenset({"bedrock/*"}), group_members=MappingProxyType({})),
        )
    assert exc.value.status_code == 403
    assert f"'{cap}'" in exc.value.detail["error"]


def test_team_admin_can_add_a_tighter_bedrock_model_id_entry_under_a_model_cap() -> None:
    existing: Final = {"gpt-5.5": {"max_budget": 10.0, "budget_duration": "1d"}}
    assert (
        _check_team_admin_model_caps(
            existing=existing,
            requested={**existing, "openai.gpt-5.5": {"max_budget": 5.0, "budget_duration": "1d"}},
            routed_models=RoutedModels(served_names=frozenset({"bedrock/*"}), group_members=MappingProxyType({})),
        )
        is None
    )


@pytest.mark.parametrize("added_entry", _BEDROCK_ROUTE_ADDED_ENTRIES, ids=["model", "pattern"])
def test_team_admin_can_add_entries_beside_a_bedrock_vendor_cap_no_route_serves(added_entry: str) -> None:
    assert (
        _check_team_admin_model_caps(
            existing=_TEAM_BEDROCK_VENDOR_CAP,
            requested={**_TEAM_BEDROCK_VENDOR_CAP, added_entry: {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=RoutedModels(served_names=frozenset({"gpt-4o"}), group_members=MappingProxyType({})),
        )
        is None
    )


def test_team_admin_cannot_lift_a_pattern_cap_off_a_global_alias_with_a_model_group_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aliased_router: Final = Router(
        model_list=[
            {
                "model_name": "bedrock-opus",
                "litellm_params": {"model": "anthropic/claude-opus-4-8", "api_key": "sk-test"},
            }
        ],
        model_group_alias={"fast-opus": "bedrock-opus"},
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", aliased_router)
    existing: Final = {"fast*": {"max_budget": 10.0, "budget_duration": "1d"}}

    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing=existing,
            requested={**existing, "bedrock-opus": {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=routed_models_of(router=aliased_router, team_id="t1"),
        )
    assert exc.value.status_code == 403
    assert "'fast*'" in exc.value.detail["error"]


def test_team_admin_cannot_lift_a_pattern_cap_with_an_access_group_named_like_a_global_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collided_router: Final = Router(
        model_list=[
            {
                "model_name": "real-x",
                "litellm_params": {"model": "anthropic/claude-opus-4-8", "api_key": "sk-test"},
                "model_info": {"access_groups": ["shared"]},
            },
            {
                "model_name": "other",
                "litellm_params": {"model": "anthropic/claude-opus-4-8", "api_key": "sk-test"},
            },
        ],
        model_group_alias={"shared": "other"},
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", collided_router)
    existing: Final = {"real-*": {"max_budget": 10.0, "budget_duration": "1d"}}

    with pytest.raises(HTTPException) as exc:
        _check_team_admin_model_caps(
            existing=existing,
            requested={**existing, "shared": {"max_budget": 1000.0, "budget_duration": "1d"}},
            routed_models=routed_models_of(router=collided_router, team_id="t1"),
        )
    assert exc.value.status_code == 403
    assert "'real-*'" in exc.value.detail["error"]


def test_team_admin_cannot_outrank_a_group_cap_through_a_team_model_both_groups_serve() -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _check_team_model_budget_update_authority

    team_router: Final = Router(
        model_list=[
            {
                "model_name": f"model_name_t1_{group}",
                "litellm_params": {"model": "anthropic/claude-opus-4-8", "api_key": "sk-test"},
                "model_info": {"team_id": "t1", "team_public_model_name": "claude-opus-4-8", "access_groups": [group]},
            }
            for group in ("a-opus", "z-opus")
        ]
    )
    existing: Final = {"z-opus": {"max_budget": 10.0, "budget_duration": "1d"}}

    with pytest.raises(HTTPException) as exc:
        _check_team_model_budget_update_authority(
            data=UpdateTeamRequest(
                team_id="t1", model_max_budget={**existing, "a-opus": {"max_budget": 100.0, "budget_duration": "1d"}}
            ),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-admin"),
            existing_model_max_budget=existing,
            routed_models_source=lambda team_id: routed_models_of(router=team_router, team_id=team_id),
        )
    assert exc.value.status_code == 403
    assert "'z-opus'" in exc.value.detail["error"]


def test_team_model_cap_authority_skips_omitted_field_malformed_rows_and_proxy_admins() -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _check_team_model_budget_update_authority

    team_admin = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-admin")
    outcomes = (
        _check_team_model_budget_update_authority(
            data=UpdateTeamRequest(team_id="t1", max_budget=1.0),
            user_api_key_dict=team_admin,
            existing_model_max_budget=_EXISTING_TEAM_MODEL_CAPS,
        ),
        _check_team_model_budget_update_authority(
            data=UpdateTeamRequest(team_id="t1", model_max_budget={}),
            user_api_key_dict=team_admin,
            existing_model_max_budget={"gpt-4o": "not-a-budget", "gpt-4o-mini": {"budget_duration": "1d"}},
        ),
        _check_team_model_budget_update_authority(
            data=UpdateTeamRequest(team_id="t1", model_max_budget=None),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
            existing_model_max_budget=_EXISTING_TEAM_MODEL_CAPS,
        ),
    )
    assert outcomes == (None, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("member_caps", "member_budget_duration"),
    [
        ({"gpt-4o": {"max_budget": 5.0, "budget_duration": "1d"}}, "30d"),
        ({}, None),
    ],
)
async def test_new_team_persists_model_max_budget(mock_db_client, mock_admin_auth, member_caps, member_budget_duration):
    mock_db_client.jsonify_team_object = lambda db_data: db_data
    mock_db_client.get_data = AsyncMock(return_value=None)
    mock_db_client.update_data = AsyncMock(return_value=MagicMock())
    mock_db_client.db = MagicMock()
    mock_db_client.db.litellm_modeltable = MagicMock()
    mock_db_client.db.litellm_modeltable.create = AsyncMock(return_value=MagicMock(id="model123"))
    mock_db_client.db.litellm_budgettable = MagicMock()
    mock_db_client.db.litellm_budgettable.create = AsyncMock(
        side_effect=lambda *, data: MagicMock(budget_id=data["budget_id"])
    )

    team_create_result = MagicMock(team_id="team-model-caps")
    team_create_result.model_dump.return_value = {"team_id": "team-model-caps"}
    mock_team_create = AsyncMock(return_value=team_create_result)
    mock_db_client.db.litellm_teamtable = MagicMock()
    mock_db_client.db.litellm_teamtable.create = mock_team_create
    _wire_team_create_tx(mock_db_client)
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable.update = AsyncMock(return_value=team_create_result)
    mock_db_client.db.litellm_usertable = MagicMock()
    mock_db_client.db.litellm_usertable.update = AsyncMock(return_value=MagicMock())

    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    member_budget_cache: Final = MagicMock()
    member_budget_cache.async_delete_cache = AsyncMock()
    with (
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.proxy_server.user_api_key_cache", member_budget_cache),
    ):
        await new_team(
            data=NewTeamRequest(
                team_alias="model-caps",
                model_max_budget={"gpt-4o": {"max_budget": 10.0, "budget_duration": "1d"}},
                team_member_budget_duration=member_budget_duration,
                team_member_model_max_budget=member_caps,
            ),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    team_data = mock_team_create.call_args.kwargs["data"]
    assert team_data["model_max_budget"] == {
        "gpt-4o": {"max_budget": 10.0, "budget_duration": "1d", "tpm_limit": None, "rpm_limit": None}
    }
    member_budget_row: Final = mock_db_client.db.litellm_budgettable.create.call_args.kwargs["data"]
    member_budget_id: Final = member_budget_row["budget_id"]
    assert team_data["metadata"]["team_member_budget_id"] == member_budget_id
    assert member_budget_row.get("budget_duration") == member_budget_duration
    stored_member_budget_model_caps: Final = json.loads(member_budget_row["model_max_budget"])
    expected_member_model_caps: Final = (
        {
            "gpt-4o": {
                "max_budget": 5.0,
                "budget_duration": "1d",
                "tpm_limit": None,
                "rpm_limit": None,
            }
        }
        if member_caps
        else {}
    )
    assert {
        model: {
            **budget,
            "tpm_limit": budget.get("tpm_limit"),
            "rpm_limit": budget.get("rpm_limit"),
        }
        for model, budget in stored_member_budget_model_caps.items()
    } == expected_member_model_caps
    member_budget_cache.async_delete_cache.assert_awaited_once_with(
        key=AuthObject.team_member_default_budget(member_budget_id).key
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_name", ["new", "update"])
@pytest.mark.parametrize(
    ("premium_user", "model_budget", "expected_status"),
    [
        (False, {"gpt-4o": {"max_budget": 10.0, "budget_duration": "1d"}}, 403),
        (True, {"gpt-4o": {"max_budget": 10.0}}, 400),
    ],
)
async def test_team_member_model_budget_validation(endpoint_name, premium_user, model_budget, expected_status):
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, ProxyException, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import (
        new_team,
    )
    from litellm.proxy.management_endpoints.team_endpoints import (
        update_team as update_team_endpoint,
    )

    endpoint: Final = new_team if endpoint_name == "new" else update_team_endpoint
    data: Final = (
        NewTeamRequest(team_alias="member-model-validation", team_member_model_max_budget=model_budget)
        if endpoint_name == "new"
        else UpdateTeamRequest(team_id="member-model-validation", team_member_model_max_budget=model_budget)
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.premium_user", premium_user),
        pytest.raises(ProxyException) as exc_info,
    ):
        await endpoint(
            data=data,
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    assert exc_info.value.code == str(expected_status)


@pytest.mark.asyncio
async def test_new_team_rejects_unenforceable_model_max_budget(mock_db_client, mock_admin_auth):
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, ProxyException
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    mock_db_client.db.litellm_teamtable.create = AsyncMock()

    with patch("litellm.proxy.proxy_server.premium_user", True), pytest.raises(ProxyException) as exc:  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        await new_team(
            data=NewTeamRequest(team_alias="model-caps", model_max_budget={"gpt-4o": {"max_budget": 10.0}}),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    assert exc.value.code == "400"
    assert "budget_duration" in str(exc.value.message)
    mock_db_client.db.litellm_teamtable.create.assert_not_awaited()


def _existing_team_with_model_caps(caps):
    existing = MagicMock()
    existing.team_id = "standalone-team-123"
    existing.organization_id = None
    existing.max_budget = None
    existing.model_id = None
    existing.model_max_budget = caps
    existing.model_dump.return_value = {
        "team_id": "standalone-team-123",
        "organization_id": None,
        "model_max_budget": caps,
        "members_with_roles": [{"user_id": "team-admin-model-caps", "role": "admin"}],
    }
    return existing


@pytest.mark.asyncio
@pytest.mark.parametrize("cleared_with", [{}, None], ids=["empty_mapping", "null"])
async def test_update_team_clearing_model_max_budget_writes_an_empty_mapping(
    disable_audit_logging_for_mocked_team, cleared_with
):
    from fastapi import Request

    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.premium_user", True),  # test-quality-ok: proxy_server module global is the endpoint's only injection point
    ):
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=_existing_team_with_model_caps(_EXISTING_TEAM_MODEL_CAPS)
        )
        mock_prisma.jsonify_team_object = lambda db_data: db_data
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_cache.async_set_cache = AsyncMock()
        updated = _existing_team_with_model_caps({})
        updated.litellm_model_table = None
        mock_prisma.db.litellm_teamtable.update = AsyncMock(return_value=updated)

        await update_team(
            data=UpdateTeamRequest(team_id="standalone-team-123", model_max_budget=cleared_with),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    assert mock_prisma.db.litellm_teamtable.update.call_args.kwargs["data"]["model_max_budget"] == {}


@pytest.mark.asyncio
async def test_update_team_model_max_budget_raise_blocked_for_team_admin():
    from fastapi import Request

    from litellm.proxy._types import ProxyException
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.user_api_key_cache") as mock_cache,  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"),  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.premium_user", True),  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        patch("litellm.proxy.proxy_server.create_audit_log_for_update", new=AsyncMock()),  # test-quality-ok: stubs the audit write so the test observes only the team update result
    ):
        mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(
            return_value=_existing_team_with_model_caps(_EXISTING_TEAM_MODEL_CAPS)
        )
        mock_cache.async_get_cache = AsyncMock(return_value=None)
        mock_prisma.db.litellm_teamtable.update = AsyncMock()

        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(
                    team_id="standalone-team-123",
                    model_max_budget={
                        **_EXISTING_TEAM_MODEL_CAPS,
                        "gpt-4o": {"max_budget": 100.0, "budget_duration": "1d"},
                    },
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-admin-model-caps", models=[]
                ),
            )

    assert exc.value.code == "403"
    assert "proxy admin" in str(exc.value.message).lower()
    mock_prisma.db.litellm_teamtable.update.assert_not_awaited()


# ---------------------------------------------------------------------------
# LIT-5722: team admins reach update_team through self_managed_routes and are
# filtered by the team_admin_editable_team_fields setting.
# ---------------------------------------------------------------------------

_TEAM_ADMIN_CALLER = UserAPIKeyAuth(
    user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-team-admin", user_id="team-admin"
)
_PROXY_ADMIN_CALLER = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-admin", user_id="admin")


def _update_request_stub():
    from unittest.mock import Mock

    from fastapi import Request

    return Mock(spec=Request)


class _TeamRowStore:
    """One team row whose writes honor their where clause, as Postgres does.

    `committed_after_read` is a proxy admin's change to the row that commits after update_team read it."""

    def __init__(
        self,
        table: MagicMock,
        row: dict[str, object],
        committed_after_read: Mapping[str, object] = MappingProxyType({}),
    ) -> None:
        self.row: Final = {
            "organization_id": None,
            "soft_budget": None,
            "model_id": None,
            "model_max_budget": None,
            "litellm_model_table": None,
            "metadata": {},
            **row,
        }
        self._committed_after_read = committed_after_read
        table.find_unique = self.find_unique
        table.update = self.update
        table.update_many = self.update_many

    def _snapshot(self) -> MagicMock:
        snapshot: Final = MagicMock(**self.row)
        snapshot.model_dump.return_value = dict(self.row)
        return snapshot

    async def find_unique(self, where: Mapping[str, object], include: Mapping[str, object] | None = None) -> MagicMock:
        snapshot: Final = self._snapshot()
        self.row.update(self._committed_after_read)
        self._committed_after_read = MappingProxyType({})
        return snapshot

    async def update(
        self, where: Mapping[str, object], data: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> MagicMock:
        self.row.update(data)
        return self._snapshot()

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        if any(self.row.get(column) != value for column, value in where.items()):
            return 0
        self.row.update(data)
        return 1


@pytest.mark.asyncio
async def test_update_team_team_admin_is_refused_before_any_write_when_no_fields_are_enabled():
    import contextlib

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        stack.enter_context(_team_admin_may_edit())
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", team_alias="renamed"),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(exc.value.code) == "403"
    assert "cannot edit team settings" in str(exc.value.message)
    assert not prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_update_team_configured_but_unsupported_field_does_not_open_editing():
    """Only fields in SUPPORTED_TEAM_ADMIN_EDITABLE_TEAM_FIELDS count, whatever general_settings says."""
    import contextlib

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        stack.enter_context(
            patch("litellm.proxy.proxy_server.general_settings", {"team_admin_editable_team_fields": ["team_alias"]})  # test-quality-ok: update_team reads general_settings as a proxy_server module global
        )
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", team_alias="renamed"),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(exc.value.code) == "403"
    assert "cannot edit team settings" in str(exc.value.message)
    assert not prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_update_team_team_admin_changing_an_unpermitted_field_is_refused_by_name():
    import contextlib

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        stack.enter_context(_team_admin_may_edit("team_alias"))
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", team_alias="renamed", tpm_limit=10),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(exc.value.code) == "403"
    assert "'tpm_limit'" in str(exc.value.message)
    assert not prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_update_team_team_admin_echoing_unpermitted_fields_unchanged_is_allowed(
    disable_audit_logging_for_mocked_team,
):
    """The dashboard resends the whole form, so only a value that differs from what is stored counts."""
    import contextlib

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        stack.enter_context(_team_admin_may_edit("team_alias"))
        result = await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", team_alias="renamed", tpm_limit=None, models=[]),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    assert result["data"].team_id == "test_team_id"
    assert prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_update_team_team_admin_cannot_clear_a_declared_metadata_key():
    import contextlib

    from litellm.proxy.management_helpers.team_metadata_validation import (
        TEAM_METADATA_SCHEMA_REGISTRY,
        parse_team_metadata_schema,
    )

    TEAM_METADATA_SCHEMA_REGISTRY.set(parse_team_metadata_schema([{"key": "cost_center", "label": "Cost Center"}]))
    try:
        with contextlib.ExitStack() as stack:
            prisma = _wire_update_team(stack, {"cost_center": "eng", "region": "eu"})
            stack.enter_context(_team_admin_may_edit("metadata"))
            with pytest.raises(ProxyException) as exc:
                await update_team(
                    data=UpdateTeamRequest(team_id="test_team_id", metadata={"region": "us"}),
                    http_request=_update_request_stub(),
                    user_api_key_dict=_TEAM_ADMIN_CALLER,
                )
    finally:
        TEAM_METADATA_SCHEMA_REGISTRY.set(())

    assert str(exc.value.code) == "403"
    assert "'cost_center'" in str(exc.value.message)
    assert not prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_update_team_team_admin_cannot_change_a_proxy_controlled_metadata_key():
    import contextlib

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {"priority": "high", "region": "eu"})
        stack.enter_context(_team_admin_may_edit("metadata"))
        with pytest.raises(ProxyException) as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", metadata={"priority": "low", "region": "eu"}),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(exc.value.code) == "403"
    assert "'priority'" in str(exc.value.message)
    assert not prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "written"),
    (
        ({"region": "us"}, {"region": "us", "lens_enabled": False}),
        (None, {"lens_enabled": False}),
        ({"region": "us", "lens_enabled": True}, None),
    ),
    ids=("leaves-the-switch-out", "null-metadata", "flips-the-switch"),
)
async def test_update_team_team_admin_keeps_the_stored_lens_switch_it_leaves_out_and_cannot_flip_it(
    requested: dict[str, object] | None,
    written: dict[str, object] | None,
    monkeypatch: pytest.MonkeyPatch,
    disable_audit_logging_for_mocked_team,
) -> None:
    from litellm.integrations.lens.collection import CollectionSettings, CollectionState
    from litellm.proxy import proxy_server
    from tests.unit.integrations.lens.collection_store import CollectionStore

    saved: Final = CollectionSettings(mode="everyone")
    managed: Final = CollectionState(CollectionStore(saved), lambda: None)
    managed.apply(saved)
    monkeypatch.setattr(proxy_server.app.state, "lens_collection", managed, raising=False)

    async def update() -> object:
        return await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", metadata=requested),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    with ExitStack() as stack:
        prisma = _wire_update_team(stack, {"region": "eu", "lens_enabled": False})
        stack.enter_context(_team_admin_may_edit("metadata"))
        if written is None:
            with pytest.raises(ProxyException) as exc:
                await update()
            assert str(exc.value.code) == "403" and "'lens_enabled'" in str(exc.value.message)
            assert not prisma.db.litellm_teamtable.update.called
            return
        await update()

    assert (
        _metadata_after_team_write(
            prisma.db.litellm_teamtable.update, prisma.db.execute_raw, {"region": "eu", "lens_enabled": False}
        )
        == written
    )


@pytest.mark.asyncio
async def test_team_admin_cannot_update_a_team_with_invalid_semantic_cache_metadata() -> None:
    with ExitStack() as stack:
        _wire_update_team(stack, {})
        stack.enter_context(_team_admin_may_edit("metadata"))
        with pytest.raises(ProxyException, match=r"metadata\.cache_params") as exc:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", metadata={"cache_params": {"ttl": -1}}),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )
    assert str(exc.value.code) == "400"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "written"),
    [
        (["copilot"], {"region": "us", "blocked_ai_tools": ["copilot"]}),
        ([], {"region": "us"}),
    ],
    ids=["replace", "clear"],
)
async def test_update_team_sets_and_clears_blocked_ai_tools_keeping_other_metadata(
    requested: list[str], written: dict[str, object], disable_audit_logging_for_mocked_team
) -> None:
    with ExitStack() as stack:
        prisma = _wire_update_team(stack, {"region": "us", "blocked_ai_tools": ["cursor"]})
        await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", blocked_ai_tools=requested),
            http_request=_update_request_stub(),
            user_api_key_dict=_PROXY_ADMIN_CALLER,
        )

    assert prisma.db.litellm_teamtable.update.call_args.kwargs["data"]["metadata"] == written


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "written"),
    [
        (
            UpdateTeamRequest(team_id="test_team_id", metadata={"region": "eu"}),
            {"region": "eu", "blocked_ai_tools": ["copilot"]},
        ),
        (UpdateTeamRequest(team_id="test_team_id", metadata={"region": "eu"}, blocked_ai_tools=[]), {"region": "eu"}),
        (
            UpdateTeamRequest(team_id="test_team_id", metadata={"region": "eu", "blocked_ai_tools": []}),
            {"region": "eu", "blocked_ai_tools": []},
        ),
        (UpdateTeamRequest(team_id="test_team_id", team_alias="renamed"), None),
    ],
    ids=["metadata-without-the-key-keeps-it", "field-clears-it", "metadata-key-clears-it", "no-metadata-no-write"],
)
async def test_admin_update_team_keeps_blocked_ai_tools_unless_the_request_names_them(
    data: UpdateTeamRequest, written: dict[str, object] | None, disable_audit_logging_for_mocked_team
) -> None:
    with ExitStack() as stack:
        prisma = _wire_update_team(stack, {"region": "us", "blocked_ai_tools": ["copilot"]})
        await update_team(data=data, http_request=_update_request_stub(), user_api_key_dict=_PROXY_ADMIN_CALLER)

    assert _metadata_after_team_write(
        prisma.db.litellm_teamtable.update, prisma.db.execute_raw, {"region": "us", "blocked_ai_tools": ["copilot"]}
    ) == (_ABSENT if written is None else written)


@pytest.mark.asyncio
async def test_update_team_keeps_a_malformed_blocked_ai_tools_stored_before_the_upgrade(
    disable_audit_logging_for_mocked_team,
) -> None:
    with ExitStack() as stack:
        prisma = _wire_update_team(stack, {"region": "us", "blocked_ai_tools": "copilot"})
        await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", metadata={"region": "eu", "blocked_ai_tools": "copilot"}),
            http_request=_update_request_stub(),
            user_api_key_dict=_PROXY_ADMIN_CALLER,
        )

    assert prisma.db.litellm_teamtable.update.call_args.kwargs["data"]["metadata"] == {
        "region": "eu",
        "blocked_ai_tools": "copilot",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [
        UpdateTeamRequest(team_id="test_team_id", blocked_ai_tools=[]),
        UpdateTeamRequest(team_id="test_team_id", metadata={"region": "us"}),
        UpdateTeamRequest(team_id="test_team_id", metadata={"region": "us", "blocked_ai_tools": []}),
    ],
    ids=["field", "metadata-replace-drops-it", "metadata-clears-it"],
)
async def test_team_admin_cannot_change_the_team_blocked_ai_tools(data: UpdateTeamRequest) -> None:
    with ExitStack() as stack:
        prisma = _wire_update_team(stack, {"region": "us", "blocked_ai_tools": ["copilot"]})
        stack.enter_context(_team_admin_may_edit("metadata"))
        with pytest.raises(ProxyException) as exc:
            await update_team(data=data, http_request=_update_request_stub(), user_api_key_dict=_TEAM_ADMIN_CALLER)

    assert str(exc.value.code) == "403"
    assert "blocked_ai_tools" in str(exc.value.message)
    assert not prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "data"),
    [
        (
            {"region": "us", "blocked_ai_tools": ["copilot"]},
            UpdateTeamRequest(team_id="test_team_id", blocked_ai_tools=[]),
        ),
        (
            {"region": "us", "blocked_ai_tools": ["copilot"]},
            UpdateTeamRequest(team_id="test_team_id", metadata={"region": "us", "blocked_ai_tools": []}),
        ),
        (
            {"region": "us", "blocked_ai_tools": ["copilot"]},
            UpdateTeamRequest(team_id="test_team_id", metadata={"region": "us", "blocked_ai_tools": ["cursor"]}),
        ),
        ({"region": "us"}, UpdateTeamRequest(team_id="test_team_id", blocked_ai_tools=["copilot"])),
    ],
    ids=["lift-with-field", "lift-in-metadata", "replace-in-metadata", "add-with-field"],
)
async def test_org_admin_cannot_change_the_team_blocked_ai_tools(
    stored: dict[str, object], data: UpdateTeamRequest
) -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_org_admin_dashboard_save(stack, stored)
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await update_team(data=data, http_request=_update_request_stub(), user_api_key_dict=_TEAM_ADMIN_CALLER)

    assert str(exc.value.code) == "403"
    assert "Only proxy admins can change blocked_ai_tools on a team." in str(exc.value.message)
    prisma.db.litellm_teamtable.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "written"),
    [
        (UpdateTeamRequest(team_id="test_team_id", team_alias="renamed"), None),
        (
            UpdateTeamRequest(team_id="test_team_id", metadata={"region": "eu"}),
            {"region": "eu", "blocked_ai_tools": ["copilot"]},
        ),
        (
            UpdateTeamRequest(team_id="test_team_id", blocked_ai_tools=["copilot"]),
            {"region": "us", "blocked_ai_tools": ["copilot"]},
        ),
        (
            UpdateTeamRequest(team_id="test_team_id", metadata={"region": "eu", "blocked_ai_tools": ["copilot"]}),
            {"region": "eu", "blocked_ai_tools": ["copilot"]},
        ),
    ],
    ids=["other-field", "metadata-without-the-key", "field-resent-unchanged", "metadata-resent-unchanged"],
)
async def test_org_admin_update_team_keeps_the_team_blocked_ai_tools(
    data: UpdateTeamRequest, written: dict[str, object] | None, disable_audit_logging_for_mocked_team: None
) -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_org_admin_dashboard_save(stack, {"region": "us", "blocked_ai_tools": ["copilot"]})
        await update_team(data=data, http_request=_update_request_stub(), user_api_key_dict=_TEAM_ADMIN_CALLER)

    assert _metadata_after_team_write(
        prisma.db.litellm_teamtable.update, prisma.db.execute_raw, {"region": "us", "blocked_ai_tools": ["copilot"]}
    ) == (_ABSENT if written is None else written)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "written"),
    [
        ({"metadata": {"blocked_ai_tools": None}}, {"region": "us"}),
        ({"metadata": {"region": "eu"}}, {"region": "eu", "blocked_ai_tools": ["copilot"]}),
        (
            {"blocked_ai_tools": ["claude-code"], "metadata": {"blocked_ai_tools": None}},
            {"region": "us", "blocked_ai_tools": ["claude-code"]},
        ),
        ({"metadata": None}, {}),
    ],
    ids=["null-clears", "omitted-keeps", "top-level-block-beats-null", "whole-metadata-null-clears"],
)
async def test_patch_team_null_clears_the_team_blocked_ai_tools(
    body: dict[str, object], written: dict[str, object]
) -> None:
    assert await _written_metadata("patch", {"region": "us", "blocked_ai_tools": ["copilot"]}, body) == written


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["post", "patch"])
@pytest.mark.parametrize(
    ("read", "saved_by_admin", "written"),
    [
        (
            {"region": "us"},
            {"region": "us", "blocked_ai_tools": ["copilot"]},
            {"region": "eu", "blocked_ai_tools": ["copilot"]},
        ),
        ({"region": "us", "blocked_ai_tools": ["copilot"]}, {"region": "us"}, {"region": "eu"}),
        (
            {"region": "us", "blocked_ai_tools": ["copilot"]},
            {"region": "us", "blocked_ai_tools": ["cursor"]},
            {"region": "eu", "blocked_ai_tools": ["cursor"]},
        ),
    ],
    ids=["admin-blocks", "admin-clears", "admin-replaces"],
)
async def test_team_metadata_update_keeps_the_block_an_admin_saved_after_the_update_read_the_team(
    kind: str, read: dict[str, object], saved_by_admin: dict[str, object], written: dict[str, object]
) -> None:
    sink: Final[dict[str, AsyncMock]] = {}
    await _drive_team_write(kind, existing_metadata=read, payload={"metadata": {"region": "eu"}}, mock_sink=sink)

    assert _metadata_after_team_write(sink["update"], sink["execute_raw"], saved_by_admin) == written


@pytest.mark.asyncio
async def test_org_admin_resending_the_block_it_read_cannot_undo_an_admin_change_saved_since() -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_update_team(stack, {"region": "us", "blocked_ai_tools": ["copilot"]})
        prisma.db.litellm_teamtable.find_unique.return_value.model_dump.return_value = {
            "team_id": "test_team_id",
            "team_alias": "test_team",
            "metadata": {"region": "us", "blocked_ai_tools": ["copilot"]},
            "organization_id": "org-1",
            "members_with_roles": [],
        }
        stack.enter_context(_org_admins(("team-admin", "org-1")))
        await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", metadata={"region": "eu", "blocked_ai_tools": ["copilot"]}),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    saved_by_admin: Final = {"region": "us", "blocked_ai_tools": ["cursor"]}
    assert _metadata_after_team_write(
        prisma.db.litellm_teamtable.update, prisma.db.execute_raw, saved_by_admin
    ) == {"region": "eu", "blocked_ai_tools": ["cursor"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"metadata": {"blocked_ai_tools": None}}, {"metadata": None}])
async def test_org_admin_cannot_clear_the_team_blocked_ai_tools_with_a_patch_null(body: dict[str, object]) -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_org_admin_dashboard_save(stack, {"region": "us", "blocked_ai_tools": ["copilot"]})
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await patch_team(
                team_id="test_team_id",
                data=PatchTeamRequest.model_validate(body),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(exc.value.code) == "403"
    assert "Only proxy admins can change blocked_ai_tools on a team." in str(exc.value.message)
    prisma.db.litellm_teamtable.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "written"),
    [({"metadata": None}, {}), ({"metadata": {"region": "eu", "blocked_ai_tools": None}}, {"region": "eu"})],
    ids=["whole-metadata-null", "key-null"],
)
async def test_team_admin_patch_null_on_an_unblocked_team_is_allowed(
    body: dict[str, object], written: dict[str, object]
) -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_update_team(stack, {"region": "us"})
        stack.enter_context(_team_admin_may_edit("metadata"))
        await patch_team(
            team_id="test_team_id",
            data=PatchTeamRequest.model_validate(body),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    assert (
        _metadata_after_team_write(prisma.db.litellm_teamtable.update, prisma.db.execute_raw, {"region": "us"})
        == written
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved_since", "written"),
    [
        (_ABSENT, {"region": "eu", "blocked_ai_tools": ["copilot"]}),
        ({"region": "us", "blocked_ai_tools": ["cursor"]}, {"region": "eu", "blocked_ai_tools": ["cursor"]}),
        ({"region": "us"}, {"region": "eu"}),
    ],
    ids=["block-unchanged", "admin-replaced-it-since", "admin-cleared-it-since"],
)
async def test_team_admin_patch_leaving_the_block_out_saves_the_other_keys_and_keeps_the_stored_block(
    saved_since: object, written: dict[str, object]
) -> None:
    read: Final = {"region": "us", "blocked_ai_tools": ["copilot"]}
    with ExitStack() as stack:
        prisma: Final = _wire_update_team(stack, read)
        stack.enter_context(_team_admin_may_edit("metadata"))
        await patch_team(
            team_id="test_team_id",
            data=PatchTeamRequest.model_validate({"metadata": {"region": "eu"}}),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    row_at_write: Final = read if saved_since is _ABSENT else saved_since
    assert (
        _metadata_after_team_write(prisma.db.litellm_teamtable.update, prisma.db.execute_raw, row_at_write)
        == written
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "stored"),
    [("patch", {"region": "us", "blocked_ai_tools": ["copilot"]}), ("post", {"region": "us"})],
    ids=["patch-on-a-blocked-team", "update-on-an-unblocked-team"],
)
async def test_team_admin_metadata_only_write_opens_no_transaction(kind: str, stored: dict[str, object]) -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_update_team(stack, stored)
        prisma.tx = MagicMock()
        stack.enter_context(_team_admin_may_edit("metadata"))
        if kind == "patch":
            await patch_team(
                team_id="test_team_id",
                data=PatchTeamRequest.model_validate({"metadata": {"region": "eu"}}),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )
        else:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", metadata={"region": "eu"}),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    prisma.tx.assert_not_called()
    assert _metadata_after_team_write(prisma.db.litellm_teamtable.update, prisma.db.execute_raw, stored) == {
        **stored,
        "region": "eu",
    }


@pytest.mark.asyncio
async def test_team_metadata_write_with_a_number_the_database_cannot_read_back_is_refused_and_saves_nothing() -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_update_team(stack, {"region": "us", "blocked_ai_tools": ["copilot"]})
        stack.enter_context(_team_admin_may_edit("metadata"))
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await patch_team(
                team_id="test_team_id",
                data=PatchTeamRequest.model_validate({"metadata": {"limit": 10**309}}),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(exc.value.code) == "400"
    prisma.db.litellm_teamtable.update.assert_not_awaited()
    prisma.db.execute_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_metadata_write_refused_by_a_max_budget_conflict_saves_no_metadata() -> None:
    with ExitStack() as stack:
        prisma: Final = _wire_update_team(stack, {"region": "us", "blocked_ai_tools": ["copilot"]})
        prisma.db.litellm_teamtable.find_unique.return_value.max_budget = 10.0
        prisma.db.litellm_teamtable.update_many = AsyncMock(return_value=0)
        transaction: Final = MagicMock()
        transaction.__aenter__ = AsyncMock(return_value=prisma.db)
        transaction.__aexit__ = AsyncMock(return_value=None)
        prisma.tx = MagicMock(return_value=transaction)
        stack.enter_context(_team_admin_may_edit("metadata", "max_budget"))
        exc: Final[pytest.ExceptionInfo[ProxyException]]
        with pytest.raises(ProxyException) as exc:
            await patch_team(
                team_id="test_team_id",
                data=PatchTeamRequest.model_validate({"metadata": {"region": "eu"}, "max_budget": 5.0}),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(exc.value.code) == "409"
    prisma.db.execute_raw.assert_not_awaited()
    assert transaction.__aexit__.await_args.args[0] is HTTPException


@pytest.mark.asyncio
async def test_update_team_team_admin_metadata_still_goes_through_the_configured_validator():
    import contextlib

    recorded: Final[list[object]] = []
    TEAM_METADATA_VALIDATOR_REGISTRY.set(
        _recording_validator(recorded, valid=False, error_message="cost center rejected, contact FinOps")
    )
    try:
        with contextlib.ExitStack() as stack:
            prisma = _wire_update_team(stack, {"cost_center": "eng"})
            prisma.db.litellm_teamtable.find_unique.return_value.team_alias = "test_team"
            stack.enter_context(patch("litellm.proxy.proxy_server.premium_user", True))
            stack.enter_context(_team_admin_may_edit("metadata"))
            with pytest.raises(ProxyException) as exc:
                await update_team(
                    data=UpdateTeamRequest(team_id="test_team_id", metadata={"cost_center": "BAD"}),
                    http_request=_update_request_stub(),
                    user_api_key_dict=_TEAM_ADMIN_CALLER,
                )
    finally:
        TEAM_METADATA_VALIDATOR_REGISTRY.set(None)

    assert str(exc.value.code) == "400"
    assert "cost center rejected" in str(exc.value.message)
    assert len(recorded) == 1
    assert not prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_update_team_team_admin_resending_stored_member_defaults_is_not_an_edit(
    disable_audit_logging_for_mocked_team,
):
    import contextlib

    from litellm.models.budget import LiteLLM_BudgetTable

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {"team_member_budget_id": "member-budget-1"})
        prisma.db.litellm_budgettable.find_unique = AsyncMock(
            return_value=LiteLLM_BudgetTable(
                budget_id="member-budget-1", max_budget=10.0, budget_duration="30d", tpm_limit=100, rpm_limit=5
            )
        )
        stack.enter_context(
            patch("litellm.proxy.proxy_server.general_settings", {"team_admin_editable_team_fields": ["tpm_limit"]})  # test-quality-ok: update_team reads general_settings as a proxy_server module global
        )
        result = await update_team(
            data=UpdateTeamRequest(
                team_id="test_team_id",
                team_member_budget=10.0,
                team_member_budget_duration="30d",
                team_member_tpm_limit=100,
                team_member_rpm_limit=5,
                tpm_limit=6,
            ),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    assert result["data"].team_id == "test_team_id"
    assert prisma.db.litellm_teamtable.update.call_args.kwargs["data"]["tpm_limit"] == 6
    assert not prisma.db.litellm_budgettable.update.called


@pytest.mark.asyncio
async def test_update_team_team_admin_changes_tpm_limit_once_a_proxy_admin_enables_it(
    disable_audit_logging_for_mocked_team,
):
    """tpm_limit is the first field a proxy admin can open to team admins; every other field stays admin-only."""
    import contextlib

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        stack.enter_context(
            patch("litellm.proxy.proxy_server.general_settings", {"team_admin_editable_team_fields": ["tpm_limit"]})  # test-quality-ok: update_team reads general_settings as a proxy_server module global
        )
        await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", tpm_limit=5000),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )
        with pytest.raises(ProxyException) as refused:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", tpm_limit=6000, rpm_limit=10),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert prisma.db.litellm_teamtable.update.await_count == 1
    assert prisma.db.litellm_teamtable.update.call_args.kwargs["data"]["tpm_limit"] == 5000
    assert str(refused.value.code) == "403"
    assert "'rpm_limit'" in str(refused.value.message)


@pytest.mark.asyncio
@pytest.mark.parametrize("reset_drift", [False, True])
@pytest.mark.parametrize("guarded", [False, True])
async def test_team_window_write_preserves_initialization_unless_a_reset_committed(
    reset_drift: bool, guarded: bool,
) -> None:
    from litellm.proxy.management_endpoints.team_endpoints import (
        _MaxBudgetGuard,
        _set_budget_reset_at,
        _write_team_update,
    )

    original: Final = {"budget_duration": "1d", "max_budget": 10.0, "reset_at": "2030-01-02T00:00:00+00:00"}
    reset: Final = "2030-01-03T00:00:00+00:00"
    team: Final = LiteLLM_TeamTable(team_id="window-team", budget_limits=[original])
    request: Final = UpdateTeamRequest(team_id=team.team_id, budget_limits=[{**original, "max_budget": 50.0}])
    prepared: Final = {}
    _set_budget_reset_at(request, prepared, team)
    requested: Final = json.loads(prepared["budget_limits"])
    database: Final = MagicMock()
    transaction: Final = database.tx.return_value.__aenter__.return_value
    transaction.query_raw = AsyncMock(return_value=[{"budget_limits": [
        {**original, "reset_at": reset if reset_drift else original["reset_at"]}
    ]}])
    transaction.litellm_teamtable.update = AsyncMock(return_value=team)
    transaction.litellm_teamtable.update_many = AsyncMock(return_value=1)
    transaction.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    await _write_team_update(
        database, team.team_id, prepared, _MaxBudgetGuard(100.0, "org") if guarded else None, team.budget_limits,
    )
    write: Final = transaction.litellm_teamtable.update_many if guarded else transaction.litellm_teamtable.update
    assert json.loads(write.call_args.kwargs["data"]["budget_limits"]) == [
        {**requested[0], "reset_at": reset if reset_drift else requested[0]["reset_at"]},
    ]
    assert write.call_args.kwargs["where"] == (
        {"team_id": team.team_id, "max_budget": 100.0, "organization_id": "org"} if guarded else {"team_id": team.team_id}
    )


@pytest.mark.asyncio
async def test_update_team_team_admin_resending_budget_settings_does_not_push_back_budget_resets(
    disable_audit_logging_for_mocked_team,
):
    """A resent budget_duration or budget_limits would otherwise recompute the reset timestamps from now."""
    import contextlib

    stored_windows = [{"budget_duration": "7d", "max_budget": 5.0, "reset_at": "2026-09-20T00:00:00Z"}]
    budgeted_team = MagicMock()
    budgeted_team.metadata = {}
    budgeted_team.model_dump.return_value = {
        "team_id": "test_team_id",
        "team_alias": "test_team",
        "metadata": {},
        "budget_duration": "30d",
        "budget_limits": stored_windows,
        "members_with_roles": [{"user_id": "team-admin", "role": "admin"}],
    }

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=budgeted_team)
        stack.enter_context(_team_admin_may_edit("tpm_limit"))
        await update_team(
            data=UpdateTeamRequest(
                team_id="test_team_id", tpm_limit=5000, budget_duration="30d", budget_limits=stored_windows
            ),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    written = prisma.db.litellm_teamtable.update.call_args.kwargs["data"]
    assert written["tpm_limit"] == 5000
    assert not {"budget_duration", "budget_reset_at", "budget_limits"} & written.keys()


@pytest.mark.asyncio
async def test_update_team_holds_a_team_admin_to_the_org_tpm_limit(disable_audit_logging_for_mocked_team):
    """The org ceiling lives on the org's budget row, so /team/update must load it to enforce the cap."""
    import contextlib

    capped_org = LiteLLM_OrganizationTable(
        organization_id="capped-org",
        budget_id="capped-budget",
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(tpm_limit=10000),
    )

    async def org_lookup(**kwargs):
        return capped_org if kwargs.get("include_budget_table") else capped_org.model_copy(
            update={"litellm_budget_table": None}
        )

    org_team = MagicMock()
    org_team.metadata = {}
    org_team.organization_id = "capped-org"
    org_team.model_dump.return_value = {
        "team_id": "test_team_id",
        "team_alias": "test_team",
        "organization_id": "capped-org",
        "metadata": {},
        "members_with_roles": [{"user_id": "team-admin", "role": "admin"}],
    }

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=org_team)
        stack.enter_context(_team_admin_may_edit("tpm_limit"))
        stack.enter_context(_not_org_admin())
        stack.enter_context(
            patch(  # test-quality-ok: update_team reads orgs through this module-level import; no seam to inject
                "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
                AsyncMock(side_effect=org_lookup),
            )
        )
        with pytest.raises(ProxyException) as over_cap:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", tpm_limit=20000),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )
        await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", tpm_limit=8000),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    assert str(over_cap.value.code) == "400"
    assert "exceeds organization's tpm_limit (10000)" in str(over_cap.value.message)
    assert prisma.db.litellm_teamtable.update.await_count == 1
    assert prisma.db.litellm_teamtable.update.call_args.kwargs["data"]["tpm_limit"] == 8000


@pytest.mark.asyncio
async def test_update_team_stops_a_team_admin_raising_an_org_team_budget_under_the_org_cap(
    disable_audit_logging_for_mocked_team: None,
):
    """The org cap alone would let a team admin with max_budget enabled grow its own team's budget up to the org's."""
    import contextlib

    budgeted_org = LiteLLM_OrganizationTable(
        organization_id="budgeted-org",
        budget_id="budgeted-org-budget",
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=100.0),
    )
    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        store = _TeamRowStore(
            prisma.db.litellm_teamtable,
            {
                "team_id": "test_team_id",
                "team_alias": "test_team",
                "organization_id": "budgeted-org",
                "max_budget": 10.0,
                "members_with_roles": [{"user_id": "team-admin", "role": "admin"}],
            },
        )
        stack.enter_context(_team_admin_may_edit("max_budget"))
        stack.enter_context(_not_org_admin())
        stack.enter_context(
            patch(  # test-quality-ok: update_team reads orgs through this module-level import; no seam to inject
                "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
                AsyncMock(return_value=budgeted_org),
            )
        )
        with pytest.raises(ProxyException) as raised:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", max_budget=50.0),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )
        budget_after_raise = store.row["max_budget"]
        await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", max_budget=5.0),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    assert str(raised.value.code) == "403"
    assert "Only a proxy admin can raise a team's max_budget" in str(raised.value.message)
    assert budget_after_raise == 10.0
    assert store.row["max_budget"] == 5.0


_UNBUDGETED_ORG = LiteLLM_OrganizationTable(
    organization_id="unbudgeted-org", budget_id="unbudgeted-org-budget", created_by="admin", updated_by="admin"
)


def _granted_raise(
    stack: ExitStack,
    organization_id: str | None,
    org_table: LiteLLM_OrganizationTable | None,
    committed_after_read: Mapping[str, object] = MappingProxyType({}),
) -> _TeamRowStore:
    """A team admin granted max_budget and raise_max_budget on a team budgeted at 10, standalone or in `org_table`."""
    prisma = _wire_update_team(stack, {})
    store = _TeamRowStore(
        prisma.db.litellm_teamtable,
        {
            "team_id": "test_team_id",
            "team_alias": "test_team",
            "organization_id": organization_id,
            "max_budget": 10.0,
            "members_with_roles": [{"user_id": "team-admin", "role": "admin"}],
        },
        committed_after_read=committed_after_read,
    )
    stack.enter_context(_team_admin_may_edit("max_budget", "raise_max_budget"))
    stack.enter_context(_not_org_admin())
    stack.enter_context(
        patch(  # test-quality-ok: update_team reads orgs through this module-level import; no seam to inject
            "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
            AsyncMock(return_value=org_table),
        )
    )
    return store


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("organization_id", "org_table"),
    [
        pytest.param(None, None, id="standalone-team"),
        pytest.param("unbudgeted-org", _UNBUDGETED_ORG, id="org-without-a-budget"),
    ],
)
async def test_update_team_lets_a_granted_team_admin_raise_a_budget_with_no_org_cap(
    disable_audit_logging_for_mocked_team: None,
    organization_id: str | None,
    org_table: LiteLLM_OrganizationTable | None,
):
    """Nothing caps the raise when the team has no organization, or its organization has no max_budget."""
    import contextlib

    with contextlib.ExitStack() as stack:
        store = _granted_raise(stack, organization_id, org_table)
        result = await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", max_budget=5000.0),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    assert result is not None
    assert store.row["max_budget"] == 5000.0


@pytest.mark.asyncio
async def test_update_team_caps_a_granted_team_admin_raise_at_the_org_budget(
    disable_audit_logging_for_mocked_team: None,
):
    import contextlib

    budgeted_org = LiteLLM_OrganizationTable(
        organization_id="budgeted-org",
        budget_id="budgeted-org-budget",
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=100.0),
    )
    with contextlib.ExitStack() as stack:
        store = _granted_raise(stack, "budgeted-org", budgeted_org)
        with pytest.raises(ProxyException) as raised:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", max_budget=100.01),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )
        budget_after_refusal = store.row["max_budget"]
        await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", max_budget=100.0),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    assert str(raised.value.code) == "400"
    assert "exceeds organization's max_budget (100.0)" in str(raised.value.message)
    assert budget_after_refusal == 10.0
    assert store.row["max_budget"] == 100.0


@pytest.mark.asyncio
async def test_update_team_still_stops_a_granted_team_admin_removing_the_budget(
    disable_audit_logging_for_mocked_team: None,
):
    import contextlib

    with contextlib.ExitStack() as stack:
        store = _granted_raise(stack, None, None)
        with pytest.raises(ProxyException) as raised:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", max_budget=None),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(raised.value.code) == "403"
    assert "Only a proxy admin can remove a team's max_budget" in str(raised.value.message)
    assert store.row["max_budget"] == 10.0


@pytest.mark.asyncio
async def test_update_team_keeps_a_budget_cut_that_lands_while_a_granted_team_admin_raise_runs(
    disable_audit_logging_for_mocked_team: None,
):
    """The raise was checked against the budget it read; a proxy admin's cut that commits in between still has
    to make the team admin reload rather than be silently overwritten."""
    import contextlib

    with contextlib.ExitStack() as stack:
        store = _granted_raise(stack, None, None, committed_after_read={"max_budget": 2.0})
        with pytest.raises(ProxyException) as raised:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", max_budget=50.0),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(raised.value.code) == "409"
    assert store.row["max_budget"] == 2.0


@pytest.mark.asyncio
async def test_update_team_keeps_an_org_move_that_lands_while_a_granted_team_admin_raise_runs(
    disable_audit_logging_for_mocked_team: None,
):
    """The raise was checked against a standalone team, so no org cap applied; a proxy admin moving the team
    into a budgeted org in between must not let the uncapped raise land on the now capped team."""
    import contextlib

    with contextlib.ExitStack() as stack:
        store = _granted_raise(stack, None, None, committed_after_read={"organization_id": "budgeted-org"})
        with pytest.raises(ProxyException) as raised:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", max_budget=500.0),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(raised.value.code) == "409"
    assert store.row["max_budget"] == 10.0
    assert store.row["organization_id"] == "budgeted-org"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("organization_id", "budget_read", "requested"),
    [
        pytest.param(None, 100.0, 90.0, id="lowering"),
        pytest.param(None, None, 90.0, id="first-budget"),
        pytest.param("budgeted-org", 100.0, 90.0, id="org-team"),
    ],
)
async def test_update_team_keeps_a_budget_cut_that_lands_while_a_team_admin_update_runs(
    disable_audit_logging_for_mocked_team: None,
    organization_id: str | None,
    budget_read: float | None,
    requested: float,
):
    """The team admin's check passed against the budget it read, which no longer holds once a proxy admin
    cut it to 20, so writing 90 would grow the team's live ceiling."""
    import contextlib

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        store = _TeamRowStore(
            prisma.db.litellm_teamtable,
            {
                "team_id": "test_team_id",
                "team_alias": "test_team",
                "organization_id": organization_id,
                "max_budget": budget_read,
                "members_with_roles": [{"user_id": "team-admin", "role": "admin"}],
            },
            committed_after_read={"max_budget": 20.0},
        )
        stack.enter_context(_team_admin_may_edit("max_budget"))
        stack.enter_context(_not_org_admin())
        stack.enter_context(
            patch(  # test-quality-ok: update_team reads orgs through this module-level import; no seam to inject
                "litellm.proxy.management_endpoints.team_endpoints.get_org_object",
                AsyncMock(
                    return_value=LiteLLM_OrganizationTable(
                        organization_id="budgeted-org",
                        budget_id="budgeted-org-budget",
                        created_by="admin",
                        updated_by="admin",
                        litellm_budget_table=LiteLLM_BudgetTable(max_budget=1000.0),
                    )
                ),
            )
        )
        with pytest.raises(ProxyException) as raised:
            await update_team(
                data=UpdateTeamRequest(team_id="test_team_id", max_budget=requested),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )

    assert str(raised.value.code) == "409"
    assert "max_budget changed" in str(raised.value.message)
    assert store.row["max_budget"] == 20.0


@pytest.mark.asyncio
async def test_update_team_org_admin_is_not_filtered_by_the_team_admin_field_list(
    disable_audit_logging_for_mocked_team,
):
    """A caller who is both org admin and roster admin keeps unrestricted edits."""
    import contextlib

    org_team = MagicMock()
    org_team.metadata = {}
    org_team.model_dump.return_value = {
        "team_id": "test_team_id",
        "team_alias": "test_team",
        "organization_id": "org-1",
        "metadata": {},
        "members_with_roles": [{"user_id": "team-admin", "role": "admin"}],
    }

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=org_team)
        stack.enter_context(_team_admin_may_edit())
        stack.enter_context(_org_admins(("team-admin", "org-1")))
        result = await update_team(
            data=UpdateTeamRequest(team_id="test_team_id", team_alias="renamed"),
            http_request=_update_request_stub(),
            user_api_key_dict=_TEAM_ADMIN_CALLER,
        )

    assert result["data"].team_id == "test_team_id"
    assert prisma.db.litellm_teamtable.update.called


@pytest.mark.asyncio
async def test_update_team_unknown_team_is_403_for_non_proxy_admins_and_404_for_proxy_admins():
    """Now that any authenticated caller reaches the handler, 'team not found' must not leak team ids."""
    import contextlib

    with contextlib.ExitStack() as stack:
        prisma = _wire_update_team(stack, {})
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)

        with pytest.raises(ProxyException) as denied:
            await update_team(
                data=UpdateTeamRequest(team_id="no-such-team", team_alias="renamed"),
                http_request=_update_request_stub(),
                user_api_key_dict=_TEAM_ADMIN_CALLER,
            )
        with pytest.raises(ProxyException) as missing:
            await update_team(
                data=UpdateTeamRequest(team_id="no-such-team", team_alias="renamed"),
                http_request=_update_request_stub(),
                user_api_key_dict=_PROXY_ADMIN_CALLER,
            )

    assert str(denied.value.code) == "403"
    assert "do not have access to this team" in str(denied.value.message)
    assert "no-such-team" not in str(denied.value.message)
    assert str(missing.value.code) == "404"


_ROSTER_ADMIN_CALLER = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="admin-1")
_MEMBER_CALLER = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="member-1")


@pytest.mark.parametrize(
    "caller, org_admin, enabled_fields, expected",
    [
        pytest.param(_PROXY_ADMIN_CALLER, False, (), {"kind": "unrestricted"}, id="proxy-admin"),
        pytest.param(
            UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, user_id="viewer"),
            False,
            ("tpm_limit",),
            {"kind": "none"},
            id="proxy-admin-viewer",
        ),
        pytest.param(_ROSTER_ADMIN_CALLER, True, (), {"kind": "unrestricted"}, id="org-admin-who-is-also-team-admin"),
        pytest.param(_ROSTER_ADMIN_CALLER, False, (), {"kind": "team_admin_disabled"}, id="team-admin-nothing-enabled"),
        pytest.param(
            _ROSTER_ADMIN_CALLER,
            False,
            ("tpm_limit",),
            {
                "kind": "team_admin",
                "editable_fields": ["tpm_limit"],
                "may_raise_max_budget": False,
                "proxy_controlled_metadata_keys": [],
            },
            id="team-admin-field-enabled",
        ),
        pytest.param(
            _ROSTER_ADMIN_CALLER,
            False,
            ("max_budget",),
            {
                "kind": "team_admin",
                "editable_fields": ["max_budget"],
                "may_raise_max_budget": False,
                "proxy_controlled_metadata_keys": [],
            },
            id="team-admin-keep-or-lower-budget",
        ),
        pytest.param(
            _ROSTER_ADMIN_CALLER,
            False,
            ("max_budget", "raise_max_budget"),
            {
                "kind": "team_admin",
                "editable_fields": ["max_budget"],
                "may_raise_max_budget": True,
                "proxy_controlled_metadata_keys": [],
            },
            id="team-admin-may-raise-budget",
        ),
        pytest.param(
            _ROSTER_ADMIN_CALLER,
            False,
            ("tpm_limit", "raise_max_budget"),
            {
                "kind": "team_admin",
                "editable_fields": ["tpm_limit"],
                "may_raise_max_budget": False,
                "proxy_controlled_metadata_keys": [],
            },
            id="team-admin-raise-without-max-budget-is-inert",
        ),
        pytest.param(_MEMBER_CALLER, False, ("tpm_limit",), {"kind": "none"}, id="plain-member"),
    ],
)
@pytest.mark.asyncio
async def test_team_info_reports_what_the_caller_may_edit(caller, org_admin, enabled_fields, expected):
    """The dashboard gates its edit form on this field instead of guessing the caller's role from the org list,
    which is premium-gated and can be empty for a dual-role org admin."""
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    team_row = LiteLLM_TeamTable(
        team_id="team-1",
        organization_id="org-1",
        members_with_roles=[Member(user_id="admin-1", role="admin"), Member(user_id="member-1", role="user")],
    )
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_prisma.get_data = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),  # test-quality-ok: no seam on team_info
        patch.object(team_endpoints, "get_all_team_memberships", AsyncMock(return_value=[])),  # test-quality-ok: no seam on team_info
        _org_admins(("admin-1", "org-1")) if org_admin else _not_org_admin(),
        _team_admin_may_edit(*enabled_fields),
    ):
        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-1",
            user_api_key_dict=caller,
        )

    assert response["team_info"].caller_edit_access.model_dump(mode="json") == expected


@pytest.mark.parametrize("enabled_fields,expect_keys", [(("metadata",), True), (("tpm_limit",), False)])
@pytest.mark.asyncio
async def test_team_info_lists_proxy_controlled_metadata_keys_only_when_metadata_is_editable(
    enabled_fields, expect_keys
):
    from fastapi import Request

    from litellm.proxy.management_endpoints import team_endpoints

    team_row = LiteLLM_TeamTable(team_id="team-1", members_with_roles=[Member(user_id="admin-1", role="admin")])
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_prisma.get_data = AsyncMock(return_value=[])

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),  # test-quality-ok: no seam on team_info
        patch.object(  # test-quality-ok: no seam on team_info
            team_endpoints, "get_all_team_memberships", AsyncMock(return_value=[])
        ),
        _not_org_admin(),
        _team_admin_may_edit(*enabled_fields),
    ):
        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request), team_id="team-1", user_api_key_dict=_ROSTER_ADMIN_CALLER
        )

    access: Final = response["team_info"].caller_edit_access
    assert access.kind == "team_admin"
    listed: Final = set(access.proxy_controlled_metadata_keys)
    assert ({"priority", "guardrails", "callback_settings"} <= listed) is expect_keys
    assert bool(access.proxy_controlled_metadata_keys) is expect_keys


def test_member_budget_patch_maps_temp_budget_fields() -> None:
    from litellm.proxy.management_endpoints.common_utils import member_budget_patch

    expiry: Final = datetime(2030, 1, 1, tzinfo=timezone.utc)
    request: Final = TeamMemberUpdateRequest(
        team_id="team-1",
        user_id="user-1",
        temp_budget_increase=50.0,
        temp_budget_expiry=expiry,
    )
    assert member_budget_patch(request) == {
        "temp_budget_increase": 50.0,
        "temp_budget_expiry": expiry,
    }


def test_member_budget_patch_stores_model_max_budget_as_json_and_clears_on_empty() -> None:
    from litellm.proxy.management_endpoints.common_utils import member_budget_patch

    request: Final = TeamMemberUpdateRequest(
        team_id="team-1",
        user_id="user-1",
        model_max_budget={"gpt-4o": {"budget_limit": 5, "time_period": "30d"}},
    )
    assert member_budget_patch(request) == {"model_max_budget": {"gpt-4o": {"max_budget": 5.0, "budget_duration": "30d"}}}

    cleared: Final = TeamMemberUpdateRequest(team_id="team-1", user_id="user-1", model_max_budget={})
    assert member_budget_patch(cleared) == {"model_max_budget": {}}


@pytest.mark.asyncio
async def test_upsert_budget_and_membership_clears_own_model_max_budget_to_empty_json() -> None:
    from litellm.proxy.management_endpoints.common_utils import upsert_budget_and_membership

    own_row: Final = SimpleNamespace(
        model_dump=lambda: {
            "budget_id": "member-b",
            "max_budget": 50.0,
            "model_max_budget": {"gpt-4o": {"max_budget": 2.5, "budget_duration": "7d"}},
        }
    )
    tx: Final = MagicMock()
    tx.litellm_budgettable.find_unique = AsyncMock(return_value=own_row)
    tx.litellm_budgettable.update = AsyncMock()
    tx.litellm_teammembership.update = AsyncMock()

    await upsert_budget_and_membership(
        tx,
        team_id="team-1",
        user_id="user-1",
        existing_budget_id="member-b",
        user_api_key_dict=UserAPIKeyAuth(user_id="admin"),
        budget_patch={"model_max_budget": None},
        team_default_budget_id="default-b",
    )

    assert tx.litellm_budgettable.update.await_args.kwargs["data"]["model_max_budget"] == "{}"
    tx.litellm_teammembership.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_upsert_budget_and_membership_clone_keeps_shared_default_model_max_budget_as_json() -> None:
    from litellm.proxy.management_endpoints.common_utils import upsert_budget_and_membership

    default_model_budget: Final = {"gpt-4o": {"max_budget": 5.0, "budget_duration": "30d"}}
    default_row: Final = SimpleNamespace(
        model_dump=lambda: {
            "budget_id": "default-b",
            "max_budget": 10.0,
            "model_max_budget": default_model_budget,
            "budget_reset_at": None,
        }
    )
    tx: Final = MagicMock()
    tx.litellm_budgettable.find_unique = AsyncMock(return_value=default_row)
    tx.litellm_budgettable.create = AsyncMock(return_value=SimpleNamespace(budget_id="member-b"))
    tx.litellm_teammembership.upsert = AsyncMock()

    await upsert_budget_and_membership(
        tx,
        team_id="team-1",
        user_id="user-1",
        existing_budget_id="default-b",
        user_api_key_dict=UserAPIKeyAuth(user_id="admin"),
        budget_patch={"tpm_limit": 7},
        team_default_budget_id="default-b",
    )

    create_data: Final = tx.litellm_budgettable.create.await_args.kwargs["data"]
    assert create_data["tpm_limit"] == 7
    assert create_data["max_budget"] == 10.0
    assert json.loads(create_data["model_max_budget"]) == {}
    assert tx.litellm_teammembership.upsert.await_args.kwargs["data"]["update"] == {
        "litellm_budget_table": {"connect": {"budget_id": "member-b"}}
    }


def test_team_member_update_request_temp_budget_fields_must_be_set_together() -> None:
    with pytest.raises(ValidationError, match="temp_budget_increase and temp_budget_expiry must be set together"):
        TeamMemberUpdateRequest(team_id="team-1", user_id="user-1", temp_budget_increase=50.0)
    with pytest.raises(ValidationError, match="temp_budget_increase and temp_budget_expiry must be set together"):
        TeamMemberUpdateRequest(team_id="team-1", user_id="user-1", temp_budget_expiry="2030-01-01T00:00:00Z")


@pytest.mark.parametrize(
    ("increase", "message"),
    [(-1.0, "greater than or equal to 0"), (float("inf"), "finite number")],
)
def test_team_member_update_request_rejects_unusable_temp_budget_increase(increase: float, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        TeamMemberUpdateRequest(
            team_id="team-1", user_id="user-1", temp_budget_increase=increase, temp_budget_expiry="2030-01-01T00:00:00Z"
        )


_DB_OUTAGE_503_BODY: Final = {
    "error": {
        "message": "Service Unavailable, the authentication database is temporarily unreachable. Please retry shortly.",
        "type": "no_db_connection",
        "param": None,
        "code": "503",
    }
}


def _user_read_raising(stores: RustAuthStores, error: Exception) -> tuple[MagicMock, MagicMock]:
    prisma_client = MagicMock()
    stores.user.error = error
    cache = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    return prisma_client, cache


def _db_unavailable_fallback_identity(route: str) -> UserAPIKeyAuth:
    from litellm.proxy.auth.auth_exception_handler import DB_UNAVAILABLE_FALLBACK_USER_ID

    return UserAPIKeyAuth(
        key_name="failed-to-connect-to-db",
        token="failed-to-connect-to-db",
        user_id=DB_UNAVAILABLE_FALLBACK_USER_ID,
        user_role=LitellmUserRoles.INTERNAL_USER,
        request_route=route,
    )


@pytest.mark.asyncio
async def test_get_org_admin_org_ids_propagates_a_db_outage_instead_of_answering_not_an_org_admin(rust_auth_stores: RustAuthStores):
    prisma_client, cache = _user_read_raising(rust_auth_stores, httpx.ConnectError("All connection attempts failed"))

    with patch("litellm.proxy.auth.auth_checks._should_check_db", return_value=True):
        with pytest.raises(httpx.ConnectError):
            await _get_org_admin_org_ids(
                user_id="outage-probe-user",
                prisma_client=prisma_client,
                user_api_key_cache=cache,
                proxy_logging_obj=None,
            )


@pytest.mark.asyncio
async def test_build_team_list_where_conditions_propagates_a_db_outage_instead_of_answering_user_not_found(rust_auth_stores: RustAuthStores):
    prisma_client, cache = _user_read_raising(rust_auth_stores, httpx.ConnectError("All connection attempts failed"))

    with patch("litellm.proxy.auth.auth_checks._should_check_db", return_value=True):
        with pytest.raises(httpx.ConnectError):
            await _build_team_list_where_conditions(
                prisma_client=prisma_client,
                team_id=None,
                team_alias=None,
                organization_id=None,
                user_id="outage-probe-user",
                use_deleted_table=False,
                user_api_key_cache=cache,
                proxy_logging_obj=None,
            )


def test_list_team_v2_answers_503_no_db_connection_when_the_callers_user_read_hits_a_db_outage(monkeypatch, rust_auth_stores: RustAuthStores):
    prisma_client, cache = _user_read_raising(rust_auth_stores, httpx.ConnectError("All connection attempts failed"))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    app.dependency_overrides[user_api_key_auth] = lambda: _db_unavailable_fallback_identity("/v2/team/list")
    try:
        with patch("litellm.proxy.auth.auth_checks._should_check_db", return_value=True):
            response = TestClient(app, raise_server_exceptions=False).get("/v2/team/list")
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)

    assert response.status_code == 503, response.text
    assert response.json() == _DB_OUTAGE_503_BODY


# --- PTU-equivalent consumption on /team/daily/activity ------------------------------------


_ONE_PTU_HOUR_OF_INPUT: Final = AZURE_PTU_CAPACITY["gpt-4.1"].normalized_tokens_per_ptu_hour


def _db_with_one_ptu_hour_of_team_spend(team_id: str) -> MagicMock:
    """The team's daily spend table holds one day of three requests on the PTU group, carrying
    one PTU-hour of gpt-4.1 uncached input; the read path behind the endpoint runs as written."""
    row: Final = SimpleNamespace(
        date="2026-09-23",
        team_id=team_id,
        api_key="ptu-key",
        model="azure/gpt-4.1",
        model_group="gpt-4.1-ptu",
        custom_llm_provider="azure",
        mcp_namespaced_tool_name=None,
        endpoint="/chat/completions",
        spend=0.0,
        prompt_tokens=_ONE_PTU_HOUR_OF_INPUT,
        completion_tokens=0,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        compression_saved_tokens=0,
        compression_savings_spend=0.0,
        prompt_caching_savings_spend=0.0,
        gateway_injected_caching_savings_spend=0.0,
        autorouter_savings_spend=0.0,
        guardrail_spend=0.0,
        customer_margin_spend=0.0,
        total_response_time_ms=0,
        timed_requests=0,
        api_requests=3,
        successful_requests=3,
        failed_requests=0,
    )
    db_client: Final = MagicMock()
    db_client.db.litellm_dailyteamspend.count = AsyncMock(return_value=1)
    db_client.db.litellm_dailyteamspend.find_many = AsyncMock(return_value=[row])
    db_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    db_client.db.litellm_deletedverificationtoken.find_many = AsyncMock(return_value=[])
    db_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[])
    return db_client


def _shared_ptu_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gpt-4.1-ptu",
                "litellm_params": {"model": "azure/gpt-4.1", "api_key": "sk-ptu", "api_base": "https://ptu.example"},
                "model_info": {
                    "id": "shared-ptu",
                    "base_model": "azure/gpt-4.1",
                    "ptu_count": 50,
                    "cost_per_ptu_per_hour": 1.0,
                    "ptu_effective_from": "2026-01-01T00:00:00Z",
                    "ptu_shares": {"team-a": 30, "team-b": 20},
                },
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("attribution_enabled", [True, False])
async def test_team_daily_activity_reports_ptu_hours_only_while_attribution_is_on(
    mock_admin_auth, monkeypatch, attribution_enabled
):
    """An hour of one PTU's input rate on gpt-4.1, in uncached input tokens, is one PTU-hour;
    the figure appears beside tokens only once the PTU flag is on, and the token totals are
    untouched either way."""
    from litellm.proxy.management_endpoints.team_endpoints import get_team_daily_activity

    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True" if attribution_enabled else "False")
    with (
        patch("litellm.proxy.proxy_server.prisma_client", _db_with_one_ptu_hour_of_team_spend("team-a")),
        patch("litellm.proxy.proxy_server.llm_router", _shared_ptu_router()),
    ):
        result = await get_team_daily_activity(
            team_ids="team-a",
            start_date="2026-09-23",
            end_date="2026-09-24",
            model=None,
            api_key=None,
            page=1,
            page_size=10,
            exclude_team_ids=None,
            user_api_key_dict=mock_admin_auth,
        )

    expected_ptu_hours = 1.0 if attribution_enabled else 0.0
    assert result.metadata.total_ptu_hours == expected_ptu_hours
    assert result.results[0].metrics.ptu_hours == expected_ptu_hours
    assert result.results[0].breakdown.model_groups["gpt-4.1-ptu"].metrics.ptu_hours == expected_ptu_hours
    assert result.metadata.total_tokens == _ONE_PTU_HOUR_OF_INPUT
    assert result.results[0].metrics.total_tokens == _ONE_PTU_HOUR_OF_INPUT


@pytest.mark.asyncio
async def test_team_daily_activity_sizes_a_team_scoped_deployment_by_its_public_name(mock_admin_auth, monkeypatch):
    """A deployment registered for one team is renamed to a unique internal name and keeps the
    name callers use in ``team_public_model_name``, which is the name the activity rows carry,
    so its sizing row is still found."""
    from litellm.proxy.management_endpoints.team_endpoints import get_team_daily_activity

    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True")
    team_scoped_router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4.1-ptu-3f9c1b",
                "litellm_params": {"model": "azure/gpt-4.1", "api_key": "sk-ptu", "api_base": "https://ptu.example"},
                "model_info": {
                    "id": "team-a-ptu",
                    "base_model": "azure/gpt-4.1",
                    "team_id": "team-a",
                    "team_public_model_name": "gpt-4.1-ptu",
                    "ptu_count": 50,
                    "cost_per_ptu_per_hour": 1.0,
                    "ptu_effective_from": "2026-01-01T00:00:00Z",
                },
            }
        ]
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", _db_with_one_ptu_hour_of_team_spend("team-a")),
        patch("litellm.proxy.proxy_server.llm_router", team_scoped_router),
    ):
        result = await get_team_daily_activity(
            team_ids="team-a",
            start_date="2026-09-23",
            end_date="2026-09-24",
            model=None,
            api_key=None,
            page=1,
            page_size=10,
            exclude_team_ids=None,
            user_api_key_dict=mock_admin_auth,
        )

    assert result.metadata.total_ptu_hours == 1.0
    assert result.results[0].breakdown.model_groups["gpt-4.1-ptu"].metrics.ptu_hours == 1.0


@pytest.mark.asyncio
async def test_team_daily_activity_reports_no_ptu_hours_to_a_team_holding_no_share(mock_admin_auth, monkeypatch):
    """The deployment is split between team-a and team-b, so team-c's page alone converts none of
    its tokens on the group even though the group is sized."""
    from litellm.proxy.management_endpoints.team_endpoints import get_team_daily_activity

    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True")
    with (
        patch("litellm.proxy.proxy_server.prisma_client", _db_with_one_ptu_hour_of_team_spend("team-c")),
        patch("litellm.proxy.proxy_server.llm_router", _shared_ptu_router()),
    ):
        result = await get_team_daily_activity(
            team_ids="team-c",
            start_date="2026-09-23",
            end_date="2026-09-24",
            model=None,
            api_key=None,
            page=1,
            page_size=10,
            exclude_team_ids=None,
            user_api_key_dict=mock_admin_auth,
        )

    assert result.metadata.total_ptu_hours == 0.0
    assert result.results[0].breakdown.model_groups["gpt-4.1-ptu"].metrics.ptu_hours == 0.0
    assert result.results[0].metrics.total_tokens == _ONE_PTU_HOUR_OF_INPUT


@pytest.mark.parametrize(
    ("start_date", "end_date"),
    (
        ("2026-9-24", "2026-09-26"),
        ("２０２６-09-24", "2026-09-26"),
        ("2026-09-01", "2026-09-4"),
        ("2026-02-30", "2026-09-26"),
    ),
)
def test_aggregated_date_range_error_rejects_non_canonical_dates(start_date: str, end_date: str) -> None:
    assert aggregated_date_range_error(start_date, end_date) == "start_date and end_date must be valid YYYY-MM-DD dates"


def test_aggregated_date_range_error_accepts_canonical_dates_and_keeps_range_checks() -> None:
    assert aggregated_date_range_error("2026-09-24", "2026-09-26") is None
    assert aggregated_date_range_error("2026-09-26", "2026-09-24") == "end_date must be on or after start_date"
    assert aggregated_date_range_error("2020-01-01", "2026-12-31") == "Date range must be at most 400 days"


@pytest.mark.asyncio
async def test_default_budget_cache_eviction_does_not_fail_after_redis_error() -> None:
    from litellm.proxy.management_endpoints.team_endpoints import TeamMemberBudgetHandler

    user_api_key_cache = MagicMock()
    user_api_key_cache.async_delete_cache = AsyncMock(side_effect=RuntimeError("redis unavailable"))

    await TeamMemberBudgetHandler._evict_default_budget_cache(
        budget_id="budget_456",
        user_api_key_cache=user_api_key_cache,
    )

    user_api_key_cache.async_delete_cache.assert_awaited_once_with(key="team_member_default_budget:budget_456")


@pytest.mark.asyncio
async def test_team_info_reports_a_missing_team_as_a_request_error_not_an_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import Request

    from litellm.proxy._types import ProxyException
    from litellm.proxy.management_endpoints import team_endpoints

    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    with pytest.raises(ProxyException) as exc_info:
        await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="no-such-team",
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert (exc_info.value.code, exc_info.value.type) == ("404", "invalid_request_error")
    assert "Authentication Error" not in exc_info.value.message


@pytest.mark.asyncio
async def test_team_info_keeps_the_auth_label_for_a_caller_outside_the_team(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import Request

    from litellm.proxy._types import ProxyException
    from litellm.proxy.management_endpoints import team_endpoints

    other_team: Final = MagicMock()
    other_team.model_dump.return_value = {"team_id": "team-a", "members_with_roles": []}
    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=other_team)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    with pytest.raises(ProxyException) as exc_info:
        await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-a",
            user_api_key_dict=UserAPIKeyAuth(user_id="outsider", user_role=LitellmUserRoles.INTERNAL_USER),
        )

    assert (exc_info.value.code, exc_info.value.type) == ("403", "auth_error")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    ({"guardrails": ["typo"]}, {"metadata": {"guardrails": ["typo"]}}),
    ids=("top_level", "metadata"),
)
async def test_new_team_rejects_an_unregistered_guardrail_before_writing(
    mock_db_client, mock_admin_auth, monkeypatch, fields
):
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, ProxyException
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    mock_db_client.db.litellm_teamtable.count = AsyncMock(return_value=0)
    mock_db_client.db.litellm_teamtable.create = AsyncMock()
    mock_db_client.writer_db.litellm_guardrailstable.find_many = AsyncMock(return_value=[])

    with pytest.raises(ProxyException) as exc:
        await new_team(
            data=NewTeamRequest(team_alias="gr-team", **fields),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    assert str(exc.value.code) == "400"
    assert "typo" in str(exc.value.message)
    mock_db_client.db.litellm_teamtable.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_team_rejects_an_added_unregistered_guardrail(mock_db_client, mock_admin_auth, monkeypatch):
    from fastapi import Request

    from litellm.proxy._types import ProxyException, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    existing = MagicMock()
    existing.metadata = {"guardrails": ["stale"]}
    existing.model_dump.return_value = {"team_id": "t1", "metadata": {"guardrails": ["stale"]}}
    mock_db_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)
    mock_db_client.db.litellm_teamtable.update = AsyncMock()
    mock_db_client.writer_db.litellm_guardrailstable.find_many = AsyncMock(return_value=[])

    with pytest.raises(ProxyException) as exc:
        await update_team(
            data=UpdateTeamRequest(team_id="t1", guardrails=["stale", "typo"]),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=mock_admin_auth,
        )

    assert str(exc.value.code) == "400"
    assert "typo" in str(exc.value.message)
    assert "stale" not in str(exc.value.message)
    mock_db_client.db.litellm_teamtable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_reset_window_change_reaches_only_members_resetting_on_the_team_window():
    """Members capped by the team default reset on a copy of its window, so a new team window must reach them."""
    from litellm.proxy.management_endpoints.team_endpoints import TeamMemberBudgetHandler

    def membership(budget_id: str, max_budget: float | None, budget_duration: str | None) -> MagicMock:
        return MagicMock(
            litellm_budget_table=MagicMock(budget_id=budget_id, max_budget=max_budget, budget_duration=budget_duration)
        )

    mock_prisma: Final = MagicMock()
    mock_prisma.db.litellm_budgettable.find_unique = AsyncMock(return_value=MagicMock(budget_duration="1d"))
    mock_prisma.db.litellm_teammembership.find_many = AsyncMock(
        return_value=[
            membership("on-team-window", None, "1d"),
            membership("own-cap", 25.0, "1d"),
            membership("own-window", None, "7d"),
            MagicMock(litellm_budget_table=None),
        ]
    )
    mock_prisma.db.litellm_budgettable.update_many = AsyncMock(return_value=1)

    await TeamMemberBudgetHandler.move_members_to_team_reset_window(
        team_id="team-1", team_member_budget_id="team-default", budget_duration="1d", prisma_client=mock_prisma
    )
    mock_prisma.db.litellm_budgettable.update_many.assert_not_awaited()

    await TeamMemberBudgetHandler.move_members_to_team_reset_window(
        team_id="team-1", team_member_budget_id="team-default", budget_duration=None, prisma_client=mock_prisma
    )
    mock_prisma.db.litellm_budgettable.update_many.assert_awaited_once_with(
        data={"budget_duration": None, "budget_reset_at": None},
        where={"budget_id": {"in": ["on-team-window"]}},
    )


@pytest.mark.asyncio
async def test_team_info_reports_current_spend_per_budget_window():
    from litellm.proxy.management_endpoints import team_endpoints

    team_row = LiteLLM_TeamTable(
        team_id="team-window",
        budget_limits=[{"budget_duration": "1d", "max_budget": 10.0, "reset_at": "2026-08-16T00:00:00+00:00"}],
    )
    mock_prisma = MagicMock()
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.get_data = AsyncMock(return_value=[])
    get_current_spend = AsyncMock(return_value=6.5)

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch("litellm.proxy.proxy_server.get_current_spend", get_current_spend),
        patch.object(team_endpoints, "get_all_team_memberships", AsyncMock(return_value=[])),
    ):
        response = await team_endpoints.team_info(
            http_request=MagicMock(spec=Request),
            team_id="team-window",
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert json.loads(response["team_info"].model_dump_json())["budget_limits_usage"] == {"1d": {"current_spend": 6.5}}
    get_current_spend.assert_awaited_once_with(
        counter_key="spend:team:team-window:window:1d",
        fallback_spend=0.0,
        max_budget=10.0,
        window_entity_type="Team",
        window_entity_id="team-window",
        window_duration="1d",
        window_start=datetime(2026, 8, 15, 0, 0, tzinfo=timezone.utc),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_duration,stored_reset,expected", [
    ("5h", "2026-07-15T15:00:00Z", "2026-07-15T10:45:00Z"),
    ("45m", "2026-07-15T11:30:00Z", "2026-07-15T11:30:00Z"),
    ("45m", "2026-07-15T10:00:00Z", "2026-07-15T10:00:00Z"),
])
async def test_team_duration_edits_use_the_writers_current_schedule(
    stored_duration: str, stored_reset: str, expected: str,
) -> None:
    import time_machine

    from litellm.proxy.management_endpoints.team_endpoints import _write_team_update
    from litellm.proxy.utils import PrismaClient

    stored: Final = {"budget_duration": stored_duration, "budget_reset_at": datetime.fromisoformat(stored_reset)}
    database: Final = MagicMock()
    database.jsonify_object = PrismaClient.jsonify_object.__get__(database)
    transaction: Final = database.tx.return_value.__aenter__.return_value
    transaction.query_raw = AsyncMock(return_value=[stored])
    transaction.litellm_teamtable.update = AsyncMock(return_value=LiteLLM_TeamTable(team_id="scalar-team"))
    payload: Final = {"budget_duration": "45m", "budget_reset_at": datetime(2026, 7, 15, 10, 45, tzinfo=timezone.utc)}
    with time_machine.travel("2026-07-15T10:17:00Z", tick=False):
        await _write_team_update(database, "scalar-team", payload, None, None)
    persisted: Final = {**stored, **transaction.litellm_teamtable.update.call_args.kwargs["data"]}
    assert persisted["budget_duration"] == "45m"
    assert persisted["budget_reset_at"] == datetime.fromisoformat(expected)


@pytest.mark.parametrize("request_type", [NewTeamRequest, UpdateTeamRequest])
@pytest.mark.parametrize(
    "windows",
    [
        [{"budget_duration": "1d", "max_budget": -1.0}],
        [{"budget_duration": "5x", "max_budget": 1.0}],
        [{"budget_duration": "1d", "max_budget": 1.0}, {"budget_duration": "1d", "max_budget": 2.0}],
    ],
    ids=["negative", "unsupported-duration", "duplicate-duration"],
)
def test_team_budget_windows_reject_invalid_windows(request_type, windows):
    with pytest.raises(ValidationError):
        request_type(team_id="team-1", budget_limits=windows)


def test_stored_team_windows_load_without_request_validation():
    team = LiteLLM_TeamTable(
        team_id="team-1", budget_limits=[{"budget_duration": "1d", "max_budget": -1.0}, {"budget_duration": "1d", "max_budget": 2.0}]
    )
    assert [window.max_budget for window in team.budget_limits or ()] == [-1.0, 2.0]


@pytest.mark.parametrize("value", ["not json", '{"a":1}', "null", "[null]", [1], {"bad": 1}])
def test_team_logging_shape_rejects_non_object_lists(value: object) -> None:
    with pytest.raises(HTTPException) as error:
        raise_on_invalid_team_logging_shape({"logging": value})
    assert error.value.status_code == 400
    assert "metadata.logging must be a list of objects" in str(error.value.detail)


@pytest.mark.parametrize("value", [None, "", {}, [], "[]", [{"callback_name": "newrelic", "callback_vars": {}}]])
def test_team_logging_shape_preserves_empty_and_previously_accepted_object_configs(value: object) -> None:
    assert raise_on_invalid_team_logging_shape({"logging": value}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("request_type", [NewTeamRequest, UpdateTeamRequest])
@pytest.mark.parametrize(
    ("org_models", "team_models", "should_allow"),
    [
        (["group-X"], ["model-A"], True),
        (["group-X"], ["group-X"], True),
        (["group-X"], ["model-B"], False),
        (["group-X"], ["group-Y"], False),
        (["group-X"], ["all-proxy-models"], False),
        (["model-A"], ["group-X"], False),
        (["openai/*"], ["openai/gpt-4o-mini"], True),
        (["openai/*"], ["openai/*"], True),
        (["openai/*"], ["openai/|*"], False),
        (["openai/*"], ["openai/gpt-*"], False),
        (["foo[bar*"], ["foo[bar*"], True),
        (["foo[bar*"], ["model-A"], False),
    ],
    ids=[
        "concrete-model-in-org-access-group",
        "org-access-group-itself",
        "concrete-model-outside-org-access-group",
        "other-access-group-rejected",
        "all-proxy-models-rejected-under-restricted-org",
        "group-rejected-when-org-only-lists-concrete-model",
        "wildcard-org-model-allows-matching-model",
        "exact-wildcard-org-model-allowed",
        "crafted-regex-wildcard-rejected",
        "sub-wildcard-not-exact-in-org-rejected",
        "exact-match-with-unbalanced-regex-bracket-allowed",
        "non-matching-model-under-unbalanced-regex-bracket-rejected",
    ],
)
async def test_check_org_team_limits_expands_org_access_groups(
    request_type: type[NewTeamRequest] | type[UpdateTeamRequest],
    org_models: list[str],
    team_models: list[str],
    should_allow: bool,
) -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _check_org_team_limits
    from litellm.router import Router

    router: Final = Router(
        model_list=[
            {
                "model_name": "model-A",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "<API_KEY>"},
                "model_info": {"access_groups": ["group-X"]},
            },
            {
                "model_name": "model-B",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "<API_KEY>"},
                "model_info": {"access_groups": ["group-Y"]},
            },
        ]
    )
    org_table: Final = LiteLLM_OrganizationTable(
        organization_id="org-access-group-test",
        budget_id="budget-access-group-test",
        models=org_models,
        created_by="admin",
        updated_by="admin",
    )
    request_data: Final = (
        NewTeamRequest(team_alias="team-1", organization_id=org_table.organization_id, models=team_models)
        if request_type is NewTeamRequest
        else UpdateTeamRequest(team_id="team-1", models=team_models)
    )
    if should_allow:
        await _check_org_team_limits(
            org_table=org_table,
            data=request_data,
            prisma_client=MagicMock(),
            llm_router=router,
        )
    else:
        with pytest.raises(HTTPException) as exc_info:
            await _check_org_team_limits(
                org_table=org_table,
                data=request_data,
                prisma_client=MagicMock(),
                llm_router=router,
            )
        assert exc_info.value.status_code == 400
        assert team_models[0] in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_team_update_is_refused_when_another_team_took_the_org_throughput_first() -> None:
    """The org guarantees 1000 TPM. team-1 asks for 690 while team-2 stood at 300, which fits, but team-2's
    raise to 400 committed before team-1's write. The write must see 400 and refuse, not store 1090."""
    from litellm.proxy.management_endpoints.team_endpoints import _OrgAllocation, _write_team_update

    tx: Final = MagicMock()
    tx.query_raw = AsyncMock(
        side_effect=[
            [{"locked": 1}],
            [
                {"team_id": "team-1", "tpm_limit": 600, "rpm_limit": None, "metadata": {}},
                {"team_id": "team-2", "tpm_limit": 400, "rpm_limit": None, "metadata": {}},
            ],
        ]
    )
    tx.litellm_teamtable.update = AsyncMock()
    tx_cm: Final = MagicMock()
    tx_cm.__aenter__ = AsyncMock(return_value=tx)
    tx_cm.__aexit__ = AsyncMock(return_value=False)
    prisma_client: Final = MagicMock()
    prisma_client.tx = MagicMock(return_value=tx_cm)
    prisma_client.db.litellm_teamtable.update = AsyncMock()
    org_table: Final = LiteLLM_OrganizationTable(
        organization_id="org-1",
        budget_id="budget-1",
        models=[],
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(tpm_limit=1000),
    )
    request_data: Final = UpdateTeamRequest(
        team_id="team-1", tpm_limit=690, metadata={"tpm_limit_type": "guaranteed_throughput"}
    )

    with pytest.raises(HTTPException, match=r"Allocated TPM limit=400 .* greater than organization TPM limit=1000"):
        await _write_team_update(
            prisma_client,
            "team-1",
            {"tpm_limit": 690},
            None,
            None,
            _OrgAllocation(org_table=org_table, data=request_data),
        )

    tx.litellm_teamtable.update.assert_not_awaited()
    prisma_client.db.litellm_teamtable.update.assert_not_awaited()
    lock_sql, lock_key = tx.query_raw.await_args_list[0].args
    assert "pg_advisory_xact_lock" in lock_sql and lock_key == "org-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_data", "refusal"),
    [
        (UpdateTeamRequest(team_id="team-1", tpm_limit=700, metadata={"tpm_limit_type": "guaranteed_throughput"}), None),
        (
            UpdateTeamRequest(team_id="team-1", tpm_limit=701, metadata={"tpm_limit_type": "guaranteed_throughput"}),
            r"Allocated TPM limit=300 \+ Team TPM limit=701 is greater than organization TPM limit=1000",
        ),
        (
            UpdateTeamRequest(
                team_id="team-1",
                metadata={"tpm_limit_type": "guaranteed_throughput", "model_tpm_limit": {"gpt-4o": 701}},
            ),
            r"Allocated TPM limit=300 \+ Team TPM limit=701 is greater than organization TPM limit=1000",
        ),
    ],
    ids=["fills what is left", "plain limit over the org", "per-model limit over the org"],
)
async def test_locked_org_throughput_recheck_reads_only_the_allocation_columns(
    request_data: UpdateTeamRequest, refusal: str | None
) -> None:
    """Saves of one organization queue on its allocation lock inside the 5 second transaction, so the read
    under the lock must not load whole team rows (members, roles, spend): in a 500 team organization that
    read made parallel saves outlive the transaction and return 500. It still counts every team's plain and
    per-model limits, whether the driver returns the metadata as a mapping or as JSON text."""
    from litellm.proxy.management_endpoints.team_endpoints import _recheck_org_guaranteed_throughput_locked

    tx: Final = MagicMock()
    tx.query_raw = AsyncMock(
        side_effect=[
            [{"locked": 1}],
            [
                {"team_id": "team-1", "tpm_limit": 600, "rpm_limit": 5, "metadata": {"model_tpm_limit": {"gpt-4o": 900}}},
                {"team_id": "team-2", "tpm_limit": 300, "rpm_limit": None, "metadata": '{"model_tpm_limit": {"gpt-4o": 300}}'},
                {"team_id": "team-3", "tpm_limit": None, "rpm_limit": None, "metadata": {}},
            ],
        ]
    )
    tx.litellm_teamtable.find_many = AsyncMock(side_effect=AssertionError("whole team rows read under the lock"))
    org_table: Final = LiteLLM_OrganizationTable(
        organization_id="org-1",
        budget_id="budget-1",
        models=[],
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(tpm_limit=1000),
    )

    with nullcontext() if refusal is None else pytest.raises(HTTPException, match=refusal):
        await _recheck_org_guaranteed_throughput_locked(tx, org_table, request_data)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_data", "should_allow"),
    [
        (UpdateTeamRequest(team_id="team-1", tpm_limit=700, metadata={"tpm_limit_type": "guaranteed_throughput"}), True),
        (UpdateTeamRequest(team_id="team-1", tpm_limit=701, metadata={"tpm_limit_type": "guaranteed_throughput"}), False),
        (NewTeamRequest(team_id="team-3", tpm_limit=101, metadata={"tpm_limit_type": "guaranteed_throughput"}), False),
    ],
    ids=["update fills what the other team leaves", "update takes more than is left", "new team counts every team"],
)
async def test_org_throughput_check_counts_the_updated_team_once(
    request_data: NewTeamRequest | UpdateTeamRequest, should_allow: bool
) -> None:
    from litellm.proxy.management_endpoints.team_endpoints import _check_org_team_limits

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(
        return_value=[
            LiteLLM_TeamTable(team_id="team-1", organization_id="org-1", tpm_limit=600),
            LiteLLM_TeamTable(team_id="team-2", organization_id="org-1", tpm_limit=300),
        ]
    )
    org_table: Final = LiteLLM_OrganizationTable(
        organization_id="org-1",
        budget_id="budget-1",
        models=[],
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(tpm_limit=1000),
    )

    with nullcontext() if should_allow else pytest.raises(HTTPException, match="greater than organization TPM limit"):
        await _check_org_team_limits(org_table=org_table, data=request_data, prisma_client=prisma_client)


@pytest.mark.asyncio
async def test_team_filter_ui_hides_secret_manager_credentials(monkeypatch):
    from litellm.proxy.management_endpoints.team_endpoints import ui_view_teams

    prisma: Final = AsyncMock()
    prisma.db.litellm_teamtable.find_many = AsyncMock(
        return_value=[
            LiteLLM_TeamTable(
                team_id="team-1",
                metadata={
                    "secret_manager_settings": {
                        "aws_secret_access_key": "stored-secret",
                        "aws_region_name": "us-gov-west-1",
                    }
                },
            )
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)

    teams: Final = await ui_view_teams(
        team_id="team",
        team_alias=None,
        page=1,
        page_size=10,
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
    )

    assert [team.metadata for team in teams] == [
        {"secret_manager_settings": {"aws_secret_access_key": "***REDACTED***", "aws_region_name": "us-gov-west-1"}}
    ]


_STORED_TEAM_SECRETS = {"aws_secret_access_key": "stored-secret", "aws_region_name": "us-gov-west-1"}
_CHANGED_SETTINGS_KEEPING_A_MASKED_SECRET = {
    "aws_secret_access_key": "***REDACTED***",
    "aws_region_name": "us-gov-east-1",
}


def _team_with_secrets(prisma: MagicMock, cache: MagicMock, stored: dict[str, object] = _STORED_TEAM_SECRETS) -> None:
    existing_team: Final = MagicMock(team_id="team-1", organization_id=None, model_id=None)
    existing_team.model_dump.return_value = {
        "team_id": "team-1",
        "organization_id": None,
        "members_with_roles": [{"user_id": "team-admin", "role": "admin"}],
        "metadata": {"secret_manager_settings": stored},
    }
    prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
    prisma.jsonify_team_object = lambda db_data: db_data
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    updated_team: Final = MagicMock(team_id="team-1", organization_id=None, litellm_model_table=None)
    updated_team.model_dump.return_value = {"team_id": "team-1", "organization_id": None}
    prisma.db.litellm_teamtable.update = AsyncMock(return_value=updated_team)
    prisma.db.execute_raw = AsyncMock(return_value=1)
    prisma.db.batch_ = lambda: QueuedBatch(prisma.db)
    prisma.writer_db.litellm_teamtable.find_unique = AsyncMock(return_value=updated_team)


@pytest.mark.asyncio
async def test_update_team_keeps_the_stored_secret_for_a_masked_value_in_changed_settings(
    disable_audit_logging_for_mocked_team,
):
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with (
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.prisma_client"
        ) as mock_prisma,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.user_api_key_cache"
        ) as mock_cache,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
    ):
        _team_with_secrets(mock_prisma, mock_cache)

        await update_team(
            data=UpdateTeamRequest(
                team_id="team-1", metadata={"secret_manager_settings": _CHANGED_SETTINGS_KEEPING_A_MASKED_SECRET}
            ),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

        written: Final = _metadata_after_team_write(
            mock_prisma.db.litellm_teamtable.update, mock_prisma.db.execute_raw, {}
        )
        assert written["secret_manager_settings"] == {**_STORED_TEAM_SECRETS, "aws_region_name": "us-gov-east-1"}


@pytest.mark.asyncio
async def test_update_team_saves_a_team_whose_stored_settings_already_hold_the_mask(
    disable_audit_logging_for_mocked_team,
):
    from fastapi import Request

    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    stored_mask: Final = {"aws_secret_access_key": "***REDACTED***", "aws_region_name": "us-gov-west-1"}
    with (
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.prisma_client"
        ) as mock_prisma,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.user_api_key_cache"
        ) as mock_cache,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
    ):
        _team_with_secrets(mock_prisma, mock_cache, stored_mask)

        await update_team(
            data=UpdateTeamRequest(team_id="team-1", max_budget=10, metadata={"secret_manager_settings": stored_mask}),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

        written: Final = mock_prisma.db.litellm_teamtable.update.call_args.kwargs["data"]
        assert written["max_budget"] == 10
        assert (
            _metadata_after_team_write(mock_prisma.db.litellm_teamtable.update, mock_prisma.db.execute_raw, {})[
                "secret_manager_settings"
            ]
            == stored_mask
        )


@pytest.mark.asyncio
async def test_update_team_refuses_a_masked_value_with_no_stored_secret_in_its_place(
    disable_audit_logging_for_mocked_team,
):
    from fastapi import Request

    from litellm.proxy._types import ProxyException, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with (
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.prisma_client"
        ) as mock_prisma,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.user_api_key_cache"
        ) as mock_cache,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
    ):
        _team_with_secrets(mock_prisma, mock_cache)

        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=UpdateTeamRequest(
                    team_id="team-1",
                    metadata={
                        "secret_manager_settings": {
                            **_CHANGED_SETTINGS_KEEPING_A_MASKED_SECRET,
                            "aws_session_token": "***REDACTED***",
                        }
                    },
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
            )

        assert exc_info.value.code == "400"
        mock_prisma.db.litellm_teamtable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_new_team_refuses_a_masked_secret_manager_credential():
    from fastapi import Request

    from litellm.proxy._types import NewTeamRequest, ProxyException
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    with pytest.raises(ProxyException) as exc_info:
        await new_team(
            data=NewTeamRequest(secret_manager_settings={"aws_secret_access_key": "***REDACTED***"}),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
        )

    assert exc_info.value.code == "400"


@pytest.mark.asyncio
async def test_update_team_refuses_a_team_admin_changing_secret_manager_settings_with_a_masked_value():
    from fastapi import Request

    from litellm.proxy._types import ProxyException, UpdateTeamRequest
    from litellm.proxy.management_endpoints.team_endpoints import update_team

    with (
        _team_admin_may_edit("metadata"),
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.prisma_client"
        ) as mock_prisma,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.user_api_key_cache"
        ) as mock_cache,
        patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            "litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin"
        ),
    ):
        _team_with_secrets(mock_prisma, mock_cache)

        with pytest.raises(ProxyException) as exc_info:
            await update_team(
                data=UpdateTeamRequest(
                    team_id="team-1", metadata={"secret_manager_settings": _CHANGED_SETTINGS_KEEPING_A_MASKED_SECRET}
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="team-admin"),
            )

        assert exc_info.value.code == "403"
        assert "secret_manager_settings" in str(exc_info.value.message)
        mock_prisma.db.litellm_teamtable.update.assert_not_awaited()


_PROXY_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")


def _team_with_stored_secrets() -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="secret-team",
        metadata={"secret_manager_settings": _STORED_TEAM_SECRETS},
    )


def _db_holding_one_team_with_stored_secrets() -> MagicMock:
    team: Final = _team_with_stored_secrets()
    prisma: Final = MagicMock()
    prisma.jsonify_team_object = lambda db_data: db_data
    prisma.get_data = AsyncMock(return_value=[])
    prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    prisma.db.litellm_teamtable.find_many = AsyncMock(return_value=[team])
    prisma.db.litellm_teamtable.count = AsyncMock(return_value=1)
    prisma.db.litellm_teamtable.create = AsyncMock(return_value=team)
    prisma.db.litellm_teamtable.update = AsyncMock(return_value=team)
    prisma.db.litellm_teammembership.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_teammembership.upsert = AsyncMock(
        return_value=LiteLLM_TeamMembership(user_id="joiner", team_id="team-1")
    )
    prisma.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_verificationtoken.group_by = AsyncMock(return_value=[])
    prisma.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma.db.litellm_usertable.upsert = AsyncMock(return_value=LiteLLM_UserTable(user_id="joiner"))
    prisma.db.litellm_usertable.update_many = AsyncMock()
    _wire_team_create_tx(prisma)
    return prisma


async def _add_a_member_to_the_team() -> object:
    with patch(  # test-quality-ok: team_member_add reads the team through get_team_object's cache layer, which a MagicMock prisma cannot answer
        "litellm.proxy.management_endpoints.team_endpoints.get_team_object",
        new_callable=AsyncMock,
        return_value=_team_with_stored_secrets(),
    ):
        return await team_member_add(
            data=TeamMemberAddRequest(team_id="team-1", member=Member(user_id="joiner", role="user")),
            user_api_key_dict=_PROXY_ADMIN,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_route",
    [
        pytest.param(
            lambda: new_team(
                data=NewTeamRequest(
                    team_alias="secret-team", metadata={"secret_manager_settings": _STORED_TEAM_SECRETS}
                ),
                http_request=MagicMock(spec=Request),
                user_api_key_dict=_PROXY_ADMIN,
            ),
            id="new_team",
        ),
        pytest.param(_add_a_member_to_the_team, id="team_member_add"),
        pytest.param(
            lambda: team_info(
                http_request=MagicMock(spec=Request),
                team_id="team-1",
                key_limit=None,
                include_members=True,
                user_api_key_dict=_PROXY_ADMIN,
            ),
            id="team_info",
        ),
        pytest.param(
            lambda: list_team(
                http_request=MagicMock(spec=Request),
                user_id=None,
                organization_id=None,
                user_api_key_dict=_PROXY_ADMIN,
            ),
            id="list_team",
        ),
        pytest.param(
            lambda: list_team_v2(
                http_request=MagicMock(spec=Request),
                user_id=None,
                organization_id=None,
                team_id=None,
                team_alias=None,
                search=None,
                page=1,
                page_size=10,
                sort_by=None,
                status=None,
                user_api_key_dict=_PROXY_ADMIN,
            ),
            id="list_team_v2",
        ),
    ],
)
async def test_team_routes_hide_secret_manager_credentials(call_route: Callable[[], Awaitable[object]]) -> None:
    with patch(  # test-quality-ok: proxy_server module global is the endpoint's only injection point
        "litellm.proxy.proxy_server.prisma_client", _db_holding_one_team_with_stored_secrets()
    ):
        response: Final = await call_route()

    serialized: Final = json.dumps(jsonable_encoder(response))
    assert "stored-secret" not in serialized
    assert '"aws_region_name": "us-gov-west-1"' in serialized
