import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from copy import copy
from datetime import datetime, timezone
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from prisma.errors import ClientNotConnectedError, UniqueViolationError

from litellm.proxy._types import (
    LiteLLM_OrganizationMembershipTable,
    LiteLLM_UserTable,
    LitellmUserRoles,
    OrganizationAddMemberResponse,
    OrganizationMemberAddRequest,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from tests.unit.proxy.management_endpoints.jwt_key_mapping_doubles import (
    CascadingJWTMappingTable,
    JWTMappingRow,
)
from tests.unit.proxy.rust_auth_stores import RustAuthStores, install_rust_auth_stores

if TYPE_CHECKING:
    from litellm.proxy._types import LiteLLM_VerificationToken


@pytest.fixture
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


@pytest.mark.asyncio
async def test_organization_update_object_permissions_existing_permission(monkeypatch):
    """
    Test updating object permissions when an organization already has an existing object_permission_id.

    This test verifies that when updating vector stores for an organization that already has an
    object_permission_id, the existing LiteLLM_ObjectPermissionTable record is updated
    with the new permissions and the object_permission_id remains the same.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import (
        LiteLLM_ObjectPermissionBase,
        LiteLLM_OrganizationTable,
    )
    from litellm.proxy.management_endpoints.organization_endpoints import (
        handle_update_object_permission,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    # Mock existing organization with object_permission_id
    existing_organization_row = LiteLLM_OrganizationTable(
        organization_id="test_org_id",
        object_permission_id="existing_perm_id_123",
        organization_alias="test_org",
        budget_id="test_budget_id",
        models=["test_model_1", "test_model_2"],
        created_by="test_created_by",
        updated_by="test_updated_by",
    )

    # Mock existing object permission record
    existing_object_permission = MagicMock()
    existing_object_permission.model_dump.return_value = {
        "object_permission_id": "existing_perm_id_123",
        "vector_stores": ["old_store_1", "old_store_2"],
    }

    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(return_value=existing_object_permission)

    # Mock upsert operation
    updated_permission = MagicMock()
    updated_permission.object_permission_id = "existing_perm_id_123"
    mock_prisma_client.db.litellm_objectpermissiontable.upsert = AsyncMock(return_value=updated_permission)

    # Test data with new object permission
    data_json = {
        "object_permission": LiteLLM_ObjectPermissionBase(
            vector_stores=["new_store_1", "new_store_2", "new_store_3"]
        ).model_dump(exclude_unset=True, exclude_none=True),
        "organization_alias": "updated_org",
    }

    # Call the function
    result = await handle_update_object_permission(
        data_json=data_json,
        existing_organization_row=existing_organization_row,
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
async def test_get_organization_daily_activity_admin_param_passing(monkeypatch):
    """
    As admin, ensure parsed params are forwarded to get_daily_activity with correct values.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import organization_endpoints
    from litellm.proxy.management_endpoints.organization_endpoints import (
        get_organization_daily_activity,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_organizationtable.find_many = AsyncMock(return_value=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    # Admin view -> skip membership restriction
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.organization_endpoints.user_api_key_has_admin_view",
        lambda _: True,
    )

    # Patch downstream common function and verify call args
    mocked_response = MagicMock(name="SpendAnalyticsPaginatedResponse")
    get_daily_activity_mock = AsyncMock(return_value=mocked_response)
    monkeypatch.setattr(organization_endpoints, "get_daily_activity", get_daily_activity_mock)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin1")
    result = await get_organization_daily_activity(
        organization_ids="org1,org2",
        start_date="2024-01-01",
        end_date="2024-01-31",
        model="gpt-4",
        api_key="test-key",
        page=2,
        page_size=5,
        exclude_organization_ids="org3",
        user_api_key_dict=auth,
    )

    # Ensure passthrough to common method with correct args
    get_daily_activity_mock.assert_awaited_once()
    kwargs = get_daily_activity_mock.call_args.kwargs
    assert kwargs["table_name"] == "litellm_dailyorganizationspend"
    assert kwargs["entity_id_field"] == "organization_id"
    assert kwargs["entity_id"] == ["org1", "org2"]
    assert kwargs["exclude_entity_ids"] == ["org3"]
    assert kwargs["start_date"] == "2024-01-01"
    assert kwargs["end_date"] == "2024-01-31"
    assert kwargs["model"] == "gpt-4"
    assert kwargs["api_key"] == "test-key"
    assert kwargs["page"] == 2
    assert kwargs["page_size"] == 5

    assert result is mocked_response


@pytest.mark.asyncio
async def test_get_organization_daily_activity_non_admin_defaults_to_admin_orgs(
    monkeypatch,
):
    """
    Non-admin with no explicit organization_ids should default to orgs they are ORG_ADMIN of.
    """
    from types import SimpleNamespace

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import organization_endpoints
    from litellm.proxy.management_endpoints.organization_endpoints import (
        get_organization_daily_activity,
    )

    # Mock prisma client and memberships
    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_organizationtable.find_many = AsyncMock(return_value=[])
    mock_prisma_client.db.litellm_organizationmembership.find_many = AsyncMock(
        return_value=[
            SimpleNamespace(organization_id="orgA", user_role=LitellmUserRoles.ORG_ADMIN.value),
            SimpleNamespace(organization_id="orgB", user_role=LitellmUserRoles.ORG_ADMIN.value),
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    # Non-admin view
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.organization_endpoints.user_api_key_has_admin_view",
        lambda _: False,
    )

    # Patch downstream aggregator
    mocked_response = MagicMock(name="SpendAnalyticsPaginatedResponse")
    get_daily_activity_mock = AsyncMock(return_value=mocked_response)
    monkeypatch.setattr(organization_endpoints, "get_daily_activity", get_daily_activity_mock)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="regular-user")
    await get_organization_daily_activity(
        organization_ids=None,
        start_date="2024-02-01",
        end_date="2024-02-28",
        model=None,
        api_key=None,
        page=1,
        page_size=10,
        exclude_organization_ids=None,
        user_api_key_dict=auth,
    )

    kwargs = get_daily_activity_mock.call_args.kwargs
    assert kwargs["entity_id"] == ["orgA", "orgB"]
    assert kwargs["start_date"] == "2024-02-01"
    assert kwargs["end_date"] == "2024-02-28"


@pytest.mark.asyncio
async def test_get_organization_daily_activity_non_admin_unauthorized_org_raises(
    monkeypatch,
):
    """
    Non-admin requesting an org they aren't ORG_ADMIN for should raise 403.
    """
    from types import SimpleNamespace

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import (
        get_organization_daily_activity,
    )

    # Mock prisma client and memberships (only orgA is admin)
    mock_prisma_client = AsyncMock()
    mock_prisma_client.db.litellm_organizationmembership.find_many = AsyncMock(
        return_value=[SimpleNamespace(organization_id="orgA", user_role=LitellmUserRoles.ORG_ADMIN.value)]
    )
    mock_prisma_client.db.litellm_organizationtable.find_many = AsyncMock(return_value=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    # Non-admin view
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.organization_endpoints.user_api_key_has_admin_view",
        lambda _: False,
    )

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="regular-user")

    with pytest.raises(HTTPException) as exc:
        await get_organization_daily_activity(
            organization_ids="orgA,orgX",  # orgX is unauthorized
            start_date="2024-03-01",
            end_date="2024-03-31",
            model=None,
            api_key=None,
            page=1,
            page_size=10,
            exclude_organization_ids=None,
            user_api_key_dict=auth,
        )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_organization_update_object_permissions_no_existing_permission(
    monkeypatch,
):
    """
    Test creating object permissions when an organization has no existing object_permission_id.

    This test verifies that when updating object permissions for an organization that has
    object_permission_id set to None, a new entry is created in the
    LiteLLM_ObjectPermissionTable and the organization is updated with the new object_permission_id.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import (
        LiteLLM_ObjectPermissionBase,
        LiteLLM_OrganizationTable,
    )
    from litellm.proxy.management_endpoints.organization_endpoints import (
        handle_update_object_permission,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    existing_organization_row_no_perm = LiteLLM_OrganizationTable(
        organization_id="test_org_id_2",
        object_permission_id=None,
        organization_alias="test_org_2",
        budget_id="test_budget_id_2",
        models=["test_model_1", "test_model_2"],
        created_by="test_created_by_2",
        updated_by="test_updated_by_2",
    )

    # Mock find_unique to return None (no existing permission)
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(return_value=None)

    # Mock upsert to create new record
    new_permission = MagicMock()
    new_permission.object_permission_id = "new_perm_id_456"
    mock_prisma_client.db.litellm_objectpermissiontable.upsert = AsyncMock(return_value=new_permission)

    data_json = {
        "object_permission": LiteLLM_ObjectPermissionBase(vector_stores=["brand_new_store"]).model_dump(
            exclude_unset=True, exclude_none=True
        ),
        "organization_alias": "updated_org_2",
    }

    result = await handle_update_object_permission(
        data_json=data_json,
        existing_organization_row=existing_organization_row_no_perm,
    )

    # Verify new object_permission_id was set
    assert "object_permission" not in result
    assert result["object_permission_id"] == "new_perm_id_456"

    # Verify upsert was called to create new record
    mock_prisma_client.db.litellm_objectpermissiontable.upsert.assert_called_once()


@pytest.mark.asyncio
async def test_organization_update_object_permissions_missing_permission_record(
    monkeypatch,
):
    """
    Test creating object permissions when existing object_permission_id record is not found.

    This test verifies that when updating object permissions for an organization that has an
    object_permission_id but the corresponding record cannot be found in the database,
    a new entry is created in the LiteLLM_ObjectPermissionTable with the new permissions.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import (
        LiteLLM_ObjectPermissionBase,
        LiteLLM_OrganizationTable,
    )
    from litellm.proxy.management_endpoints.organization_endpoints import (
        handle_update_object_permission,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    existing_organization_row_missing_perm = LiteLLM_OrganizationTable(
        organization_id="test_org_id_3",
        object_permission_id="missing_perm_id_789",
        organization_alias="test_org_3",
        budget_id="test_budget_id_3",
        models=["test_model_1", "test_model_2"],
        created_by="test_created_by_3",
        updated_by="test_updated_by_3",
    )

    # Mock find_unique to return None (permission record not found)
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(return_value=None)

    # Mock upsert to create new record
    new_permission = MagicMock()
    new_permission.object_permission_id = "recreated_perm_id_789"
    mock_prisma_client.db.litellm_objectpermissiontable.upsert = AsyncMock(return_value=new_permission)

    data_json = {
        "object_permission": LiteLLM_ObjectPermissionBase(vector_stores=["recreated_store"]).model_dump(
            exclude_unset=True, exclude_none=True
        ),
        "organization_alias": "updated_org_3",
    }

    result = await handle_update_object_permission(
        data_json=data_json,
        existing_organization_row=existing_organization_row_missing_perm,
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


@pytest.mark.asyncio
async def test_list_organization_filter_by_org_id(monkeypatch):
    """
    Test filtering organizations by org_id query parameter.

    This test verifies that when org_id is provided, only the organization
    with that exact organization_id is returned.
    """
    from types import SimpleNamespace

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import (
        list_organization,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()

    # Mock organization data
    mock_org1 = SimpleNamespace(
        organization_id="org-123",
        organization_alias="Test Org 1",
        model_dump=lambda: {
            "organization_id": "org-123",
            "organization_alias": "Test Org 1",
        },
    )

    # Mock find_many to return filtered results
    mock_prisma_client.db.litellm_organizationtable.find_many = AsyncMock(return_value=[mock_org1])

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    # Test as proxy admin
    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user")

    result = await list_organization(org_id="org-123", org_alias=None, user_api_key_dict=auth)

    # Verify the correct organization was returned
    assert len(result) == 1
    assert result[0].organization_id == "org-123"
    assert result[0].organization_alias == "Test Org 1"

    # Verify find_many was called with correct where conditions
    mock_prisma_client.db.litellm_organizationtable.find_many.assert_called_once()
    call_args = mock_prisma_client.db.litellm_organizationtable.find_many.call_args
    assert call_args.kwargs["where"] == {"organization_id": "org-123"}
    assert call_args.kwargs["include"] == {
        "litellm_budget_table": True,
        "members": True,
        "teams": True,
    }


@pytest.mark.asyncio
async def test_list_organization_filter_by_org_alias(monkeypatch):
    """
    Test filtering organizations by org_alias query parameter with case-insensitive partial matching.

    This test verifies that when org_alias is provided, organizations with matching
    organization_alias (case-insensitive partial match) are returned.
    """
    from types import SimpleNamespace

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import (
        list_organization,
    )

    # Mock prisma client
    mock_prisma_client = AsyncMock()

    # Mock organization data
    mock_org1 = SimpleNamespace(
        organization_id="org-123",
        organization_alias="My Test Organization",
        model_dump=lambda: {
            "organization_id": "org-123",
            "organization_alias": "My Test Organization",
        },
    )
    mock_org2 = SimpleNamespace(
        organization_id="org-456",
        organization_alias="Another Test Org",
        model_dump=lambda: {
            "organization_id": "org-456",
            "organization_alias": "Another Test Org",
        },
    )

    # Mock find_many to return filtered results
    mock_prisma_client.db.litellm_organizationtable.find_many = AsyncMock(return_value=[mock_org1, mock_org2])

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    # Test as proxy admin with org_alias filter
    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user")

    result = await list_organization(org_id=None, org_alias="test", user_api_key_dict=auth)

    # Verify organizations with "test" in alias were returned
    assert len(result) == 2
    assert all("test" in org.organization_alias.lower() for org in result)

    # Verify find_many was called with correct where conditions (case-insensitive contains)
    mock_prisma_client.db.litellm_organizationtable.find_many.assert_called_once()
    call_args = mock_prisma_client.db.litellm_organizationtable.find_many.call_args
    assert call_args.kwargs["where"] == {"organization_alias": {"contains": "test", "mode": "insensitive"}}
    assert call_args.kwargs["include"] == {
        "litellm_budget_table": True,
        "members": True,
        "teams": True,
    }


@pytest.mark.asyncio
async def test_organization_info_includes_user_email(monkeypatch):
    """
    Test that GET /organization/info returns user_email in members list.
    """
    from datetime import datetime

    from litellm.proxy._types import LiteLLM_OrganizationMembershipTable

    # Simulate a membership row with a nested user object that has user_email
    raw_membership = {
        "user_id": "user_abc",
        "organization_id": "org_xyz",
        "user_role": "org_admin",
        "spend": 0.0,
        "budget_id": None,
        "created_at": datetime.utcnow(),
        "updated_at": datetime.utcnow(),
        "user": {"user_email": "alice@example.com"},
        "litellm_budget_table": None,
    }

    membership = LiteLLM_OrganizationMembershipTable(**raw_membership)
    assert membership.user_email == "alice@example.com"


# Regression tests for IDOR fixes on org-scoped endpoints. Sibling cluster
# to GHSA-xxv2-fprq-9x93 (team callback IDOR): the same shape of "any
# authenticated key holder reaches an endpoint that takes an
# organization_id from the request body without an access guard." The
# fix routes ``update_organization``, ``organization_member_add``,
# ``organization_member_update``, and ``organization_member_delete``
# through the existing ``_verify_org_access`` helper.


@pytest.fixture
def unauthorized_caller():
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    return UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="random_authenticated_user",
        api_key="sk-random",
    )


@pytest.fixture
def patched_org_prisma():
    """Mock prisma so that find_unique returns a victim org and
    get_user_object reports the caller has no org membership — so
    _verify_org_access raises 403."""
    victim_row = MagicMock()
    victim_row.organization_id = "org-victim"
    victim_row.metadata = {}
    victim_row.model_dump.return_value = {"organization_id": "org-victim"}

    caller_user = MagicMock()
    caller_user.organization_memberships = []  # no admin role anywhere

    with (
        patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        patch(
            "litellm.proxy.management_endpoints.organization_endpoints.get_user_object",
            new_callable=AsyncMock,
            return_value=caller_user,
        ),
        patch(
            "litellm.proxy.proxy_server.user_api_key_cache",
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj"),
    ):
        mock_prisma.db.litellm_organizationtable.find_unique = AsyncMock(return_value=victim_row)
        yield mock_prisma


@pytest.mark.asyncio
async def test_organization_member_add_rejects_unauthorized_caller(patched_org_prisma, unauthorized_caller):
    # ``organization_member_add`` catches HTTPException in its
    # catch-all and re-wraps as ProxyException with the original status
    # code preserved.
    from unittest.mock import Mock

    from fastapi import Request

    from litellm.proxy._types import (
        OrganizationMemberAddRequest,
        OrgMember,
        ProxyException,
    )
    from litellm.proxy.management_endpoints.organization_endpoints import (
        organization_member_add,
    )

    data = OrganizationMemberAddRequest(
        organization_id="org-victim",
        member=OrgMember(role="internal_user", user_id="attacker-user"),
    )

    with pytest.raises((HTTPException, ProxyException)) as exc:
        await organization_member_add(
            data=data,
            http_request=Mock(spec=Request),
            user_api_key_dict=unauthorized_caller,
        )
    code = getattr(exc.value, "status_code", None) or getattr(exc.value, "code", None)
    assert int(code) == 403


@pytest.mark.asyncio
async def test_organization_member_update_rejects_unauthorized_caller(patched_org_prisma, unauthorized_caller):
    from litellm.proxy._types import OrganizationMemberUpdateRequest
    from litellm.proxy.management_endpoints.organization_endpoints import (
        organization_member_update,
    )

    data = OrganizationMemberUpdateRequest(
        organization_id="org-victim",
        user_id="some-other-user",
        role="org_admin",
    )

    with pytest.raises(HTTPException) as exc:
        await organization_member_update(
            data=data,
            user_api_key_dict=unauthorized_caller,
        )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "budget_payload",
    [{"max_budget_in_organization": None}, {}],
    ids=["explicit-null", "omitted"],
)
async def test_organization_member_add_budget_omission_and_null_leave_budget_unset(budget_payload, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    from litellm.proxy._types import (
        LiteLLM_OrganizationMembershipTable,
        LiteLLM_UserTable,
        LitellmUserRoles,
        OrganizationMemberAddRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.organization_endpoints import organization_member_add

    user = LiteLLM_UserTable(user_id="user-1", user_role="internal_user")

    async def create_membership(data):
        return LiteLLM_OrganizationMembershipTable(
            user_id="user-1",
            organization_id="org-1",
            user_role="internal_user",
            budget_id=data.get("budget_id"),
            created_at=datetime(2024, 1, 1),
            updated_at=datetime(2024, 1, 1),
        )

    mock_db = SimpleNamespace(
        litellm_organizationtable=SimpleNamespace(find_unique=AsyncMock(return_value=SimpleNamespace())),
        litellm_usertable=SimpleNamespace(find_unique=AsyncMock(return_value=user)),
        litellm_organizationmembership=SimpleNamespace(create=create_membership),
    )
    mock_prisma = SimpleNamespace(db=mock_db, writer_db=mock_db)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.organization_endpoints._verify_org_access",
        AsyncMock(),
    )

    response = await organization_member_add(
        data=OrganizationMemberAddRequest(
            organization_id="org-1",
            member={"role": "internal_user", "user_id": "user-1"},
            **budget_payload,
        ),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert response.updated_organization_memberships[0].budget_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "budget_payload",
    [{"max_budget_in_organization": None}, {}],
    ids=["explicit-null", "omitted"],
)
async def test_organization_member_update_budget_omission_and_null_preserve_existing_budget(
    budget_payload, monkeypatch
):
    from datetime import datetime
    from types import SimpleNamespace

    from litellm.proxy._types import LitellmUserRoles, OrganizationMemberUpdateRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import organization_endpoints

    class BudgetState:
        def __init__(self) -> None:
            self.max_budget: float | None = 100.0

        def store(self, max_budget: float | None) -> None:
            self.max_budget = max_budget

    budget_state = BudgetState()

    def membership_row():
        row = MagicMock()
        row.budget_id = "budget-1"

        def dump(**_):
            return {
                "user_id": "user-1",
                "organization_id": "org-1",
                "user_role": "internal_user",
                "budget_id": "budget-1",
                "created_at": datetime(2024, 1, 1),
                "updated_at": datetime(2024, 1, 1),
                "litellm_budget_table": {"budget_id": "budget-1", "max_budget": budget_state.max_budget},
            }

        row.model_dump.side_effect = dump
        return row

    async def update_budget(*, budget_obj, user_api_key_dict):
        budget_state.store(budget_obj.max_budget)

    mock_db = SimpleNamespace(
        litellm_organizationtable=SimpleNamespace(find_unique=AsyncMock(return_value=SimpleNamespace())),
        litellm_organizationmembership=SimpleNamespace(
            find_unique=AsyncMock(side_effect=[membership_row(), membership_row()]),
            update=AsyncMock(),
        ),
        litellm_usertable=SimpleNamespace(
            find_unique=AsyncMock(return_value=SimpleNamespace(user_role="internal_user"))
        ),
    )
    mock_prisma = SimpleNamespace(db=mock_db)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    monkeypatch.setattr(organization_endpoints, "update_budget", update_budget)
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.organization_endpoints._verify_org_access",
        AsyncMock(),
    )

    response = await organization_endpoints.organization_member_update(
        data=OrganizationMemberUpdateRequest(
            organization_id="org-1",
            user_id="user-1",
            **budget_payload,
        ),
        user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert response.litellm_budget_table is not None
    assert response.litellm_budget_table.max_budget == 100.0


@pytest.mark.asyncio
async def test_organization_member_delete_rejects_unauthorized_caller(patched_org_prisma, unauthorized_caller):
    from litellm.proxy._types import OrganizationMemberDeleteRequest
    from litellm.proxy.management_endpoints.organization_endpoints import (
        organization_member_delete,
    )

    data = OrganizationMemberDeleteRequest(
        organization_id="org-victim",
        user_id="some-other-user",
    )

    with pytest.raises(HTTPException) as exc:
        await organization_member_delete(
            data=data,
            user_api_key_dict=unauthorized_caller,
        )
    assert exc.value.status_code == 403


@pytest.mark.parametrize(
    "body",
    [{"tpm_limit": ""}, {"tmp_limit": None}],
    ids=["non-numeric-limit", "unknown-key"],
)
def test_v2_model_rejects_invalid_body(body):
    """A non-numeric limit and an unknown/misspelled key are both rejected at model validation (422 at the route)."""
    from pydantic import ValidationError

    from litellm.proxy._types import OrganizationUpdateRequestV2

    with pytest.raises(ValidationError):
        OrganizationUpdateRequestV2.model_validate(body)


class _FakeTxContext:
    def __init__(self, tx):
        self._tx = tx

    async def __aenter__(self):
        return self._tx

    async def __aexit__(self, exc_type, exc, tb):
        return False


async def _run_update_organization_v2(
    monkeypatch,
    *,
    body: dict,
    existing_budget_id,
    existing_metadata,
    existing_object_permission_id=None,
    existing_object_permission_row=None,
):
    from litellm.proxy._types import (
        LitellmUserRoles,
        OrganizationUpdateRequestV2,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints import organization_endpoints
    from litellm.proxy.management_endpoints.organization_endpoints import (
        update_organization_v2,
    )
    from litellm.proxy.utils import jsonify_object

    mock_prisma_client = AsyncMock()
    mock_prisma_client.jsonify_object = jsonify_object

    existing_org = MagicMock()
    existing_org.budget_id = existing_budget_id
    existing_org.object_permission_id = existing_object_permission_id
    existing_org.metadata = existing_metadata

    mock_prisma_client.db.litellm_organizationtable.find_unique = AsyncMock(return_value=existing_org)
    mock_prisma_client.db.litellm_organizationtable.update = AsyncMock(return_value=MagicMock())
    mock_prisma_client.db.litellm_budgettable.update = AsyncMock()
    mock_prisma_client.db.litellm_objectpermissiontable.find_unique = AsyncMock(
        return_value=existing_object_permission_row
    )
    mock_prisma_client.db.litellm_objectpermissiontable.upsert = AsyncMock()

    tx = MagicMock()
    tx.litellm_organizationtable = mock_prisma_client.db.litellm_organizationtable
    tx.litellm_budgettable = mock_prisma_client.db.litellm_budgettable
    tx.litellm_objectpermissiontable.upsert = AsyncMock()
    mock_prisma_client.db.tx = MagicMock(return_value=_FakeTxContext(tx))
    mock_prisma_client.tx = tx

    call_order = MagicMock()
    call_order.attach_mock(tx.litellm_objectpermissiontable.upsert, "permission_upsert")
    call_order.attach_mock(mock_prisma_client.db.litellm_organizationtable.update, "org_update")
    mock_prisma_client.call_order = call_order

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr(organization_endpoints, "verify_org_access", AsyncMock())

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1")
    await update_organization_v2(
        organization_id="org-1",
        data=OrganizationUpdateRequestV2.model_validate(body),
        user_api_key_dict=auth,
    )
    return mock_prisma_client


def test_v2_update_route_is_public_in_openapi():
    """PATCH /v2/organization/{organization_id} is a public route: hiding it again (include_in_schema=False)
    would drop it from openapi.json, /docs, and the generated UI API types."""
    from litellm.proxy.proxy_server import get_openapi_schema

    v2_path = get_openapi_schema()["paths"].get("/v2/organization/{organization_id}")
    assert v2_path is not None
    assert "patch" in v2_path


@pytest.mark.asyncio
async def test_v2_update_clears_tpm_limit_and_metadata(monkeypatch):
    """A cleared tpm_limit is written to the budget row as None; a cleared metadata is written as {}."""
    prisma = await _run_update_organization_v2(
        monkeypatch,
        body={"tpm_limit": None, "metadata": None},
        existing_budget_id="budget-1",
        existing_metadata={"stale": "value"},
    )

    budget_write = prisma.db.litellm_budgettable.update.await_args
    assert budget_write.kwargs["where"] == {"budget_id": "budget-1"}
    assert budget_write.kwargs["data"]["tpm_limit"] is None
    assert "soft_budget" not in budget_write.kwargs["data"]

    write_data = prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]
    assert json.loads(write_data["metadata"]) == {}
    assert "budget_id" not in write_data


@pytest.mark.asyncio
async def test_v2_update_untouched_fields_not_written(monkeypatch):
    """Omitted fields are left untouched: only organization_alias is written, no budget-row write."""
    prisma = await _run_update_organization_v2(
        monkeypatch,
        body={"organization_alias": "renamed"},
        existing_budget_id="budget-1",
        existing_metadata={"keep": "me"},
    )

    prisma.db.litellm_budgettable.update.assert_not_awaited()
    write_data = prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]
    assert write_data["organization_alias"] == "renamed"
    assert "metadata" not in write_data
    assert "tpm_limit" not in write_data


@pytest.mark.asyncio
async def test_v2_update_metadata_replaces_not_merges(monkeypatch):
    """Sending metadata replaces the stored blob wholesale; a previously-present key is gone."""
    prisma = await _run_update_organization_v2(
        monkeypatch,
        body={"metadata": {"a": 1}},
        existing_budget_id="budget-1",
        existing_metadata={"stale": "value"},
    )
    write_data = prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]
    assert json.loads(write_data["metadata"]) == {"a": 1}


@pytest.mark.asyncio
async def test_v2_rejects_null_clear_of_non_nullable_fields(monkeypatch):
    """organization_alias and models are non-nullable columns, so a null clear is a 422, not a 500."""
    from litellm.proxy._types import LitellmUserRoles, OrganizationUpdateRequestV2, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import update_organization_v2

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", AsyncMock())
    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1")

    for body in ({"organization_alias": None}, {"models": None}):
        with pytest.raises(HTTPException) as exc:
            await update_organization_v2(
                organization_id="org-1",
                data=OrganizationUpdateRequestV2.model_validate(body),
                user_api_key_dict=auth,
            )
        assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_v2_rejects_negative_max_budget(monkeypatch):
    """v2 rejects a negative max_budget with a 422 before touching the DB."""
    from litellm.proxy._types import LitellmUserRoles, OrganizationUpdateRequestV2, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import update_organization_v2

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", AsyncMock())

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1")
    with pytest.raises(HTTPException) as exc:
        await update_organization_v2(
            organization_id="org-1",
            data=OrganizationUpdateRequestV2.model_validate({"max_budget": -5}),
            user_api_key_dict=auth,
        )
    assert exc.value.status_code == 422
    assert "max_budget" in str(exc.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["tpm_limit", "rpm_limit", "max_parallel_requests"])
async def test_v2_rejects_negative_integer_limits(monkeypatch: pytest.MonkeyPatch, field: str):
    """v2 rejects negative tpm/rpm/parallel-request limits with a 422 instead of persisting them to the budget row."""
    from litellm.proxy._types import LitellmUserRoles, OrganizationUpdateRequestV2, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import update_organization_v2

    prisma_mock = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_mock)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1")
    with pytest.raises(HTTPException) as exc:
        await update_organization_v2(
            organization_id="org-1",
            data=OrganizationUpdateRequestV2.model_validate({field: -1}),
            user_api_key_dict=auth,
        )
    assert exc.value.status_code == 422
    assert field in str(exc.value.detail)
    prisma_mock.db.tx.assert_not_called()
    prisma_mock.db.litellm_budgettable.update.assert_not_awaited()
    prisma_mock.db.litellm_organizationtable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_v2_rejects_unparseable_budget_duration(monkeypatch: pytest.MonkeyPatch):
    """v2 rejects a budget_duration the parser can't read with a 422 instead of persisting it alongside a silent
    next-midnight fallback reset."""
    from litellm.proxy._types import LitellmUserRoles, OrganizationUpdateRequestV2, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import update_organization_v2

    prisma_mock = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_mock)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1")
    with pytest.raises(HTTPException) as exc:
        await update_organization_v2(
            organization_id="org-1",
            data=OrganizationUpdateRequestV2.model_validate({"budget_duration": "bogus"}),
            user_api_key_dict=auth,
        )
    assert exc.value.status_code == 422
    assert "budget_duration" in str(exc.value.detail)
    prisma_mock.db.tx.assert_not_called()
    prisma_mock.db.litellm_budgettable.update.assert_not_awaited()
    prisma_mock.db.litellm_organizationtable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_v2_rejects_caller_without_org_access(monkeypatch):
    """v2 runs the real _verify_org_access guard: a non-admin without ORG_ADMIN on the org gets 403 and no write."""
    from litellm.proxy._types import LitellmUserRoles, OrganizationUpdateRequestV2, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import organization_endpoints
    from litellm.proxy.management_endpoints.organization_endpoints import update_organization_v2

    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr(organization_endpoints, "user_api_key_has_admin_view", lambda _: False)

    caller = MagicMock()
    caller.organization_memberships = []
    monkeypatch.setattr(organization_endpoints, "get_user_object", AsyncMock(return_value=caller))

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="user-1")
    with pytest.raises(HTTPException) as exc:
        await update_organization_v2(
            organization_id="org-1",
            data=OrganizationUpdateRequestV2.model_validate({"tpm_limit": 5}),
            user_api_key_dict=auth,
        )
    assert exc.value.status_code == 403
    mock_prisma_client.db.litellm_organizationtable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_v2_wires_object_permission_onto_org_write(monkeypatch):
    """A sent object_permission merges over the existing permission row and its id is linked onto the org write."""
    existing_row = MagicMock()
    existing_row.model_dump.return_value = {
        "object_permission_id": "op-123",
        "mcp_servers": ["server-1"],
    }

    prisma = await _run_update_organization_v2(
        monkeypatch,
        body={"object_permission": {"vector_stores": ["vs-1"]}},
        existing_budget_id="budget-1",
        existing_metadata={},
        existing_object_permission_id="op-123",
        existing_object_permission_row=existing_row,
    )

    upsert = prisma.tx.litellm_objectpermissiontable.upsert.await_args.kwargs
    assert upsert["where"] == {"object_permission_id": "op-123"}
    assert upsert["data"]["update"]["mcp_servers"] == ["server-1"]
    assert upsert["data"]["update"]["vector_stores"] == ["vs-1"]
    write_data = prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]
    assert write_data["object_permission_id"] == "op-123"


@pytest.mark.asyncio
async def test_v2_object_permission_upsert_runs_inside_transaction(monkeypatch):
    """The permission upsert runs on the tx client, before the org write that links it, so a rollback cannot
    leave merged grants live on a row the org still points at."""
    prisma = await _run_update_organization_v2(
        monkeypatch,
        body={"object_permission": {"vector_stores": ["vs-1"]}},
        existing_budget_id="budget-1",
        existing_metadata={},
    )

    prisma.tx.litellm_objectpermissiontable.upsert.assert_awaited_once()
    prisma.db.litellm_objectpermissiontable.upsert.assert_not_awaited()

    upsert = prisma.tx.litellm_objectpermissiontable.upsert.await_args.kwargs
    linked_id = prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]["object_permission_id"]
    assert upsert["where"] == {"object_permission_id": linked_id}
    assert upsert["data"]["create"]["object_permission_id"] == linked_id

    ordered = [name for name, _, _ in prisma.call_order.mock_calls if name in ("permission_upsert", "org_update")]
    assert ordered == ["permission_upsert", "org_update"]


@pytest.mark.asyncio
async def test_v2_clears_object_permission_when_sent_null(monkeypatch):
    """object_permission: null detaches the org's permission row (object_permission_id -> None), no merge."""
    prisma = await _run_update_organization_v2(
        monkeypatch,
        body={"object_permission": None},
        existing_budget_id="budget-1",
        existing_metadata={},
    )

    prisma.tx.litellm_objectpermissiontable.upsert.assert_not_awaited()
    prisma.db.litellm_objectpermissiontable.find_unique.assert_not_awaited()
    write_data = prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]
    assert write_data["object_permission_id"] is None


@pytest.mark.asyncio
async def test_v2_rejects_empty_object_permission(monkeypatch):
    """object_permission: {} merges nothing, so it is rejected (send null to clear) rather than silently leaving grants."""
    from litellm.proxy._types import LitellmUserRoles, OrganizationUpdateRequestV2, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import organization_endpoints
    from litellm.proxy.management_endpoints.organization_endpoints import update_organization_v2

    mock_prisma_client = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr(organization_endpoints, "verify_org_access", AsyncMock())

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1")
    with pytest.raises(HTTPException) as exc:
        await update_organization_v2(
            organization_id="org-1",
            data=OrganizationUpdateRequestV2.model_validate({"object_permission": {}}),
            user_api_key_dict=auth,
        )
    assert exc.value.status_code == 422
    assert "object_permission" in str(exc.value.detail)
    mock_prisma_client.db.litellm_organizationtable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_v2_writes_budget_and_org_in_one_transaction(monkeypatch):
    """A change touching both the budget row and the org row runs both writes inside one prisma transaction."""
    prisma = await _run_update_organization_v2(
        monkeypatch,
        body={"tpm_limit": 500, "metadata": {"a": 1}},
        existing_budget_id="budget-1",
        existing_metadata={},
    )

    prisma.db.tx.assert_called_once()
    prisma.db.litellm_budgettable.update.assert_awaited_once()
    prisma.db.litellm_organizationtable.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_v2_serializes_model_max_budget_on_budget_write(monkeypatch):
    """model_max_budget is a Json column, so it is JSON-serialized on the budget-row write like new_budget/metadata."""
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.key_management_endpoints.validate_model_max_budget",
        lambda _: None,
    )

    prisma = await _run_update_organization_v2(
        monkeypatch,
        body={"model_max_budget": {"gpt-4o": {"max_budget": 10}}},
        existing_budget_id="budget-1",
        existing_metadata={},
    )

    written = prisma.db.litellm_budgettable.update.await_args.kwargs["data"]["model_max_budget"]
    assert isinstance(written, str)
    assert json.loads(written) == {"gpt-4o": {"max_budget": 10}}


async def _run_legacy_update_organization(
    monkeypatch: pytest.MonkeyPatch, *, body: dict[str, object], existing_budget_id: str
) -> AsyncMock:
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import organization_endpoints
    from litellm.proxy.management_endpoints.organization_endpoints import update_organization
    from litellm.proxy.utils import jsonify_object

    mock_prisma_client = AsyncMock()
    mock_prisma_client.jsonify_object = jsonify_object

    existing_org = MagicMock()
    existing_org.budget_id = existing_budget_id
    existing_org.metadata = {}
    mock_prisma_client.db.litellm_organizationtable.find_unique = AsyncMock(return_value=existing_org)
    mock_prisma_client.db.litellm_organizationtable.update = AsyncMock(return_value=MagicMock())
    mock_prisma_client.db.litellm_budgettable.update = AsyncMock()

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr(organization_endpoints, "verify_org_access", AsyncMock())

    request = MagicMock()
    request.json = AsyncMock(return_value=body)
    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-1")
    await update_organization(request=request, user_api_key_dict=auth)
    return mock_prisma_client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "twin_after"),
    [
        ({"organization_id": "org-1", "spend": 0.0}, None),
        ({"organization_id": "org-1", "organization_alias": "renamed"}, 7.0),
    ],
)
async def test_legacy_update_drops_the_committed_org_spend_only_when_it_writes_the_stored_spend(
    monkeypatch, body, twin_after
):
    from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

    spend: Final = FakeSpendCounters(redis=None, memory={"spend:committed:org:org-1": 7.0})
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", spend.store())

    await _run_legacy_update_organization(monkeypatch, body=body, existing_budget_id="budget-1")

    assert spend.memory.get("spend:committed:org:org-1") == twin_after


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"organization_id": "org-1", "tpm_limit": None},
        {"organization_id": "org-1", "litellm_budget_table": {"tpm_limit": None}},
    ],
)
async def test_legacy_update_clears_tpm_limit_when_sent_null(monkeypatch, body):
    """PATCH /organization/update with tpm_limit: null writes None to the budget row instead of dropping it."""
    prisma = await _run_legacy_update_organization(monkeypatch, body=body, existing_budget_id="budget-1")

    budget_write = prisma.db.litellm_budgettable.update.await_args
    assert budget_write.kwargs["where"] == {"budget_id": "budget-1"}
    assert budget_write.kwargs["data"]["tpm_limit"] is None
    assert "rpm_limit" not in budget_write.kwargs["data"]
    assert "tpm_limit" not in prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]


@pytest.mark.asyncio
async def test_legacy_update_without_budget_fields_skips_budget_write(monkeypatch):
    """Omitted budget fields are left untouched: renaming the org must not write the budget row."""
    prisma = await _run_legacy_update_organization(
        monkeypatch,
        body={"organization_id": "org-1", "organization_alias": "renamed"},
        existing_budget_id="budget-1",
    )

    prisma.db.litellm_budgettable.update.assert_not_awaited()
    assert prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]["organization_alias"] == "renamed"


@pytest.mark.asyncio
async def test_legacy_update_writes_sent_metadata_to_the_organization_row(monkeypatch):
    prisma = await _run_legacy_update_organization(
        monkeypatch,
        body={"organization_id": "org-1", "metadata": {"team": "search", "limits": {"rpm": 5}}},
        existing_budget_id="budget-1",
    )

    organization_write = prisma.db.litellm_organizationtable.update.await_args
    assert organization_write.kwargs["where"] == {"organization_id": "org-1"}
    assert json.loads(organization_write.kwargs["data"]["metadata"]) == {"team": "search", "limits": {"rpm": 5}}
    prisma.db.litellm_budgettable.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [[], ["litellm_budget_table"], "organization_id", 5, 1.5, True, None])
async def test_legacy_update_rejects_json_body_that_is_not_an_object_before_reading_the_database(monkeypatch, body):
    from pydantic import ValidationError

    from litellm.proxy import proxy_server

    with pytest.raises(ValidationError):
        await _run_legacy_update_organization(monkeypatch, body=body, existing_budget_id="budget-1")

    proxy_server.prisma_client.db.litellm_organizationtable.find_unique.assert_not_awaited()
    proxy_server.prisma_client.db.litellm_organizationtable.update.assert_not_awaited()


def test_build_budget_write_data_recomputes_reset_at_on_duration():
    """A sent budget_duration recomputes budget_reset_at so the reset window follows the new duration."""
    from litellm.proxy.management_endpoints.organization_endpoints import build_budget_write_data

    data = build_budget_write_data({"budget_duration": "30d"}, "admin-1")
    assert data["budget_duration"] == "30d"
    assert "budget_reset_at" in data
    assert data["updated_by"] == "admin-1"


def test_build_budget_write_data_no_reset_at_without_duration():
    """Clearing a limit writes it through untouched and does not recompute budget_reset_at."""
    from litellm.proxy.management_endpoints.organization_endpoints import build_budget_write_data

    data = build_budget_write_data({"tpm_limit": None}, "admin-1")
    assert data["tpm_limit"] is None
    assert "budget_reset_at" not in data


def test_build_budget_write_data_clears_reset_at_with_null_duration():
    """Clearing budget_duration also nulls budget_reset_at so no stale reset timestamp survives."""
    from litellm.proxy.management_endpoints.organization_endpoints import build_budget_write_data

    data = build_budget_write_data({"budget_duration": None}, "admin-1")
    assert data["budget_duration"] is None
    assert data["budget_reset_at"] is None


@pytest.mark.asyncio
async def test_get_organization_daily_activity_non_admin_without_org_admin_role_sees_nothing(
    monkeypatch,
):
    """A caller who is ORG_ADMIN of no organization must resolve to an EMPTY id
    list, never to None. None means "no entity filter" downstream, i.e. every
    organization's spend, so the natural simplification of falling back to None
    on an empty membership set turns a scoping rule into a proxy-wide leak. The
    organization-alias lookup must be scoped by that same empty list rather than
    reading the whole table.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints import organization_endpoints
    from litellm.proxy.management_endpoints.organization_endpoints import (
        get_organization_daily_activity,
    )

    mock_prisma_client = AsyncMock()
    org_table_find_many = AsyncMock(return_value=[])
    mock_prisma_client.db.litellm_organizationtable.find_many = org_table_find_many
    mock_prisma_client.db.litellm_organizationmembership.find_many = AsyncMock(return_value=[])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.organization_endpoints.user_api_key_has_admin_view",
        lambda _: False,
    )

    get_daily_activity_mock = AsyncMock(return_value=MagicMock(name="SpendAnalyticsPaginatedResponse"))
    monkeypatch.setattr(organization_endpoints, "get_daily_activity", get_daily_activity_mock)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="no-orgs-user")
    await get_organization_daily_activity(
        organization_ids=None,
        start_date="2024-04-01",
        end_date="2024-04-30",
        model=None,
        api_key=None,
        page=1,
        page_size=10,
        exclude_organization_ids=None,
        user_api_key_dict=auth,
    )

    assert get_daily_activity_mock.call_args.kwargs["entity_id"] == []
    org_table_find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_find_member_if_email_missing_row_raises_documented_400():
    """A user_email lookup that matches nothing answers with the documented 400."""
    from litellm.proxy.management_endpoints.organization_endpoints import (
        find_member_if_email,
    )

    prisma_client = AsyncMock()
    prisma_client.writer_db.litellm_usertable.find_many = AsyncMock(return_value=[])

    with pytest.raises(HTTPException) as exc_info:
        await find_member_if_email("missing@example.com", "org-1", prisma_client)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {
        "error": (
            "Unique user not found for user_email=missing@example.com. Potential duplicate OR "
            "non-existent user_email in LiteLLM_UserTable. Use 'user_id' instead."
        )
    }


@pytest.mark.asyncio
async def test_new_organization_rejects_shared_alias_tool_permission_key():
    """/organization/new creates its permission row through its own helper, so the
    ambiguous mcp_tool_permissions key check (LIT-4982) has to run there too."""
    from litellm.proxy._types import LiteLLM_ObjectPermissionBase, NewOrganizationRequest
    from litellm.proxy.management_endpoints.organization_endpoints import (
        _set_object_permission,
    )

    prisma_client = MagicMock()
    prisma_client.db.litellm_mcpservertable.find_many = AsyncMock(
        return_value=[
            MagicMock(server_id="wiki-a-id", alias="wiki", server_name="wiki_a"),
            MagicMock(server_id="wiki-b-id", alias="wiki", server_name="wiki_b"),
        ]
    )
    prisma_client.db.litellm_objectpermissiontable.create = AsyncMock()
    data = NewOrganizationRequest(
        organization_alias="org",
        object_permission=LiteLLM_ObjectPermissionBase(mcp_tool_permissions={"wiki": ["ask_question"]}),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _set_object_permission(data=data, prisma_client=prisma_client)

    assert exc_info.value.status_code == 400
    assert "wiki-a-id" in str(exc_info.value.detail)
    assert "wiki-b-id" in str(exc_info.value.detail)
    prisma_client.db.litellm_objectpermissiontable.create.assert_not_called()


@pytest.mark.asyncio
async def test_new_organization_temp_budget_fields_go_to_budget_row_not_metadata(monkeypatch):
    """temp_budget_increase/expiry are budget columns and also key-metadata field names, so
    /organization/new must write them to the budget row and keep the datetime out of the org
    metadata JSON (a datetime there broke JSON serialization and 500'd the request)."""
    from datetime import datetime, timezone

    from litellm.proxy._types import LitellmUserRoles, NewOrganizationRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import new_organization
    from litellm.proxy.utils import PrismaClient

    expiry = datetime(2099, 1, 1, tzinfo=timezone.utc)
    prisma_client = MagicMock()
    prisma_client.jsonify_object = MagicMock(side_effect=lambda data: PrismaClient.jsonify_object(prisma_client, data))
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=MagicMock(budget_id="budget-1"))
    prisma_client.db.litellm_organizationtable.create = AsyncMock(return_value={"organization_id": "org-1"})
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True, raising=False)

    response = await new_organization(
        data=NewOrganizationRequest(
            organization_alias="org",
            max_budget=10,
            temp_budget_increase=5,
            temp_budget_expiry=expiry,
        ),
        user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert response == {"organization_id": "org-1"}
    budget_write = prisma_client.db.litellm_budgettable.create.await_args.kwargs["data"]
    assert (budget_write["max_budget"], budget_write["temp_budget_increase"], budget_write["temp_budget_expiry"]) == (
        10,
        5,
        expiry,
    )
    org_write = prisma_client.db.litellm_organizationtable.create.await_args.kwargs["data"]
    assert org_write["budget_id"] == "budget-1"
    assert json.loads(org_write.get("metadata", "{}")) == {}


@pytest.mark.asyncio
async def test_new_organization_keeps_per_model_limits_in_org_metadata_not_the_budget_row(monkeypatch):
    """The rate limiter reads an organization's model_tpm_limit / model_rpm_limit from the org metadata.
    Budgets gained columns of the same name for customers, so /organization/new must still write the maps
    to metadata and leave them off the budget row."""
    from litellm.proxy._types import LitellmUserRoles, NewOrganizationRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import new_organization
    from litellm.proxy.utils import PrismaClient

    prisma_client: Final = MagicMock()
    prisma_client.jsonify_object = MagicMock(side_effect=lambda data: PrismaClient.jsonify_object(prisma_client, data))
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=MagicMock(budget_id="budget-1"))
    prisma_client.db.litellm_organizationtable.create = AsyncMock(return_value={"organization_id": "org-1"})
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True, raising=False)

    response: Final = await new_organization(
        data=NewOrganizationRequest(
            organization_alias="org",
            model_tpm_limit={"gpt-4o": 400000},
            model_rpm_limit={"gpt-4o": 200},
        ),
        user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert response == {"organization_id": "org-1"}
    budget_write: Final = prisma_client.db.litellm_budgettable.create.await_args.kwargs["data"]
    assert "model_tpm_limit" not in budget_write and "model_rpm_limit" not in budget_write, budget_write
    org_write: Final = prisma_client.db.litellm_organizationtable.create.await_args.kwargs["data"]
    assert json.loads(org_write["metadata"]) == {
        "model_tpm_limit": {"gpt-4o": 400000},
        "model_rpm_limit": {"gpt-4o": 200},
    }, org_write


def test_v2_update_organization_is_in_openapi_schema():
    """PATCH /v2/organization/{organization_id} is documented in the generated OpenAPI spec."""
    from fastapi import FastAPI

    from litellm.proxy.management_endpoints.organization_endpoints import router

    app = FastAPI()
    app.include_router(router)

    v2_path = app.openapi()["paths"]["/v2/organization/{organization_id}"]
    assert v2_path["patch"]["tags"] == ["organization management"]
    assert "OrganizationUpdateRequestV2" in json.dumps(v2_path["patch"]["requestBody"])


def _organization_route_targets() -> list[tuple[str, str]]:
    from fastapi.routing import APIRoute

    from litellm.proxy.management_endpoints.organization_endpoints import router

    return [
        (method, route.path.replace("{organization_id}", "org-under-test"))
        for route in router.routes
        if isinstance(route, APIRoute)
        for method in sorted(route.methods - {"HEAD", "OPTIONS"})
    ]


_ORGANIZATION_ROUTE_REQUESTS: Final[Mapping[tuple[str, str], Mapping[str, object]]] = MappingProxyType(
    {
        ("POST", "/organization/new"): {"json": {"organization_alias": "org-under-test"}},
        ("DELETE", "/organization/delete"): {"json": {"organization_ids": ["org-under-test"]}},
        ("GET", "/organization/info"): {"params": {"organization_id": "org-under-test"}},
        ("POST", "/organization/info"): {"json": {"organizations": ["org-under-test"]}},
        ("POST", "/organization/member_add"): {
            "json": {"organization_id": "org-under-test", "member": {"user_id": "user-1", "role": "internal_user"}}
        },
        ("PATCH", "/organization/member_update"): {"json": {"organization_id": "org-under-test", "user_id": "user-1"}},
        ("DELETE", "/organization/member_delete"): {"json": {"organization_id": "org-under-test", "user_id": "user-1"}},
    }
)


def _organization_request(method: str, path: str) -> Mapping[str, object]:
    return _ORGANIZATION_ROUTE_REQUESTS.get((method, path), {"json": {}})


def _organization_test_client() -> TestClient:
    from fastapi import FastAPI

    from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.management_endpoints.organization_endpoints import router
    from litellm.proxy.proxy_server import openai_exception_handler

    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ProxyException, openai_exception_handler)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="sk-test", user_role=LitellmUserRoles.PROXY_ADMIN
    )
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(("method", "path"), _organization_route_targets())
def test_organization_routes_are_blocked_without_enterprise_license(monkeypatch, method, path):
    """Every /organization route is enterprise-only, even for a proxy admin sending a valid request."""
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "premium_user", False, raising=False)
    monkeypatch.setattr(proxy_server, "prisma_client", None, raising=False)

    response = _organization_test_client().request(method, path, **_organization_request(method, path))

    assert response.status_code == 403
    assert "Organizations" in response.json()["detail"]["error"]


@pytest.mark.parametrize(("method", "path"), _organization_route_targets())
def test_organization_routes_reach_their_handler_with_enterprise_license(monkeypatch, method, path):
    """The same request a license refuses above now reaches the handler, which is the code reporting the missing database."""
    from litellm.proxy import proxy_server
    from litellm.proxy._types import CommonProxyErrors

    monkeypatch.setattr(proxy_server, "premium_user", True, raising=False)
    monkeypatch.setattr(proxy_server, "prisma_client", None, raising=False)

    response = _organization_test_client().request(method, path, **_organization_request(method, path))

    assert response.status_code == 500
    assert any(
        message in response.text for message in (CommonProxyErrors.db_not_connected_error.value, "No db connected")
    )


@pytest.mark.asyncio
async def test_delete_organization_evicts_the_cache_of_the_keys_it_deletes(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    """/organization/delete bulk-deletes the org's keys without going through /key/delete, so the
    key objects and the jwt_key_mapping entries (issuer-scoped ones included) pointing at them
    must be evicted here, or a deleted key keeps authenticating and a JWT identity keeps resolving
    a token hash that no longer exists until the TTLs expire. The FK cascade drops the mapping
    rows with the key rows, so the cache keys have to be read before the delete (LIT-5387)."""
    from litellm.proxy._types import DeleteOrganizationRequest, LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.organization_endpoints import delete_organization
    from litellm.redis.stores.auth_cache import AuthObject

    doomed_cache_keys: Final = (
        AuthObject.virtual_key("hashed-org-key"),
        AuthObject.jwt_key_mapping("sub", "svc-account", None),
        AuthObject.jwt_key_mapping("sub", "svc-account", "https://issuer.example"),
    )
    kept_cache_keys: Final = (
        AuthObject.virtual_key("hashed-other-key"),
        AuthObject.jwt_key_mapping("sub", "other-account", None),
    )
    kept_row: Final = JWTMappingRow("hashed-other-key", "sub", "other-account")
    jwt_table: Final = CascadingJWTMappingTable(
        rust_auth_stores.jwt_key_mapping,
        [
            JWTMappingRow("hashed-org-key", "sub", "svc-account"),
            JWTMappingRow("hashed-org-key", "sub", "svc-account", "https://issuer.example"),
            kept_row,
        ],
    )
    cache: Final = UserApiKeyCache()
    for cache_key in (*doomed_cache_keys, *kept_cache_keys):
        cache.set_cache(key=cache_key, value={"retained": True})

    prisma_client: Final = AsyncMock()
    prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(
        return_value=[SimpleNamespace(token="hashed-org-key")]
    )

    async def cascading_delete_many(where):
        jwt_table.cascade(("hashed-org-key",))
        return 1

    prisma_client.db.litellm_verificationtoken.delete_many = AsyncMock(side_effect=cascading_delete_many)
    prisma_client.db.litellm_jwtkeymapping = jwt_table
    prisma_client.db.litellm_organizationtable.delete = AsyncMock(return_value=MagicMock())

    @asynccontextmanager
    async def transaction():
        yield prisma_client.db

    prisma_client.tx = transaction

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True, raising=False)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", None)

    await delete_organization(
        data=DeleteOrganizationRequest(organization_ids=["org-doomed"]),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert all(cache.get_cache(key=cache_key) is None for cache_key in doomed_cache_keys)
    assert all(cache.get_cache(key=cache_key) == {"retained": True} for cache_key in kept_cache_keys)
    assert jwt_table.rows == (kept_row,)


@pytest.mark.asyncio
async def test_delete_organization_drops_the_committed_spend_of_the_org_and_its_teams(monkeypatch):
    from litellm.proxy._types import DeleteOrganizationRequest, LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.organization_endpoints import delete_organization
    from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

    spend: Final = FakeSpendCounters(
        redis=None,
        memory={
            "spend:committed:org:org-doomed": 7.0,
            "spend:committed:team:team-in-org": 5.0,
            "spend:committed:org:org-kept": 3.0,
            "spend:committed:team:team-elsewhere": 2.0,
        },
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", spend.store())
    prisma_client: Final = AsyncMock()
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(
        return_value=[SimpleNamespace(team_id="team-in-org", organization_id="org-doomed")]
    )
    prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_jwtkeymapping.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_organizationtable.delete = AsyncMock(return_value=MagicMock())

    @asynccontextmanager
    async def transaction():
        yield prisma_client.db

    prisma_client.tx = transaction
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True, raising=False)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", None)

    await delete_organization(
        data=DeleteOrganizationRequest(organization_ids=["org-doomed"]),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert spend.memory == {"spend:committed:org:org-kept": 3.0, "spend:committed:team:team-elsewhere": 2.0}


@pytest.mark.asyncio
async def test_delete_organization_hides_the_credentials_of_teams_in_its_response(monkeypatch):
    from litellm.proxy._types import (
        DeleteOrganizationRequest,
        LiteLLM_OrganizationTableWithMembers,
        LiteLLM_TeamTable,
        LitellmUserRoles,
        UserAPIKeyAuth,
    )
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.organization_endpoints import delete_organization
    from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    deleted_row: Final = LiteLLM_OrganizationTableWithMembers(
        organization_id="org-doomed",
        budget_id="budget-1",
        models=[],
        created_by="admin",
        updated_by="admin",
        created_at=now,
        updated_at=now,
        teams=[
            LiteLLM_TeamTable(
                team_id="team-joined-mid-delete",
                metadata={"secret_manager_settings": {"aws_secret_access_key": "stored-secret"}},
            )
        ],
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", FakeSpendCounters(redis=None).store())
    prisma_client: Final = AsyncMock()
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_jwtkeymapping.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_organizationtable.delete = AsyncMock(return_value=deleted_row)

    @asynccontextmanager
    async def transaction():
        yield prisma_client.db

    prisma_client.tx = transaction
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", None)

    deleted: Final = await delete_organization(
        data=DeleteOrganizationRequest(organization_ids=["org-doomed"]),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert [[team.metadata for team in organization.teams] for organization in deleted] == [
        [{"secret_manager_settings": {"aws_secret_access_key": "***REDACTED***"}}]
    ]


@pytest.mark.asyncio
async def test_delete_organization_is_refused_while_one_of_its_teams_holds_a_ptu_share(monkeypatch):
    """Deleting an organization deletes its teams, so a team still holding a PTU share stops it the
    way /team/delete does, before any team, member, key, or the organization itself is removed."""
    from litellm import Router
    from litellm.proxy._types import DeleteOrganizationRequest, LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import delete_organization

    shared_router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4.1-ptu",
                "litellm_params": {"model": "azure/gpt-4.1", "api_key": "sk-azure", "api_base": "https://x"},
                "model_info": {
                    "id": "shared-ptu",
                    "ptu_count": 50,
                    "cost_per_ptu_per_hour": 1.0,
                    "ptu_effective_from": "2026-01-01T00:00:00Z",
                    "ptu_shares": {"team-in-org": 30, "team-elsewhere": 20},
                },
            }
        ]
    )
    prisma_client: Final = AsyncMock()
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[SimpleNamespace(team_id="team-in-org")])
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True, raising=False)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", shared_router)

    with pytest.raises(HTTPException) as refused:
        await delete_organization(
            data=DeleteOrganizationRequest(organization_ids=["org-with-a-share"]),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert refused.value.status_code == 400
    assert "team-in-org" in str(refused.value.detail) and "shared-ptu" in str(refused.value.detail)
    prisma_client.db.litellm_teamtable.delete_many.assert_not_called()
    prisma_client.db.litellm_verificationtoken.delete_many.assert_not_called()
    prisma_client.db.litellm_organizationtable.delete.assert_not_called()


@pytest.mark.asyncio
async def test_organization_member_add_reports_an_unknown_org_as_a_request_error_not_an_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Request

    from litellm.proxy._types import (
        LitellmUserRoles,
        OrganizationMemberAddRequest,
        OrgMember,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.management_endpoints.organization_endpoints import organization_member_add

    mock_prisma_client: Final = MagicMock()
    mock_prisma_client.db.litellm_organizationtable.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    with pytest.raises(ProxyException) as exc_info:
        await organization_member_add(
            data=OrganizationMemberAddRequest(
                organization_id="no-such-org",
                member=OrgMember(role="internal_user", user_id="someone"),
            ),
            http_request=MagicMock(spec=Request),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin-1", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert (exc_info.value.code, exc_info.value.type) == ("404", "invalid_request_error")
    assert "Authentication Error" not in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_duration", ["30d", None])
async def test_new_organization_schedules_budget_reset_from_duration(monkeypatch, budget_duration):
    """/organization/new with an inline budget_duration must write budget_reset_at on the auto-created
    budget row, the way team create and /budget/new do, or the org budget never resets and the UI
    cannot show the current budget period."""
    from datetime import datetime

    from litellm.proxy._types import LitellmUserRoles, NewOrganizationRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import new_organization
    from litellm.proxy.utils import PrismaClient

    prisma_client = MagicMock()
    prisma_client.jsonify_object = MagicMock(side_effect=lambda data: PrismaClient.jsonify_object(prisma_client, data))
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=MagicMock(budget_id="budget-1"))
    prisma_client.db.litellm_organizationtable.create = AsyncMock(return_value={"organization_id": "org-1"})
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True, raising=False)

    await new_organization(
        data=NewOrganizationRequest(organization_alias="org", max_budget=100, budget_duration=budget_duration),
        user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    budget_write = prisma_client.db.litellm_budgettable.create.await_args.kwargs["data"]
    if budget_duration is None:
        assert "budget_reset_at" not in budget_write, budget_write
        return
    reset_at = budget_write["budget_reset_at"]
    assert isinstance(reset_at, datetime) and reset_at.tzinfo is not None, budget_write
    assert budget_write["budget_duration"] == budget_duration


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_duration", ["", "abc", "-1d"])
async def test_new_organization_rejects_unusable_budget_duration(monkeypatch, budget_duration):
    """/organization/new must reject a budget_duration the parser can't use with a 400, the way team, key,
    and user create do, or the budget row is stored with it and the reset job zeroes its spend every midnight."""
    from litellm.proxy._types import LitellmUserRoles, NewOrganizationRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import new_organization
    from litellm.proxy.utils import PrismaClient

    prisma_client: Final = MagicMock()
    prisma_client.jsonify_object = MagicMock(side_effect=lambda data: PrismaClient.jsonify_object(prisma_client, data))
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_budgettable.create = AsyncMock(return_value=MagicMock(budget_id="budget-1"))
    prisma_client.db.litellm_organizationtable.create = AsyncMock(return_value={"organization_id": "org-1"})
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True, raising=False)

    with pytest.raises(HTTPException) as exc_info:
        await new_organization(
            data=NewOrganizationRequest(organization_alias="org", max_budget=100, budget_duration=budget_duration),
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
        )

    assert exc_info.value.status_code == 400
    assert "budget_duration" in str(exc_info.value.detail)
    prisma_client.db.litellm_budgettable.create.assert_not_awaited()
    prisma_client.db.litellm_organizationtable.create.assert_not_awaited()


def test_organization_info_response_keeps_budget_reset_at():
    """/organization/info must return the budget row's budget_reset_at so the dashboard can show
    which budget period the org's spend covers."""
    from datetime import datetime, timezone

    from litellm.proxy._types import LiteLLM_OrganizationTableWithMembers

    reset_at = datetime(2026, 11, 1, tzinfo=timezone.utc)
    created_at = datetime(2026, 10, 1, tzinfo=timezone.utc)
    response = LiteLLM_OrganizationTableWithMembers(
        organization_id="org-1",
        organization_alias="org",
        budget_id="budget-1",
        models=[],
        created_by="admin",
        updated_by="admin",
        created_at=created_at,
        updated_at=created_at,
        litellm_budget_table={
            "budget_id": "budget-1",
            "max_budget": 100.0,
            "budget_duration": "30d",
            "budget_reset_at": reset_at,
            "created_at": created_at,
        },
    )

    assert response.model_dump()["litellm_budget_table"]["budget_reset_at"] == reset_at


class _Row(SimpleNamespace):
    def model_dump(self) -> dict[str, object]:
        return dict(vars(self))


class _TeamRows:
    def __init__(self, rows: Sequence[Mapping[str, object]]) -> None:
        self.rows: dict[str, dict[str, object]] = {str(row["team_id"]): dict(row) for row in rows}

    async def find_many(self, where: Mapping[str, object]) -> list[_Row]:
        return [_Row(**row) for row in self.rows.values() if row["organization_id"] == where["organization_id"]]

    async def find_unique(self, where: Mapping[str, str]) -> _Row | None:
        row: Final = self.rows.get(where["team_id"])
        return None if row is None else _Row(**row)

    async def update(self, where: Mapping[str, str], data: Mapping[str, str]) -> _Row:
        self.rows[where["team_id"]]["members_with_roles"] = json.loads(data["members_with_roles"])
        return _Row(**self.rows[where["team_id"]])


class _UserRows:
    def __init__(self, rows: Sequence[Mapping[str, object]]) -> None:
        self.rows: dict[str, dict[str, object]] = {str(row["user_id"]): dict(row) for row in rows}

    async def find_many(self, where: Mapping[str, Mapping[str, Sequence[str]]]) -> list[_Row]:
        if "user_email" in where:
            return [_Row(**row) for row in self.rows.values() if row["user_email"] == where["user_email"]]
        return [_Row(**row) for user_id, row in self.rows.items() if user_id in where["user_id"]["in"]]

    async def find_unique(self, where: Mapping[str, str]) -> _Row | None:
        row: Final = self.rows.get(where["user_id"])
        return _Row(**row) if row is not None else None

    async def update(self, where: Mapping[str, str], data: Mapping[str, Mapping[str, Sequence[str]]]) -> _Row:
        self.rows[where["user_id"]]["teams"] = list(data["teams"]["set"])
        return _Row(**self.rows[where["user_id"]])


class _TeamMembershipRows:
    def __init__(self, rows: Sequence[tuple[str, str]]) -> None:
        self.rows: set[tuple[str, str]] = set(rows)

    async def delete_many(self, where: Mapping[str, str]) -> int:
        doomed: Final = {(where["team_id"], where["user_id"])} & self.rows
        self.rows -= doomed
        return len(doomed)


class _KeyRows:
    def __init__(self, rows: Sequence["LiteLLM_VerificationToken"]) -> None:
        self.rows: dict[str, LiteLLM_VerificationToken] = {key.token: key for key in rows}

    def _matching(self, where: Mapping[str, object]) -> list["LiteLLM_VerificationToken"]:
        user_filter: Final = cast(Mapping[str, Sequence[str]], where["user_id"])
        return [
            key for key in self.rows.values() if key.user_id in user_filter["in"] and key.team_id == where["team_id"]
        ]

    async def find_many(self, where: Mapping[str, object]) -> list["LiteLLM_VerificationToken"]:
        return self._matching(where)

    async def delete_many(self, where: Mapping[str, object]) -> int:
        doomed: Final = self._matching(where)
        for key in doomed:
            del self.rows[key.token]
        return len(doomed)


class _AppendOnlyRows:
    def __init__(self) -> None:
        self.records: list[Mapping[str, object]] = []

    async def create_many(self, data: Sequence[Mapping[str, object]]) -> int:
        self.records.extend(data)
        return len(data)


class _OrgMembershipRows:
    def __init__(self, rows: Sequence[tuple[str, str]]) -> None:
        self.rows: set[tuple[str, str]] = set(rows)

    async def delete(self, where: Mapping[str, Mapping[str, str]]) -> _Row | None:
        member: Final = (
            where["user_id_organization_id"]["user_id"],
            where["user_id_organization_id"]["organization_id"],
        )
        if member not in self.rows:
            return None
        self.rows.remove(member)
        return _Row(user_id=member[0], organization_id=member[1])


class _OrgMemberDeleteTx:
    def __init__(self, db: SimpleNamespace, locked_rosters: Mapping[str, Sequence[object] | None]) -> None:
        self._db = db
        self._locked_rosters = locked_rosters

    def __getattr__(self, table_name: str) -> object:
        return getattr(self._db, table_name)

    async def query_raw(self, sql: str, team_id: str) -> list[Mapping[str, object]]:
        from litellm.proxy.management_endpoints.team_endpoints import TEAM_ADVISORY_LOCK_SQL

        if sql == TEAM_ADVISORY_LOCK_SQL:
            return []
        if team_id in self._locked_rosters:
            roster: Final = self._locked_rosters[team_id]
            return [] if roster is None else [{"members_with_roles": roster}]
        team: Final = self._db.litellm_teamtable.rows.get(team_id)
        return [] if team is None else [{"members_with_roles": team["members_with_roles"]}]


class _OrgMemberDeletePrisma:
    def __init__(
        self,
        *,
        teams: Sequence[Mapping[str, object]],
        users: Sequence[Mapping[str, object]],
        team_memberships: Sequence[tuple[str, str]],
        keys: Sequence["LiteLLM_VerificationToken"],
        org_memberships: Sequence[tuple[str, str]],
    ) -> None:
        self.db = SimpleNamespace(
            litellm_teamtable=_TeamRows(teams),
            litellm_usertable=_UserRows(users),
            litellm_teammembership=_TeamMembershipRows(team_memberships),
            litellm_verificationtoken=_KeyRows(keys),
            litellm_deletedverificationtoken=_AppendOnlyRows(),
            litellm_auditlog=_AppendOnlyRows(),
            litellm_organizationmembership=_OrgMembershipRows(org_memberships),
        )
        self.writer_db = self.db
        self.locked_rosters: dict[str, Sequence[object] | None] = {}

    def lag_replica(self, teams: Sequence[Mapping[str, object]], users: Sequence[Mapping[str, object]]) -> None:
        self.db = SimpleNamespace(
            **{**vars(self.writer_db), "litellm_teamtable": _TeamRows(teams), "litellm_usertable": _UserRows(users)}
        )

    @asynccontextmanager
    async def tx(self, timeout: object = None) -> AsyncIterator[_OrgMemberDeleteTx]:
        yield _OrgMemberDeleteTx(self.writer_db, self.locked_rosters)


@pytest.mark.asyncio
async def test_organization_member_delete_removes_the_user_from_every_team_of_that_organization(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    from litellm.proxy._types import (
        LiteLLM_VerificationToken,
        LitellmUserRoles,
        OrganizationMemberDeleteRequest,
        UserAPIKeyAuth,
    )
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.organization_endpoints import organization_member_delete
    from litellm.redis.stores.auth_cache import AuthObject

    lead: Final = {"user_id": "lead", "user_email": None, "role": "admin"}
    dev: Final = {"user_id": "dev", "user_email": None, "role": "admin"}
    org_team_key: Final = LiteLLM_VerificationToken(token="hash-org-team-key", user_id="dev", team_id="team-eng")
    stale_team_key: Final = LiteLLM_VerificationToken(token="hash-stale-team-key", user_id="dev", team_id="team-eng-2")
    other_org_team_key: Final = LiteLLM_VerificationToken(
        token="hash-other-team-key", user_id="dev", team_id="team-ext"
    )
    personal_key: Final = LiteLLM_VerificationToken(token="hash-personal-key", user_id="dev", team_id=None)
    prisma: Final = _OrgMemberDeletePrisma(
        teams=(
            {"team_id": "team-eng", "organization_id": "org-eng", "members_with_roles": [lead, dev]},
            {"team_id": "team-eng-2", "organization_id": "org-eng", "members_with_roles": [lead]},
            {"team_id": "team-ext", "organization_id": "org-ext", "members_with_roles": [dev]},
        ),
        users=(
            {"user_id": "dev", "user_email": "dev@example.com", "teams": ["team-eng-2", "team-ext"]},
            {"user_id": "lead", "user_email": "lead@example.com", "teams": ["team-eng", "team-eng-2"]},
        ),
        team_memberships=(
            ("team-eng", "dev"),
            ("team-eng", "lead"),
            ("team-eng-2", "lead"),
            ("team-eng-2", "dev"),
            ("team-ext", "dev"),
        ),
        keys=(org_team_key, stale_team_key, other_org_team_key, personal_key),
        org_memberships=(("dev", "org-eng"), ("lead", "org-eng"), ("dev", "org-ext")),
    )
    prisma.lag_replica(
        teams=(
            {"team_id": "team-eng", "organization_id": "org-eng", "members_with_roles": [lead]},
            {"team_id": "team-eng-2", "organization_id": "org-eng", "members_with_roles": [lead]},
        ),
        users=({"user_id": "dev", "user_email": "dev@example.com", "teams": ["team-ext"]},),
    )
    cache: Final = UserApiKeyCache()
    for cache_key in (
        AuthObject.team("team-eng"),
        AuthObject.team("team-ext"),
        AuthObject.virtual_key(org_team_key.token),
        AuthObject.virtual_key(personal_key.token),
    ):
        cache.set_cache(key=cache_key, value={"cached": True})
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", None)

    removed: Final = await organization_member_delete(
        data=OrganizationMemberDeleteRequest(organization_id="org-eng", user_id="dev"),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-admin", user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )

    assert (removed.user_id, removed.organization_id) == ("dev", "org-eng")
    assert prisma.writer_db.litellm_organizationmembership.rows == {("lead", "org-eng"), ("dev", "org-ext")}
    assert prisma.writer_db.litellm_teamtable.rows["team-eng"]["members_with_roles"] == [lead]
    assert prisma.writer_db.litellm_teamtable.rows["team-eng-2"]["members_with_roles"] == [lead]
    assert prisma.writer_db.litellm_teamtable.rows["team-ext"]["members_with_roles"] == [dev]
    assert prisma.writer_db.litellm_usertable.rows["dev"]["teams"] == ["team-ext"]
    assert prisma.writer_db.litellm_usertable.rows["lead"]["teams"] == ["team-eng", "team-eng-2"]
    assert prisma.writer_db.litellm_teammembership.rows == {
        ("team-eng", "lead"),
        ("team-eng-2", "lead"),
        ("team-ext", "dev"),
    }
    assert set(prisma.writer_db.litellm_verificationtoken.rows) == {other_org_team_key.token, personal_key.token}
    assert {record["token"] for record in prisma.writer_db.litellm_deletedverificationtoken.records} == {
        org_team_key.token,
        stale_team_key.token,
    }
    assert cache.get_cache(key=AuthObject.team("team-eng")) is None
    assert cache.get_cache(key=AuthObject.virtual_key(org_team_key.token)) is None
    assert cache.get_cache(key=AuthObject.team("team-ext")) == {"cached": True}
    assert cache.get_cache(key=AuthObject.virtual_key(personal_key.token)) == {"cached": True}


def _org_with_a_team_whose_roster_changes_under_the_lock(
    locked_roster: Sequence[object] | None,
) -> tuple[_OrgMemberDeletePrisma, Mapping[str, object]]:
    lead: Final = {"user_id": "lead", "user_email": None, "role": "admin"}
    dev: Final = {"user_id": "dev", "user_email": None, "role": "user"}
    prisma: Final = _OrgMemberDeletePrisma(
        teams=(
            {"team_id": "team-eng", "organization_id": "org-eng", "members_with_roles": [lead, dev]},
            {"team_id": "team-raced", "organization_id": "org-eng", "members_with_roles": [lead, dev]},
        ),
        users=({"user_id": "dev", "user_email": "dev@example.com", "teams": ["team-eng"]},),
        team_memberships=(("team-eng", "dev"),),
        keys=(),
        org_memberships=(("dev", "org-eng"),),
    )
    prisma.locked_rosters["team-raced"] = locked_roster
    return prisma, lead


async def _remove_dev_from_org_eng(monkeypatch, prisma: _OrgMemberDeletePrisma) -> object:
    from litellm.proxy._types import LitellmUserRoles, OrganizationMemberDeleteRequest, UserAPIKeyAuth
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.organization_endpoints import organization_member_delete

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", None)
    return await organization_member_delete(
        data=OrganizationMemberDeleteRequest(organization_id="org-eng", user_id="dev"),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-admin", user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN),
    )


@pytest.mark.asyncio
async def test_organization_member_delete_finishes_when_a_team_already_lost_the_user(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    prisma, lead = _org_with_a_team_whose_roster_changes_under_the_lock([{"user_id": "lead", "role": "admin"}])

    await _remove_dev_from_org_eng(monkeypatch, prisma)

    assert prisma.writer_db.litellm_organizationmembership.rows == set()
    assert prisma.writer_db.litellm_teamtable.rows["team-eng"]["members_with_roles"] == [lead]
    assert prisma.writer_db.litellm_usertable.rows["dev"]["teams"] == []


@pytest.mark.asyncio
async def test_organization_member_delete_keeps_the_membership_when_a_team_step_fails_otherwise(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    from fastapi import HTTPException

    prisma, _ = _org_with_a_team_whose_roster_changes_under_the_lock(None)

    with pytest.raises(HTTPException) as raised:
        await _remove_dev_from_org_eng(monkeypatch, prisma)

    assert raised.value.detail == {"error": "Team id=team-raced does not exist in db"}
    assert prisma.writer_db.litellm_organizationmembership.rows == {("dev", "org-eng")}


@pytest.mark.asyncio
async def test_organization_member_delete_by_unknown_email_touches_nothing(
    monkeypatch, rust_auth_stores: RustAuthStores
):
    from fastapi import HTTPException

    from litellm.proxy._types import LitellmUserRoles, OrganizationMemberDeleteRequest, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import organization_member_delete

    prisma, _ = _org_with_a_team_whose_roster_changes_under_the_lock([{"user_id": "lead", "role": "admin"}])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)

    with pytest.raises(HTTPException) as raised:
        await organization_member_delete(
            data=OrganizationMemberDeleteRequest(organization_id="org-eng", user_email="nobody@example.com"),
            user_api_key_dict=UserAPIKeyAuth(
                api_key="sk-admin", user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN
            ),
        )

    assert raised.value.status_code == 400
    assert prisma.writer_db.litellm_organizationmembership.rows == {("dev", "org-eng")}
    assert prisma.writer_db.litellm_usertable.rows["dev"]["teams"] == ["team-eng"]


async def _run_legacy_budget_reassignment(
    monkeypatch: pytest.MonkeyPatch,
    *,
    body: dict[str, object],
    user_role: str,
    budget_exists: bool = True,
    saved_permissions: list[dict[str, object]] | None = None,
) -> AsyncMock:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.management_endpoints import organization_endpoints
    from litellm.proxy.management_endpoints.organization_endpoints import update_organization
    from litellm.proxy.utils import jsonify_object

    mock_prisma_client: Final = AsyncMock()
    mock_prisma_client.jsonify_object = jsonify_object
    existing_org: Final = MagicMock()
    existing_org.budget_id = "budget-old"
    existing_org.metadata = {}
    mock_prisma_client.db.litellm_organizationtable.find_unique = AsyncMock(return_value=existing_org)
    mock_prisma_client.db.litellm_organizationtable.update = AsyncMock(return_value=MagicMock())
    mock_prisma_client.db.litellm_budgettable.update = AsyncMock()
    mock_prisma_client.writer_db = MagicMock()
    mock_prisma_client.writer_db.litellm_budgettable.find_unique = AsyncMock(
        return_value=MagicMock(model_dump=lambda: {"budget_id": "budget-new"}) if budget_exists else None
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr(organization_endpoints, "verify_org_access", AsyncMock())

    async def save_object_permission(*, data_json: dict[str, object], **_: object) -> dict[str, object]:
        if saved_permissions is not None:
            saved_permissions.append(data_json)  # mutable-ok: records the write the endpoint makes for the test to read
        return data_json

    monkeypatch.setattr(organization_endpoints, "handle_update_object_permission", save_object_permission)

    request: Final = MagicMock()
    request.json = AsyncMock(return_value=body)
    await update_organization(request=request, user_api_key_dict=UserAPIKeyAuth(user_role=user_role, user_id="user-1"))
    return mock_prisma_client


@pytest.mark.asyncio
async def test_legacy_update_points_the_organization_at_a_different_existing_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LitellmUserRoles

    prisma: Final = await _run_legacy_budget_reassignment(
        monkeypatch,
        body={"organization_id": "org-1", "budget_id": "budget-new"},
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    assert prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]["budget_id"] == "budget-new"
    prisma.db.litellm_budgettable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_update_keeps_the_organization_budget_when_the_same_budget_id_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LitellmUserRoles

    prisma: Final = await _run_legacy_budget_reassignment(
        monkeypatch,
        body={"organization_id": "org-1", "budget_id": "budget-old", "organization_alias": "renamed"},
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    assert "budget_id" not in prisma.db.litellm_organizationtable.update.await_args.kwargs["data"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_role", "budget_exists", "status_code"),
    [("org_admin", True, 403), ("proxy_admin", False, 400)],
)
async def test_legacy_update_refuses_a_budget_reassignment_it_cannot_honor_and_saves_nothing(
    monkeypatch: pytest.MonkeyPatch, user_role: str, budget_exists: bool, status_code: int
) -> None:
    saved_permissions: Final[list[dict[str, object]]] = []

    with pytest.raises(HTTPException) as exc:
        await _run_legacy_budget_reassignment(
            monkeypatch,
            body={
                "organization_id": "org-1",
                "budget_id": "budget-new",
                "object_permission": {"vector_stores": ["store-1"]},
            },
            user_role=user_role,
            budget_exists=budget_exists,
            saved_permissions=saved_permissions,
        )

    assert (exc.value.status_code, saved_permissions) == (status_code, [])


def _org_with_a_global_admin_member(target_role: str, *, is_member: bool) -> _OrgMemberDeletePrisma:
    admin_member: Final = {"user_id": "global-admin", "user_email": None, "role": "user"}
    return _OrgMemberDeletePrisma(
        teams=(
            {
                "team_id": "team-eng",
                "organization_id": "org-eng",
                "members_with_roles": [admin_member] if is_member else [],
            },
        ),
        users=(
            {
                "user_id": "global-admin",
                "user_email": "global-admin@example.com",
                "user_role": target_role,
                "teams": ["team-eng", "team-ext"] if is_member else ["team-ext"],
            },
        ),
        team_memberships=(("team-eng", "global-admin"),) if is_member else (),
        keys=(),
        org_memberships=(("global-admin", "org-eng"), ("global-admin", "org-ext")) if is_member else (),
    )


def _caller_of_org_eng(rust_auth_stores: RustAuthStores, caller_role: str) -> "UserAPIKeyAuth":
    from litellm.proxy._types import UserAPIKeyAuth

    global_role: Final = "internal_user" if caller_role == "org_admin" else caller_role
    rust_auth_stores.user.rows["caller"] = {
        "user_id": "caller",
        "user_role": global_role,
        "organization_memberships": [
            {
                "user_id": "caller",
                "organization_id": "org-eng",
                "user_role": "org_admin",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
            },
        ],
    }
    return UserAPIKeyAuth(user_id="caller", user_role=global_role)


async def _remove_global_admin_from_org_eng(
    monkeypatch: pytest.MonkeyPatch, prisma: _OrgMemberDeletePrisma, caller: "UserAPIKeyAuth"
) -> object:
    from litellm.proxy._types import OrganizationMemberDeleteRequest
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.management_endpoints.organization_endpoints import organization_member_delete

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", None)
    return await organization_member_delete(
        data=OrganizationMemberDeleteRequest(organization_id="org-eng", user_id="global-admin"),
        user_api_key_dict=caller,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("target_role", ["proxy_admin", "proxy_admin_viewer"])
@pytest.mark.parametrize("caller_role", ["org_admin", "proxy_admin"])
async def test_organization_member_delete_removes_only_the_org_membership_of_a_global_admin(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, target_role: str, caller_role: str
) -> None:
    prisma: Final = _org_with_a_global_admin_member(target_role, is_member=True)

    removed: Final = await _remove_global_admin_from_org_eng(
        monkeypatch, prisma, _caller_of_org_eng(rust_auth_stores, caller_role)
    )

    assert (removed.user_id, removed.organization_id) == ("global-admin", "org-eng")
    assert prisma.writer_db.litellm_organizationmembership.rows == {("global-admin", "org-ext")}
    assert prisma.writer_db.litellm_teamtable.rows["team-eng"]["members_with_roles"] == []
    assert prisma.writer_db.litellm_teammembership.rows == set()
    assert prisma.writer_db.litellm_usertable.rows == {
        "global-admin": {
            "user_id": "global-admin",
            "user_email": "global-admin@example.com",
            "user_role": target_role,
            "teams": ["team-ext"],
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_role", ["org_admin", "proxy_admin"])
async def test_organization_member_delete_of_a_non_member_returns_the_same_result_for_every_admin(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, caller_role: str
) -> None:
    prisma: Final = _org_with_a_global_admin_member("proxy_admin", is_member=False)

    removed: Final = await _remove_global_admin_from_org_eng(
        monkeypatch, prisma, _caller_of_org_eng(rust_auth_stores, caller_role)
    )

    assert removed is None
    assert prisma.writer_db.litellm_organizationmembership.rows == set()
    assert prisma.writer_db.litellm_usertable.rows["global-admin"]["user_role"] == "proxy_admin"


async def test_new_organization_writes_tool_permissions_as_one_json_string() -> None:
    """mcp_tool_permissions is keyed by server ids, which aren't GraphQL names, so it goes in as JSON text."""
    from litellm.proxy._types import LiteLLM_ObjectPermissionBase, NewOrganizationRequest
    from litellm.proxy.management_endpoints.organization_endpoints import _set_object_permission

    server_id: Final = "3e64b1c2-9f5a-4c1e-8a2b-7d0f9e6c5a41"
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_mcpservertable.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_objectpermissiontable.create = AsyncMock(return_value=MagicMock(object_permission_id="p1"))
    data: Final = NewOrganizationRequest(
        organization_alias="org",
        object_permission=LiteLLM_ObjectPermissionBase(mcp_tool_permissions={server_id: ["search"]}),
    )

    await _set_object_permission(data=data, prisma_client=prisma_client)

    written: Final = prisma_client.db.litellm_objectpermissiontable.create.await_args.kwargs["data"]
    assert isinstance(written["mcp_tool_permissions"], str)
    assert json.loads(written["mcp_tool_permissions"]) == {server_id: ["search"]}


@pytest.mark.asyncio
async def test_organization_info_hides_team_secret_manager_credentials(monkeypatch):
    from datetime import datetime, timezone

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import info_organization

    now: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    organization_row: Final = MagicMock()
    organization_row.model_dump.return_value = {
        "organization_id": "org-1",
        "budget_id": "budget-1",
        "models": [],
        "created_by": "admin",
        "updated_by": "admin",
        "created_at": now,
        "updated_at": now,
        "teams": [
            {
                "team_id": "team-1",
                "metadata": {
                    "secret_manager_settings": {
                        "aws_access_key_id": "stored-access-key-id",
                        "aws_region_name": "us-gov-west-1",
                    }
                },
            }
        ],
    }
    prisma: Final = AsyncMock()
    prisma.db.litellm_organizationtable.find_unique = AsyncMock(return_value=organization_row)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)

    organization: Final = await info_organization(
        organization_id="org-1",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
    )

    assert [team.metadata for team in organization.teams] == [
        {"secret_manager_settings": {"aws_access_key_id": "***REDACTED***", "aws_region_name": "us-gov-west-1"}}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("member_of", "org_id"), [((), None), (("org-other",), "org-1")])
async def test_list_organization_returns_nothing_outside_the_callers_organizations(monkeypatch, member_of, org_id):
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_endpoints.organization_endpoints import list_organization

    prisma: Final = AsyncMock()
    prisma.db.litellm_organizationmembership.find_many = AsyncMock(
        return_value=[SimpleNamespace(organization_id=organization_id) for organization_id in member_of]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma)

    organizations: Final = await list_organization(
        org_id=org_id,
        org_alias=None,
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="user-1"),
    )

    assert organizations == []
    prisma.db.litellm_organizationtable.find_many.assert_not_called()


class _OrgMemberTables:
    """Serves the tables behind the organization member endpoints from rows held in memory.

    Email is not a unique column, so a find_unique by email is refused the way Prisma refuses it. The read
    replica lags, so it has none of the users or memberships."""

    def __init__(self, users: tuple[LiteLLM_UserTable, ...]) -> None:
        self.users = users
        self.budgets: tuple[tuple[str | None, float | None], ...] = ()
        self.budget_authors: tuple[tuple[object, object], ...] = ()
        self.memberships: tuple[LiteLLM_OrganizationMembershipTable, ...] = ()
        self.db = SimpleNamespace(
            litellm_organizationtable=SimpleNamespace(find_unique=self._organization),
            litellm_usertable=SimpleNamespace(
                find_unique=AsyncMock(return_value=None), find_many=AsyncMock(return_value=[])
            ),
            litellm_organizationmembership=SimpleNamespace(
                create=self._create_membership, find_unique=AsyncMock(return_value=None)
            ),
        )
        self.writer_db = SimpleNamespace(
            query_raw=self._another_user_with_email,
            litellm_usertable=SimpleNamespace(find_unique=self._user_by_id, find_many=self._users_by_email),
            litellm_organizationmembership=SimpleNamespace(
                create=self._create_membership, find_unique=self._membership, find_many=self._memberships
            ),
        )

    async def _organization(self, where: dict[str, str]) -> SimpleNamespace:
        return SimpleNamespace(**where)

    async def _another_user_with_email(self, query: str, email: str, user_id: str) -> tuple[dict[str, str], ...]:
        for user in self.users:
            if user.user_id != user_id and (user.user_email or "").lower() == email.lower():
                return ({"user_id": user.user_id},)
        return ()

    async def _user_by_id(self, where: dict[str, str]) -> LiteLLM_UserTable | None:
        user_id: Final = where["user_id"]
        return next((user for user in self.users if user.user_id == user_id), None)

    async def _users_by_email(self, where: dict[str, dict[str, str]]) -> list[LiteLLM_UserTable]:
        condition: Final = where["user_email"]
        assert condition["mode"] == "insensitive"
        pattern: Final = "".join(
            {"_": ".", "%": ".*"}.get(token, re.escape(token[-1]))
            for token in re.findall(r"\\.|.", condition["equals"])
        )
        return [user for user in self.users if re.fullmatch(pattern, user.user_email or "", re.IGNORECASE)]

    async def _create_membership(
        self, data: dict[str, object], include: dict[str, bool] | None = None
    ) -> LiteLLM_OrganizationMembershipTable:
        if "litellm_budget_table" in data:
            return await self._create_membership_with_budget(cast(dict[str, dict[str, dict[str, object]]], data))
        key: Final = (data["user_id"], data["organization_id"])
        if key in {(row.user_id, row.organization_id) for row in self.memberships}:
            raise UniqueViolationError({}, message="Unique constraint failed")
        now: Final = datetime(2024, 1, 1, tzinfo=timezone.utc)
        membership: Final = LiteLLM_OrganizationMembershipTable(**data, created_at=now, updated_at=now)
        self.memberships = (*self.memberships, membership)
        return membership

    async def _create_membership_with_budget(
        self, data: dict[str, dict[str, dict[str, object]]]
    ) -> LiteLLM_OrganizationMembershipTable:
        """Every row or none, like the one transaction Prisma runs a nested write in"""
        staged: Final = copy(self)
        budget_id: Final = await staged._create_budget(data["litellm_budget_table"]["create"])
        new_user: Final = cast(dict[str, dict[str, object]], data["user"].get("connectOrCreate", {}))
        if new_user and await staged._user_by_id(cast(dict[str, str], new_user["where"])) is None:
            await staged.insert_data(new_user["create"], "user")
        user_id: Final = cast(str, (new_user.get("where") or data["user"]["connect"])["user_id"])
        saved: Final = await staged._create_membership(
            {
                "user_id": user_id,
                "organization_id": data["organization"]["connect"]["organization_id"],
                "user_role": cast(object, data["user_role"]),
                "budget_id": budget_id,
            }
        )
        self.users, self.budgets, self.memberships = staged.users, staged.budgets, staged.memberships
        self.budget_authors = staged.budget_authors
        return saved.model_copy(update={"user": await self._user_by_id({"user_id": user_id})})

    async def _memberships(self, where: dict[str, object]) -> list[LiteLLM_OrganizationMembershipTable]:
        wanted: Final = cast(dict[str, list[str]], where["user_id"])["in"]
        return [
            row for row in self.memberships if row.user_id in wanted and row.organization_id == where["organization_id"]
        ]

    async def join(self, *user_ids: str) -> None:
        for user_id in user_ids:
            await self._create_membership(
                {"user_id": user_id, "organization_id": "org-1", "user_role": "internal_user"}
            )

    async def _membership(
        self, where: dict[str, dict[str, str]], include: dict[str, bool] | None = None
    ) -> LiteLLM_OrganizationMembershipTable | None:
        key: Final = where["user_id_organization_id"]
        for row in self.memberships:
            if row.user_id == key["user_id"] and row.organization_id == key["organization_id"]:
                if include and include.get("user"):
                    return row.model_copy(update={"user": await self._user_by_id({"user_id": row.user_id})})
                return row
        return None

    async def insert_data(self, data: dict[str, object], table_name: str) -> LiteLLM_UserTable:
        user: Final = LiteLLM_UserTable.model_validate(data)
        self.users = (*self.users, user)
        return user

    async def _create_budget(self, data: dict[str, object]) -> str:
        budget_id: Final = str(data.get("budget_id", f"budget-{len(self.budgets) + 1}"))
        self.budgets = (*self.budgets, (budget_id, cast(float, data["max_budget"])))
        self.budget_authors = (*self.budget_authors, (data["created_by"], data["updated_by"]))
        return budget_id


async def _add_org_members(
    monkeypatch: pytest.MonkeyPatch,
    tables: _OrgMemberTables,
    caller_role: LitellmUserRoles = LitellmUserRoles.PROXY_ADMIN,
    **request: object,
) -> OrganizationAddMemberResponse:
    from litellm.proxy.management_endpoints import organization_endpoints

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", tables)
    monkeypatch.setattr(organization_endpoints, "verify_org_access", AsyncMock())
    return await organization_endpoints.organization_member_add(
        data=OrganizationMemberAddRequest(organization_id="org-1", **request),
        http_request=MagicMock(),
        user_api_key_dict=UserAPIKeyAuth(user_id="admin", user_role=caller_role),
    )


@pytest.mark.asyncio
async def test_only_a_proxy_admin_adds_an_existing_user_by_email(monkeypatch: pytest.MonkeyPatch) -> None:
    tables: Final = _OrgMemberTables(users=(LiteLLM_UserTable(user_id="u1", user_email="known@example.com"),))

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(
            monkeypatch,
            tables,
            caller_role=LitellmUserRoles.INTERNAL_USER,
            member={"role": "internal_user", "user_email": "known@example.com"},
            max_budget_in_organization=7.0,
        )
    created: Final = await _add_org_members(
        monkeypatch,
        tables,
        caller_role=LitellmUserRoles.INTERNAL_USER,
        member={"role": "internal_user", "user_email": "new@example.com"},
    )

    assert str(exc_info.value.code) == "403"
    assert tables.budgets == ()
    assert [user.user_email for user in created.updated_users] == ["new@example.com"]


@pytest.mark.asyncio
async def test_organization_member_add_gives_each_member_their_own_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    tables: Final = _OrgMemberTables(users=(LiteLLM_UserTable(user_id="u1"), LiteLLM_UserTable(user_id="u2")))

    response: Final = await _add_org_members(
        monkeypatch,
        tables,
        member=[{"role": "internal_user", "user_id": "u1"}, {"role": "internal_user", "user_id": "u2"}],
        max_budget_in_organization=100.0,
    )

    linked: Final = [membership.budget_id for membership in response.updated_organization_memberships]
    assert None not in linked
    assert len(set(linked)) == 2
    assert tables.budgets == tuple((budget_id, 100.0) for budget_id in linked)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_email", ["known_user@example.com", "Known_User@Example.com", " known_user@example.com "]
)
async def test_organization_member_add_by_email_uses_the_existing_user(
    monkeypatch: pytest.MonkeyPatch, requested_email: str
) -> None:
    lookalike: Final = LiteLLM_UserTable(user_id="u2", user_email="knownXuser@example.com")
    tables: Final = _OrgMemberTables(
        users=(lookalike, LiteLLM_UserTable(user_id="u1", user_email="known_user@example.com"))
    )

    response: Final = await _add_org_members(
        monkeypatch, tables, member={"role": "internal_user", "user_email": requested_email}
    )

    assert [membership.user_id for membership in response.updated_organization_memberships] == ["u1"]
    assert len(tables.users) == 2


@pytest.mark.asyncio
async def test_organization_member_add_accepts_a_user_id_with_its_own_email(monkeypatch: pytest.MonkeyPatch) -> None:
    tables: Final = _OrgMemberTables(users=(LiteLLM_UserTable(user_id="u1", user_email="known@example.com"),))

    response: Final = await _add_org_members(
        monkeypatch, tables, member={"role": "internal_user", "user_id": "u1", "user_email": "known@example.com"}
    )

    assert [membership.user_id for membership in response.updated_organization_memberships] == ["u1"]
    assert len(tables.users) == 1


@pytest.mark.asyncio
async def test_organization_member_add_by_unknown_email_creates_the_user(monkeypatch: pytest.MonkeyPatch) -> None:
    tables: Final = _OrgMemberTables(users=())

    response: Final = await _add_org_members(
        monkeypatch, tables, member={"role": "internal_user", "user_email": "new@example.com"}
    )

    assert [user.user_email for user in tables.users] == ["new@example.com"]
    assert [m.user_id for m in response.updated_organization_memberships] == [tables.users[0].user_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["", " "])
async def test_organization_member_add_with_a_blank_member_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, blank: str
) -> None:
    tables: Final = _OrgMemberTables(users=())

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(
            monkeypatch,
            tables,
            member=[
                {"role": "internal_user", "user_email": "new@example.com"},
                {"role": "internal_user", "user_email": blank},
            ],
            max_budget_in_organization=7.0,
        )

    assert str(exc_info.value.code) == "400"
    assert (tables.users, tables.budgets) == ((), ())


@pytest.mark.asyncio
async def test_a_blank_email_never_picks_the_user_who_has_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.management_endpoints.organization_endpoints import find_member_if_email

    tables: Final = _OrgMemberTables(users=(LiteLLM_UserTable(user_id="blank", user_email=""),))

    response: Final = await _add_org_members(
        monkeypatch, tables, member={"role": "internal_user", "user_id": "newcomer", "user_email": ""}
    )

    assert [membership.user_id for membership in response.updated_organization_memberships] == ["newcomer"]
    with pytest.raises(HTTPException) as exc_info:
        await find_member_if_email("", "org-1", tables)
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("member", "code"),
    [
        ({"user_id": "u1"}, "400"),
        ({"user_id": "mallory", "user_email": "known@example.com"}, "400"),
        ({"user_email": "shared@example.com"}, "400"),
    ],
    ids=["already a member", "unknown id with the email of another user", "shared email"],
)
async def test_a_refused_member_leaves_no_budget_or_membership(
    monkeypatch: pytest.MonkeyPatch, member: dict[str, str], code: str
) -> None:
    tables: Final = _OrgMemberTables(
        users=(
            LiteLLM_UserTable(user_id="u1", user_email="known@example.com"),
            LiteLLM_UserTable(user_id="u2", user_email="shared@example.com"),
            LiteLLM_UserTable(user_id="u3", user_email="shared@example.com"),
        )
    )
    await _add_org_members(monkeypatch, tables, member={"role": "internal_user", "user_id": "u1"})

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(
            monkeypatch, tables, member={"role": "org_admin", **member}, max_budget_in_organization=7.0
        )

    assert str(exc_info.value.code) == code
    assert tables.budgets == ()
    assert [(row.user_id, row.user_role) for row in tables.memberships] == [("u1", "internal_user")]


@pytest.mark.asyncio
async def test_a_negative_member_budget_is_refused_before_the_user_is_created(monkeypatch: pytest.MonkeyPatch) -> None:
    tables: Final = _OrgMemberTables(users=())

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(
            monkeypatch,
            tables,
            member={"role": "internal_user", "user_id": "newcomer"},
            max_budget_in_organization=-5.0,
        )

    assert str(exc_info.value.code) == "400"
    assert "max_budget must be a non-negative finite number. Received: -5.0" in exc_info.value.message
    assert (tables.users, tables.budgets, tables.memberships) == ((), (), ())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ("outage", "user", "membership outage"), ids=("the budget", "the user", "the membership")
)
async def test_a_new_member_who_cannot_be_saved_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    tables: Final = _FailingOrgMemberTables(users=(), failure=failure)

    with pytest.raises(ProxyException):
        await _add_org_members(
            monkeypatch,
            tables,
            member={"role": "internal_user", "user_id": "newcomer"},
            max_budget_in_organization=7.0,
        )

    assert (tables.users, tables.budgets, tables.memberships) == ((), (), ())


@pytest.mark.asyncio
async def test_a_new_user_is_saved_with_their_budget_and_membership(monkeypatch: pytest.MonkeyPatch) -> None:
    tables: Final = _OrgMemberTables(users=())

    response: Final = await _add_org_members(
        monkeypatch,
        tables,
        member={"role": "internal_user", "user_email": " new@example.com "},
        max_budget_in_organization=7.0,
    )

    [user], [(budget_id, max_budget)], [membership] = tables.users, tables.budgets, tables.memberships
    assert (user.user_email, max_budget) == ("new@example.com", 7.0)
    assert tables.budget_authors == (("admin", "admin"),)
    assert (membership.user_id, membership.budget_id) == (user.user_id, budget_id)
    assert [each.user_id for each in response.updated_users] == [user.user_id]
    assert [each.user for each in response.updated_organization_memberships] == [None]


@pytest.mark.asyncio
async def test_a_user_created_by_another_request_first_still_joins_with_one_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables: Final = _FailingOrgMemberTables(users=(), failure="taken user id")

    await _add_org_members(
        monkeypatch,
        tables,
        member={"role": "internal_user", "user_id": "newcomer"},
        max_budget_in_organization=7.0,
    )

    assert [user.user_email for user in tables.users] == ["first@example.com"]
    assert [row.budget_id for row in tables.memberships] == [budget_id for budget_id, _ in tables.budgets]
    assert len(tables.budgets) == 1


def _assert_already_in_organization(error: ProxyException) -> None:
    assert (error.type, error.param, error.code) == (
        ProxyErrorTypes.organization_member_already_in_organization,
        "member",
        "400",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("member", [{"user_id": "u1"}, {"user_email": "known@example.com"}], ids=["id", "email"])
@pytest.mark.parametrize("budget", [{}, {"max_budget_in_organization": 7.0}], ids=["no budget", "budget"])
async def test_adding_an_existing_member_is_a_400_that_keeps_their_role(
    monkeypatch: pytest.MonkeyPatch, member: dict[str, str], budget: dict[str, float]
) -> None:
    tables: Final = _OrgMemberTables(users=(LiteLLM_UserTable(user_id="u1", user_email="known@example.com"),))
    await tables.join("u1")

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(monkeypatch, tables, member={"role": "org_admin", **member}, **budget)

    _assert_already_in_organization(exc_info.value)
    assert exc_info.value.message == "User is already a member of this organization"
    assert [(row.user_id, row.user_role) for row in tables.memberships] == [("u1", "internal_user")]
    assert tables.budgets == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("order", "message", "added"),
    [
        (("u2", "u1", "u3"), "User u1 is already a member of this organization", ["u2"]),
        (("u2", "u2", "u3"), "User u2 is already a member of this organization", ["u2"]),
        (("u1",), "User u1 is already a member of this organization", []),
    ],
    ids=["existing member", "repeated new user", "only an existing member"],
)
@pytest.mark.parametrize("max_budget", [None, 7.0], ids=["no budget", "budget"])
async def test_a_member_list_stops_at_an_existing_member_and_keeps_those_before_them(
    monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...], message: str, added: list[str], max_budget: float | None
) -> None:
    tables: Final = _OrgMemberTables(users=tuple(LiteLLM_UserTable(user_id=user_id) for user_id in ("u1", "u2", "u3")))
    await tables.join("u1")

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(
            monkeypatch,
            tables,
            member=[{"role": "org_admin", "user_id": user_id} for user_id in order],
            max_budget_in_organization=max_budget,
        )

    _assert_already_in_organization(exc_info.value)
    assert exc_info.value.message == message
    assert [(row.user_id, row.user_role) for row in tables.memberships] == [
        ("u1", "internal_user"),
        *((user_id, "org_admin") for user_id in added),
    ]
    assert len(tables.budgets) == (0 if max_budget is None else len(added))


@pytest.mark.asyncio
async def test_an_empty_member_list_adds_nobody(monkeypatch: pytest.MonkeyPatch) -> None:
    response: Final = await _add_org_members(monkeypatch, _OrgMemberTables(users=()), member=[])

    assert (response.updated_users, response.updated_organization_memberships) == ([], [])


class _FailingOrgMemberTables(_OrgMemberTables):
    """Fails one write, as when another request adds the row first or the database is down"""

    def __init__(self, users: tuple[LiteLLM_UserTable, ...], failure: str) -> None:
        self.failure = failure
        super().__init__(users)

    async def _create_membership(
        self, data: dict[str, object], include: dict[str, bool] | None = None
    ) -> LiteLLM_OrganizationMembershipTable:
        if self.failure == "taken user id" and "connectOrCreate" in cast(dict[str, object], data.get("user", {})):
            self.users = (*self.users, LiteLLM_UserTable(user_id="newcomer", user_email="first@example.com"))
            error: Final = UniqueViolationError({}, message="Unique constraint failed")
            error.meta = {"modelName": "LiteLLM_OrganizationMembership", "target": ["user_id"]}
            raise error
        if "litellm_budget_table" in data:
            return await super()._create_membership(data, include)
        if self.failure == "membership":
            raise UniqueViolationError({}, message="Unique constraint failed")
        if self.failure == "membership outage":
            raise ClientNotConnectedError()
        return await super()._create_membership(data, include)

    async def insert_data(self, data: dict[str, object], table_name: str) -> LiteLLM_UserTable:
        if self.failure == "user":
            raise UniqueViolationError({}, message="Unique constraint failed")
        return await super().insert_data(data, table_name)

    async def _create_budget(self, data: dict[str, object]) -> str:
        if self.failure == "outage":
            raise ClientNotConnectedError()
        return await super()._create_budget(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["outage", "membership outage"], ids=["saving the budget", "saving the membership"])
async def test_a_database_outage_is_a_503_and_not_an_existing_member(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    tables: Final = _FailingOrgMemberTables(users=(LiteLLM_UserTable(user_id="u1"),), failure=failure)

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(
            monkeypatch, tables, member=[{"role": "internal_user", "user_id": "u1"}], max_budget_in_organization=7.0
        )

    assert (exc_info.value.type, exc_info.value.code) == (ProxyErrorTypes.no_db_connection, "503")


class _InterruptedMemberAdd(_OrgMemberTables):
    def __init__(self, *outcomes: str) -> None:
        super().__init__(users=())
        self.outcomes = iter(outcomes)
        self.attempts = 0
        self.late_commit = "late commit" in outcomes

    async def _membership(
        self, where: dict[str, dict[str, str]], include: dict[str, bool] | None = None
    ) -> LiteLLM_OrganizationMembershipTable | None:
        if self.late_commit and self.attempts == 1:
            return None
        return await super()._membership(where, include)

    async def _create_membership_with_budget(
        self, data: dict[str, dict[str, dict[str, object]]]
    ) -> LiteLLM_OrganizationMembershipTable:
        self.attempts += 1
        outcome: Final = next(self.outcomes)
        if outcome == "rollback":
            raise ClientNotConnectedError()
        if outcome in {"user before retry", "user during retry"}:
            await self.insert_data({"user_id": "u1", "user_email": "other@example.org"}, "user")
            if outcome == "user before retry":
                raise ClientNotConnectedError()
            error: Final = UniqueViolationError({}, message="Unique constraint failed")
            error.meta = {"target": ["user_id"]}
            raise error
        if outcome == "missing response":
            raise httpx.RemoteProtocolError("Connection closed before the response")
        if outcome == "write error":
            raise httpx.WriteError("Connection closed during the write")
        if outcome == "write timeout":
            raise httpx.WriteTimeout("Write timed out")
        if outcome == "same email":
            await self.insert_data({"user_id": "other", "user_email": "New@example.com"}, "user")
            raise ClientNotConnectedError()
        if outcome == "another member add":
            other: Final = {**data["litellm_budget_table"]["create"], "budget_id": "other", "max_budget": 11}
            await super()._create_membership_with_budget({**data, "litellm_budget_table": {"create": other}})
            raise ClientNotConnectedError()
        saved: Final = await super()._create_membership_with_budget(data)
        if outcome in {"lost reply", "late commit"}:
            raise httpx.RemoteProtocolError("Connection closed before the response")
        if outcome == "timeout":
            raise TimeoutError()
        return saved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcomes",
    [
        ("rollback", "success"),
        ("write error", "success"),
        ("write timeout", "success"),
        ("lost reply",),
        ("timeout",),
        ("rollback", "lost reply"),
        ("rollback", "timeout"),
        ("late commit", "success"),
    ],
)
async def test_an_interrupted_budgeted_add_returns_the_single_saved_member(
    monkeypatch: pytest.MonkeyPatch, outcomes: tuple[str, ...]
) -> None:
    tables: Final = _InterruptedMemberAdd(*outcomes)
    response: Final = await _add_org_members(
        monkeypatch,
        tables,
        member={"role": "internal_user", "user_email": "new@example.com"},
        max_budget_in_organization=0,
    )

    [user], [membership], [budget] = tables.users, tables.memberships, tables.budgets
    assert tables.attempts == len(outcomes)
    assert response.updated_users == [user]
    assert response.updated_organization_memberships == [membership]
    assert membership.user_id == user.user_id
    assert budget == (membership.budget_id, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcomes", [("another member add",), ("rollback", "another member add")])
async def test_a_competing_add_after_disconnect_is_still_a_duplicate(
    monkeypatch: pytest.MonkeyPatch, outcomes: tuple[str, ...]
) -> None:
    tables: Final = _InterruptedMemberAdd(*outcomes)
    with pytest.raises(ProxyException) as error:
        await _add_org_members(
            monkeypatch, tables, member={"role": "internal_user", "user_id": "u1"}, max_budget_in_organization=7
        )

    _assert_already_in_organization(error.value)
    assert tables.budgets == (("other", 11),)
    assert [row.budget_id for row in tables.memberships] == ["other"]


@pytest.mark.asyncio
async def test_retry_does_not_create_a_second_account_when_the_email_has_been_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables: Final = _InterruptedMemberAdd("same email", "success")
    with pytest.raises(ProxyException) as error:
        await _add_org_members(
            monkeypatch,
            tables,
            member={"role": "internal_user", "user_email": "new@example.com"},
            max_budget_in_organization=7,
        )
    assert error.value.code == "503"
    assert [user.user_id for user in tables.users] == ["other"]
    assert (tables.memberships, tables.budgets) == ((), ())


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["user before retry", "user during retry"])
async def test_user_id_collision_does_not_allow_a_third_write(monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    outcomes: Final = (when, "success") if when == "user before retry" else ("rollback", when, "success")
    tables: Final = _InterruptedMemberAdd(*outcomes)

    async def send() -> OrganizationAddMemberResponse:
        return await _add_org_members(
            monkeypatch, tables, member={"role": "internal_user", "user_id": "u1"}, max_budget_in_organization=12
        )

    if when == "user during retry":
        with pytest.raises(ProxyException) as error:
            await send()
        assert error.value.code == "503"
        assert tables.attempts == 2
        assert (tables.memberships, tables.budgets) == ((), ())

    response: Final = await send()
    [user], [membership], [budget] = tables.users, tables.memberships, tables.budgets
    assert user.user_email == "other@example.org"
    assert response.updated_users == [user]
    assert membership.user_id == user.user_id
    assert budget == (membership.budget_id, 12)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["rollback", "missing response"])
async def test_repeated_disconnects_stop_after_one_retry(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    tables: Final = _InterruptedMemberAdd(failure, failure, "success")
    with pytest.raises(ProxyException) as error:
        await _add_org_members(
            monkeypatch, tables, member={"role": "internal_user", "user_id": "u1"}, max_budget_in_organization=7
        )

    assert error.value.code == "503"
    assert tables.attempts == 2
    assert (tables.users, tables.memberships, tables.budgets) == ((), (), ())


@pytest.mark.asyncio
async def test_a_member_list_names_an_existing_member_by_email_when_only_that_was_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables: Final = _OrgMemberTables(users=(LiteLLM_UserTable(user_id="u1", user_email="known@example.com"),))
    await tables.join("u1")

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(monkeypatch, tables, member=[{"role": "org_admin", "user_email": "known@example.com"}])

    _assert_already_in_organization(exc_info.value)
    assert exc_info.value.message == "User known@example.com is already a member of this organization"


@pytest.mark.asyncio
async def test_a_membership_created_by_a_concurrent_request_is_a_400(monkeypatch: pytest.MonkeyPatch) -> None:
    tables: Final = _FailingOrgMemberTables(users=(LiteLLM_UserTable(user_id="u1"),), failure="membership")

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(
            monkeypatch, tables, member={"role": "internal_user", "user_id": "u1"}, max_budget_in_organization=7.0
        )

    _assert_already_in_organization(exc_info.value)


@pytest.mark.asyncio
async def test_a_user_created_by_a_concurrent_request_is_not_reported_as_a_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables: Final = _FailingOrgMemberTables(users=(), failure="user")

    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(monkeypatch, tables, member={"role": "internal_user", "user_id": "u1"})

    assert exc_info.value.type != ProxyErrorTypes.organization_member_already_in_organization
    assert exc_info.value.code == "500"


_TWO_USERS_ONE_EMAIL: Final = (
    LiteLLM_UserTable(user_id="u1", user_email="shared@example.com"),
    LiteLLM_UserTable(user_id="u2", user_email="shared@example.com"),
)


@pytest.mark.asyncio
async def test_organization_member_add_by_an_email_two_users_share_is_a_400(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ProxyException) as exc_info:
        await _add_org_members(
            monkeypatch,
            _OrgMemberTables(users=_TWO_USERS_ONE_EMAIL),
            member={"role": "internal_user", "user_email": "shared@example.com"},
        )

    assert str(exc_info.value.code) == "400"
    assert "Multiple users with this email" in exc_info.value.message


@pytest.mark.asyncio
async def test_find_member_if_email_returns_the_only_match_and_refuses_a_shared_email() -> None:
    from litellm.proxy.management_endpoints.organization_endpoints import find_member_if_email

    only: Final = LiteLLM_UserTable(user_id="u3", user_email="only@example.com")
    tables: Final = _OrgMemberTables(users=(*_TWO_USERS_ONE_EMAIL, only))
    await tables.join("u1", "u2", "u3")

    assert (await find_member_if_email("only@example.com", "org-1", tables)).user_id == "u3"
    with pytest.raises(HTTPException) as exc_info:
        await find_member_if_email("shared@example.com", "org-1", tables)
    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_find_member_if_email_answers_an_outsider_like_an_unknown_email() -> None:
    from litellm.proxy.management_endpoints.organization_endpoints import find_member_if_email

    tables: Final = _OrgMemberTables(users=(LiteLLM_UserTable(user_id="u4", user_email="outsider@example.com"),))

    async def answer(email: str) -> tuple[int, str]:
        with pytest.raises(HTTPException) as exc_info:
            await find_member_if_email(email, "org-1", tables)
        return exc_info.value.status_code, str(exc_info.value.detail).replace(email, "EMAIL")

    assert await answer("outsider@example.com") == await answer("unknown@example.com")


@pytest.mark.asyncio
async def test_find_member_if_email_prefers_the_exact_letter_case() -> None:
    from litellm.proxy.management_endpoints.organization_endpoints import find_member_if_email

    tables: Final = _OrgMemberTables(
        users=(
            LiteLLM_UserTable(user_id="lower", user_email="sam@example.com"),
            LiteLLM_UserTable(user_id="upper", user_email="Sam@example.com"),
        )
    )
    await tables.join("lower", "upper")

    assert (await find_member_if_email("Sam@example.com", "org-1", tables)).user_id == "upper"
    with pytest.raises(HTTPException):
        await find_member_if_email("SAM@example.com", "org-1", tables)


@pytest.mark.asyncio
async def test_find_member_if_email_never_falls_back_to_somebody_else_in_another_letter_case() -> None:
    """Otherwise repeating a delete by email would remove a second person"""
    from litellm.proxy.management_endpoints.organization_endpoints import find_member_if_email

    tables: Final = _OrgMemberTables(
        users=(
            LiteLLM_UserTable(user_id="member", user_email="Twin@example.com"),
            LiteLLM_UserTable(user_id="outsider", user_email="twin@example.com"),
        )
    )
    await tables.join("member")

    with pytest.raises(HTTPException) as exc_info:
        await find_member_if_email("twin@example.com", "org-1", tables)
    assert exc_info.value.status_code == 400
