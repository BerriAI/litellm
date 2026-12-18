import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from http import HTTPStatus
from itertools import chain
from types import MappingProxyType
from typing import Final, assert_never
from unittest.mock import ANY, AsyncMock, MagicMock, call

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient, ConnectError
from pytest_mock import MockerFixture

from litellm.redis.stores.auth_cache import AuthObject
import litellm.proxy.management_endpoints.scim.scim_v2 as scim_v2_module
from litellm.proxy._types import (
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    LitellmUserRoles,
    Member,
    NewTeamRequest,
    NewUserRequest,
    NewUserResponse,
    ProxyErrorTypes,
    ProxyException,
    TeamMemberAddRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.management_endpoints.scim.scim_v2 import (
    GroupMemberExtractionResult,
    SCIMRosterSyncError,
    UserProvisionerHelpers,
    _apply_group_patch_updates,
    _create_user_if_not_exists,
    _extract_group_member_ids,
    _extract_ids_from_path_filter,
    _handle_team_membership_changes,
    _member_ids_to_drop,
    _parse_member_entries,
    _process_group_patch_operations,
    _recompute_scim_member_roles,
    _resolve_group_member_ids,
    create_group,
    create_user,
    delete_group,
    delete_user,
    get_groups,
    get_service_provider_config,
    get_users,
    merge_placeholder,
    patch_group,
    patch_team_membership,
    patch_user,
    premium_user_check,
    scim_router,
    update_group,
    update_user,
    user_api_key_auth,
)
from litellm.proxy.management_endpoints.team_endpoints import DeletedTeams
from litellm.proxy.management_helpers.access_group_team_sync import TEAM_ADVISORY_LOCK_SQL
from litellm.proxy.management_helpers.bulk_user_creation import BULK_NEW_USER_CONCURRENCY
from litellm.proxy.management_helpers.team_roster_sync import (
    MembersMissing,
    RosterDelta,
    RosterPlan,
    RosterSync,
    RosterTarget,
    TeamGone,
)
from litellm.proxy.utils import handle_exception_on_proxy
from litellm.types.proxy.management_endpoints.scim_v2 import (
    SCIM_ADDRESSES_METADATA_KEY,
    SCIM_ENTERPRISE_USER_SCHEMA,
    SCIM_MANAGED_TEAM_METADATA_KEY,
    SCIM_TEAM_DATA_METADATA_KEY,
    SCIMAddress,
    SCIMEnterpriseUser,
    SCIMGroup,
    SCIMMember,
    SCIMPatchOp,
    SCIMPatchOperation,
    SCIMPlaceholderMergeResult,
    SCIMServiceProviderConfig,
    SCIMUser,
    SCIMUserEmail,
    SCIMUserGroup,
    SCIMUserName,
)
from tests.unit.proxy.rust_auth_stores import RustAuthStores

_SYNC_GROUP_ROSTER: Final = "litellm.proxy.management_endpoints.scim.scim_v2._sync_group_roster"


def _created_team(team_id: str | None) -> dict[str, object]:
    """What ``new_team`` answers for a group created with no members."""
    assert team_id is not None
    return LiteLLM_TeamTable(team_id=team_id, members_with_roles=[]).model_dump()


async def _every_team_exists(*, where: Mapping[str, Mapping[str, Sequence[str]]]) -> list[MagicMock]:
    return [MagicMock(team_id=team_id) for team_id in where["team_id"]["in"]]


def _stub_roster_sync(mocker: MockerFixture, team: LiteLLM_TeamTable | None = None) -> AsyncMock:
    """Stand in for the bulk roster write: apply the plan to ``team`` (else to the row the
    prisma mock answers for the group, else to an empty roster) and report the diff, so an
    endpoint test asserts the plan the endpoint decided on while the write itself is
    covered by ``test_team_roster_sync.py``."""

    async def current(group_id: str, prisma_client: MagicMock) -> LiteLLM_TeamTable:
        if team is not None:
            return team
        row = await prisma_client.db.litellm_teamtable.find_unique(where={"team_id": group_id})
        if isinstance(row, LiteLLM_TeamTable):
            return row
        return LiteLLM_TeamTable(team_id=group_id, members_with_roles=[])

    def diff(plan: RosterPlan, roster: frozenset[str]) -> tuple[frozenset[str], frozenset[str]]:
        match plan:
            case RosterTarget(member_ids=target):
                return target - roster, roster - target
            case RosterDelta(add=add, remove=remove):
                return add - roster, remove & roster
            case _:
                assert_never(plan)

    async def sync(group_id: str, plan: RosterPlan, created_via: str, prisma_client: MagicMock) -> RosterSync:
        base = await current(group_id, prisma_client)
        roster = frozenset(member.user_id for member in base.members_with_roles if member.user_id is not None)
        added, removed = diff(plan, roster)
        kept = [member for member in base.members_with_roles if member.user_id not in removed]
        joined = [Member(user_id=user_id, role="user") for user_id in sorted(added)]
        after = base.model_copy(update={"members_with_roles": [*kept, *joined]})
        return RosterSync(team=after, added=added, removed=removed)

    return mocker.patch(_SYNC_GROUP_ROSTER, AsyncMock(side_effect=sync))


@pytest.mark.asyncio
async def test_create_user_existing_user_conflict(mocker):
    """If a user already exists, create_user should raise ScimUserAlreadyExists"""

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="existing-user",
        name=SCIMUserName(familyName="User", givenName="Existing"),
        emails=[SCIMUserEmail(value="existing@example.com")],
    )

    # Create a properly structured mock for the prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value={"user_id": "existing-user"})
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())

    # Mock the _get_prisma_client_or_raise_exception to return our mock
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    mocked_new_user = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(),
    )

    with pytest.raises(HTTPException) as exc_info:
        await create_user(user=scim_user)

    # Check that it's an HTTPException with status 409
    assert exc_info.value.status_code == 409
    assert "existing-user" in str(exc_info.value.detail)
    mocked_new_user.assert_not_called()


@pytest.mark.asyncio
async def test_create_user_defaults_to_viewer(mocker, monkeypatch):
    """If no role provided, new user should default to viewer"""

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="new-user",
        name=SCIMUserName(familyName="User", givenName="New"),
        emails=[SCIMUserEmail(value="new@example.com")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    new_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id="new-user")),
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await create_user(user=scim_user)

    called_args = new_user_mock.call_args.kwargs["data"]
    assert called_args.user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


@pytest.mark.asyncio
async def test_create_user_ingests_enterprise_extension(mocker, monkeypatch):
    """A SCIM create payload carrying the enterprise extension block should land
    in the created user's metadata under scim_enterprise"""

    scim_user = SCIMUser.model_validate(
        {
            "schemas": [
                "urn:ietf:params:scim:schemas:core:2.0:User",
                SCIM_ENTERPRISE_USER_SCHEMA,
            ],
            "userName": "ent-user",
            "name": {"familyName": "User", "givenName": "Ent"},
            "emails": [{"value": "ent@example.com"}],
            SCIM_ENTERPRISE_USER_SCHEMA: {
                "costCenter": "CC-42",
                "department": "Platform",
            },
        }
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    new_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id="ent-user")),
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await create_user(user=scim_user)

    created_metadata = new_user_mock.call_args.kwargs["data"].metadata
    assert created_metadata["scim_enterprise"] == {
        "costCenter": "CC-42",
        "department": "Platform",
    }


@pytest.mark.asyncio
async def test_create_user_ingests_entitlements_and_roles(mocker, monkeypatch):
    """A SCIM create payload carrying entitlements and roles should land in the
    created user's metadata under scim_entitlements and scim_roles"""

    scim_user = SCIMUser.model_validate(
        {
            "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
            "userName": "entitled-user",
            "name": {"familyName": "User", "givenName": "Entitled"},
            "emails": [{"value": "entitled@example.com"}],
            "entitlements": [
                {
                    "value": "jira-software",
                    "display": "Jira Software",
                    "type": "app",
                    "primary": True,
                },
                "bare-entitlement",
            ],
            "roles": [{"value": "engineering-admin", "type": "role"}],
        }
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    new_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id="entitled-user")),
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await create_user(user=scim_user)

    created_metadata = new_user_mock.call_args.kwargs["data"].metadata
    assert created_metadata["scim_entitlements"] == [
        {
            "value": "jira-software",
            "display": "Jira Software",
            "type": "app",
            "primary": True,
        },
        {"value": "bare-entitlement"},
    ]
    assert created_metadata["scim_roles"] == [{"value": "engineering-admin", "type": "role"}]


@pytest.mark.asyncio
async def test_create_user_uses_default_internal_user_params_role(mocker, monkeypatch):
    """If role is set in default_internal_user_params, new user should use that role"""

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="new-user",
        name=SCIMUserName(familyName="User", givenName="New"),
        emails=[SCIMUserEmail(value="new@example.com")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    # Set default_internal_user_params with a specific role
    default_params = {
        "user_role": LitellmUserRoles.PROXY_ADMIN,
    }
    monkeypatch.setattr("litellm.default_internal_user_params", default_params, raising=False)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    new_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id="new-user")),
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await create_user(user=scim_user)

    called_args = new_user_mock.call_args.kwargs["data"]
    assert called_args.user_role == LitellmUserRoles.PROXY_ADMIN


def _mock_scim_create_user_deps(mocker: MockerFixture, scim_user: SCIMUser) -> AsyncMock:
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable into create_user
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable into create_user
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )
    return mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable into create_user
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id=scim_user.userName)),
    )


@pytest.mark.asyncio
async def test_create_user_without_groups_defers_to_default_team(mocker: MockerFixture, monkeypatch):
    """IdPs omit groups on POST /Users; teams must stay unset so new_user applies default_internal_user_params.teams"""
    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="new-user",
        emails=[SCIMUserEmail(value="new@example.com")],
    )
    monkeypatch.setattr(
        "litellm.default_internal_user_params",
        {"teams": [{"team_id": "default-team", "max_budget_in_team": 25}]},
        raising=False,
    )
    new_user_mock = _mock_scim_create_user_deps(mocker, scim_user)

    await create_user(user=scim_user)

    assert new_user_mock.call_args.kwargs["data"].teams is None
    assert new_user_mock.call_args.kwargs["user_api_key_dict"] == UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", ["new-user", " employee-42 "])
async def test_create_user_with_groups_keeps_idp_teams(mocker: MockerFixture, monkeypatch, user_id: str):
    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName=user_id,
        emails=[SCIMUserEmail(value="new@example.com")],
        groups=[SCIMUserGroup(value="idp-team")],
    )
    monkeypatch.setattr(
        "litellm.default_internal_user_params",
        {"teams": [{"team_id": "default-team", "max_budget_in_team": 25}]},
        raising=False,
    )
    new_user_mock = _mock_scim_create_user_deps(mocker, scim_user)

    await create_user(user=scim_user)

    assert new_user_mock.call_args.kwargs["data"].teams == ["idp-team"]
    assert new_user_mock.call_args.kwargs["data"].user_id == user_id


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", ["group-user", " employee-42 "])
async def test_create_user_if_not_exists_defers_to_default_team(mocker: MockerFixture, monkeypatch, user_id: str):
    monkeypatch.setattr(
        "litellm.default_internal_user_params",
        {"teams": [{"team_id": "default-team", "max_budget_in_team": 25}]},
        raising=False,
    )
    new_user_mock = mocker.patch(  # test-quality-ok: new_user is imported inside the helper, not injectable
        "litellm.proxy.management_endpoints.internal_user_endpoints.new_user",
        AsyncMock(return_value=NewUserResponse(user_id=user_id, key="k")),
    )

    created = await _create_user_if_not_exists(user_id=user_id)

    assert created is not None
    assert new_user_mock.call_args.kwargs["data"].teams is None
    assert new_user_mock.call_args.kwargs["user_api_key_dict"] == UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    assert new_user_mock.call_args.kwargs["data"].user_id == user_id


@pytest.mark.asyncio
async def test_scim_create_user_respects_default_role_set_via_ui(mocker, monkeypatch):
    """
    Default user role set to 'Internal User' via UI,
    but SCIM-created users get 'Internal Viewer' instead.

    The UI saves the setting via _update_litellm_setting, which should update
    litellm.default_internal_user_params in memory. Then SCIM create_user
    should read that in-memory value and assign the correct role.

    This test simulates the full flow:
    1. Start with default_internal_user_params = None
    2. Call update_internal_user_settings (the UI endpoint) to set role to INTERNAL_USER
    3. Create a user via SCIM
    4. Assert the user gets INTERNAL_USER (not INTERNAL_USER_VIEW_ONLY)
    """
    from litellm.proxy._types import DefaultInternalUserParams
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import (
        _update_litellm_setting,
    )

    # Step 1: Start with no default params (fresh proxy state)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    # Step 2: Simulate the UI saving "Internal User (Create/Delete/View)" as default role
    # Mock the proxy_config and store_model_in_db that _update_litellm_setting needs
    mock_proxy_config = mocker.MagicMock()
    mock_proxy_config.get_config = AsyncMock(return_value={"litellm_settings": {}})
    mock_proxy_config.save_config = AsyncMock()

    mocker.patch(
        "litellm.proxy.proxy_server.proxy_config",
        mock_proxy_config,
    )
    mocker.patch(
        "litellm.proxy.proxy_server.store_model_in_db",
        True,
    )

    import litellm
    from litellm.proxy._types import UserAPIKeyAuth

    settings = DefaultInternalUserParams(
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    await _update_litellm_setting(
        settings=settings,
        settings_key="default_internal_user_params",
        success_message="ok",
        user_api_key_dict=UserAPIKeyAuth(user_id="test-admin"),
    )

    # Verify the in-memory variable was actually updated
    assert litellm.default_internal_user_params is not None, (
        "BUG: _update_litellm_setting did not update litellm.default_internal_user_params in memory. "
        "The local variable reassignment (in_memory_var = ...) doesn't propagate back."
    )
    assert litellm.default_internal_user_params.get("user_role") == LitellmUserRoles.INTERNAL_USER

    # Step 3: Create a user via SCIM
    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="idontexist@example.com",
        emails=[SCIMUserEmail(value="idontexist@example.com")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    new_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id="idontexist@example.com")),
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await create_user(user=scim_user)

    # Step 4: Verify the user got INTERNAL_USER, not INTERNAL_USER_VIEW_ONLY
    called_args = new_user_mock.call_args.kwargs["data"]
    assert called_args.user_role == LitellmUserRoles.INTERNAL_USER, (
        f"BUG: SCIM created user with role {called_args.user_role} instead of "
        f"{LitellmUserRoles.INTERNAL_USER}. The default_internal_user_params "
        f"in-memory variable was not updated by _update_litellm_setting."
    )


@pytest.fixture
def scim_test_client():
    """An in-process SCIM application with authorization dependencies bypassed."""
    app = FastAPI()
    app.dependency_overrides[premium_user_check] = lambda: None
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    app.include_router(scim_router)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["Users", "Groups"])
@pytest.mark.parametrize(("requested_count", "effective_count"), [(0, 0), (200, 100), (1000, 100)])
async def test_scim_collection_endpoints_clamp_requested_page_size(
    scim_test_client, endpoint, requested_count, effective_count, mocker
):
    """SCIM list endpoints accept zero and cap larger client page requests."""
    mock_prisma_client = MagicMock()
    mock_prisma_client.db = MagicMock()
    table = MagicMock()
    table.find_many = AsyncMock(return_value=[])
    table.count = AsyncMock(return_value=0)
    mock_prisma_client.db.litellm_usertable = table
    mock_prisma_client.db.litellm_teamtable = table
    mocker.patch(  # test-quality-ok: HTTP validation requires an in-memory database boundary.
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    async with scim_test_client as client:
        response = await client.get(f"/scim/v2/{endpoint}?startIndex=1&count={requested_count}")

    assert response.status_code == 200
    table.find_many.assert_awaited_once_with(
        where={},
        skip=0,
        take=effective_count,
        order={"created_at": "desc"},
    )
    assert response.json()["itemsPerPage"] == 0


@pytest.mark.asyncio
async def test_get_users_filters_username_by_exposed_scim_username_for_okta(mocker):
    """
    Okta deprovisioning first locates a user with `userName eq "<email>"`.
    LiteLLM exposes SCIM userName from user_email, so the lookup must match
    user_email even when the internal user_id is a UUID.
    """
    user = LiteLLM_UserTable(
        user_id="internal-user-id",
        user_email="okta.user@example.com",
        user_alias="Okta User",
        teams=[],
        metadata={},
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=[user])
    mock_prisma_client.db.litellm_usertable.count = AsyncMock(return_value=1)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(
            return_value=SCIMUser(
                schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
                id="internal-user-id",
                userName="okta.user@example.com",
                emails=[SCIMUserEmail(value="okta.user@example.com")],
            )
        ),
    )

    response = await get_users(
        startIndex=1,
        count=10,
        filter='userName eq "okta.user@example.com"',
    )

    expected_where = {
        "OR": [
            {"user_email": "okta.user@example.com"},
            {"user_id": "okta.user@example.com"},
        ]
    }
    mock_prisma_client.db.litellm_usertable.find_many.assert_awaited_once_with(
        where=expected_where,
        skip=0,
        take=10,
        order={"created_at": "desc"},
    )
    mock_prisma_client.db.litellm_usertable.count.assert_awaited_once_with(where=expected_where)
    assert response.totalResults == 1
    assert response.Resources[0].id == "internal-user-id"


@pytest.mark.asyncio
async def test_get_users_filters_email_value_by_user_email(mocker):
    """
    SCIM clients can locate users with `emails.value eq "<email>"`; keep that
    filter as a direct user_email lookup alongside the userName fallback query.
    """
    user = LiteLLM_UserTable(
        user_id="internal-user-id",
        user_email="scim.user@example.com",
        user_alias="SCIM User",
        teams=[],
        metadata={},
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=[user])
    mock_prisma_client.db.litellm_usertable.count = AsyncMock(return_value=1)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(
            return_value=SCIMUser(
                schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
                id="internal-user-id",
                userName="scim.user@example.com",
                emails=[SCIMUserEmail(value="scim.user@example.com")],
            )
        ),
    )

    response = await get_users(
        startIndex=1,
        count=10,
        filter='emails.value eq "scim.user@example.com"',
    )

    expected_where = {"user_email": "scim.user@example.com"}
    mock_prisma_client.db.litellm_usertable.find_many.assert_awaited_once_with(
        where=expected_where,
        skip=0,
        take=10,
        order={"created_at": "desc"},
    )
    mock_prisma_client.db.litellm_usertable.count.assert_awaited_once_with(where=expected_where)
    assert response.totalResults == 1
    assert response.Resources[0].id == "internal-user-id"


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_no_email(mocker):
    """Should return None when new_user_request has no email"""
    mock_prisma_client = mocker.MagicMock()

    new_user_request = NewUserRequest(
        user_id="test-user",
        user_email=None,  # No email provided
        user_alias="Test User",
        teams=[],
        metadata={},
        auto_create_key=False,
    )

    result = await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client, new_user_request=new_user_request
    )

    assert result is None


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_no_existing_user(mocker):
    """Should return None when no existing user is found with the email"""
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    new_user_request = NewUserRequest(
        user_id="test-user",
        user_email="test@example.com",
        user_alias="Test User",
        teams=["team1"],
        metadata={"key": "value"},
        auto_create_key=False,
    )

    result = await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client, new_user_request=new_user_request
    )

    assert result is None
    mock_prisma_client.db.litellm_usertable.find_first.assert_called_once_with(where={"user_email": "test@example.com"})


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_existing_user_updated(mocker):
    """Should keep the existing user_id, sync team roster, and return SCIMUser

    Regression: a SCIM userName differing from the matched row's user_id used to
    re-key the user row, orphaning virtual keys, team rosters, memberships and
    spend logs that still referenced the old id.
    """
    existing_user = mocker.MagicMock()
    existing_user.user_id = "old-user-id"
    existing_user.user_email = "test@example.com"
    existing_user.user_alias = "Old Name"
    existing_user.teams = ["old-team"]
    existing_user.metadata = {"old": "data"}

    updated_user = {
        "user_id": "old-user-id",
        "user_email": "test@example.com",
        "user_alias": "New Name",
        "teams": ["new-team"],
        "metadata": '{"new": "data"}',
    }

    mock_scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        id="old-user-id",
        userName="test@example.com",
        name=SCIMUserName(familyName="Name", givenName="New"),
        emails=[SCIMUserEmail(value="test@example.com")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)

    mock_transform = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=mock_scim_user),
    )
    mock_membership = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )

    new_user_request = NewUserRequest(
        user_id="new-user-id",
        user_email="test@example.com",
        user_alias="New Name",
        teams=["new-team"],
        metadata={"new": "data"},
        auto_create_key=False,
    )

    result = await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client, new_user_request=new_user_request
    )

    assert result == mock_scim_user

    mock_prisma_client.db.litellm_usertable.find_first.assert_called_once_with(where={"user_email": "test@example.com"})

    update_calls = mock_prisma_client.db.litellm_usertable.update.call_args_list
    assert len(update_calls) == 1
    assert update_calls[0].kwargs == {
        "where": {"user_id": "old-user-id"},
        "data": {
            "user_email": "test@example.com",
            "user_alias": "New Name",
            "metadata": '{"new": "data"}',
        },
    }

    mock_membership.assert_awaited_once_with(
        user_id="old-user-id",
        existing_teams=["old-team"],
        new_teams=["new-team"],
    )

    mock_transform.assert_called_once_with(updated_user)


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_roster_changes_use_existing_user_id(mocker):
    """Roster add/remove must be issued for the matched row's user_id, not the SCIM userName.

    Regression: the rename made removals run against the new id, so a roster still
    holding the old id reported "User not found in team" and the stale entry survived.
    """
    existing_user = mocker.MagicMock()
    existing_user.user_id = "oidc-sub-123"
    existing_user.user_email = "member@example.com"
    existing_user.user_alias = "Member"
    existing_user.teams = ["old-team"]
    existing_user.metadata = {}

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={})

    mock_team_member_add = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
        AsyncMock(),
    )
    mock_team_member_delete = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=None),
    )

    new_user_request = NewUserRequest(
        user_id="scim-username",
        user_email="member@example.com",
        user_alias="Member",
        teams=["new-team"],
        metadata={},
        auto_create_key=False,
    )

    await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client, new_user_request=new_user_request
    )

    assert mock_team_member_add.await_args.kwargs["data"].member.user_id == "oidc-sub-123"
    assert mock_team_member_delete.await_args.kwargs["data"].user_id == "oidc-sub-123"
    assert mock_prisma_client.db.litellm_usertable.update.await_args.kwargs["where"] == {"user_id": "oidc-sub-123"}


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_syncs_roster_and_dedups_teams(mocker):
    """Existing-email upsert must add the user to the team roster via the shared
    team_member_add path and dedup the teams built from repeated SCIM groups.

    Regression: previously the user's ``teams`` array was raw-written (with
    duplicates) and the team roster (members_with_roles / LiteLLM_TeamMembership)
    was never touched, so the user appeared in the group on their profile but was
    absent from the team directly.
    """
    existing_user = mocker.MagicMock()
    existing_user.user_id = "same-id"
    existing_user.user_email = "member@example.com"
    existing_user.user_alias = "Member"
    existing_user.teams = []
    existing_user.metadata = {}

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={})

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=None),
    )
    mock_membership = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )

    new_user_request = NewUserRequest(
        user_id="same-id",
        user_email="member@example.com",
        user_alias="Member",
        teams=["team-a", "team-a", "team-b"],
        metadata={},
        auto_create_key=False,
    )

    await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client, new_user_request=new_user_request
    )

    mock_membership.assert_awaited_once_with(
        user_id="same-id",
        existing_teams=[],
        new_teams=["team-a", "team-b"],
    )

    update_calls = mock_prisma_client.db.litellm_usertable.update.call_args_list
    assert len(update_calls) == 1
    assert update_calls[0].kwargs["where"] == {"user_id": "same-id"}


class _EmailMatchedUserRow:
    def __init__(self, user: LiteLLM_UserTable) -> None:
        self.user = user

    async def find_first(self, *, where: dict[str, object]) -> LiteLLM_UserTable:
        return self.user

    async def update(self, *, where: dict[str, object], data: dict[str, object]) -> LiteLLM_UserTable:
        self.user = self.user.model_copy(update=data)
        return self.user


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_keeps_record_team_order(mocker: MockerFixture):
    user_rows: Final = _EmailMatchedUserRow(
        LiteLLM_UserTable(
            user_id="same-id",
            user_email="member@example.com",
            user_alias="Member",
            teams=["team-zeta", "team-alpha", "team-kappa"],
            metadata={},
        )
    )
    mock_prisma_client: Final = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = user_rows

    mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the helper
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=None),
    )
    membership: Final = mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )

    await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client,
        new_user_request=NewUserRequest(
            user_id="same-id",
            user_email="member@example.com",
            user_alias="Member",
            teams=["team-mu", "team-kappa", "team-beta", "team-zeta"],
            metadata={},
            auto_create_key=False,
        ),
    )

    membership.assert_awaited_once_with(
        user_id="same-id",
        existing_teams=["team-zeta", "team-alpha", "team-kappa"],
        new_teams=["team-zeta", "team-kappa", "team-mu", "team-beta"],
    )
    assert user_rows.user.teams == ["team-zeta", "team-alpha", "team-kappa"]


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_without_teams_preserves_memberships(mocker):
    """Adoption via POST /Users without ``groups`` must keep the user's existing teams.

    Regression: Entra manages membership exclusively through /Groups and never sends
    ``groups`` on POST /Users, so the empty team list was treated as the desired
    state and the adopted user was removed from every team roster and had ``teams``
    overwritten with [].
    """
    existing_user = mocker.MagicMock()
    existing_user.user_id = "adopted-id"
    existing_user.user_email = "member@example.com"
    existing_user.user_alias = "Member"
    existing_user.teams = ["team-a", "team-b"]
    existing_user.metadata = {}

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={})

    mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the helper
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=None),
    )
    mock_team_member_add = (
        mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the helper
            "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
            AsyncMock(),
        )
    )
    mock_team_member_delete = (
        mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the helper
            "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete",
            AsyncMock(),
        )
    )

    new_user_request = NewUserRequest(
        user_id="entra-object-id",
        user_email="member@example.com",
        user_alias="Member",
        teams=[],
        metadata={},
        auto_create_key=False,
    )

    await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client, new_user_request=new_user_request
    )

    mock_team_member_add.assert_not_awaited()
    mock_team_member_delete.assert_not_awaited()

    update_calls = mock_prisma_client.db.litellm_usertable.update.call_args_list
    assert len(update_calls) == 1
    assert update_calls[0].kwargs["where"] == {"user_id": "adopted-id"}


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_roster_add_failure_blocks_teams_write(mocker):
    """A genuine roster add failure must propagate and must not persist the teams array.

    Regression: the roster sync went through patch_team_membership which swallowed
    real team_member_add failures, so the endpoint reported success and wrote a
    teams array listing a team the roster never received. The strict path now
    surfaces the failure so user.teams and members_with_roles cannot diverge.
    """
    existing_user = mocker.MagicMock()
    existing_user.user_id = "uid"
    existing_user.user_email = "member@example.com"
    existing_user.user_alias = "Member"
    existing_user.teams = []
    existing_user.metadata = {}

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={})

    mock_team_member_add = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
        AsyncMock(side_effect=HTTPException(status_code=404, detail={"error": "Team not found"})),
    )

    new_user_request = NewUserRequest(
        user_id="uid",
        user_email="member@example.com",
        user_alias="Member",
        teams=["missing-team"],
        metadata={},
        auto_create_key=False,
    )

    with pytest.raises(SCIMRosterSyncError) as exc_info:
        await UserProvisionerHelpers.handle_existing_user_by_email(
            prisma_client=mock_prisma_client, new_user_request=new_user_request
        )

    mock_team_member_add.assert_awaited_once()
    assert "add uid to missing-team" in str(exc_info.value)
    assert mock_prisma_client.db.litellm_usertable.update.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("roster", "repaired"),
    [([{"user_id": "uid", "role": "user"}], True), ([], False)],
    ids=["still-on-roster", "removed-before-the-lock"],
)
async def test_handle_existing_user_by_email_roster_add_already_member_repairs_user_teams(
    mocker, roster: list[dict[str, str]], repaired: bool
):
    existing_user = mocker.MagicMock()
    existing_user.user_id = "uid"
    existing_user.user_email = "member@example.com"
    existing_user.user_alias = "Member"
    existing_user.teams = []
    existing_user.metadata = {}

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={})
    tx = mocker.MagicMock()
    tx.query_raw = AsyncMock(side_effect=[[{"locked": None}], [{"members_with_roles": roster}]])
    tx.litellm_usertable.update_many = AsyncMock(return_value=1)
    tx_context = mocker.MagicMock()
    tx_context.__aenter__ = AsyncMock(return_value=tx)
    tx_context.__aexit__ = AsyncMock(return_value=False)
    mock_prisma_client.tx = mocker.MagicMock(return_value=tx_context)
    user_api_key_cache = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(key=AuthObject.user("uid"), value={"user_id": "uid", "teams": []})
    mocker.patch(  # test-quality-ok: the repair reads the proxy's process-wide cache, not an injected one
        "litellm.proxy.proxy_server.user_api_key_cache",
        user_api_key_cache,
    )
    mocker.patch(  # test-quality-ok: the roster helpers resolve the proxy prisma client at module level
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    mock_team_member_add = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
        AsyncMock(
            side_effect=ProxyException(
                message="already in team",
                type=ProxyErrorTypes.team_member_already_in_team.value,
                param=None,
                code=400,
            )
        ),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=None),
    )

    new_user_request = NewUserRequest(
        user_id="uid",
        user_email="member@example.com",
        user_alias="Member",
        teams=["team-x"],
        metadata={},
        auto_create_key=False,
    )

    await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client, new_user_request=new_user_request
    )

    mock_team_member_add.assert_awaited_once()
    assert tx.query_raw.await_args_list[0].args == (TEAM_ADVISORY_LOCK_SQL, "team-x")
    if repaired:
        tx.litellm_usertable.update_many.assert_awaited_once_with(
            where={"user_id": "uid", "NOT": {"teams": {"has": "team-x"}}},
            data={"teams": {"push": ["team-x"]}},
        )
    else:
        tx.litellm_usertable.update_many.assert_not_awaited()
    assert (await user_api_key_cache.async_get_cache(key=AuthObject.user("uid")) is None) is repaired
    update_calls = mock_prisma_client.db.litellm_usertable.update.call_args_list
    assert len(update_calls) == 1


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_roster_remove_failure_blocks_teams_write(mocker):
    """A genuine roster removal failure must propagate and must not persist the teams array,
    symmetrically with add failures, so user.teams cannot drop a team the roster still holds."""
    existing_user = mocker.MagicMock()
    existing_user.user_id = "uid"
    existing_user.user_email = "member@example.com"
    existing_user.user_alias = "Member"
    existing_user.teams = ["old-team"]
    existing_user.metadata = {}

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={})

    mock_team_member_delete = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete",
        AsyncMock(side_effect=HTTPException(status_code=500, detail={"error": "No db connected"})),
    )

    mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the helper
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
        AsyncMock(),
    )

    new_user_request = NewUserRequest(
        user_id="uid",
        user_email="member@example.com",
        user_alias="Member",
        teams=["replacement-team"],
        metadata={},
        auto_create_key=False,
    )

    with pytest.raises(SCIMRosterSyncError) as exc_info:
        await UserProvisionerHelpers.handle_existing_user_by_email(
            prisma_client=mock_prisma_client, new_user_request=new_user_request
        )

    mock_team_member_delete.assert_awaited_once()
    assert "remove uid from old-team" in str(exc_info.value)
    assert mock_prisma_client.db.litellm_usertable.update.await_count == 0


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_roster_remove_already_absent_is_noop(mocker):
    """A user already absent from the team is the idempotent removal no-op even under the
    strict path: the upsert succeeds and the deduped teams array is still persisted."""
    existing_user = mocker.MagicMock()
    existing_user.user_id = "uid"
    existing_user.user_email = "member@example.com"
    existing_user.user_alias = "Member"
    existing_user.teams = ["old-team"]
    existing_user.metadata = {}

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={})

    mock_team_member_delete = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete",
        AsyncMock(side_effect=HTTPException(status_code=400, detail={"error": "User not found in team"})),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=None),
    )

    mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the helper
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
        AsyncMock(),
    )

    new_user_request = NewUserRequest(
        user_id="uid",
        user_email="member@example.com",
        user_alias="Member",
        teams=["replacement-team"],
        metadata={},
        auto_create_key=False,
    )

    await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client, new_user_request=new_user_request
    )

    mock_team_member_delete.assert_awaited_once()
    update_calls = mock_prisma_client.db.litellm_usertable.update.call_args_list
    assert len(update_calls) == 1


@pytest.mark.asyncio
async def test_handle_team_membership_changes_no_changes(mocker):
    """Should not call patch_team_membership when existing teams equal new teams"""
    mock_patch_team_membership = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.patch_team_membership",
        AsyncMock(),
    )

    # Same teams - no changes
    await _handle_team_membership_changes(
        user_id="test-user",
        existing_teams=["team1", "team2"],
        new_teams=["team1", "team2"],
    )

    # Should not be called since no changes
    mock_patch_team_membership.assert_not_called()


@pytest.mark.asyncio
async def test_handle_team_membership_changes_add_teams(mocker):
    """Should call patch_team_membership with teams to add"""
    mock_patch_team_membership = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.patch_team_membership",
        AsyncMock(),
    )

    # Adding teams
    await _handle_team_membership_changes(
        user_id="test-user",
        existing_teams=["team1"],
        new_teams=["team1", "team2", "team3"],
    )

    # Verify the call was made once
    mock_patch_team_membership.assert_called_once()

    # Check the arguments more flexibly to handle order variations
    call_args = mock_patch_team_membership.call_args
    assert call_args[1]["user_id"] == "test-user"
    assert set(call_args[1]["teams_ids_to_add_user_to"]) == {"team2", "team3"}
    assert call_args[1]["teams_ids_to_remove_user_from"] == []


@pytest.mark.asyncio
async def test_handle_team_membership_changes_remove_teams(mocker):
    """Should call patch_team_membership with teams to remove"""
    mock_patch_team_membership = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.patch_team_membership",
        AsyncMock(),
    )

    # Removing teams
    await _handle_team_membership_changes(
        user_id="test-user",
        existing_teams=["team1", "team2", "team3"],
        new_teams=["team1"],
    )

    # Verify the call was made once
    mock_patch_team_membership.assert_called_once()

    # Check the arguments more flexibly to handle order variations
    call_args = mock_patch_team_membership.call_args
    assert call_args[1]["user_id"] == "test-user"
    assert call_args[1]["teams_ids_to_add_user_to"] == []
    assert set(call_args[1]["teams_ids_to_remove_user_from"]) == {"team2", "team3"}


@pytest.mark.asyncio
async def test_handle_team_membership_changes_add_and_remove(mocker):
    """Should call patch_team_membership with both teams to add and remove"""
    mock_patch_team_membership = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.patch_team_membership",
        AsyncMock(),
    )

    # Both adding and removing teams
    await _handle_team_membership_changes(
        user_id="test-user",
        existing_teams=["team1", "team2"],
        new_teams=["team2", "team3"],
    )

    # Verify the call was made once
    mock_patch_team_membership.assert_called_once()

    # Check the arguments - team1 should be removed, team3 should be added, team2 stays
    call_args = mock_patch_team_membership.call_args
    assert call_args[1]["user_id"] == "test-user"
    assert call_args[1]["teams_ids_to_add_user_to"] == ["team3"]
    assert call_args[1]["teams_ids_to_remove_user_from"] == ["team1"]


class _TeamRosterRecord:
    def __init__(self, missing_team: str) -> None:
        self.missing_team = missing_team
        self.teams: tuple[str, ...] = ()

    async def team_member_add(self, *, data: TeamMemberAddRequest, user_api_key_dict: UserAPIKeyAuth) -> None:
        if data.team_id == self.missing_team:
            raise HTTPException(status_code=404, detail={"error": "Team not found"})
        self.teams = (*self.teams, data.team_id)


@pytest.mark.asyncio
async def test_handle_team_membership_changes_adds_teams_in_request_order_when_one_fails(mocker: MockerFixture):
    requested_teams: Final = (
        "team-zeta",
        "team-alpha",
        "team-kappa",
        "team-kept",
        "team-mu",
        "team-missing",
        "team-beta",
        "team-omega",
        "team-delta",
        "team-sigma",
        "team-gamma",
        "team-tau",
    )
    roster: Final = _TeamRosterRecord(missing_team="team-missing")
    mocker.patch(  # test-quality-ok: team_member_add is module-level, not injectable into the helper
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
        roster.team_member_add,
    )

    with pytest.raises(SCIMRosterSyncError):
        await _handle_team_membership_changes(
            user_id="test-user",
            existing_teams=["team-kept"],
            new_teams=list(requested_teams),
        )

    assert roster.teams == tuple(team for team in requested_teams if team not in {"team-kept", "team-missing"})


@pytest.mark.asyncio
async def test_update_user_success(mocker):
    """Should successfully update user with PUT request"""
    # Mock existing user
    existing_user = mocker.MagicMock()
    existing_user.teams = ["old-team"]

    # Mock updated user
    updated_user = {
        "user_id": "test-user",
        "user_email": "updated@example.com",
        "user_alias": "Updated User",
        "teams": ["new-team"],
        "metadata": '{"scim_metadata": {"givenName": "Updated", "familyName": "User"}}',
    }

    # Mock SCIM user for request
    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="test-user",
        name=SCIMUserName(familyName="User", givenName="Updated"),
        emails=[SCIMUserEmail(value="updated@example.com")],
        groups=[SCIMUserGroup(value="new-team")],
    )

    # Mock SCIM user for response
    response_scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        id="test-user",
        userName="test-user",
        name=SCIMUserName(familyName="User", givenName="Updated"),
        emails=[SCIMUserEmail(value="updated@example.com")],
    )

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=_every_team_exists)

    # Mock dependencies
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=response_scim_user),
    )

    # Call update_user
    result = await update_user(user_id="test-user", user=scim_user)

    # Verify result
    assert result == response_scim_user

    # Verify database update was called with correct data
    mock_prisma_client.db.litellm_usertable.update.assert_called_once()
    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert call_args[1]["where"] == {"user_id": "test-user"}
    assert call_args[1]["data"]["user_email"] == "updated@example.com"


@pytest.mark.asyncio
async def test_update_user_put_with_valueless_entitlements_deactivates_user(scim_test_client, mocker):
    existing_user = mocker.MagicMock()
    existing_user.teams = []
    existing_user.metadata = {"scim_active": True}

    updated_user = {
        "user_id": "suspend-me",
        "user_email": "suspend@example.com",
        "user_alias": None,
        "teams": [],
        "metadata": "{}",
    }
    response_scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        id="suspend-me",
        userName="suspend-me",
        active=False,
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)

    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )
    set_keys_blocked_mock = mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._set_user_keys_blocked",
        AsyncMock(return_value=1),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=response_scim_user),
    )

    async with scim_test_client as client:
        response = await client.put(
            "/scim/v2/Users/suspend-me",
            json={
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                "userName": "suspend-me",
                "emails": [{"value": "suspend@example.com", "primary": True}],
                "entitlements": [{"groups": ["S0506MKA55L", "S0506MKA56M"]}],
                "roles": [{"display": "Viewer"}],
                "active": False,
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["active"] is False

    written_metadata = json.loads(mock_prisma_client.db.litellm_usertable.update.call_args.kwargs["data"]["metadata"])
    assert written_metadata["scim_active"] is False
    assert written_metadata["scim_entitlements"] == [{"groups": ["S0506MKA55L", "S0506MKA56M"]}]
    assert written_metadata["scim_roles"] == [{"display": "Viewer"}]
    set_keys_blocked_mock.assert_awaited_once_with(user_id="suspend-me", blocked=True)


@pytest.mark.asyncio
async def test_update_user_put_deactivates_and_blocks_keys_when_a_group_has_no_team(
    mocker: MockerFixture, scim_test_client: AsyncClient
) -> None:
    existing_user: Final = mocker.MagicMock()
    existing_user.teams = []
    existing_user.metadata = {}

    mock_prisma_client: Final = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(
        return_value={"user_id": "leaver", "user_email": "leaver@example.com", "teams": [], "metadata": "{}"}
    )
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[])
    mock_patch_team_membership: Final = mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2.patch_team_membership",
        AsyncMock(),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    set_keys_blocked_mock: Final = mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._set_user_keys_blocked",
        AsyncMock(return_value=1),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(
            return_value=SCIMUser(
                schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
                id="leaver",
                userName="leaver",
                active=False,
            )
        ),
    )

    async with scim_test_client as client:
        response = await client.put(
            "/scim/v2/Users/leaver",
            json={
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                "userName": "leaver",
                "emails": [{"value": "leaver@example.com", "primary": True}],
                "groups": [{"value": "no-such-team"}],
                "active": False,
            },
        )

    assert response.status_code == 200, response.text
    update_data: Final = mock_prisma_client.db.litellm_usertable.update.call_args.kwargs["data"]
    assert json.loads(update_data["metadata"])["scim_active"] is False
    assert "teams" not in update_data
    mock_patch_team_membership.assert_not_called()
    set_keys_blocked_mock.assert_awaited_once_with(user_id="leaver", blocked=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("groups", [None, []], ids=["groups-omitted", "groups-empty"])
async def test_update_user_without_groups_preserves_memberships_and_role(mocker, monkeypatch, groups):
    """Okta profile PUTs carry no `groups` or `groups: []`; neither may drop teams (and their keys) or recompute role"""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    existing_user = mocker.MagicMock()
    existing_user.teams = ["litellm-admins", "engineering"]
    existing_user.metadata = {}

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="okta-user",
        name=SCIMUserName(familyName="Renamed", givenName="Okta"),
        emails=[SCIMUserEmail(value="okta@example.com")],
        **({} if groups is None else {"groups": groups}),
    )
    response_scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        id="okta-user",
        userName="okta-user",
        emails=[SCIMUserEmail(value="okta@example.com")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={"user_id": "okta-user"})

    mocker.patch(  # test-quality-ok: update_user's collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(  # test-quality-ok: update_user's collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(  # test-quality-ok: update_user's collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=response_scim_user),
    )
    patch_membership = mocker.patch(  # test-quality-ok: roster writes are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2.patch_team_membership",
        AsyncMock(),
    )

    result = await update_user(user_id="okta-user", user=scim_user)

    assert result == response_scim_user
    patch_membership.assert_not_awaited()
    update_data = mock_prisma_client.db.litellm_usertable.update.call_args.kwargs["data"]
    assert "teams" not in update_data
    assert "user_role" not in update_data


@pytest.mark.asyncio
async def test_update_user_put_keeps_the_record_order_of_teams_the_user_already_has(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.proxy_server import proxy_config

    async def no_scim_admin_group() -> dict[str, object]:
        return {}

    monkeypatch.setattr(proxy_config, "get_config", no_scim_admin_group)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    existing_user: Final = mocker.MagicMock()
    existing_user.teams = ["team-zeta", "team-alpha", "team-kappa"]
    existing_user.metadata = {}
    scim_user: Final = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="order-user",
        emails=[SCIMUserEmail(value="order@example.com")],
        groups=[
            SCIMUserGroup(value="team-mu"),
            SCIMUserGroup(value="team-kappa"),
            SCIMUserGroup(value="team-beta"),
            SCIMUserGroup(value="team-zeta"),
        ],
    )
    mock_prisma_client: Final = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={"user_id": "order-user"})
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=_every_team_exists)
    mocker.patch(  # test-quality-ok: update_user's collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(  # test-quality-ok: update_user's collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(  # test-quality-ok: update_user's collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )
    patch_membership: Final = mocker.patch(  # test-quality-ok: roster writes are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2.patch_team_membership",
        AsyncMock(),
    )

    await update_user(user_id="order-user", user=scim_user)

    patch_membership.assert_awaited_once_with(
        user_id="order-user",
        teams_ids_to_add_user_to=["team-mu", "team-beta"],
        teams_ids_to_remove_user_from=["team-alpha"],
        raise_on_error=True,
    )
    update_data: Final = mock_prisma_client.db.litellm_usertable.update.call_args.kwargs["data"]
    assert "teams" not in update_data


@pytest.mark.asyncio
async def test_update_user_not_found(mocker):
    """Should raise 404 when user doesn't exist"""
    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="nonexistent-user",
        name=SCIMUserName(familyName="User", givenName="Test"),
        emails=[SCIMUserEmail(value="test@example.com")],
    )

    # Mock dependencies to raise HTTPException for user not found
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mocker.MagicMock()),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(side_effect=HTTPException(status_code=404, detail={"error": "User not found"})),
    )

    # Should raise ProxyException (which wraps the HTTPException)
    with pytest.raises(ProxyException):
        await update_user(user_id="nonexistent-user", user=scim_user)


@pytest.mark.asyncio
async def test_patch_user_success(mocker):
    """Should successfully patch user with PATCH request"""
    # Mock existing user
    existing_user = mocker.MagicMock()
    existing_user.teams = ["team1"]
    existing_user.metadata = {}

    # Mock updated user
    updated_user = {
        "user_id": "test-user",
        "user_alias": "Patched User",
        "teams": ["team1", "team2"],
        "metadata": '{"scim_metadata": {}}',
    }

    # Mock patch operations
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[
            SCIMPatchOperation(op="replace", path="displayName", value="Patched User"),
            SCIMPatchOperation(op="add", path="groups", value=[{"value": "team2"}]),
        ],
    )

    # Mock response SCIM user
    response_scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        id="test-user",
        userName="test-user",
        name=SCIMUserName(familyName="User", givenName="Patched"),
    )

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=_every_team_exists)

    # Mock dependencies
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=response_scim_user),
    )

    # Call patch_user
    result = await patch_user(user_id="test-user", patch_ops=patch_ops)

    # Verify result
    assert result == response_scim_user

    # Verify database update was called
    mock_prisma_client.db.litellm_usertable.update.assert_called_once()
    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert call_args[1]["where"] == {"user_id": "test-user"}


@pytest.mark.asyncio
async def test_patch_user_not_found(mocker):
    """Should raise 404 when user doesn't exist for patch"""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="replace", path="displayName", value="New Name")],
    )

    # Mock dependencies to raise HTTPException for user not found
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mocker.MagicMock()),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(side_effect=HTTPException(status_code=404, detail={"error": "User not found"})),
    )

    # Should raise ProxyException (which wraps the HTTPException)
    with pytest.raises(ProxyException):
        await patch_user(user_id="nonexistent-user", patch_ops=patch_ops)


@pytest.mark.asyncio
async def test_get_service_provider_config(mocker):
    """Test the get_service_provider_config endpoint"""
    # Mock the Request object
    mock_request = mocker.MagicMock()
    mock_request.url = "https://example.com/scim/v2/ServiceProviderConfig"

    # Call the endpoint
    result = await get_service_provider_config(mock_request)

    # Verify it returns the correct response
    assert isinstance(result, SCIMServiceProviderConfig)
    assert result.schemas == ["urn:ietf:params:scim:schemas:core:2.0:ServiceProviderConfig"]
    assert result.patch.supported is True
    assert result.bulk.supported is False
    assert result.meta is not None
    assert result.meta["resourceType"] == "ServiceProviderConfig"


@pytest.mark.asyncio
async def test_update_group_metadata_serialization_issue(mocker):
    """
    Test that update_group properly serializes metadata to avoid Prisma DataError.

    This test reproduces the issue where metadata was passed as a dict instead of
    a JSON string, causing: "Invalid argument type. `metadata` should be of any
    of the following types: `JsonNullValueInput`, `Json`"
    """
    from litellm.proxy.management_endpoints.scim.scim_v2 import update_group
    from litellm.types.proxy.management_endpoints.scim_v2 import SCIMGroup, SCIMMember

    # Create test data
    group_id = "test-group-id"
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Test Group",
        members=[SCIMMember(value="user1", display="User One")],
    )

    # Mock existing team with metadata
    mock_existing_team = mocker.MagicMock()
    mock_existing_team.team_id = group_id
    mock_existing_team.team_alias = "Old Group Name"
    mock_existing_team.members = ["user1"]
    mock_existing_team.metadata = {"existing_key": "existing_value"}
    mock_existing_team.created_at = None
    mock_existing_team.updated_at = None

    # Mock updated team response
    mock_updated_team = mocker.MagicMock()
    mock_updated_team.team_id = group_id
    mock_updated_team.team_alias = "Test Group"
    mock_updated_team.members = ["user1"]
    mock_updated_team.created_at = None
    mock_updated_team.updated_at = None

    # Create a properly structured mock for the prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()

    # Mock team operations
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=mock_existing_team)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_updated_team)

    # Mock user operations
    mock_user = mocker.MagicMock()
    mock_user.user_id = "user1"
    mock_user.user_email = "user1@example.com"  # Add proper string value for user_email
    mock_user.teams = [group_id]
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mock_user)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=mock_user)

    # Mock the _get_prisma_client_or_raise_exception to return our mock
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    _stub_roster_sync(mocker)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    # Mock the transformation function
    mock_scim_group_response = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Test Group",
        members=[SCIMMember(value="user1", display="User One")],
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(return_value=mock_scim_group_response),
    )

    # Call the function that had the bug
    await update_group(group_id=group_id, group=scim_group)

    # Verify the team update was called
    mock_prisma_client.db.litellm_teamtable.update.assert_called_once()

    # Get the call arguments to verify metadata serialization
    call_args = mock_prisma_client.db.litellm_teamtable.update.call_args
    update_data = call_args[1]["data"]

    # Verify that metadata is properly serialized as a string, not a dict
    # This is the critical check that would have caught the original bug
    assert "metadata" in update_data
    metadata = update_data["metadata"]

    # The fix should ensure metadata is serialized as a JSON string
    assert isinstance(metadata, str), f"metadata should be a JSON string, but got {type(metadata)}"

    # Verify we can parse it back to verify it contains the expected data
    import json

    parsed_metadata = json.loads(metadata)
    assert "existing_key" in parsed_metadata
    assert "scim_data" in parsed_metadata


@pytest.mark.asyncio
async def test_team_membership_management(mocker):
    """members_with_roles is the source of truth for a team's member ids."""
    from litellm.proxy._types import Member
    from litellm.proxy.management_endpoints.scim.scim_v2 import (
        _get_team_member_user_ids_from_team,
    )

    # Mock team with members_with_roles as source of truth
    mock_team = mocker.MagicMock()
    mock_team.members_with_roles = [
        Member(user_id="user1", role="user"),
        Member(user_id="user2", role="user"),
    ]
    mock_team.members = ["user1", "user2", "user3"]  # This should be ignored

    # Test that members_with_roles is source of truth
    member_ids = await _get_team_member_user_ids_from_team(mock_team)
    assert set(member_ids) == {"user1", "user2"}
    assert "user3" not in member_ids  # Should not be included even though in members


@pytest.mark.asyncio
async def test_update_group_e2e(mocker):
    """
    End-to-end test for update_group endpoint:
    - Updates group metadata (displayName)
    - Handles complete member replacement (add/remove members)
    - Verifies members_with_roles is updated as source of truth
    - Tests the full flow from SCIM request to database updates
    """
    from litellm.proxy._types import LiteLLM_TeamTable, Member
    from litellm.proxy.management_endpoints.scim.scim_transformations import (
        ScimTransformations,
    )

    # Setup test data
    group_id = "test-team-123"

    # Mock existing team in database
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Old Team Name",
        members=["user1", "user2"],  # This should be ignored
        members_with_roles=[
            Member(user_id="user1", role="user"),
            Member(user_id="user2", role="user"),
        ],
        metadata={"existing_key": "existing_value"},
    )

    # Mock updated SCIM group request
    scim_group_update = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Updated Team Name",
        members=[
            SCIMMember(value="user2", display="User Two"),  # Keep user2
            SCIMMember(value="user3", display="User Three"),  # Add user3
            SCIMMember(value="user4", display="User Four"),  # Add user4
        ],
    )

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()

    # Mock database operations
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())

    # Mock the updated team that gets returned from database
    updated_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Updated Team Name",
        members=["user2", "user3", "user4"],
        members_with_roles=[
            Member(user_id="user2", role="user"),
            Member(user_id="user3", role="user"),
            Member(user_id="user4", role="user"),
        ],
        metadata={
            "existing_key": "existing_value",
            "scim_data": scim_group_update.model_dump(),
        },
    )
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=updated_team)
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(side_effect=[existing_team, updated_team])

    # Mock user validation (all users exist)
    mock_user = mocker.MagicMock()
    mock_users: Final = tuple(LiteLLM_UserTable(user_id=user_id) for user_id in ("user2", "user3", "user4"))
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mock_user)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    # Mock dependencies
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    sync_mock = _stub_roster_sync(mocker)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    # Mock SCIM transformation
    expected_scim_response = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Updated Team Name",
        members=[
            SCIMMember(value="user2", display="user2"),
            SCIMMember(value="user3", display="user3"),
            SCIMMember(value="user4", display="user4"),
        ],
    )
    mocker.patch.object(
        ScimTransformations,
        "transform_litellm_team_to_scim_group",
        AsyncMock(return_value=expected_scim_response),
    )

    # Execute the update_group function
    result = await update_group(group_id=group_id, group=scim_group_update)

    # Verify database update was called with correct data
    mock_prisma_client.db.litellm_teamtable.update.assert_called_once()
    update_call_args = mock_prisma_client.db.litellm_teamtable.update.call_args

    # Check the update parameters
    assert update_call_args[1]["where"]["team_id"] == group_id
    update_data = update_call_args[1]["data"]
    assert update_data["team_alias"] == "Updated Team Name"

    # Verify metadata includes both existing data and SCIM data
    metadata_str = update_data["metadata"]
    import json

    metadata = json.loads(metadata_str)
    assert metadata["existing_key"] == "existing_value"
    assert "scim_data" in metadata
    assert metadata["scim_data"]["displayName"] == "Updated Team Name"

    assert sync_mock.await_args_list == [
        call(
            group_id,
            RosterTarget(member_ids=frozenset({"user2", "user3", "user4"})),
            "scim_group_membership",
            mock_prisma_client,
        )
    ]

    # Verify the response
    assert result.id == group_id
    assert result.displayName == "Updated Team Name"
    assert len(result.members) == 3

    # Verify SCIM transformation was called with updated team
    ScimTransformations.transform_litellm_team_to_scim_group.assert_called_once_with(updated_team)


def _rows_by_exact_id(
    user_row: Callable[[Mapping[str, str]], LiteLLM_UserTable | MagicMock | None],
) -> Callable[..., tuple[LiteLLM_UserTable | MagicMock, ...]]:
    """``find_many`` stand-in for a table where members match only exact user ids."""

    def rows(where: Mapping[str, object], take: int | None = None) -> tuple[LiteLLM_UserTable, ...]:
        clauses: Final = where["OR"]
        assert isinstance(clauses, list)
        fields: Final = tuple(next(iter(clause)) for clause in clauses)
        assert fields == ("user_id", "sso_user_id", "user_email"), fields
        user_filter: Final = clauses[0]["user_id"]
        assert isinstance(user_filter, dict)
        assert tuple(user_filter) == ("in",)
        values: Final = user_filter["in"]
        assert isinstance(values, list)
        assert all(isinstance(value, str) for value in values)
        found: Final = tuple(user_row({"user_id": value}) for value in values)
        return tuple(row for row in found if row is not None)

    return rows


def _user_row_for(where: Mapping[str, str]) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(user_id=where["user_id"])


@pytest.mark.asyncio
async def test_create_group_with_nonexistent_users_rejects(mocker, monkeypatch):
    """
    Test that creating a group with non-existent users is rejected when scim_upsert_user is False.
    Per SCIM 2.0 protocol, users must exist before being added to groups.
    This prevents security issues where users not assigned to app get provisioned via group membership.
    """

    # Mock the feature flag to False (SCIM 2.0 strict mode)
    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": False}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    # Test data
    group_id = "test-group-123"
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Test Group",
        members=[
            SCIMMember(value="existing-user", display="Existing User"),  # This user exists
            SCIMMember(value="new-user-1", display="New User 1"),  # This user doesn't exist
            SCIMMember(value="new-user-2", display="New User 2"),  # This user doesn't exist
        ],
    )

    #########################################################
    # We expect the request to be rejected with 400 error
    #########################################################

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()

    # Mock team operations - team doesn't exist yet
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())

    # Mock user lookup - only existing-user exists
    def mock_user_lookup(where):
        user_id = where["user_id"]
        if user_id == "existing-user":
            mock_user = mocker.MagicMock()
            mock_user.user_id = user_id
            return mock_user
        return None  # new-user-1 and new-user-2 don't exist

    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(mock_user_lookup))

    # Mock dependencies
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    # Execute the create_group function - should raise ProxyException
    with pytest.raises(ProxyException) as exc_info:
        await create_group(group=scim_group)

    # Verify it's a 400 Bad Request
    assert int(exc_info.value.code) == 400
    assert "does not exist" in str(exc_info.value.message)
    assert "new-user-1" in str(exc_info.value.message) or "new-user-2" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_update_group_with_nonexistent_users_rejects(mocker, monkeypatch):
    """
    Test that updating a group with non-existent users is rejected when scim_upsert_user is False.
    Per SCIM 2.0 protocol, users must exist before being added to groups.
    """

    # Mock the feature flag to False (SCIM 2.0 strict mode)
    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": False}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    # Test data
    group_id = "existing-group-456"

    # Mock existing team
    mock_existing_team = mocker.MagicMock()
    mock_existing_team.team_id = group_id
    mock_existing_team.team_alias = "Old Group Name"
    mock_existing_team.members = ["old-user"]
    mock_existing_team.members_with_roles = [{"user_id": "old-user", "role": "user"}]
    mock_existing_team.metadata = {"existing": "data"}

    # SCIM group update request
    scim_group_update = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Updated Group Name",
        members=[
            SCIMMember(value="existing-user", display="Existing User"),  # This user exists
            SCIMMember(value="new-user-3", display="New User 3"),  # This user doesn't exist
            SCIMMember(value="new-user-4", display="New User 4"),  # This user doesn't exist
        ],
    )

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()

    # Mock team operations
    def mock_team_lookup(where):
        return mock_existing_team if where["team_id"] == group_id else None

    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(side_effect=mock_team_lookup)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())

    # Mock updated team response
    mock_updated_team = mocker.MagicMock()
    mock_updated_team.team_id = group_id
    mock_updated_team.team_alias = "Updated Group Name"
    mock_updated_team.members = ["existing-user", "new-user-3", "new-user-4"]
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=mock_updated_team)

    # Mock user lookup - only existing-user exists
    def mock_user_lookup(where):
        user_id = where["user_id"]
        if user_id == "existing-user":
            mock_user = mocker.MagicMock()
            mock_user.user_id = user_id
            return mock_user
        return None  # new-user-3 and new-user-4 don't exist

    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(mock_user_lookup))

    # Mock dependencies
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_team_exists",
        AsyncMock(return_value=mock_existing_team),
    )

    # Execute the update_group function - should raise ProxyException
    with pytest.raises(ProxyException) as exc_info:
        await update_group(group_id=group_id, group=scim_group_update)

    # Verify it's a 400 Bad Request
    assert int(exc_info.value.code) == 400
    assert "does not exist" in str(exc_info.value.message)
    assert "new-user-3" in str(exc_info.value.message) or "new-user-4" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_create_group_with_nonexistent_users_creates_when_flag_true(mocker, monkeypatch):
    """
    Test that creating a group with non-existent users creates them when scim_upsert_user is True.
    This preserves backward compatible behavior.
    """

    # Mock the feature flag to True (backward compatible mode)
    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": True}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    # Test data
    group_id = "test-group-123"
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Test Group",
        members=[
            SCIMMember(value="existing-user", display="Existing User"),  # This user exists
            SCIMMember(value="new-user-1", display="New User 1"),  # This user doesn't exist - should be created
            SCIMMember(value="new-user-2", display="New User 2"),  # This user doesn't exist - should be created
        ],
    )

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()

    # Mock team operations - team doesn't exist yet
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())

    # Mock user lookup - only existing-user exists initially
    def mock_user_lookup(where):
        user_id = where["user_id"]
        if user_id == "existing-user":
            mock_user = mocker.MagicMock()
            mock_user.user_id = user_id
            return mock_user
        return None  # new-user-1 and new-user-2 don't exist

    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(mock_user_lookup))

    # Mock user creation
    created_user_1 = NewUserResponse(user_id="new-user-1", key="test-key-1")
    created_user_2 = NewUserResponse(user_id="new-user-2", key="test-key-2")
    mock_create_user = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(side_effect=[created_user_1, created_user_2]),
    )

    # Mock new_team
    mock_team = mocker.MagicMock()
    mock_team.team_id = group_id
    mock_new_team = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_team",
        AsyncMock(return_value=mock_team),
    )

    _stub_roster_sync(mocker)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    # Mock transformation
    mock_scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Test Group",
        members=[],
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(return_value=mock_scim_group),
    )

    # Mock dependencies
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    # Execute the create_group function - should succeed
    await create_group(group=scim_group)

    # Verify users were created
    assert mock_create_user.call_count == 2
    assert mock_create_user.call_args_list[0].kwargs["user_id"] == "new-user-1"
    assert mock_create_user.call_args_list[1].kwargs["user_id"] == "new-user-2"

    # Verify team was created
    mock_new_team.assert_called_once()


@pytest.mark.asyncio
async def test_extract_group_member_ids_with_flag_true_creates_users(mocker, monkeypatch):
    """
    Test that _extract_group_member_ids creates users when scim_upsert_user is True.
    """

    # Mock the feature flag to True (backward compatible mode)
    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": True}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    # Test data
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="test-group",
        displayName="Test Group",
        members=[
            SCIMMember(value="existing-user", display="Existing User"),  # This user exists
            SCIMMember(value="new-user-1", display="New User 1"),  # This user doesn't exist - should be created
        ],
    )

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())

    # Mock user lookup - only existing-user exists initially
    def mock_user_lookup(where):
        user_id = where["user_id"]
        if user_id == "existing-user":
            mock_user = mocker.MagicMock()
            mock_user.user_id = user_id
            return mock_user
        return None  # new-user-1 doesn't exist

    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(mock_user_lookup))

    # Mock user creation
    created_user = NewUserResponse(user_id="new-user-1", key="test-key-1")
    mock_create_user = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=created_user),
    )

    # Mock dependencies
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    # Execute the function
    result = await _extract_group_member_ids(scim_group)

    # Verify result
    assert "existing-user" in result.existing_member_ids
    assert "existing-user" in result.all_member_ids
    assert "new-user-1" in result.all_member_ids
    assert len(result.created_users) == 1

    # Verify user was created
    mock_create_user.assert_called_once_with(user_id="new-user-1", created_via="scim_group_membership")


@pytest.mark.asyncio
async def test_extract_group_member_ids_with_flag_false_rejects(mocker, monkeypatch):
    """
    Test that _extract_group_member_ids rejects non-existent users when scim_upsert_user is False.
    """

    # Mock the feature flag to False (SCIM 2.0 strict mode)
    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": False}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    # Test data
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="test-group",
        displayName="Test Group",
        members=[
            SCIMMember(value="existing-user", display="Existing User"),  # This user exists
            SCIMMember(value="new-user-1", display="New User 1"),  # This user doesn't exist - should be rejected
        ],
    )

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())

    # Mock user lookup - only existing-user exists
    def mock_user_lookup(where):
        user_id = where["user_id"]
        if user_id == "existing-user":
            mock_user = mocker.MagicMock()
            mock_user.user_id = user_id
            return mock_user
        return None  # new-user-1 doesn't exist

    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(mock_user_lookup))

    # Mock dependencies
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    # Execute the function - should raise HTTPException
    with pytest.raises(HTTPException) as exc_info:
        await _extract_group_member_ids(scim_group)

    # Verify it's a 400 Bad Request
    assert exc_info.value.status_code == 400
    assert "does not exist" in str(exc_info.value.detail)
    assert "new-user-1" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_process_group_patch_operations_with_flag_true_creates_users(mocker, monkeypatch):
    """
    Test that _process_group_patch_operations creates users when scim_upsert_user is True.
    """

    # Mock the feature flag to True (backward compatible mode)
    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": True}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    # Test data
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "new-user-1"}])],
    )

    # Mock existing team
    mock_existing_team = mocker.MagicMock()
    mock_existing_team.members = []
    mock_existing_team.metadata = {}

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()

    # Mock user lookup - new-user-1 doesn't exist
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())

    # Mock user creation
    created_user = NewUserResponse(user_id="new-user-1", key="test-key-1")
    mock_create_user = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=created_user),
    )

    # Execute the function
    update_data, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=mock_existing_team,
        prisma_client=mock_prisma_client,
    )

    # Verify result
    assert "new-user-1" in final_members

    # Verify user was created
    mock_create_user.assert_called_once_with(user_id="new-user-1", created_via="scim_group_patch")


@pytest.mark.asyncio
async def test_process_group_patch_operations_with_flag_false_rejects(mocker, monkeypatch):
    """
    Test that _process_group_patch_operations rejects non-existent users when scim_upsert_user is False.
    """

    # Mock the feature flag to False (SCIM 2.0 strict mode)
    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": False}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    # Test data
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "new-user-1"}])],
    )

    # Mock existing team
    mock_existing_team = mocker.MagicMock()
    mock_existing_team.members = []
    mock_existing_team.metadata = {}

    # Mock prisma client
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()

    # Mock user lookup - new-user-1 doesn't exist
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=[])
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())

    # Execute the function - should raise HTTPException
    with pytest.raises(HTTPException) as exc_info:
        await _process_group_patch_operations(
            patch_ops=patch_ops,
            existing_team=mock_existing_team,
            prisma_client=mock_prisma_client,
        )

    # Verify it's a 400 Bad Request
    assert exc_info.value.status_code == 400
    assert "does not exist" in str(exc_info.value.detail)
    assert "new-user-1" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_create_user_grants_admin_when_in_scim_admin_group(mocker, monkeypatch):
    """When scim_admin_group is configured and a created user's groups include it,
    the user is provisioned as PROXY_ADMIN."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="new-admin",
        emails=[SCIMUserEmail(value="new-admin@example.com")],
        groups=[SCIMUserGroup(value="litellm-admins", display="LiteLLM Admins")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    new_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id="new-admin")),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await create_user(user=scim_user)

    called_args = new_user_mock.call_args.kwargs["data"]
    assert called_args.user_role == LitellmUserRoles.PROXY_ADMIN


@pytest.mark.asyncio
async def test_create_user_keeps_default_when_not_in_scim_admin_group(mocker, monkeypatch):
    """When scim_admin_group is configured but the user's groups don't include it,
    the user keeps the non-admin default role."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="regular-user",
        emails=[SCIMUserEmail(value="regular@example.com")],
        groups=[SCIMUserGroup(value="engineering", display="Engineering")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    new_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id="regular-user")),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await create_user(user=scim_user)

    called_args = new_user_mock.call_args.kwargs["data"]
    assert called_args.user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


@pytest.mark.asyncio
async def test_update_user_demotes_admin_when_removed_from_scim_admin_group(mocker, monkeypatch):
    """Core demotion test: a PUT whose new groups no longer include the configured
    admin group must re-evaluate the role and write the non-admin default, so an
    admin removed from the IdP group is demoted without re-login."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    existing_user = mocker.MagicMock()
    existing_user.teams = ["litellm-admins"]
    existing_user.metadata = {}

    updated_user = {
        "user_id": "demote-me",
        "user_email": "demote@example.com",
        "user_alias": None,
        "teams": ["engineering"],
        "metadata": "{}",
    }

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="demote-me",
        emails=[SCIMUserEmail(value="demote@example.com")],
        groups=[SCIMUserGroup(value="engineering", display="Engineering")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=_every_team_exists)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await update_user(user_id="demote-me", user=scim_user)

    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert call_args[1]["data"]["user_role"] == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


@pytest.mark.asyncio
async def test_update_user_does_not_force_role_when_scim_admin_group_unset(mocker, monkeypatch):
    """When scim_admin_group is unset, PUT must not touch user_role (current
    behavior preserved)."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    existing_user = mocker.MagicMock()
    existing_user.teams = ["litellm-admins"]
    existing_user.metadata = {}

    updated_user = {
        "user_id": "no-touch",
        "user_email": "no-touch@example.com",
        "user_alias": None,
        "teams": ["litellm-admins"],
        "metadata": "{}",
    }

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="no-touch",
        emails=[SCIMUserEmail(value="no-touch@example.com")],
        groups=[SCIMUserGroup(value="litellm-admins", display="LiteLLM Admins")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await update_user(user_id="no-touch", user=scim_user)

    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert "user_role" not in call_args[1]["data"]


@pytest.mark.asyncio
async def test_update_user_keeps_the_admin_role_from_a_group_with_no_team_named_like_the_scim_admin_group(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config() -> dict[str, dict[str, str]]:
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    existing_user: Final = mocker.MagicMock()
    existing_user.teams = []
    existing_user.metadata = {}
    scim_user: Final = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="an-admin",
        emails=[SCIMUserEmail(value="an-admin@example.com")],
        groups=[SCIMUserGroup(value="no-such-team", display="litellm-admins")],
    )

    mock_prisma_client: Final = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(
        return_value={"user_id": "an-admin", "teams": [], "metadata": "{}"}
    )
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[])
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await update_user(user_id="an-admin", user=scim_user)

    update_data: Final = mock_prisma_client.db.litellm_usertable.update.call_args.kwargs["data"]
    assert update_data["user_role"] == LitellmUserRoles.PROXY_ADMIN
    assert "teams" not in update_data


@pytest.mark.asyncio
async def test_update_user_demotes_when_default_params_lack_user_role(mocker, monkeypatch):
    """Regression: default_internal_user_params set without a user_role key must
    still resolve to the non-admin default on demotion, not silently skip and
    leave the user PROXY_ADMIN."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", {"max_budget": 10}, raising=False)

    existing_user = mocker.MagicMock()
    existing_user.teams = ["litellm-admins"]
    existing_user.metadata = {}

    updated_user = {
        "user_id": "demote-me",
        "user_email": "demote@example.com",
        "user_alias": None,
        "teams": ["engineering"],
        "metadata": "{}",
    }

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="demote-me",
        emails=[SCIMUserEmail(value="demote@example.com")],
        groups=[SCIMUserGroup(value="engineering", display="Engineering")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=_every_team_exists)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )

    await update_user(user_id="demote-me", user=scim_user)

    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert call_args[1]["data"]["user_role"] == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


@pytest.mark.asyncio
async def test_patch_user_demotes_admin_when_removed_from_scim_admin_group(mocker, monkeypatch):
    """PATCH that drops the admin team from the resulting team set must write the
    non-admin default, mirroring the PUT demotion path."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    existing_user = mocker.MagicMock()
    existing_user.teams = ["litellm-admins"]
    existing_user.metadata = {}

    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="replace", path="groups", value=[{"value": "engineering"}])],
    )

    updated_user = {
        "user_id": "demote-me",
        "user_alias": None,
        "teams": ["engineering"],
        "metadata": "{}",
    }

    engineering_team = mocker.MagicMock()
    engineering_team.team_alias = "Engineering"

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=engineering_team)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=_every_team_exists)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(
            return_value=SCIMUser(
                schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
                userName="demote-me",
            )
        ),
    )

    await patch_user(user_id="demote-me", patch_ops=patch_ops)

    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert call_args[1]["data"]["user_role"] == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


@pytest.mark.asyncio
async def test_patch_user_grants_admin_by_team_display_name(mocker, monkeypatch):
    """PATCH carries groups as team ids, so admin-group matching must fall back to
    each team's display name; an admin group configured as a human-readable alias
    grants PROXY_ADMIN even when the team id differs."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "LiteLLM Admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    existing_user = mocker.MagicMock()
    existing_user.teams = []
    existing_user.metadata = {}

    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="replace", path="groups", value=[{"value": "team-abc-123"}])],
    )

    updated_user = {
        "user_id": "promote-me",
        "user_alias": None,
        "teams": ["team-abc-123"],
        "metadata": "{}",
    }

    admin_team = mocker.MagicMock()
    admin_team.team_alias = "LiteLLM Admins"

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_user)
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=admin_team)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=_every_team_exists)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(
            return_value=SCIMUser(
                schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
                userName="promote-me",
            )
        ),
    )

    await patch_user(user_id="promote-me", patch_ops=patch_ops)

    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert call_args[1]["data"]["user_role"] == LitellmUserRoles.PROXY_ADMIN


def _member_row(mocker, user_id: str, teams: Sequence[str]) -> MagicMock:
    row = mocker.MagicMock()
    row.user_id = user_id
    row.teams = list(teams)
    return row


def _scim_admin_prisma(mocker, *, user_teams, teammates: Sequence[tuple[str, Sequence[str]]] = ()):
    """Prisma double and its one transaction, in which the user resolves to user_teams,
    ``teammates`` are further (user_id, teams) rows, and teams expose an alias equal to
    their id. Only the transaction answers reads, so a role written outside it fails the
    role-recompute helper tests."""
    user = _member_row(mocker, "member-1", user_teams)
    members = (user, *(_member_row(mocker, user_id, teams) for user_id, teams in teammates))

    def _team_find_unique(where):
        team = mocker.MagicMock()
        team.team_id = where["team_id"]
        team.team_alias = where["team_id"]
        return team

    def _teams_find_many(where):
        return tuple(_team_find_unique({"team_id": team_id}) for team_id in where["team_id"]["in"])

    def _users_find_many(where):
        return tuple(member for member in members if member.user_id in where["user_id"]["in"])

    tx = mocker.MagicMock()
    tx.query_raw = AsyncMock(return_value=[])
    tx.execute_raw = AsyncMock(return_value=1)
    tx.litellm_usertable.find_many = AsyncMock(side_effect=_users_find_many)
    tx.litellm_usertable.update = AsyncMock(return_value=user)
    tx.litellm_teamtable.find_many = AsyncMock(side_effect=_teams_find_many)

    @asynccontextmanager
    async def _tx(timeout=None):
        yield tx

    prisma = mocker.MagicMock()
    prisma.tx = _tx
    return prisma, tx


@pytest.mark.asyncio
async def test_recompute_scim_member_roles_demotes_when_not_in_admin_group(mocker, monkeypatch):
    """The shared recompute helper writes the non-admin default for a member whose
    resulting teams no longer include the configured admin group."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    prisma, tx = _scim_admin_prisma(mocker, user_teams=["engineering"])

    await _recompute_scim_member_roles(prisma, ["member-1"])

    tx.execute_raw.assert_awaited_once_with(ANY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, ["member-1"])


@pytest.mark.asyncio
async def test_recompute_scim_member_roles_grants_when_in_admin_group(mocker, monkeypatch):
    """The shared recompute helper grants PROXY_ADMIN when a member's resulting
    teams include the configured admin group."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    prisma, tx = _scim_admin_prisma(mocker, user_teams=["litellm-admins"])

    await _recompute_scim_member_roles(prisma, ["member-1"])

    tx.execute_raw.assert_awaited_once_with(ANY, LitellmUserRoles.PROXY_ADMIN, ["member-1"])


@pytest.mark.asyncio
async def test_recompute_scim_member_roles_stops_serving_a_demoted_members_cached_admin_role(mocker, monkeypatch):
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)
    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.user("member-1"), value={"user_id": "member-1", "user_role": LitellmUserRoles.PROXY_ADMIN.value}
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    prisma, tx = _scim_admin_prisma(mocker, user_teams=["engineering"])

    await _recompute_scim_member_roles(prisma, ["member-1"])

    tx.execute_raw.assert_awaited_once_with(ANY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, ["member-1"])
    assert await cache.async_get_cache(key=AuthObject.user("member-1")) is None


@pytest.mark.asyncio
async def test_recompute_scim_member_roles_noop_when_admin_group_unset(mocker, monkeypatch):
    """With scim_admin_group unset the recompute helper must not touch any role,
    preserving current behavior for SCIM group writes."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    prisma, tx = _scim_admin_prisma(mocker, user_teams=["litellm-admins"])

    await _recompute_scim_member_roles(prisma, ["member-1"])

    tx.execute_raw.assert_not_called()
    tx.litellm_usertable.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_group_recomputes_roles_for_changed_members(mocker):
    """PUT /Groups must recompute the global role for every member whose
    membership changed, so an admin dropped from the admin group is demoted."""
    from litellm.proxy._types import LiteLLM_TeamTable, Member
    from litellm.proxy.management_endpoints.scim.scim_transformations import (
        ScimTransformations,
    )

    group_id = "test-team-123"
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Admins",
        members=["user1", "user2"],
        members_with_roles=[
            Member(user_id="user1", role="user"),
            Member(user_id="user2", role="user"),
        ],
        metadata={},
    )
    scim_group_update = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Admins",
        members=[SCIMMember(value="user2"), SCIMMember(value="user3")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mocker.MagicMock())
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    _stub_roster_sync(mocker, existing_team)
    recompute_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch.object(
        ScimTransformations,
        "transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group_update),
    )

    await update_group(group_id=group_id, group=scim_group_update)

    recompute_mock.assert_awaited_once()
    assert set(recompute_mock.call_args[0][1]) == {"user1", "user3"}


@pytest.mark.asyncio
async def test_patch_group_recomputes_roles_for_changed_members(mocker):
    """PATCH /Groups must recompute the global role for every member whose
    membership changed, mirroring the PUT path."""
    from litellm.proxy._types import LiteLLM_TeamTable, Member
    from litellm.proxy.management_endpoints.scim.scim_transformations import (
        ScimTransformations,
    )

    group_id = "test-team-123"
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Admins",
        members=["user1", "user2"],
        members_with_roles=[
            Member(user_id="user1", role="user"),
            Member(user_id="user2", role="user"),
        ],
        metadata={},
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "user1"}])],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mocker.MagicMock())
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    _stub_roster_sync(mocker, existing_team)
    recompute_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch.object(
        ScimTransformations,
        "transform_litellm_team_to_scim_group",
        AsyncMock(
            return_value=SCIMGroup(
                schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
                id=group_id,
                displayName="Admins",
            )
        ),
    )

    await patch_group(group_id=group_id, patch_ops=patch_ops)

    recompute_mock.assert_awaited_once()
    assert set(recompute_mock.call_args[0][1]) == {"user1"}


_SCIM_CALLER: Final = UserAPIKeyAuth(api_key="hashed-scim-token", user_id="idp-service-user")
_ADMIN_GROUP: Final = "litellm-admins"
_DEMOTED: Final = call(ANY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, ["member-1"])


def _group_delete_mocks(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    team: LiteLLM_TeamTable | None,
    *,
    teammates: Sequence[tuple[str, Sequence[str]]] = (),
) -> tuple[MagicMock, MagicMock, AsyncMock]:
    """Prisma and its transaction, whose users are left in no team once the delete detached
    them and whose group lookup answers ``team``, plus the patched team delete, which hands
    its transaction and the roster it read under the lock, member-1 and every teammate, to
    the caller's write."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": _ADMIN_GROUP}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)
    prisma, tx = _scim_admin_prisma(mocker, user_teams=[], teammates=teammates)
    prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=prisma),
    )
    roster: Final = ("member-1", *(user_id for user_id, _ in teammates))

    async def delete_rows(
        *, before_commit: Callable[[object, tuple[str, ...]], Awaitable[None]] | None = None, **_: object
    ) -> DeletedTeams:
        if before_commit is not None:
            await before_commit(tx, roster)
        return DeletedTeams(team_ids=(_ADMIN_GROUP,))

    delete_team_mock: Final = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.delete_validated_team_rows",
        AsyncMock(side_effect=delete_rows),
    )
    return prisma, tx, delete_team_mock


def _admin_group_team() -> LiteLLM_TeamTable:
    return LiteLLM_TeamTable(team_id=_ADMIN_GROUP, members_with_roles=[Member(user_id="member-1", role="user")])


@pytest.mark.asyncio
async def test_delete_group_demotes_a_member_who_was_admin_only_through_the_deleted_group(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    """DELETE /Groups answers 204 and writes the non-admin role for a member who was
    admin only through the deleted group, once, inside the team delete."""
    _, tx, _ = _group_delete_mocks(mocker, monkeypatch, _admin_group_team())

    response: Final = await delete_group(group_id=_ADMIN_GROUP, user_api_key_dict=_SCIM_CALLER)

    assert response.status_code == 204
    assert tx.execute_raw.await_args_list == [_DEMOTED]


@pytest.mark.asyncio
async def test_delete_group_demotes_every_member_on_the_roster_the_team_delete_read_under_the_lock(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    """A member a concurrent PUT added to the admin group after this delete read the
    group is on the roster the team delete read under the lock, so the one role write
    covers that late member too."""
    _, tx, _ = _group_delete_mocks(mocker, monkeypatch, _admin_group_team(), teammates=(("member-2", ()),))

    response: Final = await delete_group(group_id=_ADMIN_GROUP, user_api_key_dict=_SCIM_CALLER)

    assert response.status_code == 204
    assert tx.execute_raw.await_args_list == [
        call(ANY, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, ["member-1", "member-2"]),
    ]


@pytest.mark.asyncio
async def test_delete_group_fails_when_the_role_writes_fail(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    """The role writes run on the team delete's transaction, so when they fail the
    request fails with them and the identity provider's retry finds the group."""
    _, tx, _ = _group_delete_mocks(mocker, monkeypatch, _admin_group_team())
    tx.execute_raw.side_effect = RuntimeError("database unavailable")

    with pytest.raises(ProxyException) as raised:
        await delete_group(group_id=_ADMIN_GROUP, user_api_key_dict=_SCIM_CALLER)

    assert raised.value.code == "500"


@pytest.mark.asyncio
async def test_delete_group_answers_404_when_a_concurrent_delete_removed_the_team_first(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    """A concurrent delete that removed the group while this one waited on the team lock
    leaves the team delete nothing to delete or report, so this request answers 404, the
    same as a group that never existed."""
    _, _, delete_team_mock = _group_delete_mocks(mocker, monkeypatch, _admin_group_team())
    delete_team_mock.side_effect = None
    delete_team_mock.return_value = DeletedTeams(team_ids=())

    with pytest.raises(ProxyException) as raised:
        await delete_group(group_id=_ADMIN_GROUP, user_api_key_dict=_SCIM_CALLER)

    assert raised.value.code == "404"


@pytest.mark.asyncio
async def test_delete_group_of_an_unknown_group_answers_404_without_deleting_or_touching_roles(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    _, tx, delete_team_mock = _group_delete_mocks(mocker, monkeypatch, None)

    with pytest.raises(ProxyException) as raised:
        await delete_group(group_id="missing-team", user_api_key_dict=_SCIM_CALLER)

    assert raised.value.code == "404"
    delete_team_mock.assert_not_awaited()
    tx.execute_raw.assert_not_called()


@pytest.mark.asyncio
async def test_delete_group_is_refused_while_the_team_holds_a_ptu_share(mocker, monkeypatch):
    """A SCIM group is a team, so an identity provider deleting one that still holds a PTU share is
    refused like /team/delete, with the team and its members' team lists left as they were."""
    from litellm import Router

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
                    "ptu_shares": {"test-team-123": 30, "team-2": 20},
                },
            }
        ]
    )
    existing_team = mocker.MagicMock()
    existing_team.members_with_roles = [Member(user_id="user1", role="user")]
    member = mocker.MagicMock()
    member.teams = ["test-team-123"]
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_teamtable.delete = AsyncMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=member)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.update = AsyncMock()
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", shared_router)

    with pytest.raises(ProxyException) as refused:
        await delete_group(group_id="test-team-123", user_api_key_dict=_SCIM_CALLER)

    assert refused.value.code == "400"
    assert "test-team-123" in str(refused.value.message) and "shared-ptu" in str(refused.value.message)


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_applies_role_when_admin_group_set(mocker):
    """When admin_group is configured, re-upserting an existing email persists the
    resolved role so a now-non-admin user can't keep a stale PROXY_ADMIN."""
    existing_user = mocker.MagicMock()
    existing_user.user_id = "old-user-id"

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={"user_id": "new-user-id"})
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=mocker.MagicMock()),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )

    new_user_request = NewUserRequest(
        user_id="new-user-id",
        user_email="test@example.com",
        teams=["engineering"],
        metadata={},
        auto_create_key=False,
        user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
    )

    await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client,
        new_user_request=new_user_request,
        admin_group="litellm-admins",
    )

    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert call_args[1]["data"]["user_role"] == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_leaves_role_when_admin_group_unset(mocker):
    """With admin_group unset, the existing-email upsert must not write user_role,
    preserving current behavior when the feature is off."""
    existing_user = mocker.MagicMock()
    existing_user.user_id = "old-user-id"

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={"user_id": "new-user-id"})
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=mocker.MagicMock()),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )

    new_user_request = NewUserRequest(
        user_id="new-user-id",
        user_email="test@example.com",
        teams=["engineering"],
        metadata={},
        auto_create_key=False,
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client,
        new_user_request=new_user_request,
    )

    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert "user_role" not in call_args[1]["data"]


@pytest.mark.asyncio
async def test_create_user_existing_email_upsert_demotes_when_admin_group_set(mocker, monkeypatch):
    """End-to-end create wiring: a SCIM POST that upserts an existing email while
    the user is not in the admin group must write the non-admin default, not leave
    a stale PROXY_ADMIN."""
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_admin_group": "litellm-admins"}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)
    monkeypatch.setattr("litellm.default_internal_user_params", None, raising=False)

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="returning-user",
        emails=[SCIMUserEmail(value="returning@example.com")],
        groups=[SCIMUserGroup(value="engineering", display="Engineering")],
    )

    existing_user = mocker.MagicMock()
    existing_user.user_id = "returning-user"

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value={"user_id": "returning-user"})

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    new_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_user",
        AsyncMock(return_value=NewUserRequest(user_id="returning-user")),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_user_to_scim_user",
        AsyncMock(return_value=scim_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )

    await create_user(user=scim_user)

    new_user_mock.assert_not_called()
    call_args = mock_prisma_client.db.litellm_usertable.update.call_args
    assert call_args[1]["data"]["user_role"] == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY


@pytest.mark.asyncio
async def test_create_group_recomputes_roles_for_members(mocker):
    """POST /Groups must recompute the global role for the new team's members, so a
    team created with the admin-group display name elevates its members."""
    from litellm.proxy.management_endpoints.scim.scim_transformations import (
        ScimTransformations,
    )

    group_id = "admin-team-1"
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="LiteLLM Admins",
        members=[SCIMMember(value="user1"), SCIMMember(value="user2")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mocker.MagicMock())
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_team",
        AsyncMock(return_value=_created_team(scim_group.id)),
    )
    _stub_roster_sync(mocker)
    recompute_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch.object(
        ScimTransformations,
        "transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group),
    )

    await create_group(group=scim_group)

    recompute_mock.assert_awaited_once()
    assert set(recompute_mock.call_args[0][1]) == {"user1", "user2"}


@pytest.mark.asyncio
async def test_update_group_rename_recomputes_retained_members(mocker):
    """A PUT that renames the group (alias changes) but leaves membership unchanged
    must still recompute retained members, since a rename can flip whether the
    group matches scim_admin_group by display name."""
    from litellm.proxy._types import LiteLLM_TeamTable, Member
    from litellm.proxy.management_endpoints.scim.scim_transformations import (
        ScimTransformations,
    )

    group_id = "test-team-123"
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="LiteLLM Admins",
        members=["user1"],
        members_with_roles=[Member(user_id="user1", role="user")],
        metadata={},
    )
    scim_group_update = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Engineering",
        members=[SCIMMember(value="user1")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mocker.MagicMock())
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    _stub_roster_sync(mocker, existing_team)
    recompute_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch.object(
        ScimTransformations,
        "transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group_update),
    )

    await update_group(group_id=group_id, group=scim_group_update)

    recompute_mock.assert_awaited_once()
    assert set(recompute_mock.call_args[0][1]) == {"user1"}


@pytest.mark.asyncio
async def test_patch_group_rename_recomputes_retained_members(mocker):
    """A PATCH that renames the group (displayName op) but leaves membership
    unchanged must still recompute retained members, mirroring the PUT path."""
    from litellm.proxy._types import LiteLLM_TeamTable, Member
    from litellm.proxy.management_endpoints.scim.scim_transformations import (
        ScimTransformations,
    )

    group_id = "test-team-123"
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="LiteLLM Admins",
        members=["user1"],
        members_with_roles=[Member(user_id="user1", role="user")],
        metadata={},
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="replace", path="displayName", value="Engineering")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=existing_team)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mocker.MagicMock())
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    _stub_roster_sync(mocker, existing_team)
    recompute_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch.object(
        ScimTransformations,
        "transform_litellm_team_to_scim_group",
        AsyncMock(
            return_value=SCIMGroup(
                schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
                id=group_id,
                displayName="Engineering",
            )
        ),
    )

    await patch_group(group_id=group_id, patch_ops=patch_ops)

    recompute_mock.assert_awaited_once()
    assert set(recompute_mock.call_args[0][1]) == {"user1"}


@pytest.mark.asyncio
async def test_process_group_patch_operations_add_retains_existing_members(mocker, monkeypatch):
    """A SCIM group ``add`` operation must not drop members already in the team.

    Team membership lives in members_with_roles; team creation leaves the legacy
    ``members`` column empty. Seeding the patch result from that empty column
    made an ``add`` recompute the member set from scratch and remove everyone
    already in the team. The result set must be seeded from members_with_roles so
    existing members survive an add of a new one.
    """

    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": True}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    existing_team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],  # legacy column intentionally empty, as real teams leave it
        members_with_roles=[Member(user_id="existing-user", role="user")],
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "new-user"}])],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    # new-user already exists in the DB
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=(mocker.MagicMock(user_id="new-user"),))

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=mock_prisma_client,
    )

    assert final_members == {"existing-user", "new-user"}


@pytest.mark.asyncio
async def test_process_group_patch_operations_remove_uses_members_with_roles(mocker, monkeypatch):
    """A ``remove`` op must diff against members_with_roles, so removing one
    member leaves the rest of the team intact rather than emptying it."""

    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": True}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    existing_team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],
        members_with_roles=[
            Member(user_id="keep-user", role="user"),
            Member(user_id="drop-user", role="user"),
        ],
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "drop-user"}])],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mocker.MagicMock(user_id="drop-user"))
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=mock_prisma_client,
    )

    assert final_members == {"keep-user"}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["members", "Members"])
async def test_process_group_patch_operations_remove_members_without_value_or_filter_removes_every_member(
    mocker: MockerFixture, path: str
):
    """RFC 7644 section 3.5.2.2: a remove on a multi-valued attribute with no
    filter removes all of its values"""
    existing_team: Final = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],
        members_with_roles=[
            Member(user_id="member-1", role="user"),
            Member(user_id="member-2", role="user"),
        ],
    )
    patch_ops: Final = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path=path)],
    )

    _, final_members, replace_target = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=mocker.MagicMock(),
    )

    assert final_members == set()
    assert replace_target == set()


@pytest.mark.asyncio
async def test_get_groups_reports_members_from_members_with_roles(mocker):
    """GET /Groups must report members from members_with_roles (the source of
    truth), not the legacy ``members`` column that team creation leaves empty.
    Reporting an empty member list makes the IdP repeatedly re-provision."""
    team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],  # legacy column empty
        members_with_roles=[Member(user_id="member-1", role="user")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[team])
    mock_prisma_client.db.litellm_teamtable.count = AsyncMock(return_value=1)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=(mocker.MagicMock(user_id="member-1", user_email="member-1@example.com"),)
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    response = await get_groups(startIndex=1, count=10, filter=None)

    assert [m.value for m in response.Resources[0].members] == ["member-1"]


@pytest.mark.asyncio
async def test_apply_group_patch_updates_writes_only_the_patched_columns_and_evicts_the_cached_team(mocker):
    """The group PATCH apply must not write the legacy ``members`` column.

    Membership is reconciled onto the source of truth (members_with_roles and
    each member's user.teams) separately; writing the legacy column here too
    would create a second, unread copy of membership that can drift from the
    source of truth, which is the inconsistency this PR removes. The write also
    evicts the team cached under its id and its old alias, so a rename-only PATCH
    is not served from the stale copy until its TTL expires.
    """
    from litellm.proxy import proxy_server

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    updated = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=updated)
    proxy_server.user_api_key_cache.set_cache(key=AuthObject.team("team-1"), value={"team_id": "team-1"})
    proxy_server.user_api_key_cache.set_cache(key=AuthObject.team_alias("Old"), value={"team_id": "team-1"})

    result = await _apply_group_patch_updates(
        group_id="team-1",
        update_data={"team_alias": "Renamed"},
        prisma_client=mock_prisma_client,
        team_alias="Old",
    )

    assert result is updated
    mock_prisma_client.db.litellm_teamtable.update.assert_awaited_once()
    assert mock_prisma_client.db.litellm_teamtable.update.await_args.kwargs["data"] == {"team_alias": "Renamed"}
    assert proxy_server.user_api_key_cache.get_cache(AuthObject.team("team-1")) is None
    assert proxy_server.user_api_key_cache.get_cache(AuthObject.team_alias("Old")) is None


@pytest.mark.asyncio
async def test_apply_group_patch_updates_with_nothing_to_write_reads_the_team_and_keeps_its_cache(mocker):
    from litellm.proxy import proxy_server

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    existing = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock()
    proxy_server.user_api_key_cache.set_cache(key=AuthObject.team("team-2"), value={"team_id": "team-2"})

    result = await _apply_group_patch_updates(
        group_id="team-2", update_data={}, prisma_client=mock_prisma_client, team_alias="Kept"
    )

    assert result is existing
    mock_prisma_client.db.litellm_teamtable.update.assert_not_awaited()
    assert proxy_server.user_api_key_cache.get_cache(AuthObject.team("team-2")) is not None


def _mock_prisma_for_delete_user(mocker, team):
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock()
    return mock_prisma_client


def _patch_delete_user_dependencies(mocker, mock_prisma_client, existing_user) -> AsyncMock:
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._set_user_keys_blocked",
        AsyncMock(),
    )
    return (
        mocker.patch(  # test-quality-ok: the locked user row delete is module-level, not injectable into the endpoint
            "litellm.proxy.management_endpoints.scim.scim_v2.delete_users_from_current_teams",
            AsyncMock(return_value=1),
        )
    )


@pytest.mark.asyncio
async def test_delete_user_prunes_members_with_roles(mocker):
    """Deleting a SCIM user must remove them from every team they belong to via
    team_member_delete, which prunes members_with_roles (the source of truth for
    SCIM group membership) so GET /Groups no longer returns a dangling reference
    to the now-deleted user."""
    user_id = "scim-del-user"

    existing_user = mocker.MagicMock()
    existing_user.teams = ["team-1"]

    team = LiteLLM_TeamTable(
        team_id="team-1",
        members=[user_id, "other-user"],
        members_with_roles=[Member(user_id=user_id, role="user"), Member(user_id="other-user", role="admin")],
    )

    mock_prisma_client = _mock_prisma_for_delete_user(mocker, team)
    delete_rows_mock = _patch_delete_user_dependencies(mocker, mock_prisma_client, existing_user)
    team_member_delete_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete",
        AsyncMock(),
    )

    await delete_user(user_id=user_id)

    team_member_delete_mock.assert_awaited_once()
    call = team_member_delete_mock.call_args
    assert call.kwargs["data"].team_id == "team-1"
    assert call.kwargs["data"].user_id == user_id
    assert call.kwargs["user_api_key_dict"].user_role == LitellmUserRoles.PROXY_ADMIN
    assert delete_rows_mock.await_args.kwargs["user_ids"] == (user_id,)


@pytest.mark.asyncio
async def test_delete_user_surfaces_prune_failure_and_keeps_user(mocker):
    """A genuine failure while pruning members_with_roles must surface: the
    endpoint fails loudly and the user row is NOT deleted, so we never report a
    successful delete while leaving a dangling member (SCIM DELETE is idempotent,
    so the IdP retries)."""
    user_id = "scim-del-user"

    existing_user = mocker.MagicMock()
    existing_user.teams = ["team-1"]

    team = LiteLLM_TeamTable(
        team_id="team-1",
        members=[user_id],
        members_with_roles=[Member(user_id=user_id, role="user")],
    )

    mock_prisma_client = _mock_prisma_for_delete_user(mocker, team)
    delete_rows_mock = _patch_delete_user_dependencies(mocker, mock_prisma_client, existing_user)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete",
        AsyncMock(side_effect=Exception("database connection lost")),
    )

    with pytest.raises(ProxyException):
        await delete_user(user_id=user_id)

    delete_rows_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_user_skips_teams_where_not_a_member(mocker):
    """If the user is not in a team's members_with_roles, deletion must treat that
    team as a no-op (no team_member_delete call, no error) and still delete the
    user, so a stale legacy membership can't block the delete."""
    user_id = "scim-del-user"

    existing_user = mocker.MagicMock()
    existing_user.teams = ["team-1"]

    team = LiteLLM_TeamTable(
        team_id="team-1",
        members=[user_id],
        members_with_roles=[Member(user_id="someone-else", role="admin")],
    )

    mock_prisma_client = _mock_prisma_for_delete_user(mocker, team)
    delete_rows_mock = _patch_delete_user_dependencies(mocker, mock_prisma_client, existing_user)
    team_member_delete_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete",
        AsyncMock(),
    )

    await delete_user(user_id=user_id)

    team_member_delete_mock.assert_not_awaited()
    delete_rows_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_user_answers_500_so_the_idp_retries_when_pushes_keep_moving_the_user(mocker):
    """When group pushes keep adding the user to new teams while the delete waits on their row,
    the locked delete gives up without deleting anything, and the endpoint must say so with a 5xx
    rather than a 204 the IdP would never retry."""
    existing_user = mocker.MagicMock()
    existing_user.teams = []
    mock_prisma_client = _mock_prisma_for_delete_user(mocker, None)
    delete_rows_mock = _patch_delete_user_dependencies(mocker, mock_prisma_client, existing_user)
    delete_rows_mock.return_value = "the users' teams kept changing while they were being deleted, try again"

    with pytest.raises(ProxyException) as exc_info:
        await delete_user(user_id="scim-del-user")

    assert int(exc_info.value.code) == 500
    assert "kept changing" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_patch_group_add_applies_delta_and_keeps_concurrent_add(mocker):
    """A group PATCH ``op: add`` is a delta against the live roster, never a snapshot-based
    absolute target. The roster write enrolls exactly the members this request named on
    top of whatever the roster holds when it takes the lock, so a member a concurrent
    request added between this request's read and its write is kept, not deleted."""
    group_id = "team-concurrent"
    snapshot_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Group",
        members_with_roles=[Member(user_id="zed", role="user")],
        metadata={"externalId": "grp-ext"},
    )
    live_team = snapshot_team.model_copy(
        update={"members_with_roles": [Member(user_id="zed", role="user"), Member(user_id="carol", role="user")]}
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "bob"}])],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=snapshot_team)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=snapshot_team)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    _stub_roster_sync(mocker, live_team)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    group = await patch_group(group_id=group_id, patch_ops=patch_ops)

    assert sorted(member.value for member in group.members or []) == ["bob", "carol", "zed"]


@pytest.mark.asyncio
async def test_patch_group_replace_stays_absolute_against_concurrent_roster(mocker):
    """A group PATCH ``replace`` declares the roster is exactly the given set, so it is
    planned as a target, never as a delta. A member another request added concurrently
    is dropped by the roster write, where a delta rebased onto the live roster would
    wrongly keep it."""
    group_id = "team-replace-concurrent"
    snapshot_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Group",
        members_with_roles=[Member(user_id="zed", role="user")],
        metadata={"externalId": "grp-ext"},
    )
    live_team = snapshot_team.model_copy(
        update={"members_with_roles": [Member(user_id="zed", role="user"), Member(user_id="carol", role="user")]}
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="replace", path="members", value=[{"value": "alice"}])],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=snapshot_team)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=snapshot_team)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    _stub_roster_sync(mocker, live_team)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    group = await patch_group(group_id=group_id, patch_ops=patch_ops)

    assert [member.value for member in group.members or []] == ["alice"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operations, expected",
    [
        ([SCIMPatchOperation(op="remove", path="members")], []),
        (
            [
                SCIMPatchOperation(op="remove", path="members"),
                SCIMPatchOperation(op="add", path="members", value=[{"value": "alice"}]),
            ],
            ["alice"],
        ),
    ],
)
async def test_patch_group_remove_every_member_clears_the_live_roster(
    mocker: MockerFixture, operations: list[SCIMPatchOperation], expected: list[str]
):
    """A ``remove`` on ``members`` with no value or filter empties the roster, so it is
    planned as a target like ``replace``. A member the snapshot read missed (a lagging
    replica, or a request that added it after the read) is still removed by the
    roster write, where a delta built from the snapshot would keep it."""
    group_id: Final = "team-remove-all-concurrent"
    snapshot_team: Final = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Group",
        members_with_roles=[Member(user_id="zed", role="user")],
        metadata={"externalId": "grp-ext"},
    )
    live_team: Final = snapshot_team.model_copy(
        update={"members_with_roles": [Member(user_id="zed", role="user"), Member(user_id="carol", role="user")]}
    )
    patch_ops: Final = SCIMPatchOp(schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"], Operations=operations)

    mock_prisma_client: Final = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=snapshot_team)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=snapshot_team)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    _stub_roster_sync(mocker, live_team)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)

    group: Final = await patch_group(group_id=group_id, patch_ops=patch_ops)

    assert [member.value for member in group.members or []] == expected


@pytest.mark.parametrize(
    "path, attribute, expected",
    [
        ('members[value eq "user-1"]', "members", ["user-1"]),
        ("members[value eq 'user-1']", "members", ["user-1"]),
        ('members[value EQ "user-1"]', "members", ["user-1"]),
        ('members[ value  eq  "user-1" ]', "members", ["user-1"]),
        ('groups[value eq "team-1"]', "groups", ["team-1"]),
        ('members[value eq "Mixed-CASE-Id"]', "members", ["Mixed-CASE-Id"]),
        ('members[value eq "a\\"b"]', "members", ['a"b']),
        ('members[value eq "a\\\\b"]', "members", ["a\\b"]),
        ("members[value eq 'a\\'b']", "members", ["a'b"]),
        ("members", "members", []),
        ('groups[value eq "team-1"]', "members", []),
        (None, "members", []),
        ('members[value eq ""]', "members", []),
        ("members[value eq user-1]", "members", []),
        ("members[value eq unintendeduser]", "members", []),
    ],
)
def test_extract_ids_from_path_filter(path, attribute, expected):
    assert _extract_ids_from_path_filter(path, attribute) == expected


def test_extract_ids_from_path_filter_unterminated_is_linear():
    """A pathological unterminated quoted filter must not trigger super-linear
    backtracking; it returns no id and completes near-instantly."""
    pathological = 'members[value eq "' + ("\\" * 200)

    start = time.perf_counter()
    result = _extract_ids_from_path_filter(pathological, "members")
    elapsed = time.perf_counter() - start

    assert result == []
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_process_group_patch_remove_filtered_path_without_value(mocker):
    """Okta sends group membership removals as a filtered path with no request
    body value; the member id must be parsed out of members[value eq "..."]"""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path='members[value eq "user-1"]')],
    )

    existing_team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],
        members_with_roles=[
            Member(user_id="user-1", role="user"),
            Member(user_id="user-2", role="user"),
        ],
    )

    prisma_client = mocker.MagicMock()
    prisma_client.db = mocker.MagicMock()
    prisma_client.db.litellm_usertable = mocker.MagicMock()
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=LiteLLM_UserTable(user_id="user-1"))
    prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=prisma_client,
    )

    assert final_members == {"user-2"}


@pytest.mark.asyncio
async def test_process_group_patch_add_filtered_path_without_value(mocker):
    """A filtered add path with no body value adds the id parsed from the filter."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path='members[value eq "user-3"]')],
    )

    existing_team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],
        members_with_roles=[Member(user_id="user-1", role="user")],
    )

    prisma_client = mocker.MagicMock()
    prisma_client.db = mocker.MagicMock()
    prisma_client.db.litellm_usertable = mocker.MagicMock()
    prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=(LiteLLM_UserTable(user_id="user-3"),))

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=prisma_client,
    )

    assert final_members == {"user-1", "user-3"}


@pytest.mark.asyncio
async def test_process_group_patch_replace_empty_value_does_not_use_path_filter(mocker):
    """An explicit empty replace value must clear membership rather than pull an
    id from the filtered path, which would retain one member and drop the rest."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="replace", path='members[value eq "user-1"]', value=[])],
    )

    existing_team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],
        members_with_roles=[
            Member(user_id="user-1", role="user"),
            Member(user_id="user-2", role="user"),
        ],
    )

    prisma_client = mocker.MagicMock()
    prisma_client.db = mocker.MagicMock()
    prisma_client.db.litellm_usertable = mocker.MagicMock()
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=LiteLLM_UserTable(user_id="user-1"))
    prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=prisma_client,
    )

    assert final_members == set()


def _member_resolution_prisma(
    mocker: MockerFixture,
    *,
    users: set[str],
    teams: set[str],
    unmanaged_teams: frozenset[str] = frozenset(),
    email_to_user_id: Mapping[str, str] | None = None,
    email_to_user_ids: Mapping[str, tuple[str, ...]] | None = None,
    sso_user_id_to_user_id: Mapping[str, str] | None = None,
) -> MagicMock:
    """Prisma mock where only the given ids resolve to a user row / team row.

    ``teams`` are teams a SCIM group write created, so they carry provenance;
    ``unmanaged_teams`` resolve too but look like a team an admin created here.
    """

    def team_row(team_id: str) -> LiteLLM_TeamTable | None:
        if team_id in teams:
            return LiteLLM_TeamTable(team_id=team_id, metadata={SCIM_MANAGED_TEAM_METADATA_KEY: True})
        if team_id in unmanaged_teams:
            return LiteLLM_TeamTable(team_id=team_id, metadata={})
        return None

    def user_row(where: Mapping[str, str]) -> LiteLLM_UserTable | None:
        user_id: Final = where["user_id"]
        if user_id in users:
            return LiteLLM_UserTable(user_id=user_id)
        return None

    prisma_client = mocker.MagicMock()
    prisma_client.db = mocker.MagicMock()
    prisma_client.db.litellm_usertable = mocker.MagicMock()
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(side_effect=user_row)

    emails_to_ids: Final[Mapping[str, tuple[str, ...]]] = (
        dict(email_to_user_ids)
        if email_to_user_ids is not None
        else ({email: (user_id,) for email, user_id in email_to_user_id.items()} if email_to_user_id else {})
    )
    ssos_to_ids: Final[Mapping[str, str]] = dict(sso_user_id_to_user_id) if sso_user_id_to_user_id else {}
    user_ids: Final = tuple(
        dict.fromkeys(chain(users, chain.from_iterable(emails_to_ids.values()), ssos_to_ids.values()))
    )
    user_rows: Final = tuple(
        LiteLLM_UserTable(
            user_id=user_id,
            user_email=next((email for email, ids in emails_to_ids.items() if user_id in ids), None),
            sso_user_id=next((subject for subject, mapped_id in ssos_to_ids.items() if mapped_id == user_id), None),
        )
        for user_id in user_ids
    )

    def identity_rows(where: Mapping[str, object], take: int | None = None) -> tuple[LiteLLM_UserTable, ...]:
        """Stand-in for the cross-field lookup with the production comparison modes."""
        clauses: Final = where["OR"]
        assert isinstance(clauses, list)
        fields: Final = tuple(next(iter(clause)) for clause in clauses)
        assert fields in (("user_id", "sso_user_id", "user_email"), ("sso_user_id", "user_email")), fields

        def values_for(clause: Mapping[str, object], field: str, *, insensitive: bool) -> tuple[str, ...]:
            criterion: Final = clause[field]
            if isinstance(criterion, str):
                assert not insensitive
                return (criterion,)
            assert isinstance(criterion, dict), criterion
            if "in" in criterion:
                expected_keys: Final = ("in", "mode") if insensitive else ("in",)
                assert tuple(criterion) == expected_keys
                if insensitive:
                    assert criterion["mode"] == "insensitive"
                values: Final = criterion["in"]
                assert isinstance(values, list)
                assert all(isinstance(value, str) for value in values)
                return tuple(values)
            assert insensitive
            assert tuple(criterion) == ("equals", "mode")
            assert criterion["mode"] == "insensitive"
            value: Final = criterion["equals"]
            assert isinstance(value, str)
            return (value,)

        by_field: Final = dict(zip(fields, clauses))
        user_id_values: Final = (
            values_for(by_field["user_id"], "user_id", insensitive=False) if "user_id" in by_field else ()
        )
        sso_values: Final = values_for(by_field["sso_user_id"], "sso_user_id", insensitive=False)
        email_values: Final = values_for(by_field["user_email"], "user_email", insensitive=True)
        matched: Final = tuple(
            row
            for row in user_rows
            if row.user_id in user_id_values
            or row.sso_user_id in sso_values
            or (row.user_email or "").casefold() in {value.casefold() for value in email_values}
        )
        return matched[:take] if take else matched

    def team_lookup(where: Mapping[str, str]) -> LiteLLM_TeamTable | None:
        team_id: Final = where["team_id"]
        return team_row(team_id)

    async def team_rows(where: Mapping[str, object]) -> tuple[LiteLLM_TeamTable, ...]:
        criterion: Final = where["team_id"]
        assert isinstance(criterion, dict)
        assert tuple(criterion) == ("in",)
        team_ids: Final = criterion["in"]
        assert isinstance(team_ids, list)
        assert all(isinstance(team_id, str) for team_id in team_ids)
        return tuple(team for team_id in team_ids if (team := team_row(team_id)) is not None)

    prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=identity_rows)
    prisma_client.db.litellm_teamtable = mocker.MagicMock()
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(side_effect=team_lookup)
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=team_rows)
    return prisma_client


@pytest.fixture
def scim_upsert_user_enabled(monkeypatch):
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": True}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)


@pytest.fixture
def scim_upsert_user_disabled(monkeypatch):
    from litellm.proxy.proxy_server import proxy_config

    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": False}}

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)


@pytest.mark.asyncio
async def test_create_group_ignores_nested_group_members(mocker, scim_upsert_user_enabled):
    """Entra sends nested groups as members with ``type: "Group"``. Treating that
    GUID as a user id provisioned a phantom internal user per nested group."""
    nested_group_id = "8f1e9d70-0000-4a0e-9a1e-nested"
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="parent-group",
        displayName="Parent Group",
        members=[
            SCIMMember(value="real-user", display="Real User", type="User"),
            SCIMMember(value=nested_group_id, display="Nested Group", type="Group"),
        ],
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=_member_resolution_prisma(mocker, users={"real-user"}, teams=set())),
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )
    new_team_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_team",
        AsyncMock(return_value=_created_team(scim_group.id)),
    )
    sync_mock = _stub_roster_sync(mocker)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    await create_group(group=scim_group)

    create_user_mock.assert_not_called()
    assert new_team_mock.call_args.kwargs["data"].members_with_roles == []
    assert sync_mock.await_args.args[1] == RosterDelta(add=frozenset({"real-user"}), remove=frozenset())


@pytest.mark.asyncio
async def test_update_group_ignores_nested_group_members(mocker, scim_upsert_user_enabled):
    """PUT /Groups must drop nested-group members too, so a full sync from the IdP
    neither provisions nor enrolls the nested group's GUID."""
    group_id = "parent-group"
    nested_group_id = "8f1e9d70-0000-4a0e-9a1e-nested"
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Parent Group",
        members=[],
        members_with_roles=[],
        metadata={},
    )
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Parent Group",
        members=[
            SCIMMember(value="real-user", display="Real User", type="User"),
            SCIMMember(value=nested_group_id, display="Nested Group", type="Group"),
        ],
    )

    prisma_client = _member_resolution_prisma(mocker, users={"real-user"}, teams={group_id})
    prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=existing_team)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_team_exists",
        AsyncMock(return_value=existing_team),
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )
    _stub_roster_sync(mocker, existing_team)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch("litellm.proxy.proxy_server.prisma_client", prisma_client)

    response = await update_group(group_id=group_id, group=scim_group)

    create_user_mock.assert_not_called()
    assert [member.value for member in response.members or []] == ["real-user"]


@pytest.mark.asyncio
async def test_process_group_patch_operations_ignores_nested_group_members(mocker, scim_upsert_user_enabled):
    """PATCH bodies bypass SCIMGroup parsing, so ``type`` must be read off the raw
    member dicts; otherwise a nested group is indistinguishable from a user id."""
    nested_group_id = "8f1e9d70-0000-4a0e-9a1e-nested"
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[
            SCIMPatchOperation(
                op="add",
                path="members",
                value=[
                    {"value": "real-user", "display": "Real User", "type": "User"},
                    {"value": nested_group_id, "display": "Nested Group", "type": "Group"},
                ],
            )
        ],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="incumbent", role="user")],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users={"real-user"}, teams=set()),
    )

    create_user_mock.assert_not_called()
    assert final_members == {"incumbent", "real-user"}


@pytest.mark.asyncio
async def test_unprovisioned_group_members_are_created_concurrently_up_to_the_bulk_limit(
    mocker, scim_upsert_user_enabled
):
    in_flight = 0
    peak = 0

    async def create_user(user_id: str, created_via: str = "scim_group") -> NewUserResponse:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return NewUserResponse(user_id=user_id, key="")

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(side_effect=create_user),
    )
    newcomers = [f"newcomer-{index:02d}" for index in range(3 * BULK_NEW_USER_CONCURRENCY)]
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": user_id} for user_id in newcomers])],
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=LiteLLM_TeamTable(team_id="group", team_alias="Group", members=[], members_with_roles=[]),
        prisma_client=_member_resolution_prisma(mocker, users=set(), teams=set()),
    )

    assert final_members == set(newcomers)
    assert peak == BULK_NEW_USER_CONCURRENCY


@pytest.mark.asyncio
@pytest.mark.parametrize("newcomer_count, admitted", [(1, True), (2, False)])
async def test_group_push_creates_its_new_members_only_when_they_all_fit_the_license_seats(
    mocker: MockerFixture, scim_upsert_user_enabled: None, newcomer_count: int, admitted: bool
):
    """Members a group push creates are seats too: the batch is checked against the seat limit
    up front, so a push cannot create users past it the way per-user checks racing each other could."""
    from litellm.proxy.auth.litellm_license import LicenseCheck

    license_check: Final = LicenseCheck()
    license_check.airgapped_license_data = {"max_users": 3}
    mocker.patch("litellm.proxy.proxy_server._license_check", license_check)

    async def count(where: Mapping[str, object] | None = None) -> int:
        return 0 if where is not None else 2

    prisma_client: Final = _member_resolution_prisma(mocker, users=set(), teams=set())
    prisma_client.db.litellm_usertable.count = AsyncMock(side_effect=count)
    create_user_mock: Final = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(side_effect=lambda user_id, created_via: NewUserResponse(user_id=user_id, key="")),
    )
    newcomers: Final = [f"newcomer-{index}" for index in range(newcomer_count)]
    patch_ops: Final = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": user_id} for user_id in newcomers])],
    )
    push: Final = _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=LiteLLM_TeamTable(team_id="group", team_alias="Group", members=[], members_with_roles=[]),
        prisma_client=prisma_client,
    )

    if admitted:
        _, final_members, _ = await push
        assert final_members == set(newcomers)
        return
    with pytest.raises(HTTPException) as exc_info:
        await push
    assert exc_info.value.status_code == 403
    assert "License is over limit" in str(exc_info.value.detail)
    create_user_mock.assert_not_called()


@pytest.mark.asyncio
async def test_process_group_patch_operations_ignores_lowercase_group_type(mocker, scim_upsert_user_enabled):
    """The ``type`` comparison is case-insensitive; IdPs are not consistent about it."""
    nested_group_id = "8f1e9d70-0000-4a0e-9a1e-nested"
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": nested_group_id, "type": "group"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users=set(), teams=set()),
    )

    create_user_mock.assert_not_called()
    assert final_members == set()


@pytest.mark.asyncio
async def test_process_group_patch_operations_skips_member_matching_existing_team(mocker, scim_upsert_user_enabled):
    """Okta sends filtered paths and untyped ids, so a nested group arrives with no
    ``type`` at all; an id that names an existing team is still not a user."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "child-team"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="incumbent", role="user")],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users=set(), teams={"child-team", "parent-group"}),
    )

    create_user_mock.assert_not_called()
    assert final_members == {"incumbent"}


@pytest.mark.asyncio
async def test_process_group_patch_operations_prefers_user_over_team_for_colliding_id(mocker, scim_upsert_user_enabled):
    """Nothing stops a user id from also being a team id, so the user lookup has to
    win; ordering the team check first would silently stop syncing that user."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "dual-id"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[],
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users={"dual-id"}, teams={"dual-id"}),
    )

    assert final_members == {"dual-id"}


@pytest.mark.asyncio
async def test_create_group_whose_roster_write_fails_leaves_no_team_so_the_retry_creates_it(
    mocker: MockerFixture, scim_upsert_user_enabled: None
):
    """A POST whose roster write failed left the empty team behind, so the identity provider's
    retry got a 409 and the group never filled."""
    group_id: Final = "new-group"
    scim_group: Final = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Engineering",
        members=[SCIMMember(value="user1"), SCIMMember(value="user2")],
    )
    teams: Final[dict[str, LiteLLM_TeamTable]] = {}

    async def find_team(where: Mapping[str, str]) -> LiteLLM_TeamTable | None:
        return teams.get(where["team_id"])

    async def delete_team(where: Mapping[str, str]) -> LiteLLM_TeamTable | None:
        return teams.pop(where["team_id"], None)

    async def create_team(data: NewTeamRequest, **kwargs: object) -> dict[str, object]:
        assert data.team_id is not None
        teams[data.team_id] = LiteLLM_TeamTable(team_id=data.team_id, members_with_roles=[])
        return teams[data.team_id].model_dump()

    prisma_client: Final = mocker.MagicMock()
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(side_effect=find_team)
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())
    prisma_client.db.litellm_teamtable.delete = AsyncMock(side_effect=delete_team)
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mocker.MagicMock())
    prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=prisma_client),
    )
    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2.new_team", AsyncMock(side_effect=create_team))
    filled: Final = RosterSync(
        team=LiteLLM_TeamTable(
            team_id=group_id,
            members_with_roles=[Member(user_id="user1", role="user"), Member(user_id="user2", role="user")],
        ),
        added=frozenset({"user1", "user2"}),
        removed=frozenset(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.sync_team_roster",
        AsyncMock(
            side_effect=[
                MembersMissing(team_id=group_id, user_ids=("user2",)),
                MembersMissing(team_id=group_id, user_ids=("user2",)),
                filled,
            ]
        ),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="user2", key="k")),
    )
    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles", AsyncMock())
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group),
    )

    with pytest.raises(ProxyException) as first_push:
        await create_group(group=scim_group)
    await create_group(group=scim_group)

    assert first_push.value.code == "500"
    assert tuple(teams) == (group_id,)


@pytest.mark.asyncio
async def test_create_group_strict_mode_accepts_group_and_team_members(mocker, scim_upsert_user_disabled):
    """Strict mode (scim_upsert_user=False) rejects unknown *users*; a nested group
    is not a user, so it must be dropped rather than 400 the whole sync."""
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="parent-group",
        displayName="Parent Group",
        members=[
            SCIMMember(value="real-user", type="User"),
            SCIMMember(value="nested-group-guid", type="Group"),
            SCIMMember(value="child-team"),
        ],
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=_member_resolution_prisma(mocker, users={"real-user"}, teams={"child-team"})),
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )
    new_team_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_team",
        AsyncMock(return_value=_created_team(scim_group.id)),
    )
    sync_mock = _stub_roster_sync(mocker)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    await create_group(group=scim_group)

    create_user_mock.assert_not_called()
    assert new_team_mock.call_args.kwargs["data"].members_with_roles == []
    assert sync_mock.await_args.args[1] == RosterDelta(add=frozenset({"real-user"}), remove=frozenset())


@pytest.mark.asyncio
async def test_create_group_strict_mode_still_rejects_unknown_user(mocker, scim_upsert_user_disabled):
    """The strict-mode 400 must name the unknown *user* and stay quiet about the
    nested group sharing the request."""
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="parent-group",
        displayName="Parent Group",
        members=[
            SCIMMember(value="nested-group-guid", type="Group"),
            SCIMMember(value="unknown-user"),
        ],
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=_member_resolution_prisma(mocker, users=set(), teams=set())),
    )

    with pytest.raises(ProxyException) as exc_info:
        await create_group(group=scim_group)

    assert int(exc_info.value.code) == 400
    assert "unknown-user" in str(exc_info.value.message)
    assert "nested-group-guid" not in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_process_group_patch_remove_unknown_member_does_not_create_user(mocker, scim_upsert_user_enabled):
    """A ``remove`` of an id we don't know is an idempotent no-op. Upserting the id
    first, only to drop it from the roster, made removals a phantom-user factory."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "long-gone"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="keep-user", role="user")],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users={"keep-user"}, teams=set()),
    )

    create_user_mock.assert_not_called()
    assert final_members == {"keep-user"}


@pytest.mark.parametrize(
    "operation",
    [
        SCIMPatchOperation(op="remove", path='members[value eq "long-gone"]', value=None),
        SCIMPatchOperation(op="remove", path="members", value=[{"value": "long-gone"}]),
        SCIMPatchOperation(op="remove", path="members", value=[{"value": "long-gone", "type": "Group"}]),
    ],
    ids=["path-filter", "unknown-id", "nested-group"],
)
@pytest.mark.asyncio
async def test_process_group_patch_remove_unknown_member_does_not_reject_in_strict_mode(
    mocker, scim_upsert_user_disabled, operation
):
    """Strict mode must not 400 a removal: refusing to drop an id the IdP already
    forgot leaves the roster permanently out of sync."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[operation],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="keep-user", role="user")],
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users={"keep-user"}, teams=set()),
    )

    assert final_members == {"keep-user"}


@pytest.mark.asyncio
async def test_process_group_patch_remove_drops_member_without_user_row(mocker, scim_upsert_user_enabled):
    """Phantom members already on a roster (their user row is gone) must still be
    removable, so the removal id is honoured even though it resolves to nothing."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "phantom"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[
            Member(user_id="keep-user", role="user"),
            Member(user_id="phantom", role="user"),
        ],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users={"keep-user"}, teams=set()),
    )

    create_user_mock.assert_not_called()
    assert final_members == {"keep-user"}


_NESTED_GROUP_ID = "8f1e9d70-0000-4a0e-9a1e-nested"


@pytest.mark.parametrize(
    "member_entry, user_rows, team_rows",
    [
        ({"value": _NESTED_GROUP_ID, "type": "Group"}, {"keep-user", _NESTED_GROUP_ID}, set()),
        ({"value": _NESTED_GROUP_ID, "type": "Group"}, {"keep-user"}, set()),
        ({"value": _NESTED_GROUP_ID, "type": "Group"}, {"keep-user"}, {_NESTED_GROUP_ID}),
        ({"value": _NESTED_GROUP_ID}, {"keep-user"}, {_NESTED_GROUP_ID}),
    ],
    ids=["phantom-user-row-exists", "user-row-already-deleted", "child-group-is-a-team", "untyped-team-id"],
)
@pytest.mark.asyncio
async def test_process_group_patch_remove_discards_non_user_member(
    mocker, scim_upsert_user_enabled, member_entry, user_rows, team_rows
):
    """Rosters written before nested groups were understood still carry those ids,
    and the IdP removes them exactly as it added them; a removal that resolved its
    ids first would classify them as non-users and leave them stuck on the team."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[member_entry])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[
            Member(user_id="keep-user", role="user"),
            Member(user_id=_NESTED_GROUP_ID, role="user"),
        ],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users=user_rows, teams=team_rows),
    )

    create_user_mock.assert_not_called()
    assert final_members == {"keep-user"}


@pytest.mark.asyncio
async def test_process_group_patch_add_keeps_member_typed_user_that_collides_with_team_id(
    mocker, scim_upsert_user_enabled
):
    """The team lookup only exists to catch nested groups that arrive untyped. An id
    the IdP calls a User is a user, and IdP ids collide with team ids easily."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "123456", "type": "User"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="123456", key="new-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users=set(), teams={"123456", "parent-group"}),
    )

    assert create_user_mock.call_args.kwargs["user_id"] == "123456"
    assert final_members == {"123456"}


@pytest.mark.parametrize("member_type", ["Device", " group ", "Machine"])
@pytest.mark.asyncio
async def test_process_group_patch_operations_skips_non_user_member_types(
    mocker, scim_upsert_user_enabled, member_type
):
    """A team holds users, so a member that declares itself to be anything else is
    dropped; enumerating the types worth skipping would leave the next one to leak."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "not-a-user", "type": member_type}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users=set(), teams=set()),
    )

    create_user_mock.assert_not_called()
    assert final_members == set()


@pytest.mark.parametrize(
    "team_metadata, expect_provisioned",
    [
        ({SCIM_MANAGED_TEAM_METADATA_KEY: True}, False),
        ({SCIM_TEAM_DATA_METADATA_KEY: {"displayName": "Child.Apps"}}, False),
        ({}, True),
        (None, True),
        ({SCIM_MANAGED_TEAM_METADATA_KEY: False}, True),
        ({SCIM_TEAM_DATA_METADATA_KEY: None}, True),
    ],
    ids=[
        "scim-managed",
        "legacy-scim-data",
        "admin-created",
        "no-metadata",
        "marker-unset",
        "legacy-key-without-value",
    ],
)
@pytest.mark.asyncio
async def test_process_group_patch_team_match_needs_scim_provenance(
    mocker, scim_upsert_user_enabled, team_metadata, expect_provisioned
):
    """A bare member id that names a team is only evidence of a nested group when the
    identity provider is what wrote that team. Teams created here can share an id with
    a real user, and skipping those members stops provisioning them entirely."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "child-team"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[],
    )
    prisma_client = _member_resolution_prisma(mocker, users=set(), teams=set())
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(
        return_value=(LiteLLM_TeamTable(team_id="child-team", metadata=team_metadata),)
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="child-team", key="new-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=prisma_client,
    )

    assert create_user_mock.called is expect_provisioned
    assert final_members == ({"child-team"} if expect_provisioned else set())


@pytest.mark.asyncio
async def test_create_group_strict_mode_rejects_id_matching_admin_created_team(mocker, scim_upsert_user_disabled):
    """Strict mode drops nested groups but reports unknown users. A team an admin
    created here says nothing about the member, so the member is an unknown user."""
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="parent-group",
        displayName="Parent Group",
        members=[SCIMMember(value="admin-team")],
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(
            return_value=_member_resolution_prisma(
                mocker, users=set(), teams=set(), unmanaged_teams=frozenset({"admin-team"})
            )
        ),
    )

    with pytest.raises(ProxyException) as exc_info:
        await create_group(group=scim_group)

    assert int(exc_info.value.code) == 400
    assert "admin-team" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_create_group_stamps_scim_provenance(mocker, scim_upsert_user_enabled):
    """The provenance the classifier reads only exists if the group writes stamp it;
    a SCIM-created team that carries no mark looks admin-created forever after."""
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="child-group",
        displayName="Child.Apps",
        members=[],
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=_member_resolution_prisma(mocker, users=set(), teams=set())),
    )
    new_team_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_team",
        AsyncMock(return_value=_created_team(scim_group.id)),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    await create_group(group=scim_group)

    assert new_team_mock.call_args.kwargs["data"].metadata == {SCIM_MANAGED_TEAM_METADATA_KEY: True}


@pytest.mark.asyncio
@pytest.mark.parametrize("as_pydantic", [False, True])
async def test_create_group_applies_default_team_params(
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    scim_upsert_user_enabled: None,
    as_pydantic: bool,
):
    """SCIM-created teams must honor litellm_settings.default_team_params, including
    models, the same way SSO auto-created teams do."""
    import litellm
    from litellm.types.proxy.management_endpoints.ui_sso import DefaultTeamSSOParams

    default_params = {
        "models": ["no-default-models"],
        "max_budget": 25.0,
        "budget_duration": "30d",
        "tpm_limit": 100,
        "rpm_limit": 10,
    }
    monkeypatch.setattr(
        litellm,
        "default_team_params",
        DefaultTeamSSOParams(**default_params) if as_pydantic else default_params,
    )

    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="defaults-group",
        displayName="Defaults.Apps",
        members=[],
    )

    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable into create_group
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=_member_resolution_prisma(mocker, users=set(), teams=set())),
    )
    new_team_mock = (
        mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable into create_group
            "litellm.proxy.management_endpoints.scim.scim_v2.new_team",
            AsyncMock(return_value=_created_team(scim_group.id)),
        )
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable into create_group
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group),
    )
    mocker.patch(  # test-quality-ok: endpoint collaborators are module-level, not injectable into create_group
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    await create_group(group=scim_group)

    team_request = new_team_mock.call_args.kwargs["data"]
    assert team_request.models == ["no-default-models"]
    assert team_request.max_budget == 25.0
    assert team_request.budget_duration == "30d"
    assert team_request.tpm_limit == 100
    assert team_request.rpm_limit == 10
    assert team_request.team_id == "defaults-group"
    assert team_request.team_alias == "Defaults.Apps"
    assert team_request.metadata == {SCIM_MANAGED_TEAM_METADATA_KEY: True}


@pytest.mark.asyncio
async def test_update_group_stamps_scim_provenance(mocker, scim_upsert_user_enabled):
    """A PUT full sync adopts a team the identity provider now owns, and the stamp has
    to land alongside the existing metadata rather than replacing it."""
    import json

    group_id = "child-group"
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Child.Apps",
        members=[],
        members_with_roles=[],
        metadata={"existing_key": "kept"},
    )
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Child.Apps",
        members=[],
    )

    prisma_client = _member_resolution_prisma(mocker, users=set(), teams=set())
    prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=existing_team)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_team_exists",
        AsyncMock(return_value=existing_team),
    )
    _stub_roster_sync(mocker)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(return_value=scim_group),
    )

    await update_group(group_id=group_id, group=scim_group)

    written = json.loads(prisma_client.db.litellm_teamtable.update.call_args.kwargs["data"]["metadata"])
    assert written[SCIM_MANAGED_TEAM_METADATA_KEY] is True
    assert written["existing_key"] == "kept"
    assert SCIM_TEAM_DATA_METADATA_KEY in written


@pytest.mark.asyncio
async def test_process_group_patch_stamps_scim_provenance(mocker, scim_upsert_user_enabled):
    """PATCH is how Okta adopts a group, so a membership-only patch has to stamp the
    team too; otherwise the group it manages never gains provenance."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "real-user"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[],
        metadata={"existing_key": "kept"},
    )

    update_data, _, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users={"real-user"}, teams=set()),
    )

    assert update_data["metadata"][SCIM_MANAGED_TEAM_METADATA_KEY] is True
    assert update_data["metadata"]["existing_key"] == "kept"


@pytest.mark.parametrize("member_type", ["direct", "Device"])
@pytest.mark.asyncio
async def test_process_group_patch_keeps_existing_user_with_unrecognized_type(
    mocker, scim_upsert_user_enabled, member_type
):
    """Clients do stamp non-canonical types on real members (RFC 7643 defines
    ``direct`` for ``User.groups``). Dropping a member whose id is a live user would
    revoke that user's team access on the next full sync, so the type is only
    grounds for skipping once the user lookup has missed."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="add", path="members", value=[{"value": "real-user", "type": member_type}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users={"real-user"}, teams=set()),
    )

    create_user_mock.assert_not_called()
    assert final_members == {"real-user"}


@pytest.mark.parametrize(
    "second_creation",
    [None, NewUserResponse(user_id="dup-user", key="second-key")],
    ids=["second-creation-fails", "both-creations-succeed"],
)
@pytest.mark.asyncio
async def test_resolve_group_member_ids_dedupes_repeated_member(mocker, scim_upsert_user_enabled, second_creation):
    """An id the request lists twice is one member. Admitting it twice writes a
    duplicate members_with_roles row, and the second creation of the same id fails
    against the real unique constraint even when the first one succeeded."""
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(side_effect=[NewUserResponse(user_id="dup-user", key="first-key"), second_creation]),
    )

    result = await _resolve_group_member_ids(
        members=[SCIMMember(value="dup-user"), SCIMMember(value="dup-user")],
        created_via="scim_group_membership",
        prisma_client=_member_resolution_prisma(mocker, users=set(), teams=set()),
    )

    assert result.all_member_ids == ["dup-user"]


def _identity_lookup(*values: str) -> object:
    unique_values: Final = tuple(dict.fromkeys(values))
    subjects: Final = list(dict.fromkeys(value.strip() for value in unique_values))
    return call(
        where={
            "OR": [
                {"user_id": {"in": list(unique_values)}},
                {"sso_user_id": {"in": subjects}},
                {"user_email": {"in": subjects, "mode": "insensitive"}},
            ]
        }
    )


@pytest.mark.asyncio
async def test_resolve_group_member_ids_matches_sso_user_id(mocker, scim_upsert_user_enabled):
    """An OIDC subject in a group payload must resolve to the existing user's
    internal id instead of provisioning a placeholder."""
    prisma_client = _member_resolution_prisma(
        mocker,
        users=set(),
        teams=set(),
        sso_user_id_to_user_id={"member-sub": "sso-user"},
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(),
    )

    result = await _resolve_group_member_ids(
        members=[SCIMMember(value=" member-sub ")],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )

    create_user_mock.assert_not_called()
    assert result.existing_member_ids == ["sso-user"]
    assert result.created_users == []
    assert result.all_member_ids == ["sso-user"]
    assert prisma_client.db.litellm_usertable.find_many.await_args_list == [_identity_lookup(" member-sub ")]


@pytest.mark.asyncio
async def test_resolve_group_member_ids_matches_user_email(mocker, scim_upsert_user_enabled):
    """A group member email must resolve to the existing user's internal id
    when the identity provider sends email rather than the user id."""
    prisma_client = _member_resolution_prisma(
        mocker,
        users=set(),
        teams=set(),
        email_to_user_id={"member@example.com": "email-user"},
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(),
    )

    result = await _resolve_group_member_ids(
        members=[SCIMMember(value="member@example.com")],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )

    create_user_mock.assert_not_called()
    assert result.existing_member_ids == ["email-user"]
    assert result.created_users == []
    assert result.all_member_ids == ["email-user"]
    assert prisma_client.db.litellm_usertable.find_many.await_args_list == [_identity_lookup("member@example.com")]


@pytest.mark.parametrize(
    "pushed",
    ["MEMBER@EXAMPLE.COM", "Member@Example.com", " member@example.com "],
    ids=["upper", "mixed", "padded"],
)
@pytest.mark.asyncio
async def test_resolve_group_member_ids_matches_user_email_as_the_write_path_would(
    mocker, scim_upsert_user_enabled, pushed
):
    """The member value must be compared the way the layer that would reject a
    placeholder compares it.

    ``new_user`` refuses a duplicate email case-insensitively and after stripping, so
    a lookup that is stricter than that resolves nothing, creates a placeholder, and
    is refused by that same layer, which surfaces as a 500 on the whole group push.
    """
    prisma_client = _member_resolution_prisma(
        mocker,
        users=set(),
        teams=set(),
        email_to_user_id={"member@example.com": "email-user"},
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=None),
    )

    result = await _resolve_group_member_ids(
        members=[SCIMMember(value=pushed)],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )

    create_user_mock.assert_not_called()
    assert result.all_member_ids == ["email-user"]


@pytest.mark.parametrize(
    "population",
    [
        {"email_to_user_ids": {"duplicate@example.com": ("email-user-a", "email-user-b")}},
        {"email_to_user_ids": {"duplicate@example.com": ("email-user-a",), "DUPLICATE@EXAMPLE.COM": ("email-user-b",)}},
        {
            "sso_user_id_to_user_id": {"duplicate@example.com": "sso-user"},
            "email_to_user_id": {"duplicate@example.com": "email-user"},
        },
    ],
    ids=["same-email-twice", "emails-differing-only-in-case", "one-account-by-sso-another-by-email"],
)
@pytest.mark.asyncio
async def test_resolve_group_member_ids_rejects_a_value_naming_two_accounts(
    mocker, scim_upsert_user_enabled, caplog, population
):
    """A value that names two accounts names a real person we cannot identify, so
    the write is refused rather than attributed to one of them.

    Every shape of collision is refused, not just two rows holding the same email
    verbatim: rows whose emails differ only in case are one row to the layer that
    rejects duplicates, and a value that is one account's SSO identity and another's
    email would otherwise be handed to whichever field happened to be searched first.

    It must not fall through to placeholder creation. That path can only fail: the
    placeholder carries ``user_email`` set to the member value, which the duplicate
    email check rejects, and the recovery lookup that follows searches by ``user_id``
    and so misses the very rows that caused the collision. The operator's data problem
    then surfaces as an HTTP 500 the identity provider retries forever.
    """
    prisma_client = _member_resolution_prisma(mocker, users=set(), teams=set(), **population)
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=None),
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with pytest.raises(HTTPException) as exc_info:
            await _resolve_group_member_ids(
                members=[SCIMMember(value="duplicate@example.com")],
                created_via="scim_group_membership",
                prisma_client=prisma_client,
            )

    assert exc_info.value.status_code == 400
    assert "duplicate@example.com" in str(exc_info.value.detail)
    assert "more than one" in str(exc_info.value.detail)
    create_user_mock.assert_not_called()
    assert any(
        record.levelno >= logging.WARNING
        and "duplicate@example.com" in record.getMessage()
        and "more than one account" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_resolve_group_member_ids_does_not_fold_case_on_the_sso_identity(mocker, scim_upsert_user_enabled):
    """An email and an SSO identity are not comparable the same way.

    OIDC defines ``sub`` as case-sensitive and nothing folds its case on the way in,
    so two subjects differing only in case are two people. Folding it would hand the
    group to an account the provider never named, which is the mis-grant the email
    comparison is deliberately loose enough to avoid and this one is not.
    """
    prisma_client = _member_resolution_prisma(
        mocker,
        users=set(),
        teams=set(),
        sso_user_id_to_user_id={"AbC-subject": "other-user"},
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="abc-subject", key="placeholder-key")),
    )

    result = await _resolve_group_member_ids(
        members=[SCIMMember(value="abc-subject")],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )

    assert result.existing_member_ids == []
    assert result.all_member_ids == ["abc-subject"]
    create_user_mock.assert_awaited_once_with(user_id="abc-subject", created_via="scim_group_membership")


@pytest.mark.asyncio
async def test_resolve_group_member_ids_ambiguous_email_outranks_upsert_rejection(mocker, scim_upsert_user_disabled):
    """Ambiguity does not depend on scim_upsert_user, so the operator gets the
    actionable message on either setting rather than being told to create a user that
    already exists twice."""
    prisma_client = _member_resolution_prisma(
        mocker,
        users=set(),
        teams=set(),
        email_to_user_ids={"duplicate@example.com": ("email-user-a", "email-user-b")},
    )

    with pytest.raises(HTTPException) as exc_info:
        await _resolve_group_member_ids(
            members=[SCIMMember(value="duplicate@example.com")],
            created_via="scim_group_membership",
            prisma_client=prisma_client,
        )

    assert exc_info.value.status_code == 400
    assert "more than one" in str(exc_info.value.detail)
    assert "does not exist" not in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_create_group_rejects_ambiguous_member_email(mocker, scim_upsert_user_enabled):
    """The refusal reaches the endpoint, so the identity provider sees a 400 on the
    group write rather than a 500 it will retry."""
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id="ambiguous-group",
        displayName="Ambiguous Group",
        members=[SCIMMember(value="duplicate@example.com")],
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(
            return_value=_member_resolution_prisma(
                mocker,
                users=set(),
                teams=set(),
                email_to_user_ids={"duplicate@example.com": ("email-user-a", "email-user-b")},
            )
        ),
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=None),
    )

    with pytest.raises(ProxyException) as exc_info:
        await create_group(group=scim_group)

    assert int(exc_info.value.code) == 400
    assert "duplicate@example.com" in str(exc_info.value.message)
    create_user_mock.assert_not_called()


@pytest.mark.parametrize(
    "removed_by",
    ["member@example.com", "member-sub"],
    ids=["by-email", "by-sso-subject"],
)
@pytest.mark.asyncio
async def test_process_group_patch_remove_by_the_id_the_directory_added_with(
    mocker, scim_upsert_user_enabled, removed_by
):
    """A directory removes people by the same id it added them with.

    Resolving on add and not on remove would let someone keep a team after the
    directory took them out of the group: the roster holds the canonical user id, so
    subtracting the email or the subject the request names would match nothing.
    """
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": removed_by}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="real-user", role="user"), Member(user_id="keep-user", role="user")],
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="phantom-user", key="phantom-key")),
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(
            mocker,
            users={"real-user", "keep-user"},
            teams=set(),
            email_to_user_id={"member@example.com": "real-user"},
            sso_user_id_to_user_id={"member-sub": "real-user"},
        ),
    )

    create_user_mock.assert_not_called()
    assert final_members == {"keep-user"}


@pytest.mark.asyncio
async def test_process_group_patch_remove_still_drops_a_placeholder_by_its_literal_id(mocker, scim_upsert_user_enabled):
    """An earlier release put unmatched ids on the roster verbatim, so a remove has to
    keep clearing the id as written even once it also resolves."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "legacy@example.com"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[
            Member(user_id="legacy@example.com", role="user"),
            Member(user_id="keep-user", role="user"),
        ],
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(mocker, users={"keep-user"}, teams=set()),
    )

    assert final_members == {"keep-user"}


@pytest.mark.asyncio
async def test_process_group_patch_remove_when_the_id_turned_ambiguous_after_admission(
    mocker, scim_upsert_user_enabled
):
    """Ambiguity is a property of the table as it stands, not of the value.

    Someone admitted while their email was theirs alone must stay removable after a
    second account takes that email. Resolving the removal against the whole table
    would find two accounts, decline to pick, drop nobody, and still answer 200,
    leaving the person the directory just removed holding the team.
    """
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "shared@example.com"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="admitted-user", role="user"), Member(user_id="keep-user", role="user")],
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        # the newcomer took the address but never joined the group
        prisma_client=_member_resolution_prisma(
            mocker,
            users={"admitted-user", "keep-user"},
            teams=set(),
            email_to_user_ids={"shared@example.com": ("admitted-user", "newcomer")},
        ),
    )

    assert final_members == {"keep-user"}


@pytest.mark.asyncio
async def test_process_group_patch_remove_refuses_a_value_naming_one_member_by_id_and_another_by_email(
    mocker, scim_upsert_user_enabled
):
    """One value must never revoke two people.

    A SCIM-provisioned account is keyed by its userName, so a canonical user id that
    looks like an email is ordinary rather than exotic, and a second account can hold
    that address as its email. Counting the id as written and the resolved accounts
    separately makes each look singular, and the removal then takes both.
    """
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "shared@example.com"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[
            Member(user_id="shared@example.com", role="user"),
            Member(user_id="other-account", role="user"),
        ],
    )

    with pytest.raises(HTTPException) as exc_info:
        await _process_group_patch_operations(
            patch_ops=patch_ops,
            existing_team=existing_team,
            prisma_client=_member_resolution_prisma(
                mocker,
                users={"shared@example.com", "other-account"},
                teams=set(),
                email_to_user_id={"shared@example.com": "other-account"},
            ),
        )

    assert exc_info.value.status_code == 400
    assert "shared@example.com" in str(exc_info.value.detail)
    assert "more than one member of this group" in str(exc_info.value.detail)


@pytest.mark.parametrize("position", [0, 1, 2], ids=["first", "middle", "last"])
@pytest.mark.asyncio
async def test_process_group_patch_remove_finds_the_member_past_the_bounded_read(
    mocker, scim_upsert_user_enabled, position
):
    """A removal has to know *which* accounts a value names, not merely whether it
    names several, so it reads them all.

    An add stops after two matches, which is all it needs to decide the value is
    ambiguous. Reusing that bounded read here would silently drop the member whenever
    the one on the roster sorted past the cap, which no fixture smaller than the cap
    can show. The member is placed at each position so the test cannot pass by luck
    of ordering.
    """
    strangers = ["stranger-one", "stranger-two"]
    sharers = tuple(strangers[:position] + ["admitted-user"] + strangers[position:])
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "shared@example.com"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="admitted-user", role="user"), Member(user_id="keep-user", role="user")],
    )

    _, final_members, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=_member_resolution_prisma(
            mocker,
            users={"admitted-user", "keep-user"},
            teams=set(),
            email_to_user_ids={"shared@example.com": sharers},
        ),
    )

    assert final_members == {"keep-user"}


@pytest.mark.asyncio
async def test_process_group_patch_remove_refuses_when_two_members_share_the_id(mocker, scim_upsert_user_enabled):
    """When both accounts a value names are on the roster the removal is genuinely
    undecidable, so it fails rather than reporting a removal it did not perform or
    revoking a membership the directory did not name."""
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="members", value=[{"value": "shared@example.com"}])],
    )
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="member-a", role="user"), Member(user_id="member-b", role="user")],
    )

    with pytest.raises(HTTPException) as exc_info:
        await _process_group_patch_operations(
            patch_ops=patch_ops,
            existing_team=existing_team,
            prisma_client=_member_resolution_prisma(
                mocker,
                users={"member-a", "member-b"},
                teams=set(),
                email_to_user_ids={"shared@example.com": ("member-a", "member-b")},
            ),
        )

    assert exc_info.value.status_code == 400
    assert "shared@example.com" in str(exc_info.value.detail)
    assert "more than one member of this group" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_resolve_group_member_ids_exact_user_id_wins_when_it_names_nobody_else(mocker, scim_upsert_user_enabled):
    """The canonical user id stays authoritative, including when the same account also
    holds that value as its email, which is how a SCIM-provisioned account is keyed."""
    prisma_client = _member_resolution_prisma(
        mocker,
        users={"member-id"},
        teams=set(),
        email_to_user_id={"member-id": "member-id"},
    )
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(),
    )

    result = await _resolve_group_member_ids(
        members=[SCIMMember(value="member-id")],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )

    create_user_mock.assert_not_called()
    assert result.existing_member_ids == ["member-id"]
    assert result.all_member_ids == ["member-id"]


@pytest.mark.parametrize(
    "population",
    [
        {"sso_user_id_to_user_id": {"member-id": "someone-else"}},
        {"email_to_user_id": {"member-id": "someone-else"}},
    ],
    ids=["another-account-by-sso", "another-account-by-email"],
)
@pytest.mark.asyncio
async def test_resolve_group_member_ids_refuses_a_user_id_that_names_another_account(
    mocker, scim_upsert_user_enabled, caplog, population
):
    """An exact user id is checked for collisions like every other match.

    Taking it on sight would hand the group to whichever account happened to be keyed
    by the value. The placeholders this bug provisioned are exactly that shape, since
    they are keyed by the very id the provider keeps pushing, so on a tenant that
    already has them the real account can never win. Refusing names the problem
    instead of silently landing on the placeholder again.
    """
    prisma_client = _member_resolution_prisma(mocker, users={"member-id"}, teams=set(), **population)
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=None),
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with pytest.raises(HTTPException) as exc_info:
            await _resolve_group_member_ids(
                members=[SCIMMember(value="member-id")],
                created_via="scim_group_membership",
                prisma_client=prisma_client,
            )

    assert exc_info.value.status_code == 400
    assert "member-id" in str(exc_info.value.detail)
    create_user_mock.assert_not_called()
    assert any(record.levelno >= logging.WARNING and "someone-else" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_resolve_group_member_ids_detects_all_identity_collisions_with_an_exact_id(
    mocker, scim_upsert_user_enabled
):
    """A value that names three accounts remains ambiguous, even when one account's id matches exactly."""
    prisma_client = _member_resolution_prisma(
        mocker,
        users={"shared"},
        teams=set(),
        sso_user_id_to_user_id={"shared": "by-sso"},
        email_to_user_id={"shared": "by-email"},
    )
    create_user_mock = mocker.patch(  # test-quality-ok: user creation is module-level, not injectable into the resolver
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=None),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _resolve_group_member_ids(
            members=[SCIMMember(value="shared", type="direct")],
            created_via="scim_group_membership",
            prisma_client=prisma_client,
        )

    assert exc_info.value.status_code == 400
    assert "shared" in str(exc_info.value.detail)
    create_user_mock.assert_not_called()
    assert prisma_client.db.litellm_usertable.find_many.await_args_list == [_identity_lookup("shared")]
    prisma_client.db.litellm_usertable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_group_member_ids_reads_the_user_table_once_per_push(mocker, scim_upsert_user_enabled):
    prisma_client = _member_resolution_prisma(
        mocker,
        users={"by-id"},
        teams={"by-team"},
        email_to_user_id={"by-email@example.com": "email-user"},
    )
    mocker.patch(  # test-quality-ok: user creation is module-level, not injectable into the resolver
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="nobody", key="key")),
    )

    result = await _resolve_group_member_ids(
        members=[
            SCIMMember(value="by-id", type="direct"),
            SCIMMember(value="by-email@example.com"),
            SCIMMember(value="by-team"),
            SCIMMember(value="nobody"),
        ],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )

    assert result.all_member_ids == ["by-id", "email-user", "nobody"]
    prisma_client.db.litellm_usertable.find_unique.assert_not_awaited()
    prisma_client.db.litellm_teamtable.find_unique.assert_not_awaited()
    assert prisma_client.db.litellm_usertable.find_many.await_args_list == [
        _identity_lookup("by-id", "by-email@example.com", "by-team", "nobody")
    ]
    assert prisma_client.db.litellm_teamtable.find_many.await_args_list == [
        call(where={"team_id": {"in": ["by-email@example.com", "by-team", "nobody"]}})
    ]


@pytest.mark.asyncio
async def test_resolve_group_member_ids_chunks_member_lookups_by_batch_size(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, scim_upsert_user_enabled: None
):
    members: Final = (
        SCIMMember(value="member-id", type="direct"),
        SCIMMember(value="member@example.com"),
        SCIMMember(value="member-sub"),
        SCIMMember(value="unknown-one"),
        SCIMMember(value="unknown-two"),
        SCIMMember(value="member-id", type="direct"),
    )

    async def resolve() -> tuple[GroupMemberExtractionResult, MagicMock]:
        prisma_client: Final = _member_resolution_prisma(
            mocker,
            users={"member-id"},
            teams=set(),
            email_to_user_id={"member@example.com": "email-user"},
            sso_user_id_to_user_id={"member-sub": "sso-user"},
        )
        mocker.patch(
            "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
            AsyncMock(
                side_effect=[
                    NewUserResponse(user_id="unknown-one", key="key-one"),
                    NewUserResponse(user_id="unknown-two", key="key-two"),
                ]
            ),
        )
        result: Final = await _resolve_group_member_ids(
            members=members,
            created_via="scim_group_membership",
            prisma_client=prisma_client,
        )
        return result, prisma_client

    default_result, _ = await resolve()
    with monkeypatch.context() as context:
        context.setattr(scim_v2_module, "SCIM_GROUP_MEMBER_LOOKUP_BATCH_SIZE", 2)
        chunked_result, prisma_client = await resolve()

    assert (
        chunked_result.all_member_ids
        == default_result.all_member_ids
        == [
            "member-id",
            "email-user",
            "sso-user",
            "unknown-one",
            "unknown-two",
        ]
    )
    assert (
        chunked_result.existing_member_ids
        == default_result.existing_member_ids
        == [
            "member-id",
            "email-user",
            "sso-user",
            "member-id",
        ]
    )
    assert (
        chunked_result.created_users
        == default_result.created_users
        == [
            NewUserResponse(user_id="unknown-one", key="key-one"),
            NewUserResponse(user_id="unknown-two", key="key-two"),
        ]
    )
    user_calls: Final = prisma_client.db.litellm_usertable.find_many.await_args_list
    assert len(user_calls) == 3
    user_id_chunks: Final = tuple(tuple(entry.kwargs["where"]["OR"][0]["user_id"]["in"]) for entry in user_calls)
    assert all(len(chunk) <= 2 for chunk in user_id_chunks)
    assert tuple(chain.from_iterable(user_id_chunks)) == (
        "member-id",
        "member@example.com",
        "member-sub",
        "unknown-one",
        "unknown-two",
    )


@pytest.mark.asyncio
async def test_member_ids_to_drop_batches_user_id_email_and_sso_resolution(mocker: MockerFixture):
    prisma_client: Final = _member_resolution_prisma(
        mocker,
        users={"user-id"},
        teams=set(),
        email_to_user_id={"member@example.com": "email-user"},
        sso_user_id_to_user_id={"member-sub": "sso-user"},
    )

    dropped: Final = await _member_ids_to_drop(
        members=[
            SCIMMember(value="user-id"),
            SCIMMember(value="MEMBER@example.com"),
            SCIMMember(value="member-sub"),
        ],
        roster=frozenset({"user-id", "email-user", "sso-user"}),
        prisma_client=prisma_client,
    )

    assert dropped == frozenset({"user-id", "email-user", "sso-user"})
    assert prisma_client.db.litellm_usertable.find_many.await_args_list == [
        _identity_lookup("MEMBER@example.com", "member-sub", "user-id")
    ]


@pytest.mark.asyncio
async def test_resolve_group_member_ids_warns_before_creating_unmatched_placeholder(
    mocker, scim_upsert_user_enabled, caplog
):
    """An unmatched member still follows upsert behavior, but operators receive
    a warning before the placeholder can leave an SSO user teamless."""
    prisma_client = _member_resolution_prisma(mocker, users=set(), teams=set())
    create_user_mock = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=NewUserResponse(user_id="placeholder", key="placeholder-key")),
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        result = await _resolve_group_member_ids(
            members=[SCIMMember(value="unmatched-id")],
            created_via="scim_group_membership",
            prisma_client=prisma_client,
        )

    create_user_mock.assert_awaited_once_with(user_id="unmatched-id", created_via="scim_group_membership")
    assert result.existing_member_ids == []
    assert result.created_users == [NewUserResponse(user_id="placeholder", key="placeholder-key")]
    assert result.all_member_ids == ["unmatched-id"]
    assert any(
        record.levelno >= logging.WARNING
        and "unmatched-id" in record.getMessage()
        and "matched no user by user_id, sso_user_id or user_email" in record.getMessage()
        and "real account stays teamless" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "operation",
    [
        SCIMPatchOperation(op="add", path="members", value=[{"value": "   "}]),
        SCIMPatchOperation(op="remove", path="members", value=[{"value": "   "}]),
        SCIMPatchOperation(op="remove", path='members[value eq "   "]', value=None),
    ],
    ids=["add", "remove", "remove-path-filter"],
)
@pytest.mark.asyncio
async def test_process_group_patch_rejects_blank_member_id(mocker, scim_upsert_user_enabled, operation):
    """A blank id names nobody. The removal path stopped resolving its members, so it
    has to keep rejecting one on its own."""
    patch_ops = SCIMPatchOp(schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"], Operations=[operation])
    existing_team = LiteLLM_TeamTable(
        team_id="parent-group",
        team_alias="Parent Group",
        members=[],
        members_with_roles=[Member(user_id="keep-user", role="user")],
    )

    with pytest.raises(HTTPException) as exc_info:
        await _process_group_patch_operations(
            patch_ops=patch_ops,
            existing_team=existing_team,
            prisma_client=_member_resolution_prisma(mocker, users={"keep-user"}, teams=set()),
        )

    assert exc_info.value.status_code == 400


def test_scim_member_round_trips_type():
    """``type`` has to survive parsing; dropping it is what made a nested group
    look like a user id."""
    assert SCIMMember.model_validate({"value": "x", "type": "Group"}).type == "Group"
    assert SCIMMember(value="x").type is None


@pytest.mark.parametrize("junk_type", [123, True, {}, [], 1.5])
def test_scim_member_treats_non_string_type_as_absent(junk_type):
    """Before ``type`` was a field, junk in it was parsed away; typing the field must
    not start rejecting those requests, and both parsers have to agree it is typeless."""
    assert SCIMMember.model_validate({"value": "x", "type": junk_type}).type is None
    assert _parse_member_entries([{"value": "x", "type": junk_type}])[0].type is None


@pytest.mark.asyncio
async def test_get_groups_members_are_typed_as_users(mocker):
    """Group members we report back are always users, and saying so keeps the
    response from emitting a null ``type``."""
    team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],
        members_with_roles=[Member(user_id="member-1", role="user")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[team])
    mock_prisma_client.db.litellm_teamtable.count = AsyncMock(return_value=1)
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(
        return_value=(mocker.MagicMock(user_id="member-1", user_email="member-1@example.com"),)
    )

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )

    response = await get_groups(startIndex=1, count=10, filter=None)

    assert [m.type for m in response.Resources[0].members] == ["User"]


@pytest.mark.asyncio
async def test_update_user_roster_add_failure_propagates_and_skips_teams_write(mocker):
    """PUT /Users must surface a genuine roster add failure instead of returning 200.

    Regression: the failure was swallowed, the IdP recorded the push as successful
    and never retried, and the user row was still written with a teams array the
    team roster never received.
    """
    existing_user = mocker.MagicMock()
    existing_user.teams = ["old-team"]

    scim_user = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User"],
        userName="test-user",
        name=SCIMUserName(familyName="User", givenName="Updated"),
        emails=[SCIMUserEmail(value="updated@example.com")],
        groups=[SCIMUserGroup(value="new-team")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.writer_db = mock_prisma_client.db
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock()
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=_every_team_exists)

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
        AsyncMock(side_effect=HTTPException(status_code=404, detail={"error": "Team not found"})),
    )
    delete_mock = mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete", AsyncMock())

    with pytest.raises(ProxyException) as exc_info:
        await update_user(user_id="test-user", user=scim_user)

    delete_mock.assert_awaited_once()
    assert exc_info.value.code == "404"
    assert "add test-user to new-team" in exc_info.value.message
    mock_prisma_client.db.litellm_usertable.update.assert_not_called()


@pytest.mark.asyncio
async def test_patch_user_roster_remove_failure_propagates_and_skips_teams_write(mocker):
    """PATCH /Users must surface a genuine roster remove failure instead of returning 200."""
    existing_user = mocker.MagicMock()
    existing_user.teams = ["team1", "team2"]
    existing_user.metadata = {}

    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="remove", path="groups", value=[{"value": "team2"}])],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock()

    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete",
        AsyncMock(side_effect=HTTPException(status_code=500, detail={"error": "db unavailable"})),
    )

    with pytest.raises(ProxyException):
        await patch_user(user_id="test-user", patch_ops=patch_ops)

    mock_prisma_client.db.litellm_usertable.update.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_status, second_status, expected_status",
    [(404, 404, 404), (404, 500, 500), (500, 500, 500)],
)
async def test_roster_sync_error_status_follows_unanimous_failures(
    mocker, first_status, second_status, expected_status
):
    """Aggregating several failures must not flatten a unanimous 4xx into a 500.

    A push naming a team that does not exist is not retryable, so the IdP has to keep
    seeing the 404. Only a batch whose failures disagree falls back to 500.
    """

    async def add_member(**kwargs):
        status = first_status if kwargs["data"].team_id == "team-a" else second_status
        raise HTTPException(status_code=status, detail={"error": "nope"})

    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2.team_member_add", AsyncMock(side_effect=add_member))

    with pytest.raises(SCIMRosterSyncError) as exc_info:
        await patch_team_membership(
            user_id="user1",
            teams_ids_to_add_user_to=["team-a", "team-b"],
            teams_ids_to_remove_user_from=[],
            raise_on_error=True,
        )

    assert exc_info.value.status_code == expected_status
    assert "2 of 2 team membership writes" in str(exc_info.value)


def _raise_as_a_management_endpoint_does(internals: str) -> None:
    try:
        raise RuntimeError(internals)
    except RuntimeError as e:
        raise handle_exception_on_proxy(e)


def _raise_unconverted(internals: str) -> None:
    raise RuntimeError(internals)


def _raise_as_team_member_add_does(internals: str) -> None:
    try:
        raise RuntimeError(internals)
    except RuntimeError as e:
        raise HTTPException(
            status_code=500, detail={"error": f"Unable to add user - user1, to team - team-b, for reason - {e}"}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raise_failure",
    [_raise_as_a_management_endpoint_does, _raise_unconverted, _raise_as_team_member_add_does],
    ids=["converted", "unconverted", "wrapped-in-its-own-500"],
)
async def test_a_roster_write_that_fails_unexpectedly_names_the_write_but_not_the_error_text(
    mocker: MockerFixture, raise_failure: Callable[[str], None]
):
    internals: Final = "connection to server at 10.0.4.17 port 5432 failed for user litellm_prod"

    async def add_member(**kwargs: object) -> None:
        if kwargs["data"].team_id == "team-a":
            raise HTTPException(status_code=404, detail={"error": "Team not found: team-a"})
        raise_failure(internals)

    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2.team_member_add", AsyncMock(side_effect=add_member))

    with pytest.raises(SCIMRosterSyncError) as exc_info:
        await patch_team_membership(
            user_id="user1",
            teams_ids_to_add_user_to=["team-a", "team-b"],
            teams_ids_to_remove_user_from=[],
            raise_on_error=True,
        )

    assert [failure.description for failure in exc_info.value.failures] == [
        "add user1 to team-a: Team not found: team-a",
        f"add user1 to team-b: {HTTPStatus.INTERNAL_SERVER_ERROR.phrase}",
    ]
    assert internals not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_team", ["team-a", "team-b", "team-c"])
async def test_patch_team_membership_attempts_every_team_before_reporting(mocker, failing_team):
    """A failing team must not strand the same user's remaining adds and removes.

    Regression: the add loop bailed on the first failure, which skipped both the later
    adds and every removal, so a multi-team SCIM push reconciled only a prefix of the
    requested changes while reporting one failure.
    """

    async def add_member(**kwargs):
        if kwargs["data"].team_id == failing_team:
            raise HTTPException(status_code=500, detail={"error": "db unavailable"})

    add_mock = AsyncMock(side_effect=add_member)
    delete_mock = AsyncMock()
    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2.team_member_add", add_mock)
    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete", delete_mock)

    with pytest.raises(SCIMRosterSyncError) as exc_info:
        await patch_team_membership(
            user_id="user1",
            teams_ids_to_add_user_to=["team-a", "team-b", "team-c"],
            teams_ids_to_remove_user_from=["team-d"],
            raise_on_error=True,
        )

    assert [call.kwargs["data"].team_id for call in add_mock.call_args_list] == ["team-a", "team-b", "team-c"]
    assert [call.kwargs["data"].team_id for call in delete_mock.call_args_list] == ["team-d"]

    message = str(exc_info.value)
    assert "1 of 4 team membership writes" in message
    assert f"add user1 to {failing_team}" in message
    assert not [team for team in {"team-a", "team-b", "team-c"} - {failing_team} if f"add user1 to {team}" in message]


def _put_group_whose_member_is_deleted_mid_push(mocker: MockerFixture, group_id: str) -> set[str]:
    """Wire a PUT whose member ``user2`` resolves as an existing user and then has its row
    deleted before the locked roster write, and return the ids the endpoint creates."""
    existing_team: Final = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Engineering",
        members_with_roles=[Member(user_id="user1", role="user")],
        metadata={},
    )
    created: Final[set[str]] = set()

    async def create_user(user_id: str, created_via: str) -> NewUserResponse:
        created.add(user_id)
        return NewUserResponse(user_id=user_id, key="k")

    async def sync(team_id: str, **kwargs: object) -> RosterSync | MembersMissing:
        if "user2" not in created:
            return MembersMissing(team_id=team_id, user_ids=("user2",))
        return RosterSync(
            team=existing_team.model_copy(
                update={
                    "members_with_roles": [Member(user_id="user1", role="user"), Member(user_id="user2", role="user")]
                }
            ),
            added=frozenset({"user2"}),
            removed=frozenset(),
        )

    prisma_client: Final = mocker.MagicMock()
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=existing_team)
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=())
    prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=existing_team)
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=_rows_by_exact_id(_user_row_for))
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=prisma_client),
    )
    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2.sync_team_roster", AsyncMock(side_effect=sync))
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(side_effect=create_user),
    )
    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles", AsyncMock())
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(side_effect=_group_of_roster),
    )
    return created


async def _group_of_roster(team: LiteLLM_TeamTable) -> SCIMGroup:
    return SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=team.team_id,
        displayName=team.team_alias or team.team_id,
        members=[SCIMMember(value=member.user_id) for member in team.members_with_roles if member.user_id is not None],
    )


def _engineering_group(group_id: str) -> SCIMGroup:
    return SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Engineering",
        members=[SCIMMember(value="user1"), SCIMMember(value="user2")],
    )


@pytest.mark.asyncio
async def test_update_group_creates_a_member_deleted_mid_push_again(mocker: MockerFixture, scim_upsert_user_enabled):
    """A user deleted between member resolution and the locked roster write failed the whole
    push with a 500, where the per-member write created the member again and answered 200."""
    created: Final = _put_group_whose_member_is_deleted_mid_push(mocker, "test-team-123")

    response: Final = await update_group(group_id="test-team-123", group=_engineering_group("test-team-123"))

    assert created == {"user2"}
    assert [member.value for member in response.members or []] == ["user1", "user2"]


@pytest.mark.asyncio
async def test_update_group_creates_members_deleted_between_its_retries_again(
    mocker: MockerFixture, scim_upsert_user_enabled
):
    group_id: Final = "test-team-123"
    created: Final = _put_group_whose_member_is_deleted_mid_push(mocker, group_id)
    members: Final = [Member(user_id=user_id, role="user") for user_id in ("user1", "user2", "user3")]

    async def sync(team_id: str, **kwargs: object) -> RosterSync | MembersMissing:
        missing = next((user_id for user_id in ("user2", "user3") if user_id not in created), None)
        if missing is not None:
            return MembersMissing(team_id=team_id, user_ids=(missing,))
        return RosterSync(
            team=LiteLLM_TeamTable(team_id=team_id, members_with_roles=members),
            added=frozenset({"user2", "user3"}),
            removed=frozenset(),
        )

    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2.sync_team_roster", AsyncMock(side_effect=sync))
    group: Final = _engineering_group(group_id).model_copy(
        update={"members": [SCIMMember(value=member.user_id) for member in members]}
    )

    response: Final = await update_group(group_id=group_id, group=group)

    assert created == {"user2", "user3"}
    assert [member.value for member in response.members or []] == ["user1", "user2", "user3"]


@pytest.mark.asyncio
async def test_update_group_in_strict_mode_fails_when_a_member_is_deleted_mid_push(
    mocker: MockerFixture, scim_upsert_user_disabled
):
    """With scim_upsert_user False a group write never creates users, so a member deleted
    mid-push is refused like any member that is not a user yet, instead of being created
    behind the setting that forbids it."""
    created: Final = _put_group_whose_member_is_deleted_mid_push(mocker, "test-team-123")

    with pytest.raises(ProxyException) as exc_info:
        await update_group(group_id="test-team-123", group=_engineering_group("test-team-123"))

    assert exc_info.value.code == "400"
    assert "does not exist" in exc_info.value.message
    assert "user2" in exc_info.value.message
    assert created == set()


@pytest.mark.asyncio
async def test_update_group_roster_failure_propagates(mocker: MockerFixture, scim_upsert_user_enabled):
    """PUT /Groups must fail loudly when the roster write cannot land every member,
    instead of reporting a successful membership sync to the IdP."""
    group_id: Final = "test-team-123"
    _ = _put_group_whose_member_is_deleted_mid_push(mocker, group_id)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.sync_team_roster",
        AsyncMock(return_value=MembersMissing(team_id=group_id, user_ids=("user2",))),
    )
    recompute_mock: Final = mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    with pytest.raises(ProxyException) as exc_info:
        await update_group(group_id=group_id, group=_engineering_group(group_id))

    assert exc_info.value.code == "500"
    assert "user2" in exc_info.value.message
    recompute_mock.assert_not_called()


@pytest.mark.asyncio
async def test_resolve_group_member_ids_raises_when_creation_fails(mocker, scim_upsert_user_enabled):
    """A member whose user row can neither be found nor created must fail the
    request. Regression: the resolver silently dropped that member and the group
    write reported success, so the IdP recorded the user as provisioned while the
    team roster was missing them."""
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=None),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _resolve_group_member_ids(
            members=[SCIMMember(value="member-1")],
            created_via="scim_group_membership",
            prisma_client=_member_resolution_prisma(mocker, users=set(), teams=set()),
        )

    assert exc_info.value.status_code == 500
    assert "member-1" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_resolve_group_member_ids_admits_member_created_concurrently(mocker, scim_upsert_user_enabled):
    """When creation fails because a concurrent request already created the user,
    the member is still admitted: the id resolves to a real user row, so failing
    or dropping it would be wrong either way."""
    prisma_client = _member_resolution_prisma(mocker, users=set(), teams=set())
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=LiteLLM_UserTable(user_id="raced-user"))
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._create_user_if_not_exists",
        AsyncMock(return_value=None),
    )

    result = await _resolve_group_member_ids(
        members=[SCIMMember(value="raced-user")],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )

    assert result.all_member_ids == ["raced-user"]
    assert len(result.created_users) == 0


@pytest.mark.asyncio
async def test_patch_group_404s_when_team_deleted_mid_request(mocker):
    """A group deleted between the existence check and the roster write must 404.

    The roster write reports the team gone instead of a roster, and patch_group used to
    dereference a None row while building the response.
    """
    group_id = "team-gone"

    snapshot_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Group",
        members_with_roles=[Member(user_id="zed", role="user")],
        metadata={"externalId": "grp-ext"},
    )

    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="replace", path="displayName", value="Renamed")],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=snapshot_team)
    mock_prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=None)

    mocker.patch(  # test-quality-ok: stubs the collaborator so the test pins the endpoint's own error contract
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(  # test-quality-ok: stubs the collaborator so the test pins the endpoint's own error contract
        "litellm.proxy.management_endpoints.scim.scim_v2.sync_team_roster",
        AsyncMock(return_value=TeamGone(team_id=group_id)),
    )
    mocker.patch(  # test-quality-ok: stubs the collaborator so the test pins the endpoint's own error contract
        "litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles",
        AsyncMock(),
    )

    with pytest.raises(ProxyException) as exc_info:
        await patch_group(group_id=group_id, patch_ops=patch_ops)

    assert exc_info.value.code == "404"
    assert f"Group not found with ID: {group_id}" in exc_info.value.message


_SHADOW_MEMBER_VALUE: Final = "00u1shadow"
_SHADOWED_ACCOUNT: Final = "real-1"
_SHADOWED_GROUP: Final = "grp-eng"


def _shadowed_tenant_rows() -> tuple[LiteLLM_UserTable, ...]:
    """A placeholder keyed by the raw member value, and the real account that value names by SSO id."""
    return (
        LiteLLM_UserTable(user_id=_SHADOW_MEMBER_VALUE, user_email=_SHADOW_MEMBER_VALUE, teams=[_SHADOWED_GROUP]),
        LiteLLM_UserTable(user_id=_SHADOWED_ACCOUNT, user_email="alice@example.com", sso_user_id=_SHADOW_MEMBER_VALUE),
    )


def _shadow_tenant_prisma(
    mocker: MockerFixture,
    *,
    rows: Sequence[LiteLLM_UserTable],
    keys_owned_by: Mapping[str, int] = MappingProxyType({}),
) -> MagicMock:
    """Prisma fake whose user rows are live: deleting one removes it from every later lookup."""
    users: Final[dict[str, LiteLLM_UserTable]] = {row.user_id: row for row in rows}
    team: Final = LiteLLM_TeamTable(
        team_id=_SHADOWED_GROUP,
        members=[_SHADOW_MEMBER_VALUE],
        members_with_roles=[Member(user_id=_SHADOW_MEMBER_VALUE, role="user")],
        metadata={SCIM_MANAGED_TEAM_METADATA_KEY: True},
    )

    async def find_unique(where: Mapping[str, str]) -> LiteLLM_UserTable | None:
        return users.get(where["user_id"])

    def values_for(clause: Mapping[str, object], field: str, *, insensitive: bool) -> tuple[str, ...]:
        criterion: Final = clause[field]
        if isinstance(criterion, str):
            assert not insensitive
            return (criterion,)
        assert isinstance(criterion, dict), criterion
        if "in" in criterion:
            expected_keys: Final = ("in", "mode") if insensitive else ("in",)
            assert tuple(criterion) == expected_keys
            if insensitive:
                assert criterion["mode"] == "insensitive"
            values: Final = criterion["in"]
            assert isinstance(values, list)
            assert all(isinstance(value, str) for value in values)
            return tuple(values)
        assert insensitive
        assert tuple(criterion) == ("equals", "mode")
        assert criterion["mode"] == "insensitive"
        value: Final = criterion["equals"]
        assert isinstance(value, str)
        return (value,)

    def clause_matches(row: LiteLLM_UserTable, clause: Mapping[str, object]) -> bool:
        field: Final = next(iter(clause))
        if field == "user_id":
            return row.user_id in values_for(clause, field, insensitive=False)
        if field == "sso_user_id":
            return row.sso_user_id in values_for(clause, field, insensitive=False)
        email_values: Final = frozenset(
            value.casefold() for value in values_for(clause, "user_email", insensitive=True)
        )
        return (row.user_email or "").casefold() in email_values

    async def identity_rows(where: Mapping[str, object], take: int | None = None) -> tuple[LiteLLM_UserTable, ...]:
        clauses: Final = where["OR"]
        assert isinstance(clauses, list)
        fields: Final = tuple(next(iter(clause)) for clause in clauses)
        assert fields in (("user_id", "sso_user_id", "user_email"), ("sso_user_id", "user_email")), fields
        matched: Final = tuple(row for row in users.values() if any(clause_matches(row, clause) for clause in clauses))
        return matched[:take] if take else matched

    async def delete(where: Mapping[str, str]) -> LiteLLM_UserTable | None:
        return users.pop(where["user_id"], None)

    async def keys_for(where: Mapping[str, object]) -> tuple[MagicMock, ...]:
        return tuple(mocker.MagicMock() for _ in range(keys_owned_by.get(str(where["user_id"]), 0)))

    async def team_lookup(where: Mapping[str, str]) -> LiteLLM_TeamTable | None:
        return team if where["team_id"] == team.team_id else None

    async def team_rows(where: Mapping[str, object]) -> tuple[LiteLLM_TeamTable, ...]:
        criterion: Final = where["team_id"]
        assert isinstance(criterion, dict)
        assert tuple(criterion) == ("in",)
        team_ids: Final = criterion["in"]
        assert isinstance(team_ids, list)
        assert all(isinstance(team_id, str) for team_id in team_ids)
        return (team,) if team.team_id in team_ids else ()

    prisma_client = mocker.MagicMock()
    prisma_client.db = mocker.MagicMock()
    prisma_client.db.litellm_usertable = mocker.MagicMock()
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(side_effect=find_unique)
    prisma_client.db.litellm_usertable.find_many = AsyncMock(side_effect=identity_rows)
    prisma_client.db.litellm_usertable.delete = AsyncMock(side_effect=delete)
    prisma_client.db.litellm_teamtable = mocker.MagicMock()
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(side_effect=team_lookup)
    prisma_client.db.litellm_teamtable.find_many = AsyncMock(side_effect=team_rows)
    prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=team)
    prisma_client.db.litellm_verificationtoken = mocker.MagicMock()
    prisma_client.db.litellm_verificationtoken.find_many = AsyncMock(side_effect=keys_for)
    prisma_client.db.litellm_invitationlink = mocker.MagicMock(delete_many=AsyncMock(return_value=0))
    prisma_client.db.litellm_organizationmembership = mocker.MagicMock(delete_many=AsyncMock(return_value=0))
    prisma_client.db.litellm_teammembership = mocker.MagicMock(delete_many=AsyncMock(return_value=0))

    async def locked_user_delete(*, user_ids: Sequence[str], **_: object) -> int:
        deleted: Final = [await prisma_client.db.litellm_usertable.delete(where={"user_id": uid}) for uid in user_ids]
        return sum(row is not None for row in deleted)

    mocker.patch(  # test-quality-ok: the locked user row delete runs in a transaction this fake does not model
        "litellm.proxy.management_endpoints.scim.scim_v2.delete_users_from_current_teams",
        AsyncMock(side_effect=locked_user_delete),
    )
    return prisma_client


@pytest.fixture
def shadowed_tenant(mocker, monkeypatch, scim_upsert_user_enabled) -> MagicMock:
    from litellm.proxy import proxy_server

    prisma_client: Final = _shadow_tenant_prisma(mocker, rows=_shadowed_tenant_rows())
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    return prisma_client


async def _push_shadow_member(prisma_client: MagicMock):
    return await _resolve_group_member_ids(
        members=[SCIMMember(value=_SHADOW_MEMBER_VALUE)],
        created_via="scim_group_membership",
        prisma_client=prisma_client,
    )


@pytest.mark.asyncio
async def test_merge_placeholder_hands_the_group_to_the_shadowed_account(mocker, shadowed_tenant):
    """Every group push of the shadowing value is refused until the placeholder is folded into
    the real account; after the merge the same push resolves to that account."""
    team_member_add_mock = (
        mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the endpoint
            "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add", AsyncMock()
        )
    )
    team_member_delete_mock = (
        mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the endpoint
            "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete", AsyncMock()
        )
    )

    with pytest.raises(HTTPException) as before:
        await _push_shadow_member(shadowed_tenant)
    assert before.value.status_code == 400

    result: Final = await merge_placeholder(user_id=_SHADOW_MEMBER_VALUE)

    assert result == SCIMPlaceholderMergeResult(
        placeholder_user_id=_SHADOW_MEMBER_VALUE,
        merged_into_user_id=_SHADOWED_ACCOUNT,
        team_ids=(_SHADOWED_GROUP,),
    )
    added: Final = team_member_add_mock.call_args.kwargs["data"]
    assert (added.team_id, added.member.user_id) == (_SHADOWED_GROUP, _SHADOWED_ACCOUNT)
    dropped: Final = team_member_delete_mock.call_args.kwargs["data"]
    assert (dropped.team_id, dropped.user_id) == (_SHADOWED_GROUP, _SHADOW_MEMBER_VALUE)
    shadowed_tenant.db.litellm_usertable.delete.assert_awaited_once_with(where={"user_id": _SHADOW_MEMBER_VALUE})

    after: Final = await _push_shadow_member(shadowed_tenant)
    assert after.all_member_ids == [_SHADOWED_ACCOUNT]
    assert after.created_users == []


@pytest.mark.asyncio
async def test_merge_placeholder_keeps_the_placeholder_when_the_roster_write_fails(mocker, shadowed_tenant):
    """If the real account cannot join the team, the placeholder stays on it, or the membership is gone
    from both accounts."""
    mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the endpoint
        "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add",
        AsyncMock(side_effect=Exception("database connection lost")),
    )
    team_member_delete_mock = (
        mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the endpoint
            "litellm.proxy.management_endpoints.scim.scim_v2.team_member_delete", AsyncMock()
        )
    )

    with pytest.raises(ProxyException):
        await merge_placeholder(user_id=_SHADOW_MEMBER_VALUE)

    team_member_delete_mock.assert_not_awaited()
    shadowed_tenant.db.litellm_usertable.delete.assert_not_awaited()
    assert await shadowed_tenant.db.litellm_usertable.find_unique(where={"user_id": _SHADOW_MEMBER_VALUE}) is not None


@pytest.mark.parametrize(
    ("rows", "keys_owned_by", "merged", "reason"),
    [
        pytest.param(_shadowed_tenant_rows(), {}, _SHADOWED_ACCOUNT, "SSO identity of its own", id="real-account"),
        pytest.param(
            _shadowed_tenant_rows(), {_SHADOW_MEMBER_VALUE: 2}, _SHADOW_MEMBER_VALUE, "2 virtual keys", id="owns-keys"
        ),
        pytest.param(_shadowed_tenant_rows()[:1], {}, _SHADOW_MEMBER_VALUE, "shadows no account", id="names-nobody"),
        pytest.param(
            (*_shadowed_tenant_rows(), LiteLLM_UserTable(user_id="real-2", user_email=_SHADOW_MEMBER_VALUE.upper())),
            {},
            _SHADOW_MEMBER_VALUE,
            "names 2 accounts (real-1, real-2)",
            id="names-two-accounts",
        ),
    ],
)
@pytest.mark.asyncio
async def test_merge_placeholder_refuses_rows_that_are_not_a_lone_placeholder(
    mocker, monkeypatch, scim_upsert_user_enabled, rows, keys_owned_by, merged, reason
):
    """Only a row with no SSO identity and no keys whose id names exactly one other account is folded;
    anything else could move memberships to the wrong person, so nothing is written."""
    from litellm.proxy import proxy_server

    prisma_client: Final = _shadow_tenant_prisma(mocker, rows=rows, keys_owned_by=keys_owned_by)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    team_member_add_mock = (
        mocker.patch(  # test-quality-ok: roster helpers are module-level, not injectable into the endpoint
            "litellm.proxy.management_endpoints.scim.scim_v2.team_member_add", AsyncMock()
        )
    )

    with pytest.raises(ProxyException) as exc_info:
        await merge_placeholder(user_id=merged)

    assert int(exc_info.value.code) == 409
    assert reason in str(exc_info.value.message)
    team_member_add_mock.assert_not_awaited()
    prisma_client.db.litellm_usertable.delete.assert_not_awaited()


class _PatchedTeamRow:
    def __init__(self, team: LiteLLM_TeamTable) -> None:
        self.team = team
        self.written: dict[str, object] = {}

    async def find_unique(self, *, where: dict[str, object]) -> LiteLLM_TeamTable:
        return self.team

    async def update(self, *, where: dict[str, object], data: dict[str, object]) -> LiteLLM_TeamTable:
        self.written = data
        self.team = LiteLLM_TeamTable(
            **{**self.team.model_dump(), **data, "metadata": json.loads(str(data["metadata"]))}
        )
        return self.team


@pytest.mark.asyncio
async def test_patch_group_pathless_replace_applies_attributes_and_drops_empty_key(mocker, monkeypatch):
    """Okta Push Groups renames a group with a path-less ``replace`` whose value is a
    partial Group resource. Each attribute must apply as if sent with its own path and
    the resource must land in the ``scim_data`` snapshot, never whole under an empty
    metadata key, and an empty key an earlier push left behind must be dropped so the
    team saves from the Admin UI again."""
    from litellm.proxy import proxy_server

    group_id = "team-1"
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="okta-push-group",
        members=[],
        members_with_roles=[Member(user_id="user1", role="user")],
        metadata={
            "": {"id": group_id, "displayName": "okta-push-group-stale"},
            "scim_managed": True,
            "scim_data": {"id": group_id, "displayName": "okta-push-group", "externalId": "ext-1"},
        },
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[
            SCIMPatchOperation(
                op="replace",
                value={"id": group_id, "displayName": "okta-push-group-renamed", "externalId": "ext-2"},
            )
        ],
    )

    team_rows = _PatchedTeamRow(existing_team)
    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_teamtable = team_rows
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=mocker.MagicMock())
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=())

    monkeypatch.setattr(proxy_server, "prisma_client", mock_prisma_client)
    _stub_roster_sync(mocker)
    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles", AsyncMock())

    response = await patch_group(group_id=group_id, patch_ops=patch_ops)

    assert response.id == group_id
    assert response.displayName == "okta-push-group-renamed"
    written = team_rows.written
    assert written["team_alias"] == "okta-push-group-renamed"
    written_metadata = json.loads(written["metadata"])
    assert "" not in written_metadata
    assert written_metadata["externalId"] == "ext-2"
    assert written_metadata["scim_data"] == {
        "id": group_id,
        "displayName": "okta-push-group-renamed",
        "externalId": "ext-2",
    }
    assert written_metadata["scim_managed"] is True


@pytest.mark.asyncio
async def test_process_group_patch_operations_pathless_replace_members_is_absolute(mocker, monkeypatch):
    """A path-less ``replace`` carrying ``members`` declares the whole roster exactly like
    ``replace`` with path ``members``, so it must be reported as the replace target, and the
    read-only ``id`` it carries must never become a metadata key."""

    async def mock_get_config():
        return {"litellm_settings": {"scim_upsert_user": True}}

    from litellm.proxy.proxy_server import proxy_config

    monkeypatch.setattr(proxy_config, "get_config", mock_get_config)

    existing_team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],
        members_with_roles=[Member(user_id="old-user", role="user")],
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op="replace", value={"id": "team-1", "members": [{"value": "new-user"}]})],
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_many = AsyncMock(return_value=(mocker.MagicMock(user_id="new-user"),))

    update_data, final_members, replace_target = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=mock_prisma_client,
    )

    assert final_members == {"new-user"}
    assert replace_target == {"new-user"}
    assert "id" not in update_data["metadata"]
    assert "" not in update_data["metadata"]
    assert update_data["metadata"]["scim_data"] == {"id": "team-1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("later_op", "expected_alias", "expected_external_id", "expected_snapshot"),
    [
        (
            SCIMPatchOperation(op="replace", path="displayName", value="path-wins"),
            "path-wins",
            "ext-pathless",
            {"id": "team-1", "displayName": "path-wins", "externalId": "ext-pathless"},
        ),
        (
            SCIMPatchOperation(op="remove", path="displayName"),
            None,
            "ext-pathless",
            {"id": "team-1", "externalId": "ext-pathless"},
        ),
        (
            SCIMPatchOperation(op="replace", path="externalId", value="ext-path-wins"),
            "pathless-name",
            "ext-path-wins",
            {"id": "team-1", "displayName": "pathless-name", "externalId": "ext-path-wins"},
        ),
    ],
)
async def test_process_group_patch_operations_later_path_op_wins_over_pathless_snapshot(
    mocker, later_op, expected_alias, expected_external_id, expected_snapshot
):
    """Operations apply in order (RFC 7644 Section 3.5.2), so a path op after a path-less one
    decides both the team's value and the ``scim_data`` snapshot; the snapshot must never keep
    the path-less value the later op replaced or removed."""
    existing_team = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="Team One",
        members=[],
        members_with_roles=[],
        metadata={"scim_managed": True, "scim_data": {"id": "team-1", "displayName": "Team One"}},
    )
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[
            SCIMPatchOperation(
                op="replace",
                value={"id": "team-1", "displayName": "pathless-name", "externalId": "ext-pathless"},
            ),
            later_op,
        ],
    )

    update_data, _, _ = await _process_group_patch_operations(
        patch_ops=patch_ops,
        existing_team=existing_team,
        prisma_client=mocker.MagicMock(),
    )

    assert update_data["team_alias"] == expected_alias
    assert update_data["metadata"].get("externalId") == expected_external_id
    assert update_data["metadata"]["scim_data"] == expected_snapshot


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("op", "value"),
    [("remove", {"displayName": "okta-push-group"}), ("replace", "okta-push-group-renamed")],
)
async def test_process_group_patch_operations_rejects_pathless_op_it_cannot_apply(mocker, op, value):
    """A path-less ``remove`` has no target and a path-less ``add``/``replace`` needs an
    object value (RFC 7644 Section 3.5.2); neither may fall through to a metadata write
    under an empty key."""
    existing_team = LiteLLM_TeamTable(team_id="team-1", team_alias="Team One", members=[], members_with_roles=[])
    patch_ops = SCIMPatchOp(
        schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
        Operations=[SCIMPatchOperation(op=op, value=value)],
    )

    with pytest.raises(HTTPException) as exc:
        await _process_group_patch_operations(
            patch_ops=patch_ops,
            existing_team=existing_team,
            prisma_client=mocker.MagicMock(),
        )

    assert exc.value.status_code == 400


_LARGE_PUSH: Final = tuple(f"user-{index:03d}" for index in range(500))


async def _group_listing_the_roster(team: LiteLLM_TeamTable) -> SCIMGroup:
    return SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=team.team_id,
        displayName=team.team_alias or team.team_id,
        members=[SCIMMember(value=member.user_id) for member in team.members_with_roles if member.user_id is not None],
    )


async def _push_group(verb: str, group_id: str, scim_group: SCIMGroup) -> SCIMGroup:
    match verb:
        case "POST":
            return await create_group(group=scim_group)
        case "PUT":
            return await update_group(group_id=group_id, group=scim_group)
        case "PATCH":
            patch_ops: Final = SCIMPatchOp(
                schemas=["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
                Operations=[
                    SCIMPatchOperation(op="add", path="members", value=[{"value": user_id} for user_id in _LARGE_PUSH])
                ],
            )
            return await patch_group(group_id=group_id, patch_ops=patch_ops)
        case _:
            raise AssertionError(verb)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verb, expected_plan, created_via",
    [
        ("POST", RosterDelta(add=frozenset(_LARGE_PUSH), remove=frozenset()), "scim_group_membership"),
        ("PUT", RosterTarget(member_ids=frozenset(_LARGE_PUSH)), "scim_group_membership"),
        ("PATCH", RosterDelta(add=frozenset(_LARGE_PUSH), remove=frozenset()), "scim_group_patch"),
    ],
)
async def test_group_push_of_500_members_reads_the_user_table_once_and_writes_the_roster_once(
    mocker: MockerFixture,
    scim_upsert_user_enabled: None,
    verb: str,
    expected_plan: RosterPlan,
    created_via: str,
):
    """A group push costs one read of the user table and one roster write however many
    members it carries. Resolving and enrolling members one at a time made a 500-member
    push outlast the edge in front of the proxy, so the IdP saw a 504 and retried."""
    group_id = "large-group"
    existing_team = LiteLLM_TeamTable(
        team_id=group_id,
        team_alias="Everyone",
        members_with_roles=[],
        metadata={SCIM_MANAGED_TEAM_METADATA_KEY: True},
    )
    scim_group = SCIMGroup(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:Group"],
        id=group_id,
        displayName="Everyone",
        members=[SCIMMember(value=user_id) for user_id in _LARGE_PUSH],
    )
    prisma_client = _member_resolution_prisma(mocker, users=set(_LARGE_PUSH), teams=set())
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None if verb == "POST" else existing_team)
    prisma_client.db.litellm_teamtable.update = AsyncMock(return_value=existing_team)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.new_team", AsyncMock(return_value=_created_team(group_id))
    )
    mocker.patch("litellm.proxy.management_endpoints.scim.scim_v2._recompute_scim_member_roles", AsyncMock())
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2.ScimTransformations.transform_litellm_team_to_scim_group",
        AsyncMock(side_effect=_group_listing_the_roster),
    )
    sync_mock = _stub_roster_sync(mocker, existing_team)

    response = await _push_group(verb, group_id, scim_group)

    assert (response.id, sorted(member.value for member in response.members)) == (group_id, sorted(_LARGE_PUSH))
    assert sync_mock.await_args_list == [call(group_id, expected_plan, created_via, prisma_client)]
    assert prisma_client.db.litellm_usertable.find_many.await_count == 1
    prisma_client.db.litellm_usertable.find_unique.assert_not_awaited()
    prisma_client.db.litellm_teamtable.find_many.assert_not_awaited()


_SCIM_ERROR_URN: Final = "urn:ietf:params:scim:api:messages:2.0:Error"


def _okta_user(user_name: str) -> dict[str, object]:
    return {
        "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
        "userName": user_name,
        "externalId": "00u00000001",
        "name": {"givenName": "Okta", "familyName": "User"},
        "emails": [{"value": user_name, "primary": True, "type": "work"}],
        "displayName": "Okta User",
        "active": True,
    }


@pytest.fixture
def proxy_scim_client(monkeypatch: pytest.MonkeyPatch) -> AsyncClient:
    from litellm.proxy import proxy_server

    monkeypatch.setitem(proxy_server.app.dependency_overrides, premium_user_check, lambda: None)
    return AsyncClient(transport=ASGITransport(app=proxy_server.app), base_url="http://test")


@pytest.fixture
def proxy_admin_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setitem(
        proxy_server.app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )


def _proxy_database(monkeypatch: pytest.MonkeyPatch, users: MagicMock, teams: MagicMock) -> MagicMock:
    from litellm.proxy import proxy_server

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_usertable = users
    prisma_client.db.litellm_teamtable = teams
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
    return prisma_client


@pytest.mark.asyncio
async def test_create_user_past_the_license_seat_cap_answers_a_scim_error_naming_the_license(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.litellm_license import LicenseCheck

    license_check: Final = LicenseCheck()
    license_check.airgapped_license_data = {"max_users": 1}
    monkeypatch.setattr(proxy_server, "_license_check", license_check)
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=None)
    users.find_first = AsyncMock(return_value=None)
    users.count = AsyncMock(side_effect=lambda where=None: 0 if where is not None else 2)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        async with proxy_scim_client as client:
            response = await client.post("/scim/v2/Users", json=_okta_user("user-b@okta-test.com"))

    reason: Final = "License is over limit. Please contact support@berri.ai to upgrade your license."
    assert (response.status_code, response.headers["content-type"], response.json()) == (
        403,
        "application/scim+json",
        {"schemas": [_SCIM_ERROR_URN], "status": "403", "detail": reason},
    )
    assert any(
        record.levelno == logging.WARNING
        and "user-b@okta-test.com" in record.getMessage()
        and "403" in record.getMessage()
        and reason in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "body", "existing_users", "existing_teams", "reason"),
    [
        (
            "/scim/v2/Users",
            _okta_user("user-a@okta-test.com"),
            LiteLLM_UserTable(user_id="user-a@okta-test.com"),
            None,
            "User already exists with username: user-a@okta-test.com",
        ),
        (
            "/scim/v2/Groups",
            {"schemas": ["urn:ietf:params:scim:schemas:core:2.0:Group"], "id": "eng", "displayName": "Engineering"},
            None,
            LiteLLM_TeamTable(team_id="eng"),
            "Group already exists with ID: eng",
        ),
    ],
    ids=["duplicate-userName", "duplicate-group"],
)
async def test_creating_a_resource_that_already_exists_answers_409_with_scim_type_uniqueness(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    body: dict[str, object],
    existing_users: LiteLLM_UserTable | None,
    existing_teams: LiteLLM_TeamTable | None,
    reason: str,
):
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=existing_users)
    teams: Final = MagicMock()
    teams.find_unique = AsyncMock(return_value=existing_teams)
    _proxy_database(monkeypatch, users=users, teams=teams)

    async with proxy_scim_client as client:
        response = await client.post(path, json=body)

    assert (response.status_code, response.headers["content-type"], response.json()) == (
        409,
        "application/scim+json",
        {"schemas": [_SCIM_ERROR_URN], "status": "409", "detail": reason, "scimType": "uniqueness"},
    )


@pytest.mark.asyncio
async def test_a_user_whose_email_matches_another_only_ignoring_case_answers_409_with_scim_type_uniqueness(
    proxy_scim_client: AsyncClient, proxy_admin_caller: None, monkeypatch: pytest.MonkeyPatch
):
    existing: Final = LiteLLM_UserTable(user_id="erin-from-okta", user_email="erin@example.com")

    async def find_first(where: dict[str, object]) -> LiteLLM_UserTable | None:
        match where:
            case {"user_email": {"equals": str() as email, "mode": "insensitive"}} if email.casefold() == "erin@example.com":
                return existing
            case _:
                return None

    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=None)
    users.find_first = AsyncMock(side_effect=find_first)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    async with proxy_scim_client as client:
        response = await client.post("/scim/v2/Users", json=_okta_user("Erin@Example.com"))

    assert (response.status_code, response.headers["content-type"], response.json()) == (
        409,
        "application/scim+json",
        {
            "schemas": [_SCIM_ERROR_URN],
            "status": "409",
            "detail": "User with email erin@example.com already exists",
            "scimType": "uniqueness",
        },
    )


@pytest.mark.asyncio
async def test_an_unexpected_failure_before_the_handler_answers_a_scim_error_and_logs_what_broke(
    proxy_scim_client: AsyncClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    from litellm.proxy import proxy_server

    internals: Final = "row decode failed for column metadata"

    def fail_while_authenticating() -> UserAPIKeyAuth:
        raise RuntimeError(internals)

    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, fail_while_authenticating)

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        async with proxy_scim_client as client:
            response = await client.post("/scim/v2/Users", json=_okta_user("user-d@okta-test.com"))

    assert (response.status_code, response.headers["content-type"], response.json()) == (
        500,
        "application/scim+json",
        {"schemas": [_SCIM_ERROR_URN], "status": "500", "detail": HTTPStatus.INTERNAL_SERVER_ERROR.phrase},
    )
    assert internals not in response.text
    assert any(internals in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_an_unexpected_failure_inside_a_handler_answers_the_status_phrase_and_logs_what_broke(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    internals: Final = "connection to server at 10.0.4.17 port 5432 failed for user litellm_prod"
    users: Final = MagicMock()
    users.find_many = AsyncMock(side_effect=RuntimeError(internals))
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        async with proxy_scim_client as client:
            response = await client.get("/scim/v2/Users")

    assert (response.status_code, response.headers["content-type"], response.json()) == (
        500,
        "application/scim+json",
        {"schemas": [_SCIM_ERROR_URN], "status": "500", "detail": HTTPStatus.INTERNAL_SERVER_ERROR.phrase},
    )
    assert internals not in response.text
    assert any(internals in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_a_server_error_a_handler_raises_on_purpose_keeps_its_reason(
    proxy_scim_client: AsyncClient, proxy_admin_caller: None, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)

    async with proxy_scim_client as client:
        response = await client.get("/scim/v2/Users")

    assert (response.status_code, response.headers["content-type"], response.json()) == (
        500,
        "application/scim+json",
        {"schemas": [_SCIM_ERROR_URN], "status": "500", "detail": "No database connected"},
    )


@pytest.mark.asyncio
async def test_an_auth_check_during_a_database_outage_answers_503_with_its_retry_hint(
    proxy_scim_client: AsyncClient, monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", "sk-master")
    outage: Final = ConnectError("All connection attempts failed")
    _ = _proxy_database(monkeypatch, users=MagicMock(), teams=MagicMock())
    monkeypatch.setattr(rust_auth_stores.key, "find", AsyncMock(side_effect=outage))

    async with proxy_scim_client as client:
        response = await client.post(
            "/scim/v2/Users",
            json=_okta_user("user-a@okta-test.com"),
            headers={"Authorization": "Bearer sk-a-key-the-cache-has-not-seen"},
        )

    assert (response.status_code, response.headers["content-type"], response.json()) == (
        503,
        "application/scim+json",
        {
            "schemas": [_SCIM_ERROR_URN],
            "status": "503",
            "detail": PrismaDBExceptionHandler.database_unavailable_message(outage),
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "logged_as"),
    [
        (json.dumps({**_okta_user("gail@okta-test.com"), "emails": "gail@okta-test.com"}), "gail@okta-test.com"),
        ('{"userName": "gail@okta-test.com",', "with no readable userName"),
    ],
    ids=["schema-mismatch", "malformed-json"],
)
async def test_a_create_with_a_body_the_schema_rejects_logs_the_user_name_it_was_for(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    caplog: pytest.LogCaptureFixture,
    body: str,
    logged_as: str,
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        async with proxy_scim_client as client:
            response = await client.post(
                "/scim/v2/Users", content=body, headers={"Content-Type": "application/scim+json"}
            )

    assert response.status_code == 422
    assert [record.getMessage() for record in caplog.records if "SCIM create user" in record.getMessage()] == [
        f"SCIM create user {logged_as} failed with 422: {response.json()['detail']}"
    ]


@pytest.mark.asyncio
async def test_only_a_create_refused_by_the_key_check_logs_the_user_name_it_was_for(
    proxy_scim_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    rust_auth_stores: RustAuthStores,
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", "sk-master")
    _ = _proxy_database(monkeypatch, users=MagicMock(), teams=MagicMock())
    unknown_key: Final = {"Authorization": "Bearer sk-not-a-real-key"}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        async with proxy_scim_client as client:
            created = await client.post("/scim/v2/Users", json=_okta_user("hank@okta-test.com"), headers=unknown_key)
            listed = await client.get("/scim/v2/Users", headers=unknown_key)

    assert (created.status_code, listed.status_code) == (401, 401)
    assert [record.getMessage() for record in caplog.records if "SCIM create user" in record.getMessage()] == [
        "SCIM create user hank@okta-test.com failed with 401: Authentication Error, Invalid API key provided."
    ]


@pytest.mark.asyncio
async def test_a_key_the_proxy_does_not_know_answers_401_as_a_scim_error_with_the_auth_reason(
    proxy_scim_client: AsyncClient, monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", "sk-master")
    _ = _proxy_database(monkeypatch, users=MagicMock(), teams=MagicMock())

    async with proxy_scim_client as client:
        response = await client.post(
            "/scim/v2/Users",
            json=_okta_user("user-a@okta-test.com"),
            headers={"Authorization": "Bearer sk-not-a-real-key"},
        )

    assert (response.status_code, response.headers["content-type"], response.json()) == (
        401,
        "application/scim+json",
        {"schemas": [_SCIM_ERROR_URN], "status": "401", "detail": "Authentication Error, Invalid API key provided."},
    )


@pytest.mark.asyncio
async def test_a_body_that_fails_validation_answers_422_as_a_scim_error_without_echoing_the_input(
    proxy_scim_client: AsyncClient, proxy_admin_caller: None
):
    from pydantic import TypeAdapter, ValidationError

    rejected_value: Final = "definitely-not-a-boolean"
    with pytest.raises(ValidationError) as pydantic_rejection:
        TypeAdapter(bool).validate_python(rejected_value)

    async with proxy_scim_client as client:
        response = await client.post(
            "/scim/v2/Users", json={**_okta_user("user-c@okta-test.com"), "active": rejected_value}
        )

    assert (response.status_code, response.headers["content-type"], response.json()) == (
        422,
        "application/scim+json",
        {
            "schemas": [_SCIM_ERROR_URN],
            "status": "422",
            "detail": f"body.active: {pydantic_rejection.value.errors()[0]['msg']}",
        },
    )
    assert rejected_value not in response.text


@pytest.mark.asyncio
async def test_a_refused_placeholder_merge_keeps_the_proxy_error_shape(
    proxy_scim_client: AsyncClient, proxy_admin_caller: None, monkeypatch: pytest.MonkeyPatch
):
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=None)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    async with proxy_scim_client as client:
        response = await client.post("/scim/v2/placeholders/ghost-user/merge")

    error: Final = response.json()["error"]
    assert (response.status_code, response.headers["content-type"], error["code"]) == (
        404,
        "application/json",
        "404",
    )
    assert "User not found with ID: ghost-user" in error["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_email", "expected_emails"),
    [
        ("jane.doe@example.com", [{"value": "jane.doe@example.com", "type": None, "primary": True}]),
        (None, []),
    ],
    ids=["with-email", "without-email"],
)
async def test_get_users_matched_by_user_id_returns_matching_username(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    user_email: str | None,
    expected_emails: list[dict[str, object]],
):
    object_id: Final = "1b2c-object-id"
    existing: Final = LiteLLM_UserTable(
        user_id=object_id,
        user_email=user_email,
        user_alias="Jane Doe",
        teams=[],
        metadata={},
    )
    users: Final = MagicMock()
    users.find_many = AsyncMock(return_value=[existing])
    users.count = AsyncMock(return_value=1)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    async with proxy_scim_client as client:
        response: Final = await client.get("/scim/v2/Users", params={"filter": f'userName eq "{object_id}"'})

    assert response.status_code == 200
    payload: Final = response.json()
    assert payload["totalResults"] == 1
    resource: Final = payload["Resources"][0]
    assert resource["id"] == object_id
    assert resource["userName"] == object_id
    assert resource["emails"] == expected_emails


@pytest.mark.asyncio
async def test_get_users_matched_by_email_keeps_email_as_username(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
):
    existing: Final = LiteLLM_UserTable(
        user_id="1b2c-object-id",
        user_email="jane.doe@example.com",
        user_alias="Jane Doe",
        teams=[],
        metadata={},
    )
    users: Final = MagicMock()
    users.find_many = AsyncMock(return_value=[existing])
    users.count = AsyncMock(return_value=1)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    async with proxy_scim_client as client:
        response: Final = await client.get("/scim/v2/Users", params={"filter": 'userName eq "jane.doe@example.com"'})

    assert response.status_code == 200
    resource: Final = response.json()["Resources"][0]
    assert resource["id"] == "1b2c-object-id"
    assert resource["userName"] == "jane.doe@example.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("page_size", (1, 2))
async def test_get_users_preserves_usernames_when_email_and_id_match_different_users(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    page_size: int,
) -> None:
    alias: Final = "shared@example.com"
    id_match: Final = LiteLLM_UserTable(user_id=alias, user_email="other@example.com", teams=[])
    email_match: Final = LiteLLM_UserTable(user_id="email-match-id", user_email=alias, teams=[])
    matches: Final = (id_match, email_match)
    users: Final = MagicMock()
    users.find_many = AsyncMock(return_value=matches[:page_size])
    users.count = AsyncMock(return_value=len(matches))
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    async with proxy_scim_client as client:
        response: Final = await client.get(
            "/scim/v2/Users", params={"filter": f'userName eq "{alias}"', "count": page_size}
        )

    assert response.status_code == 200, response.text
    payload: Final = response.json()
    assert payload["totalResults"] == 2
    assert [(row["id"], row["userName"]) for row in payload["Resources"]] == [
        (alias, "other@example.com"),
        ("email-match-id", alias),
    ][:page_size]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_filter",
    [
        'emails[type eq "work"].value eq "jane.doe@example.com"',
        'externalId eq "ext-1"',
        'userName eq "a" and active eq true',
        'userName sw "jane"',
        'userName eq "unterminated',
        "not a filter",
        "userName eq Jane Doe",
    ],
    ids=[
        "path-filter",
        "unsupported-attribute",
        "compound-and",
        "unsupported-operator",
        "unmatched-quote",
        "malformed",
        "unquoted-multiword",
    ],
)
async def test_get_users_rejects_unparseable_and_unsupported_filters_with_invalid_filter(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    bad_filter: str,
):
    users: Final = MagicMock()
    users.find_many = AsyncMock(return_value=[])
    users.count = AsyncMock(return_value=0)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    async with proxy_scim_client as client:
        response: Final = await client.get("/scim/v2/Users", params={"filter": bad_filter})

    assert response.status_code == 400
    assert response.headers["content-type"] == "application/scim+json"
    body: Final = response.json()
    assert body["schemas"] == [_SCIM_ERROR_URN]
    assert body["status"] == "400"
    assert body["scimType"] == "invalidFilter"
    assert body["detail"]
    users.find_many.assert_not_awaited()
    users.count.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("blank_filter", ("", " \t "))
async def test_get_users_lists_users_for_blank_filters(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    blank_filter: str,
) -> None:
    existing: Final = LiteLLM_UserTable(user_id="existing-user", user_email="existing@example.com", teams=[])
    users: Final = MagicMock()
    users.find_many = AsyncMock(return_value=[existing])
    users.count = AsyncMock(return_value=1)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())

    async with proxy_scim_client as client:
        response: Final = await client.get("/scim/v2/Users", params={"filter": blank_filter})

    assert response.status_code == 200, response.text
    body: Final = response.json()
    assert body["totalResults"] == 1
    assert [(user["id"], user["userName"]) for user in body["Resources"]] == [("existing-user", "existing@example.com")]
    assert users.find_many.call_args.kwargs["where"] == {}
    assert users.count.call_args.kwargs["where"] == {}


@pytest.mark.asyncio
async def test_handle_existing_user_by_email_persists_sso_user_id(mocker):
    existing_user = LiteLLM_UserTable(
        user_id="existing-id",
        user_email="entra@example.org",
        user_alias="Old Alias",
        teams=[],
        metadata={},
    )
    updated_row = LiteLLM_UserTable(
        user_id="existing-id",
        user_email="entra@example.org",
        user_alias="Entra User",
        sso_user_id="entra-object-id",
        teams=[],
        metadata={
            "scim_metadata": {
                "userName": "entra-object-id",
                "externalId": "entra-object-id",
                "displayName": "Entra User",
            }
        },
    )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=existing_user)
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(return_value=updated_row)

    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._handle_team_membership_changes",
        AsyncMock(),
    )

    req = NewUserRequest(
        user_id="entra-object-id",
        user_email="entra@example.org",
        user_alias="Entra User",
        sso_user_id="entra-object-id",
        metadata=updated_row.metadata,
        auto_create_key=False,
    )

    result = await UserProvisionerHelpers.handle_existing_user_by_email(
        prisma_client=mock_prisma_client,
        new_user_request=req,
    )

    assert result is not None
    assert result.id == "existing-id"
    assert result.userName == "entra-object-id"
    assert result.externalId == "entra-object-id"
    assert result.displayName == "Entra User"
    update_kwargs = mock_prisma_client.db.litellm_usertable.update.call_args.kwargs
    assert update_kwargs["data"]["sso_user_id"] == "entra-object-id"


@pytest.mark.asyncio
async def test_update_user_put_round_trips_entra_profile_fields(mocker):
    object_id = "00000000-0000-4000-8000-000000000003"
    existing_user = LiteLLM_UserTable(user_id=object_id, teams=[], metadata={})

    stored_row: dict[str, object] = {}

    async def fake_update(*, where, data):
        stored_row.update(data)
        return LiteLLM_UserTable(
            user_id=where["user_id"],
            user_email=data["user_email"],
            user_alias=data["user_alias"],
            sso_user_id=data["sso_user_id"],
            teams=data.get("teams", existing_user.teams),
            metadata=json.loads(data["metadata"]),
        )

    mock_prisma_client = mocker.MagicMock()
    mock_prisma_client.db.litellm_usertable.update = AsyncMock(side_effect=fake_update)
    mock_prisma_client.db.litellm_teamtable.find_many = AsyncMock(return_value=[])
    mocker.patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._get_prisma_client_or_raise_exception",
        AsyncMock(return_value=mock_prisma_client),
    )
    mocker.patch(
        "litellm.proxy.management_endpoints.scim.scim_v2._check_user_exists",
        AsyncMock(return_value=existing_user),
    )

    payload = SCIMUser(
        schemas=["urn:ietf:params:scim:schemas:core:2.0:User", SCIM_ENTERPRISE_USER_SCHEMA],
        userName=object_id,
        externalId=object_id,
        displayName="PUT Updated",
        name=SCIMUserName(givenName="Example", familyName="User", formatted="PUT Updated"),
        emails=[SCIMUserEmail(value="put@example.org", type="work", primary=True)],
        title="Principal Engineer",
        addresses=[SCIMAddress(type="work", country="GB")],
        enterprise_user=SCIMEnterpriseUser(organization="Example Org", department="Platform"),
    )

    result = await update_user(user_id=object_id, user=payload)

    assert result.userName == object_id
    assert result.externalId == object_id
    assert result.displayName == "PUT Updated"
    assert result.name is not None
    assert result.name.formatted == "PUT Updated"
    assert result.title == "Principal Engineer"
    assert result.addresses == [SCIMAddress(type="work", country="GB")]
    assert result.enterprise_user == SCIMEnterpriseUser(organization="Example Org", department="Platform")


@pytest.mark.asyncio
async def test_entra_user_round_trip_create_get_patch_and_filter(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
):
    object_id = "00000000-0000-4000-8000-000000000001"
    store: dict[str, LiteLLM_UserTable] = {}

    async def fake_new_user(*, data, user_api_key_dict):
        row = LiteLLM_UserTable(
            user_id=data.user_id,
            user_email=data.user_email,
            user_alias=data.user_alias,
            sso_user_id=data.sso_user_id,
            teams=list(data.teams or []),
            metadata=dict(data.metadata or {}),
        )
        store[row.user_id] = row
        return NewUserResponse(
            key="",
            user_id=row.user_id,
            user_email=row.user_email,
            user_alias=row.user_alias,
            teams=row.teams,
            metadata=row.metadata,
        )

    async def fake_find_unique(*, where):
        return store.get(where.get("user_id"))

    async def fake_find_many(*, where=None, skip=0, take=10, order=None):
        rows = list(store.values())
        if where and "OR" in where:
            targets = {c.get("user_email") or c.get("user_id") for c in where["OR"]}
            rows = [r for r in rows if r.user_email in targets or r.user_id in targets]
        return rows[skip : skip + take]

    async def fake_count(*, where=None):
        return len(await fake_find_many(where=where))

    async def fake_update(*, where, data):
        row = store[where["user_id"]]
        updated = LiteLLM_UserTable(
            user_id=row.user_id,
            user_email=data.get("user_email", row.user_email),
            user_alias=data.get("user_alias", row.user_alias),
            sso_user_id=data.get("sso_user_id", row.sso_user_id),
            teams=data.get("teams", row.teams),
            metadata=(
                json.loads(data["metadata"])
                if isinstance(data.get("metadata"), str)
                else data.get("metadata", row.metadata)
            ),
        )
        store[row.user_id] = updated
        return updated

    users = MagicMock()
    users.find_unique = AsyncMock(side_effect=fake_find_unique)
    users.find_first = AsyncMock(return_value=None)
    users.find_many = AsyncMock(side_effect=fake_find_many)
    users.count = AsyncMock(side_effect=fake_count)
    users.update = AsyncMock(side_effect=fake_update)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())
    monkeypatch.setattr(scim_v2_module, "new_user", AsyncMock(side_effect=fake_new_user))
    monkeypatch.setattr(scim_v2_module, "_get_scim_admin_group", AsyncMock(return_value=None))

    create_payload = {
        "schemas": [
            "urn:ietf:params:scim:schemas:core:2.0:User",
            SCIM_ENTERPRISE_USER_SCHEMA,
        ],
        "userName": object_id,
        "externalId": object_id,
        "displayName": "Example User",
        "name": {
            "givenName": "Example",
            "familyName": "User",
            "formatted": "Example User",
        },
        "emails": [{"value": "scim-test@example.org", "type": "work", "primary": True}],
        "title": "Example Role",
        "addresses": [{"type": "work", "country": "DE"}],
        "active": True,
        SCIM_ENTERPRISE_USER_SCHEMA: {
            "organization": "Example Organization",
            "department": "Example Department",
        },
    }

    async with proxy_scim_client as client:
        created_resp = await client.post("/scim/v2/Users", json=create_payload)
        assert created_resp.status_code == 201
        created_body = created_resp.json()
        assert created_body["id"] == object_id
        assert created_body["userName"] == object_id
        assert created_body["externalId"] == object_id
        assert created_body["displayName"] == "Example User"
        assert created_body["name"]["formatted"] == "Example User"
        assert created_body["title"] == "Example Role"
        assert created_body["addresses"] == [{"type": "work", "country": "DE"}]
        assert created_body[SCIM_ENTERPRISE_USER_SCHEMA]["organization"] == "Example Organization"
        assert created_body[SCIM_ENTERPRISE_USER_SCHEMA]["department"] == "Example Department"
        assert store[object_id].sso_user_id == object_id
        assert SCIM_ADDRESSES_METADATA_KEY in (store[object_id].metadata or {})

        get_resp = await client.get(f"/scim/v2/Users/{object_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["userName"] == object_id
        assert get_resp.json()["externalId"] == object_id
        assert get_resp.json()["title"] == "Example Role"
        assert get_resp.json()["addresses"] == [{"type": "work", "country": "DE"}]

        patch_payload = {
            "schemas": ["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
            "Operations": [
                {"op": "Replace", "path": "externalId", "value": object_id},
                {"op": "Replace", "path": "displayName", "value": "Example Updated"},
                {"op": "Replace", "path": "name.formatted", "value": "Example Updated"},
                {"op": "Replace", "path": "title", "value": "Updated Role"},
                {"op": "Replace", "path": 'addresses[type eq "work"].country', "value": "GB"},
            ],
        }
        patch_resp = await client.patch(f"/scim/v2/Users/{object_id}", json=patch_payload)
        assert patch_resp.status_code == 200

        after_patch_resp = await client.get(f"/scim/v2/Users/{object_id}")
        assert after_patch_resp.status_code == 200
        patched = after_patch_resp.json()
        assert patched["userName"] == object_id
        assert patched["externalId"] == object_id
        assert patched["displayName"] == "Example Updated"
        assert patched["name"]["formatted"] == "Example Updated"
        assert patched["title"] == "Updated Role"
        assert patched["addresses"] == [{"type": "work", "country": "GB"}]
        assert patched[SCIM_ENTERPRISE_USER_SCHEMA]["organization"] == "Example Organization"
        assert patched[SCIM_ENTERPRISE_USER_SCHEMA]["department"] == "Example Department"

        filter_resp = await client.get("/scim/v2/Users", params={"filter": f'userName eq "{object_id}"'})
        assert filter_resp.status_code == 200
        filter_body = filter_resp.json()
        assert filter_body["totalResults"] == 1
        assert filter_body["Resources"][0]["userName"] == object_id
        assert filter_body["Resources"][0]["title"] == "Updated Role"
        assert filter_body["Resources"][0]["addresses"] == [{"type": "work", "country": "GB"}]


@pytest.mark.asyncio
async def test_get_users_matches_renamed_scim_metadata_username(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
):
    object_id: Final = "00000000-0000-4000-8000-000000000099"
    renamed: Final = LiteLLM_UserTable(
        user_id=object_id,
        user_email="old-alias@example.org",
        user_alias="Renamed User",
        teams=[],
        metadata={"scim_metadata": {"userName": "renamed-user@example.org"}},
    )

    async def fake_find_many(*, where=None, skip=0, take=10, order=None):
        clauses = (where or {}).get("OR") or ()
        matched: list[LiteLLM_UserTable] = []
        for clause in clauses:
            if clause.get("user_email") == renamed.user_email or clause.get("user_id") == renamed.user_id:
                matched.append(renamed)
            in_ids = (clause.get("user_id") or {}).get("in") if isinstance(clause.get("user_id"), dict) else None
            if in_ids and renamed.user_id in in_ids and renamed not in matched:
                matched.append(renamed)
        return matched[skip : skip + take]

    async def fake_count(*, where=None):
        return len(await fake_find_many(where=where))

    users: Final = MagicMock()
    users.find_many = AsyncMock(side_effect=fake_find_many)
    users.count = AsyncMock(side_effect=fake_count)
    prisma_client: Final = _proxy_database(monkeypatch, users=users, teams=MagicMock())
    prisma_client.db.query_raw = AsyncMock(return_value=[{"user_id": object_id}])

    async with proxy_scim_client as client:
        response: Final = await client.get(
            "/scim/v2/Users",
            params={"filter": 'userName eq "renamed-user@example.org"'},
        )

    assert response.status_code == 200
    body: Final = response.json()
    assert body["totalResults"] == 1
    assert body["Resources"][0]["id"] == object_id
    assert body["Resources"][0]["userName"] == "renamed-user@example.org"
    prisma_client.db.query_raw.assert_awaited_once()
    assert prisma_client.db.query_raw.await_args.args[1] == "renamed-user@example.org"


@pytest.mark.asyncio
async def test_scim_user_write_logs_redact_addresses(
    proxy_scim_client: AsyncClient,
    proxy_admin_caller: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    object_id: Final = "00000000-0000-4000-8000-000000000101"
    existing: Final = LiteLLM_UserTable(
        user_id=object_id,
        user_email="addr@example.org",
        teams=[],
        metadata={},
    )
    users: Final = MagicMock()
    users.find_unique = AsyncMock(return_value=existing)
    users.find_first = AsyncMock(return_value=None)
    users.update = AsyncMock(return_value=existing)
    _proxy_database(monkeypatch, users=users, teams=MagicMock())
    monkeypatch.setattr(scim_v2_module, "new_user", AsyncMock(return_value=NewUserResponse(key="", user_id=object_id, user_email="addr@example.org", teams=[], metadata={})))
    monkeypatch.setattr(scim_v2_module, "_get_scim_admin_group", AsyncMock(return_value=None))

    secret_street: Final = "742 Evergreen Terrace Secret"
    secret_postal: Final = "99999-SECRET"

    with caplog.at_level("DEBUG"):
        async with proxy_scim_client as client:
            await client.post(
                "/scim/v2/Users",
                json={
                    "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                    "userName": "new-addr-user",
                    "emails": [{"value": "new-addr@example.org", "type": "work", "primary": True}],
                    "addresses": [{"type": "home", "streetAddress": secret_street, "postalCode": secret_postal}],
                },
            )
            await client.put(
                f"/scim/v2/Users/{object_id}",
                json={
                    "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                    "userName": object_id,
                    "emails": [{"value": "addr@example.org", "type": "work", "primary": True}],
                    "addresses": [{"type": "home", "streetAddress": secret_street, "postalCode": secret_postal}],
                },
            )
            await client.patch(
                f"/scim/v2/Users/{object_id}",
                json={
                    "schemas": ["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
                    "Operations": [
                        {
                            "op": "Replace",
                            "path": "addresses",
                            "value": [{"type": "home", "streetAddress": secret_street, "postalCode": secret_postal}],
                        }
                    ],
                },
            )

    assert secret_street not in caplog.text
    assert secret_postal not in caplog.text
