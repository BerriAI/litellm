import asyncio
import contextlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, TypeAlias
from litellm._uuid import uuid
from unittest import mock

from dotenv import load_dotenv
from fastapi import HTTPException, Request

from litellm.constants import PROXY_DB_LOOKUP_STALL_WINDOW_SECONDS
from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker

load_dotenv()


import pytest

import litellm
from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
    new_project,
    update_project,
    delete_project,
    project_info,
)
from litellm.proxy.management_helpers.model_quota_policy import ModelRoute, TeamDeployment, router_model_routes
from litellm.proxy.proxy_server import (
    LitellmUserRoles,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import ProxyLogging


from litellm.redis.stores.auth_cache import AuthObject
from litellm.proxy._types import (
    LiteLLM_ProjectTable,
    NewProjectRequest,
    UpdateProjectRequest,
    DeleteProjectRequest,
    UserAPIKeyAuth,
    LiteLLM_OrganizationMembershipTable,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    Member,
    ProxyException,
)
from litellm.proxy.management.teams.authz import TeamAccess
from litellm.proxy.management.users.service import PrismaOrgRoles
from tests._master_key import MASTER_KEY
from tests.unit.proxy.rust_auth_stores import install_rust_auth_stores

proxy_logging_obj = ProxyLogging(user_api_key_cache=UserApiKeyCache())


### VALIDATION TESTS ###


def test_check_team_project_limits_models_not_in_team():
    """
    Test that creating a project with models not in the team raises an error.
    """
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _check_team_project_limits,
    )
    from litellm.proxy._types import LiteLLM_TeamTable

    team = LiteLLM_TeamTable(
        team_id="test-team",
        models=["gpt-5.5", "gpt-5-mini"],
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5", "claude-3"],  # claude-3 not in team
    )

    with pytest.raises(Exception, match="not in team's allowed models\\. Team allowed models") as exc_info:
        _check_team_project_limits(team_object=team, data=data)

    assert "claude-3" in str(exc_info.value.detail)
    assert "not in team's allowed models" in str(exc_info.value.detail)


def test_check_team_project_limits_budget_exceeds_team():
    """
    Test that creating a project with budget > team budget raises an error.
    """
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _check_team_project_limits,
    )
    from litellm.proxy._types import LiteLLM_TeamTable

    team = LiteLLM_TeamTable(
        team_id="test-team",
        models=["gpt-5.5"],
        max_budget=100.0,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5"],
        max_budget=150.0,  # exceeds team's 100.0
    )

    with pytest.raises(Exception, match="Project max_budget") as exc_info:
        _check_team_project_limits(team_object=team, data=data)

    assert "exceeds team's max_budget" in str(exc_info.value.detail)


def test_check_team_project_limits_valid_subset():
    """
    Test that a valid project (models subset, budget within limit) passes.
    """
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _check_team_project_limits,
    )
    from litellm.proxy._types import LiteLLM_TeamTable

    team = LiteLLM_TeamTable(
        team_id="test-team",
        models=["gpt-5.5", "gpt-5-mini", "claude-3"],
        max_budget=1000.0,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5", "gpt-5-mini"],
        max_budget=500.0,
    )

    # Should not raise
    _check_team_project_limits(team_object=team, data=data)


def test_check_team_project_limits_all_proxy_models():
    """
    Test that team with 'all-proxy-models' allows any project models.
    """
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _check_team_project_limits,
    )
    from litellm.proxy._types import LiteLLM_TeamTable

    team = LiteLLM_TeamTable(
        team_id="test-team",
        models=["all-proxy-models"],
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5", "claude-3", "anything-goes"],
    )

    # Should not raise - team allows all models
    _check_team_project_limits(team_object=team, data=data)


def test_check_team_project_limits_tpm_exceeds_team():
    """
    Test that project tpm_limit exceeding team tpm_limit raises an error.
    """
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _check_team_project_limits,
    )
    from litellm.proxy._types import LiteLLM_TeamTable

    team = LiteLLM_TeamTable(
        team_id="test-team",
        models=["gpt-5.5"],
        tpm_limit=10000,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5"],
        tpm_limit=20000,  # exceeds team's 10000
    )

    with pytest.raises(Exception, match="Project tpm_limit") as exc_info:
        _check_team_project_limits(team_object=team, data=data)

    assert "exceeds team's tpm_limit" in str(exc_info.value.detail)


def test_check_team_project_limits_negative_budget():
    """
    Test that negative budget values raise an error.
    """
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _check_team_project_limits,
    )
    from litellm.proxy._types import LiteLLM_TeamTable

    team = LiteLLM_TeamTable(
        team_id="test-team",
        models=["gpt-5.5"],
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5"],
        max_budget=-10.0,
    )

    with pytest.raises(Exception, match="max_budget cannot be negative\\. Received") as exc_info:
        _check_team_project_limits(team_object=team, data=data)

    assert "cannot be negative" in str(exc_info.value.detail)


def test_check_team_project_limits_soft_budget_gte_max():
    """
    Test that soft_budget >= max_budget raises an error.
    """
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _check_team_project_limits,
    )
    from litellm.proxy._types import LiteLLM_TeamTable

    team = LiteLLM_TeamTable(
        team_id="test-team",
        models=["gpt-5.5"],
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5"],
        max_budget=100.0,
        soft_budget=100.0,  # equal to max, should fail
    )

    with pytest.raises(Exception, match="must be strictly lower than max_budget") as exc_info:
        _check_team_project_limits(team_object=team, data=data)

    assert "must be strictly lower" in str(exc_info.value.detail)


def test_premium_user_gate():
    """
    Test that project endpoints require premium_user=True.
    """

    # This test just validates the premium_user check exists
    # The actual endpoint test would need prisma, but we can verify
    # the import path works
    setattr(litellm.proxy.proxy_server, "premium_user", False)

    # Verify that CommonProxyErrors.not_premium_user exists
    from litellm.proxy._types import CommonProxyErrors

    assert hasattr(CommonProxyErrors, "not_premium_user")

    # Reset
    setattr(litellm.proxy.proxy_server, "premium_user", True)


def test_project_model_access_denied_error_type():
    """
    Test that ProxyErrorTypes.project_model_access_denied exists.
    """
    from litellm.proxy._types import ProxyErrorTypes

    assert hasattr(ProxyErrorTypes, "project_model_access_denied")
    assert ProxyErrorTypes.project_model_access_denied.value == "project_model_access_denied"

    # Test the classmethod resolves correctly
    result = ProxyErrorTypes.get_model_access_error_type_for_object("project")
    assert result == ProxyErrorTypes.project_model_access_denied


def test_project_cached_obj_has_last_refreshed_at():
    """
    Test that LiteLLM_ProjectTableCachedObj has last_refreshed_at field
    matching LiteLLM_TeamTableCachedObj pattern.
    """
    from litellm.proxy._types import (
        LiteLLM_ProjectTableCachedObj,
        LiteLLM_ProjectTable,
    )

    # Verify inheritance
    assert issubclass(LiteLLM_ProjectTableCachedObj, LiteLLM_ProjectTable)

    # Verify last_refreshed_at field exists and defaults to None
    obj = LiteLLM_ProjectTableCachedObj(
        project_id="test",
        created_by="admin",
        updated_by="admin",
    )
    assert obj.last_refreshed_at is None

    # Verify it can be set
    obj.last_refreshed_at = 1234567890.0
    assert obj.last_refreshed_at == 1234567890.0


@pytest.mark.asyncio
async def test_project_max_budget_check_fires_alert():
    """
    Test that _project_max_budget_check fires a budget alert
    when project exceeds its max budget (matches _team_max_budget_check pattern).
    """
    from litellm.proxy.auth.auth_checks import _project_max_budget_check
    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_ProjectTableCachedObj,
    )

    project = LiteLLM_ProjectTableCachedObj(
        project_id="test-project",
        spend=150.0,
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=100.0),
    )

    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="user-1",
        team_id="team-1",
    )

    mock_proxy_logging = mock.AsyncMock(spec=ProxyLogging)
    mock_proxy_logging.budget_alerts = mock.AsyncMock()

    with pytest.raises(litellm.BudgetExceededError) as exc_info:
        await _project_max_budget_check(
            project_object=project,
            valid_token=valid_token,
            proxy_logging_obj=mock_proxy_logging,
        )

    assert "Project=test-project" in str(exc_info.value)
    assert "150.0" in str(exc_info.value)


@pytest.mark.asyncio
async def test_project_soft_budget_check():
    """
    Test that _project_soft_budget_check triggers alert when soft budget is exceeded.
    """
    from litellm.proxy.auth.auth_checks import _project_soft_budget_check
    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_ProjectTableCachedObj,
    )

    project = LiteLLM_ProjectTableCachedObj(
        project_id="test-project",
        spend=80.0,
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(soft_budget=75.0),
    )

    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="user-1",
        team_id="team-1",
    )

    mock_proxy_logging = mock.AsyncMock(spec=ProxyLogging)
    mock_proxy_logging.budget_alerts = mock.AsyncMock()

    # Should not raise (soft budget only alerts, doesn't block)
    await _project_soft_budget_check(
        project_object=project,
        valid_token=valid_token,
        proxy_logging_obj=mock_proxy_logging,
    )


@pytest.mark.asyncio
async def test_project_soft_budget_check_no_alert_under_budget():
    """
    Test that _project_soft_budget_check does NOT trigger alert when under soft budget.
    """
    from litellm.proxy.auth.auth_checks import _project_soft_budget_check
    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_ProjectTableCachedObj,
    )

    project = LiteLLM_ProjectTableCachedObj(
        project_id="test-project",
        spend=50.0,
        created_by="admin",
        updated_by="admin",
        litellm_budget_table=LiteLLM_BudgetTable(soft_budget=75.0),
    )

    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="user-1",
        team_id="team-1",
    )

    mock_proxy_logging = mock.AsyncMock(spec=ProxyLogging)
    mock_proxy_logging.budget_alerts = mock.AsyncMock()

    # Should not raise and should not alert
    await _project_soft_budget_check(
        project_object=project,
        valid_token=valid_token,
        proxy_logging_obj=mock_proxy_logging,
    )


def test_litellm_entity_type_has_project():
    """
    Test that Litellm_EntityType has PROJECT member for budget alerts.
    """
    from litellm.proxy._types import Litellm_EntityType

    assert hasattr(Litellm_EntityType, "PROJECT")
    assert Litellm_EntityType.PROJECT.value == "project"


@pytest.mark.asyncio
async def test_list_projects_returns_timestamps():
    """
    Test that /project/list returns created_at and updated_at for each project.
    """
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock, MagicMock, patch

    from litellm_enterprise.proxy.management_endpoints.project_endpoints import list_projects
    from litellm.proxy._types import LiteLLM_ProjectTable

    now = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)

    # Build a fake DB row that includes created_at and updated_at
    fake_project = MagicMock()
    fake_project.model_dump.return_value = {
        "project_id": "proj-1",
        "project_alias": "test-project",
        "team_id": "team-1",
        "created_by": "admin",
        "updated_by": "admin",
        "created_at": now,
        "updated_at": now,
        "models": [],
        "spend": 0.0,
        "blocked": False,
        "budget_id": None,
        "description": None,
        "metadata": None,
        "model_spend": None,
        "model_rpm_limit": None,
        "model_tpm_limit": None,
        "object_permission_id": None,
        "litellm_budget_table": None,
        "object_permission": None,
    }
    # Make the fake row behave like a Pydantic model for FastAPI serialization
    fake_project.project_id = "proj-1"
    fake_project.created_at = now
    fake_project.updated_at = now

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_projecttable.find_many = AsyncMock(return_value=[fake_project])

    with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
        response = await list_projects(
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN,
                api_key=MASTER_KEY,
                user_id="1234",
            ),
        )

    assert len(response) == 1
    project = response[0]
    assert project.created_at == now
    assert project.updated_at == now


def test_litellm_project_table_has_timestamp_fields():
    """
    Test that LiteLLM_ProjectTable model includes created_at and updated_at fields,
    so the /project/list response_model exposes them.
    """
    from litellm.proxy._types import LiteLLM_ProjectTable

    fields = LiteLLM_ProjectTable.model_fields
    assert "created_at" in fields, "LiteLLM_ProjectTable must have created_at field"
    assert "updated_at" in fields, "LiteLLM_ProjectTable must have updated_at field"


@pytest.mark.asyncio
async def test_update_project_invalidates_cached_project_object(monkeypatch):
    """
    LIT-3803 regression: auth reads projects cache-first with no freshness check,
    so /project/update must evict the cached project. Before the fix, a project
    cached with models=[] kept bypassing the new allowlist until the TTL expired.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.auth.auth_checks import get_project_object
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    project_id = f"project-{uuid.uuid4()}"
    cache = UserApiKeyCache()

    stores = install_rust_auth_stores(monkeypatch)
    stores.project.seed(project_id, LiteLLM_ProjectTable(project_id=project_id, team_id=None, models=[]))

    mock_prisma = MagicMock()
    mock_prisma.jsonify_object = lambda data: data

    seeded = await get_project_object(project_id=project_id, prisma_client=mock_prisma, user_api_key_cache=cache)
    assert seeded is not None and seeded.models == []

    updated_models = ["gemini-2.5-flash-image", "gemini-3.1-flash-lite-preview"]
    existing_row = MagicMock(team_id=None, budget_id=None, object_permission_id=None)
    updated_row = MagicMock()
    updated_row.model_dump = lambda: {
        "project_id": project_id,
        "team_id": None,
        "models": updated_models,
    }

    mock_prisma.db.litellm_projecttable.find_unique = AsyncMock(return_value=existing_row)
    mock_prisma.db.litellm_projecttable.update = AsyncMock(return_value=updated_row)

    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", mock_prisma)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", cache)

    await update_project(
        data=UpdateProjectRequest(project_id=project_id, models=updated_models),
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN,
            api_key=MASTER_KEY,
            user_id="1234",
        ),
    )

    stores.project.seed(project_id, LiteLLM_ProjectTable(project_id=project_id, team_id=None, models=updated_models))
    refreshed = await get_project_object(project_id=project_id, prisma_client=mock_prisma, user_api_key_cache=cache)
    assert refreshed is not None
    assert refreshed.models == updated_models


@pytest.mark.asyncio
async def test_delete_project_invalidates_cached_project_object(monkeypatch):
    """
    LIT-3803 regression: /project/delete must evict the cached project so auth
    stops enforcing (or trusting) a project that no longer exists.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.auth.auth_checks import get_project_object
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    project_id = f"project-{uuid.uuid4()}"
    cache = UserApiKeyCache()

    stores = install_rust_auth_stores(monkeypatch)
    stores.project.seed(project_id, LiteLLM_ProjectTable(project_id=project_id, team_id=None, models=["gpt-5.5"]))
    row = MagicMock()
    row.model_dump = lambda: {"project_id": project_id, "team_id": None, "models": ["gpt-5.5"]}

    mock_prisma = MagicMock()
    mock_prisma.db.litellm_projecttable.find_unique = AsyncMock(return_value=row)

    seeded = await get_project_object(project_id=project_id, prisma_client=mock_prisma, user_api_key_cache=cache)
    assert seeded is not None

    mock_prisma.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_projecttable.delete = AsyncMock(return_value=row)

    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", mock_prisma)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", cache)

    await delete_project(
        data=DeleteProjectRequest(project_ids=[project_id]),
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN,
            api_key=MASTER_KEY,
            user_id="1234",
        ),
    )

    stores.project.reader.pop(project_id)
    stores.project.writer.pop(project_id)
    assert await get_project_object(project_id=project_id, prisma_client=mock_prisma, user_api_key_cache=cache) is None


@pytest.mark.asyncio
async def test_update_project_succeeds_when_cache_eviction_fails(monkeypatch):
    """
    The DB write has already committed when eviction runs, so a cache backend
    error must not turn a successful update into a 500; the stale entry is
    bounded by the TTL instead.
    """
    from unittest.mock import AsyncMock, MagicMock

    project_id = f"project-{uuid.uuid4()}"
    failing_cache = MagicMock()
    failing_cache.async_delete_cache = AsyncMock(side_effect=ConnectionError("redis down"))

    existing_row = MagicMock(team_id=None, budget_id=None, object_permission_id=None)
    updated_row = MagicMock()

    mock_prisma = MagicMock()
    mock_prisma.jsonify_object = lambda data: data
    mock_prisma.db.litellm_projecttable.find_unique = AsyncMock(return_value=existing_row)
    mock_prisma.db.litellm_projecttable.update = AsyncMock(return_value=updated_row)

    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", mock_prisma)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", failing_cache)

    response = await update_project(
        data=UpdateProjectRequest(project_id=project_id, models=["gpt-oss-120b"]),
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN,
            api_key=MASTER_KEY,
            user_id="1234",
        ),
    )

    assert response is updated_row
    assert failing_cache.async_delete_cache.await_args_list == [
        mock.call(key=f"project_id:{project_id}"),
        mock.call(key=f'customer_app:["project", "{project_id}"]'),
    ]


@pytest.mark.asyncio
async def test_project_eviction_publishes_cross_worker_invalidation(monkeypatch):
    """
    Single-worker eviction only fixes the handling worker; the broadcast is what
    lets every other worker drop its in-memory copy instead of serving the stale
    project until the TTL expires.
    """
    from unittest.mock import AsyncMock, patch

    from litellm.proxy.auth.auth_checks import delete_cached_project_object
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    project_id = f"project-{uuid.uuid4()}"
    with patch(
        "litellm.proxy.common_utils.cache_invalidation_pubsub.publish_cache_invalidation",
        new=AsyncMock(),
    ) as mock_publish:
        await delete_cached_project_object(project_id=project_id, user_api_key_cache=UserApiKeyCache())

    assert mock_publish.await_args_list == [
        mock.call(cache_key=AuthObject.project(project_id).key),
        mock.call(cache_key=AuthObject.customer_app("project", project_id).key),
    ]


def test_enforce_project_model_quota_missing_both_raises():
    """A model added to a project without rpm/tpm is rejected."""
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )

    data = NewProjectRequest(team_id="test-team", models=["gpt-5.5"])
    with pytest.raises(HTTPException) as exc_info:
        _raise_on_missing_project_model_quota(data)
    assert "gpt-5.5" in str(exc_info.value.detail)
    assert "rpm/tpm quota" in str(exc_info.value.detail)


def test_enforce_project_model_quota_missing_tpm_raises():
    """A model with rpm but no tpm is rejected."""
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5"],
        model_rpm_limit={"gpt-5.5": 100},
    )
    with pytest.raises(HTTPException):
        _raise_on_missing_project_model_quota(data)


def test_enforce_project_model_quota_all_present_passes():
    """A model with both rpm and tpm set passes."""
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5"],
        model_rpm_limit={"gpt-5.5": 100},
        model_tpm_limit={"gpt-5.5": 1000},
    )
    assert _raise_on_missing_project_model_quota(data) is None


def test_enforce_project_model_quota_no_models_passes():
    """A project with no models has nothing to enforce."""
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )

    data = NewProjectRequest(team_id="test-team")
    assert _raise_on_missing_project_model_quota(data) is None


def test_enforce_project_model_quota_zero_rejected():
    """A zero quota is non-positive -> rejected (downstream treats it as exhausted)."""
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5"],
        model_rpm_limit={"gpt-5.5": 0},
        model_tpm_limit={"gpt-5.5": 1000},
    )
    with pytest.raises(HTTPException):
        _raise_on_missing_project_model_quota(data)


def test_enforce_project_model_quota_negative_rejected():
    """A negative quota is non-positive -> rejected."""
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["gpt-5.5"],
        model_rpm_limit={"gpt-5.5": 100},
        model_tpm_limit={"gpt-5.5": -1},
    )
    with pytest.raises(HTTPException):
        _raise_on_missing_project_model_quota(data)


def test_update_quota_adds_model_without_quota_rejected():
    """Adding a model via /project/update without quota is rejected (the bypass)."""
    import types

    from litellm.proxy._types import UpdateProjectRequest
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota_on_update,
    )

    existing = types.SimpleNamespace(models=[], metadata={})
    data = UpdateProjectRequest(project_id="p", models=["gpt-5.5"])  # adds model, no quota
    with pytest.raises(HTTPException):
        _raise_on_missing_project_model_quota_on_update(data, existing)


def test_update_quota_adds_model_with_quota_passes():
    """Adding a model with a positive quota via update passes."""
    import types

    from litellm.proxy._types import UpdateProjectRequest
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota_on_update,
    )

    existing = types.SimpleNamespace(models=[], metadata={})
    data = UpdateProjectRequest(
        project_id="p",
        models=["gpt-5.5"],
        model_rpm_limit={"gpt-5.5": 100},
        model_tpm_limit={"gpt-5.5": 1000},
    )
    assert _raise_on_missing_project_model_quota_on_update(data, existing) is None


def test_update_quota_partial_update_keeps_existing_valid_passes():
    """A partial update that doesn't touch models/quota keeps existing valid quota -> passes."""
    import types

    from litellm.proxy._types import UpdateProjectRequest
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota_on_update,
    )

    existing = types.SimpleNamespace(
        models=["gpt-5.5"],
        metadata={"model_rpm_limit": {"gpt-5.5": 100}, "model_tpm_limit": {"gpt-5.5": 1000}},
    )
    data = UpdateProjectRequest(project_id="p", description="unrelated change")
    assert _raise_on_missing_project_model_quota_on_update(data, existing) is None


def test_update_quota_existing_quotaless_model_rejected():
    """A project already holding a quota-less model is rejected on any update (fail-closed)."""
    import types

    from litellm.proxy._types import UpdateProjectRequest
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota_on_update,
    )

    existing = types.SimpleNamespace(models=["gpt-5.5"], metadata={})
    data = UpdateProjectRequest(project_id="p", description="unrelated change")
    with pytest.raises(HTTPException):
        _raise_on_missing_project_model_quota_on_update(data, existing)


def _enforced_new_project_mocks(
    monkeypatch: pytest.MonkeyPatch, team_models: list[str], llm_router: object, quota_setting: object = True
) -> None:
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm_enterprise.proxy.management_endpoints import project_endpoints as pe

    team = LiteLLM_TeamTable(team_id="test-team", models=team_models)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", mock.MagicMock())
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", llm_router)
    monkeypatch.setattr(litellm.proxy.proxy_server, "general_settings", {"enforce_project_model_quota": quota_setting})
    monkeypatch.setattr(pe, "_validate_team_exists", mock.AsyncMock(return_value=team))
    monkeypatch.setattr(pe, "_check_user_permission_for_project", mock.AsyncMock(return_value=True))


async def _run_new_project(data: NewProjectRequest) -> None:
    await new_project(
        data=data,
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key=MASTER_KEY, user_id="1234"),
    )


@pytest.mark.asyncio
async def test_new_project_flag_on_missing_rpm_tpm_returns_400(monkeypatch):
    """End-to-end: with the flag on, POST /project/new rejects a model added without rpm/tpm."""
    _enforced_new_project_mocks(monkeypatch, team_models=["gpt-5.5"], llm_router=None)

    with pytest.raises(ProxyException, match="rpm/tpm quota") as exc_info:
        await _run_new_project(NewProjectRequest(team_id="test-team", models=["gpt-5.5"]))

    # new_project re-wraps the HTTPException, so assert on the string form.
    assert "rpm/tpm quota" in str(exc_info.value)


def _answer_budget_queries(
    mock_prisma: mock.MagicMock, project_row: mock.MagicMock, *, named_outside_relations: bool
) -> None:
    async def query_raw(query: str, *_: str) -> list[dict[str, object]]:
        if "FOR UPDATE" in query:
            return [{"budget_id": project_row.budget_id}]
        return [{"referenced": named_outside_relations}]

    mock_prisma.db.query_raw = query_raw


def _project_update_mocks(monkeypatch, stored_metadata: dict, team_id: str | None = None) -> mock.MagicMock:
    existing_row = mock.MagicMock(team_id=team_id, budget_id=None, object_permission_id=None, metadata=stored_metadata)
    mock_prisma = mock.MagicMock()
    mock_prisma.jsonify_object = lambda data: data
    mock_prisma.db.litellm_projecttable.find_unique = mock.AsyncMock(return_value=existing_row)
    mock_prisma.db.litellm_projecttable.update = mock.AsyncMock(return_value=mock.MagicMock())
    mock_prisma.db.litellm_budgettable.count = mock.AsyncMock(return_value=1)
    _answer_budget_queries(mock_prisma, existing_row, named_outside_relations=False)
    mock_prisma.tx.return_value.__aenter__ = mock.AsyncMock(return_value=mock_prisma.db)
    mock_prisma.tx.return_value.__aexit__ = mock.AsyncMock(return_value=None)
    mock_prisma.writer_db = mock.MagicMock()
    mock_prisma.writer_db.litellm_projecttable.find_unique = mock.AsyncMock(
        return_value={"project_id": "project-update-test", "team_id": team_id}
    )
    mock_prisma.writer_db.litellm_verificationtoken.count = mock.AsyncMock(return_value=0)

    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", mock_prisma)
    monkeypatch.setattr(litellm.proxy.proxy_server, "user_api_key_cache", UserApiKeyCache())
    return mock_prisma


async def _run_project_update(project_id: str, **fields) -> None:
    await update_project(
        data=UpdateProjectRequest(project_id=project_id, **fields),
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN,
            api_key=MASTER_KEY,
            user_id="1234",
        ),
    )


def _written_project_data(mock_prisma: mock.MagicMock) -> dict:
    return mock_prisma.db.litellm_projecttable.update.await_args.kwargs["data"]


@pytest.mark.asyncio
async def test_update_project_object_permission_validation_precedes_budget_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id: Final = "project-object-permission-validation"
    mock_prisma: Final = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.budget_id = "budget-project"
    budget_table: Final = mock.MagicMock()
    budget_table.update = mock.AsyncMock()
    mock_prisma.db.litellm_budgettable = budget_table

    def jsonify_object_permission_as_string(payload: dict[str, object]) -> dict[str, object]:
        return {**payload, "object_permission": '{"vector_stores": ["replacement-store"]}'}

    mock_prisma.jsonify_object = jsonify_object_permission_as_string

    with pytest.raises(ProxyException) as error:
        await _run_project_update(
            project_id,
            max_budget=50,
            object_permission={"vector_stores": ["replacement-store"]},
        )

    assert error.value.code == "500"
    assert "Input should be a valid dictionary" in error.value.message
    assert "input_type=str" in error.value.message
    budget_table.update.assert_not_awaited()
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_project_rejects_move_when_attached_teamless_key_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id: Final = "project-teamless-key"
    destination_team_id: Final = "team-b"
    mock_prisma: Final = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.team_id = "team-a"
    mock_prisma.db.litellm_projecttable.find_unique.return_value.budget_id = "budget-project"
    budget_table: Final = mock.MagicMock()
    budget_table.update = mock.AsyncMock()
    mock_prisma.db.litellm_budgettable = budget_table
    mock_prisma.db.litellm_teamtable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_TeamTable(team_id=destination_team_id)
    )
    mock_prisma.db.litellm_verificationtoken.count = mock.AsyncMock(return_value=0)
    mock_prisma.writer_db = mock.MagicMock()
    mock_prisma.writer_db.litellm_projecttable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_ProjectTable(project_id=project_id, team_id="team-a")
    )

    async def count_teamless_keys(*, where: Mapping[str, object]) -> int:
        conditions: Final = where.get("OR")
        return int(isinstance(conditions, list) and {"team_id": None} in conditions)

    mock_prisma.writer_db.litellm_verificationtoken.count = mock.AsyncMock(side_effect=count_teamless_keys)

    with pytest.raises(ProxyException) as error:
        await _run_project_update(
            project_id,
            team_id=destination_team_id,
            max_budget=50,
        )

    expected_detail: Final = {
        "error": (
            f"Project {project_id} has 1 key(s) that do not belong to team {destination_team_id}. "
            "Detach or delete them before moving the project."
        )
    }
    assert error.value.code == "400"
    assert expected_detail["error"] in error.value.message
    mock_prisma.writer_db.litellm_verificationtoken.count.assert_awaited_once()
    mock_prisma.db.litellm_verificationtoken.count.assert_not_awaited()
    budget_table.update.assert_not_awaited()
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_project_rejects_move_when_writer_team_differs_from_stale_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id: Final = "project-replica-lag"
    destination_team_id: Final = "team-a"
    mock_prisma: Final = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.team_id = destination_team_id
    mock_prisma.db.litellm_teamtable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_TeamTable(team_id=destination_team_id)
    )
    mock_prisma.db.litellm_verificationtoken.count = mock.AsyncMock(return_value=0)
    mock_prisma.writer_db.litellm_projecttable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_ProjectTable(project_id=project_id, team_id="team-b")
    )
    mock_prisma.writer_db.litellm_verificationtoken.count = mock.AsyncMock(return_value=1)

    with pytest.raises(ProxyException) as error:
        await _run_project_update(project_id, team_id=destination_team_id)

    assert error.value.code == "400"
    assert (
        f"Project {project_id} has 1 key(s) that do not belong to team {destination_team_id}. "
        "Detach or delete them before moving the project."
    ) in error.value.message
    mock_prisma.writer_db.litellm_projecttable.find_unique.assert_awaited_once()
    mock_prisma.writer_db.litellm_verificationtoken.count.assert_awaited_once()
    mock_prisma.db.litellm_verificationtoken.count.assert_not_awaited()
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_project_slow_writer_ownership_reads_do_not_stall_db_tracker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id: Final = "project-slow-writer"
    source_team_id: Final = "team-source"
    destination_team_id: Final = "team-destination"
    mock_prisma: Final = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.team_id = source_team_id
    mock_prisma.db.litellm_teamtable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_TeamTable(team_id=destination_team_id, models=[])
    )

    async def slow_project_lookup(*, where: Mapping[str, object]) -> LiteLLM_ProjectTable:
        assert where == {"project_id": project_id}
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return LiteLLM_ProjectTable(project_id=project_id, team_id=source_team_id)

    async def slow_key_count(*, where: Mapping[str, object]) -> int:
        assert where == {
            "project_id": project_id,
            "OR": [{"team_id": {"not": destination_team_id}}, {"team_id": None}],
        }
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        return 0

    mock_prisma.writer_db.litellm_projecttable.find_unique = mock.AsyncMock(side_effect=slow_project_lookup)
    mock_prisma.writer_db.litellm_verificationtoken.count = mock.AsyncMock(side_effect=slow_key_count)
    monkeypatch.setattr("litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.0)

    db_lookup_stall_tracker.clear()
    try:
        await _run_project_update(project_id, team_id=destination_team_id)
        assert mock_prisma.writer_db.litellm_projecttable.find_unique.await_count == 1
        assert mock_prisma.writer_db.litellm_verificationtoken.count.await_count == 1
        mock_prisma.db.litellm_projecttable.update.assert_awaited_once()
        assert db_lookup_stall_tracker.stalled_within(PROXY_DB_LOOKUP_STALL_WINDOW_SECONDS) is False
    finally:
        db_lookup_stall_tracker.clear()


@pytest.mark.asyncio
async def test_update_project_team_limit_error_precedes_mismatched_key_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id: Final = "project-team-limit-precedence"
    source_team_id: Final = "team-source"
    destination_team_id: Final = "team-destination"
    mock_prisma: Final = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.team_id = source_team_id
    mock_prisma.db.litellm_teamtable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_TeamTable(
            team_id=destination_team_id,
            models=["allowed-model"],
        )
    )
    mock_prisma.writer_db.litellm_projecttable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_ProjectTable(project_id=project_id, team_id=source_team_id)
    )
    mock_prisma.writer_db.litellm_verificationtoken.count = mock.AsyncMock(return_value=1)

    with pytest.raises(ProxyException, match="not in team's allowed models") as error:
        await _run_project_update(project_id, team_id=destination_team_id, models=["disallowed-model"])

    assert error.value.code == "400"
    mock_prisma.writer_db.litellm_verificationtoken.count.assert_not_awaited()
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_project_allows_move_when_no_attached_keys_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    project_id: Final = "project-without-keys"
    destination_team_id: Final = "team-b"
    mock_prisma: Final = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.team_id = "team-a"
    mock_prisma.db.litellm_teamtable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_TeamTable(team_id=destination_team_id)
    )
    mock_prisma.db.litellm_verificationtoken.count = mock.AsyncMock(return_value=0)
    mock_prisma.writer_db.litellm_projecttable.find_unique = mock.AsyncMock(
        return_value=LiteLLM_ProjectTable(project_id=project_id, team_id="team-a")
    )

    await _run_project_update(project_id, team_id=destination_team_id)

    mock_prisma.writer_db.litellm_verificationtoken.count.assert_awaited_once()
    mock_prisma.db.litellm_verificationtoken.count.assert_not_awaited()
    mock_prisma.db.litellm_projecttable.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_project_clears_model_itpm_limit_sent_as_an_empty_map(monkeypatch):
    """
    LIT-4693 regression: an omitted key means "leave this alone", so the only way to drop a
    per-model input/output TPM quota is to send it as an explicitly empty map. The written
    metadata must stop carrying the quota, otherwise the proxy keeps enforcing a limit the
    operator has already removed in the UI.
    """
    project_id = f"project-{uuid.uuid4()}"
    mock_prisma = _project_update_mocks(
        monkeypatch,
        {"owner": "platform", "model_itpm_limit": {"gpt-4": 60}, "model_otpm_limit": {"gpt-4": 40}},
    )

    await _run_project_update(project_id, model_itpm_limit={}, model_otpm_limit={})

    written_metadata = _written_project_data(mock_prisma)["metadata"]
    assert written_metadata["model_itpm_limit"] == {}
    assert written_metadata["model_otpm_limit"] == {}


@pytest.mark.asyncio
async def test_update_project_leaves_metadata_untouched_when_no_limit_is_sent(monkeypatch):
    """
    The other half of the same contract: an update that says nothing about the limits must not
    write metadata at all. That is what makes a dropped key silently preserve the old quota, so
    the UI has to send the empty map instead of omitting it.
    """
    project_id = f"project-{uuid.uuid4()}"
    mock_prisma = _project_update_mocks(monkeypatch, {"model_itpm_limit": {"gpt-4": 60}})

    await _run_project_update(project_id, description="renamed only")

    assert "metadata" not in _written_project_data(mock_prisma)


@pytest.mark.asyncio
async def test_update_project_clears_only_the_explicit_budget_cap(monkeypatch):
    mock_prisma = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.budget_id = "budget-clear-test"
    mock_prisma.db.litellm_budgettable.update = mock.AsyncMock()

    await _run_project_update("project-clear-test", max_budget=None)

    mock_prisma.db.litellm_budgettable.update.assert_awaited_once_with(
        where={"budget_id": "budget-clear-test"},
        data={"max_budget": None, "updated_by": "1234"},
    )
    assert "max_budget" not in _written_project_data(mock_prisma)


def _shared_budget_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    other_holders: bool,
    named_outside_relations: bool,
    budget_limits: Sequence[Mapping[str, object]] | None = None,
) -> mock.MagicMock:
    mock_prisma = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.budget_id = "budget-tier"
    mock_prisma.db.litellm_budgettable.count = mock.AsyncMock(return_value=0 if other_holders else 1)
    _answer_budget_queries(
        mock_prisma,
        mock_prisma.db.litellm_projecttable.find_unique.return_value,
        named_outside_relations=named_outside_relations,
    )
    mock_prisma.db.litellm_budgettable.find_unique = mock.AsyncMock(
        return_value={
            "budget_id": "budget-tier",
            "name": "tier",
            "max_budget": 50.0,
            "soft_budget": None,
            "rpm_limit": 40,
            "budget_duration": "30d",
            "model_max_budget": {"gpt-5.5": {"max_budget": 5.0, "budget_duration": "1d"}},
            "budget_reset_count": 3,
            "budget_limits": budget_limits,
            "created_by": "tier-author",
            "updated_by": "tier-author",
            "projects": None,
        }
    )
    mock_prisma.db.litellm_budgettable.update = mock.AsyncMock()
    mock_prisma.db.litellm_budgettable.create = mock.AsyncMock(return_value=mock.MagicMock(budget_id="budget-own"))
    return mock_prisma


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("other_holders", "named_outside_relations"),
    [(True, False), (False, True)],
    ids=["held by another row", "named by a default, catalog, or template"],
)
async def test_update_project_copies_a_budget_row_that_something_else_uses(
    monkeypatch: pytest.MonkeyPatch, other_holders: bool, named_outside_relations: bool
) -> None:
    mock_prisma = _shared_budget_mocks(
        monkeypatch, other_holders=other_holders, named_outside_relations=named_outside_relations
    )

    await _run_project_update("project-shared-budget", max_budget=9)

    mock_prisma.db.litellm_budgettable.update.assert_not_awaited()
    mock_prisma.db.litellm_budgettable.create.assert_awaited_once_with(
        data={
            "max_budget": 9.0,
            "rpm_limit": 40,
            "budget_duration": "30d",
            "model_max_budget": {"gpt-5.5": {"max_budget": 5.0, "budget_duration": "1d"}},
            "created_by": "1234",
            "updated_by": "1234",
        }
    )
    assert _written_project_data(mock_prisma)["budget_id"] == "budget-own"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_limits",
    [[], [{"budget_duration": "1d", "max_budget": 5.0, "reset_at": "2026-01-02T00:00:00+00:00"}]],
    ids=["no windows", "one window"],
)
async def test_update_project_copies_a_shared_budget_row_whose_budget_limits_is_a_list(
    monkeypatch: pytest.MonkeyPatch, stored_limits: Sequence[Mapping[str, object]]
) -> None:
    from prisma import Json

    mock_prisma: Final = _shared_budget_mocks(
        monkeypatch, other_holders=True, named_outside_relations=False, budget_limits=stored_limits
    )

    await _run_project_update("project-shared-budget", max_budget=9)

    written: Final = mock_prisma.db.litellm_budgettable.create.await_args.kwargs["data"]["budget_limits"]
    assert isinstance(written, Json)
    assert written.data == stored_limits
    assert _written_project_data(mock_prisma)["budget_id"] == "budget-own"


@pytest.mark.asyncio
async def test_update_project_keeps_the_shared_budget_row_when_the_edit_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_prisma = _shared_budget_mocks(monkeypatch, other_holders=True, named_outside_relations=False)

    await _run_project_update("project-shared-budget", max_budget=50, rpm_limit=40)

    mock_prisma.db.litellm_budgettable.update.assert_not_awaited()
    mock_prisma.db.litellm_budgettable.create.assert_not_awaited()
    assert "budget_id" not in _written_project_data(mock_prisma)


@pytest.mark.parametrize("entry", ["all-proxy-models", "*", "azure/*"])
def test_enforce_project_model_quota_rejects_entries_that_expand_at_request_time(entry):
    """A quota keyed on a wildcard entry is never applied by the limiter, so it fails loudly."""
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=[entry],
        model_rpm_limit={entry: 10},
        model_tpm_limit={entry: 1000},
    )
    with pytest.raises(HTTPException) as exc_info:
        _raise_on_missing_project_model_quota(data)
    assert exc_info.value.status_code == 400
    assert entry in str(exc_info.value.detail)
    assert "expand to multiple models at request time" in str(exc_info.value.detail)


def test_enforce_project_model_quota_rejects_access_group_only_when_router_defines_it():
    """A plain model name passes; the same name is rejected once the router reports it as an access group."""
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )

    data = NewProjectRequest(
        team_id="test-team",
        models=["prod-models"],
        model_rpm_limit={"prod-models": 10},
        model_tpm_limit={"prod-models": 1000},
    )
    assert _raise_on_missing_project_model_quota(data, access_group_names=frozenset()) is None
    with pytest.raises(HTTPException) as exc_info:
        _raise_on_missing_project_model_quota(data, access_group_names=frozenset({"prod-models"}))
    assert "prod-models" in str(exc_info.value.detail)
    assert "expand to multiple models at request time" in str(exc_info.value.detail)


def test_update_quota_rejects_wildcard_left_on_project():
    """An update that leaves a wildcard entry on the project is rejected even when it carries a quota."""
    import types

    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota_on_update,
    )

    existing = types.SimpleNamespace(
        models=["all-proxy-models"],
        metadata={"model_rpm_limit": {"all-proxy-models": 10}, "model_tpm_limit": {"all-proxy-models": 1000}},
    )
    data = UpdateProjectRequest(project_id="p", description="unrelated change")
    with pytest.raises(HTTPException) as exc_info:
        _raise_on_missing_project_model_quota_on_update(data, existing)
    assert "all-proxy-models" in str(exc_info.value.detail)
    assert "expand to multiple models at request time" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_new_project_flag_on_access_group_model_returns_400(monkeypatch):
    """End-to-end: the router's access groups reach the check, so an access-group entry is rejected."""
    llm_router = mock.MagicMock()
    llm_router.registry.return_value.access_groups.return_value = {"prod-models": ["gpt-5.5"]}
    _enforced_new_project_mocks(monkeypatch, team_models=["prod-models"], llm_router=llm_router)
    data = NewProjectRequest(
        team_id="test-team",
        models=["prod-models"],
        model_rpm_limit={"prod-models": 10},
        model_tpm_limit={"prod-models": 1000},
    )

    with pytest.raises(ProxyException, match="expand to multiple models at request time") as exc_info:
        await _run_new_project(data)

    assert "prod-models" in str(exc_info.value)
    assert "expand to multiple models at request time" in str(exc_info.value)


_CUSTOMER_QUOTA_POLICY: Final = {
    "providers": {"vertex_ai": ["rpm", "tpm"], "runwayml": []},
    "models": {"veo-*": ["rpm"], "jev-latest": []},
}

_CUSTOMER_MODEL_PROVIDERS: Final = {
    "gemini-3.8-flash": frozenset({"vertex_ai"}),
    "veo-3.1-lite-generate-001": frozenset({"vertex_ai"}),
    "runway-gen4-turbo": frozenset({"runwayml"}),
}


def _customer_route_of(model: str) -> ModelRoute:
    return ModelRoute(providers=_CUSTOMER_MODEL_PROVIDERS.get(model, frozenset()))


def _quota_error(
    models: list[str],
    rpm: dict[str, int] | None = None,
    tpm: dict[str, int] | None = None,
    setting: object = _CUSTOMER_QUOTA_POLICY,
    route_of: Callable[[str], ModelRoute] = _customer_route_of,
) -> str | None:
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
    )
    from litellm.proxy.management_helpers.model_quota_policy import parse_model_quota_setting

    policy: Final = parse_model_quota_setting(setting)
    assert policy is not None
    data: Final = NewProjectRequest(team_id="test-team", models=models, model_rpm_limit=rpm, model_tpm_limit=tpm)
    try:
        _raise_on_missing_project_model_quota(data, frozenset(), policy, route_of)
    except HTTPException as e:
        rejection: Final = e
    else:
        return None
    assert rejection.status_code == 400
    return str(rejection.detail)


def test_quota_policy_exempts_provider_and_passthrough_name_but_keeps_vertex_strict():
    assert _quota_error(["runway-gen4-turbo", "jev-latest"]) is None
    error: Final = _quota_error(["gemini-3.8-flash"], rpm={"gemini-3.8-flash": 10})
    assert error is not None
    assert "gemini-3.8-flash (model_tpm_limit)" in error


def test_quota_policy_model_pattern_overrides_its_provider_per_limit():
    assert _quota_error(["veo-3.1-lite-generate-001"], rpm={"veo-3.1-lite-generate-001": 5}) is None
    error: Final = _quota_error(["veo-3.1-lite-generate-001"], tpm={"veo-3.1-lite-generate-001": 5000})
    assert error is not None
    assert "veo-3.1-lite-generate-001 (model_rpm_limit)" in error
    assert "model_tpm_limit" not in error


@pytest.mark.parametrize(
    ("model", "rpm", "tpm", "expected_missing"),
    [
        ("runway-gen4-turbo", {"runway-gen4-turbo": 0}, None, "runway-gen4-turbo (model_rpm_limit)"),
        ("jev-latest", None, {"jev-latest": -5}, "jev-latest (model_tpm_limit)"),
        (
            "veo-3.1-lite-generate-001",
            {"veo-3.1-lite-generate-001": 5},
            {"veo-3.1-lite-generate-001": 0},
            "veo-3.1-lite-generate-001 (model_tpm_limit)",
        ),
    ],
)
def test_quota_policy_rejects_a_non_positive_limit_set_on_an_exempt_model(
    model: str, rpm: dict[str, int] | None, tpm: dict[str, int] | None, expected_missing: str
):
    error: Final = _quota_error([model], rpm=rpm, tpm=tpm)
    assert error is not None
    assert expected_missing in error


def test_quota_policy_error_names_each_model_with_the_limits_it_misses():
    error: Final = _quota_error(["gemini-3.8-flash", "veo-3.1-lite-generate-001", "runway-gen4-turbo"])
    assert error is not None
    assert "gemini-3.8-flash (model_rpm_limit and model_tpm_limit)" in error
    assert "veo-3.1-lite-generate-001 (model_rpm_limit)" in error
    assert "runway-gen4-turbo" not in error


@pytest.mark.parametrize(
    "setting, model, expected_missing",
    [
        ({"default": ["tpm"]}, "unrouted-name", "unrouted-name (model_tpm_limit)"),
        ({"default": [], "providers": {"runwayml": ["rpm"]}}, "runway-gen4-turbo", "(model_rpm_limit)"),
        (
            {"providers": {"runwayml": []}, "models": {"runway-gen4-turbo": ["tpm"]}},
            "runway-gen4-turbo",
            "(model_tpm_limit)",
        ),
        ({"models": {"runway-*": [], "runway-gen4-turbo": ["rpm"]}}, "runway-gen4-turbo", "(model_rpm_limit)"),
        ({"models": {"veo-*": [], "veo-3.1-lite-*": ["rpm"]}}, "veo-3.1-lite-generate-001", "(model_rpm_limit)"),
        ({"models": {"gpt-5-mini*": [], "gpt-*-*-*": ["rpm"]}}, "gpt-5-mini-fast", "(model_rpm_limit)"),
    ],
)
def test_quota_policy_precedence_is_model_then_pattern_then_provider_then_default(
    setting: object, model: str, expected_missing: str
):
    error: Final = _quota_error([model], setting=setting)
    assert error is not None
    assert expected_missing in error


def test_quota_policy_model_entry_matches_names_literally_apart_from_star():
    setting: Final = {"models": {"claude-opus-5-5[1m]": [], "gpt.5": []}}
    assert _quota_error(["claude-opus-5-5[1m]"], setting=setting) is None
    assert _quota_error(["claude-opus-5-51"], setting=setting) is not None
    assert _quota_error(["gptx5"], setting=setting) is not None


def test_quota_policy_model_on_several_providers_needs_every_required_limit():
    def mixed_providers(_model: str) -> ModelRoute:
        return ModelRoute(providers=frozenset({"runwayml", "vertex_ai"}))

    error: Final = _quota_error(["video-pool"], rpm={"video-pool": 10}, route_of=mixed_providers)
    assert error is not None
    assert "video-pool (model_tpm_limit)" in error


def test_quota_policy_model_pattern_matches_from_the_start_like_the_router():
    setting: Final = {"providers": {"vertex_ai": ["rpm", "tpm"]}, "models": {"*-lite": []}}
    assert _quota_error(["veo-3.1-lite-generate-001"], setting=setting) is None
    assert _quota_error(["gemini-3.8-flash"], setting=setting) is not None


def _team_vertex_route(called_model: str) -> Callable[[str], ModelRoute]:
    def route_of(_model: str) -> ModelRoute:
        return ModelRoute(team_deployments=frozenset({TeamDeployment(provider="vertex_ai", called_model=called_model)}))

    return route_of


def test_quota_policy_matches_a_team_model_by_the_model_it_calls():
    borrowed_name: Final = _quota_error(["jev-latest"], route_of=_team_vertex_route("gemini-3.8-flash"))
    veo_call: Final = _quota_error(
        ["video-team"], rpm={"video-team": 5}, route_of=_team_vertex_route("veo-3.1-generate-001")
    )
    assert borrowed_name is not None and "jev-latest (model_rpm_limit and model_tpm_limit)" in borrowed_name
    assert veo_call is None


def test_quota_policy_team_model_beside_a_shared_one_needs_both_routes_limits():
    def team_vertex_beside_shared_runway(_model: str) -> ModelRoute:
        return ModelRoute(
            providers=frozenset({"runwayml"}),
            team_deployments=frozenset({TeamDeployment(provider="vertex_ai", called_model="gemini-3.8-flash")}),
        )

    error: Final = _quota_error(["media-latest"], rpm={"media-latest": 5}, route_of=team_vertex_beside_shared_runway)
    assert error is not None and "media-latest (model_tpm_limit)" in error


@pytest.mark.parametrize(
    "setting", [True, "true", "false", 1, ["rpm"], {"enabled": True}, {"provider": {"runwayml": []}}]
)
def test_quota_setting_truthy_non_policy_value_still_requires_both_limits(setting: object):
    error: Final = _quota_error(["runway-gen4-turbo"], setting=setting)
    assert error is not None
    assert "runway-gen4-turbo (model_rpm_limit and model_tpm_limit)" in error


@pytest.mark.parametrize("setting", [False, None, {}, "", 0, []])
def test_quota_setting_off_enforces_nothing(setting: object):
    from litellm.proxy.management_helpers.model_quota_policy import parse_model_quota_setting

    assert parse_model_quota_setting(setting) is None


def test_update_quota_policy_resolves_providers_for_the_resulting_models():
    import types

    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota_on_update,
    )
    from litellm.proxy.management_helpers.model_quota_policy import parse_model_quota_setting

    policy: Final = parse_model_quota_setting(_CUSTOMER_QUOTA_POLICY)
    assert policy is not None
    existing: Final = types.SimpleNamespace(models=["runway-gen4-turbo"], metadata={})
    assert (
        _raise_on_missing_project_model_quota_on_update(
            UpdateProjectRequest(project_id="p", description="unrelated change"),
            existing,
            frozenset(),
            policy,
            _customer_route_of,
        )
        is None
    )
    with pytest.raises(HTTPException) as exc_info:
        _raise_on_missing_project_model_quota_on_update(
            UpdateProjectRequest(project_id="p", models=["runway-gen4-turbo", "gemini-3.8-flash"]),
            existing,
            frozenset(),
            policy,
            _customer_route_of,
        )
    assert "gemini-3.8-flash (model_rpm_limit and model_tpm_limit)" in str(exc_info.value.detail)


def _customer_router() -> "litellm.Router":
    return litellm.Router(
        model_list=[
            {
                "model_name": "gemini-3.8-flash",
                "litellm_params": {"model": "vertex_ai/gemini-3.8-flash", "vertex_project": "qa-project"},
            },
            {
                "model_name": "veo-3.1-lite-generate-001",
                "litellm_params": {"model": "vertex_ai/veo-3.1-lite-generate-001", "vertex_project": "qa-project"},
            },
            {
                "model_name": "runway-gen4-turbo",
                "litellm_params": {"model": "runwayml/gen4_turbo", "api_key": "qa-runway-key"},
            },
        ]
    )


def test_quota_providers_come_from_the_one_wildcard_route_requests_use():
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "gen4*", "litellm_params": {"model": "runwayml/gen4*", "api_key": "qa-runway-key"}},
            {
                "model_name": "media-team-gen",
                "litellm_params": {"model": "vertex_ai/*", "vertex_project": "qa-project"},
                "model_info": {"team_id": "media-team", "team_public_model_name": "gen*"},
            },
        ]
    )

    assert router_model_routes(router, "media-team")("gen4_turbo") == ModelRoute(
        team_deployments=frozenset({TeamDeployment(provider="vertex_ai", called_model="4_turbo")})
    )
    assert router_model_routes(router, None)("gen4_turbo") == ModelRoute(providers=frozenset({"runwayml"}))


def test_quota_providers_read_the_provider_behind_a_known_api_base():
    groq_api_base: Final = "https://api.groq.com/openai/v1"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "qa-llama",
                "litellm_params": {"model": "qa-llama", "api_base": groq_api_base, "api_key": "qa-groq-key"},
            },
            {
                "model_name": "qa-runway",
                "litellm_params": {"model": "gen4_turbo", "custom_llm_provider": "runwayml", "api_base": groq_api_base},
            },
        ]
    )
    route_of: Final = router_model_routes(router, None)

    assert route_of("qa-llama").providers == frozenset({"groq"})
    assert route_of("qa-runway").providers == frozenset({"runwayml"})


def test_quota_policy_rejects_an_unknown_provider_id():
    from pydantic import ValidationError

    from litellm.proxy.management_helpers.model_quota_policy import parse_model_quota_setting

    with pytest.raises(ValidationError, match=r"unknown provider ids \['runway'\]"):
        parse_model_quota_setting({"providers": {"vertex_ai": ["rpm"], "runway": []}})


def test_quota_policy_accepts_a_provider_registered_at_runtime(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.management_helpers.model_quota_policy import parse_model_quota_setting

    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list, "qa-custom-llm"])
    policy: Final = parse_model_quota_setting({"providers": {"qa-custom-llm": []}})

    assert policy is not None
    assert policy.providers["qa-custom-llm"] == frozenset()


_TEAM_WRITE_POLICY: Final = {"providers": {"vertex_ai": ["rpm", "tpm"], "runwayml": []}, "models": {"jev-latest": []}}
_VERTEX_PARAMS: Final = {"model": "vertex_ai/gemini-3.8-flash", "vertex_project": "qa-project"}
_RUNWAY_PARAMS: Final = {"model": "gen4_turbo", "custom_llm_provider": "runwayml"}


def _team_deployment(public_name: str, model_id: str, litellm_params: Mapping[str, object]) -> dict[str, object]:
    return {
        "model_name": f"model_name_media-team_{model_id}",
        "litellm_params": dict(litellm_params),
        "model_info": {"id": model_id, "team_id": "media-team", "team_public_model_name": public_name},
    }


@pytest.mark.parametrize(
    ("setting", "public_name", "proxy_params", "team_routes", "replaced_id", "written_params", "added"),
    [
        pytest.param(
            _TEAM_WRITE_POLICY,
            "jev-latest",
            {"model": "openai/jev-latest"},
            (),
            None,
            _VERTEX_PARAMS,
            {"rpm", "tpm"},
            id="team-add-on-vertex-behind-an-exempt-proxy-name",
        ),
        pytest.param(
            _TEAM_WRITE_POLICY,
            "jev-latest",
            {"model": "openai/jev-latest"},
            (),
            None,
            _RUNWAY_PARAMS,
            set(),
            id="team-add-on-an-exempt-provider",
        ),
        pytest.param(
            _TEAM_WRITE_POLICY,
            "jev-latest",
            {"model": "openai/jev-latest"},
            (),
            None,
            {"model": "aihubmix/jev-latest"},
            set(),
            id="team-add-through-a-json-provider-matches-the-model-it-calls",
        ),
        pytest.param(
            _TEAM_WRITE_POLICY,
            "media-latest",
            _VERTEX_PARAMS,
            (("t1", _RUNWAY_PARAMS),),
            "t1",
            None,
            {"rpm", "tpm"},
            id="team-delete-falls-back-to-the-proxy-vertex-route",
        ),
        pytest.param(
            _TEAM_WRITE_POLICY,
            "media-latest",
            _VERTEX_PARAMS,
            (("t1", _RUNWAY_PARAMS), ("t2", _RUNWAY_PARAMS)),
            "t1",
            None,
            set(),
            id="team-delete-keeps-a-sibling-team-route",
        ),
        pytest.param(
            _TEAM_WRITE_POLICY,
            "media-latest",
            _VERTEX_PARAMS,
            (("t1", _RUNWAY_PARAMS),),
            "t1",
            _VERTEX_PARAMS,
            {"rpm", "tpm"},
            id="team-update-moves-the-route-to-vertex",
        ),
        pytest.param(
            True,
            "jev-latest",
            {"model": "openai/jev-latest"},
            (),
            None,
            _VERTEX_PARAMS,
            set(),
            id="true-already-requires-both-limits",
        ),
    ],
)
def test_team_model_write_adds_only_the_limits_its_new_route_requires(
    setting: object,
    public_name: str,
    proxy_params: Mapping[str, object],
    team_routes: tuple[tuple[str, Mapping[str, object]], ...],
    replaced_id: str | None,
    written_params: Mapping[str, object] | None,
    added: set[str],
):
    from litellm.proxy.management_helpers.model_quota_policy import (
        limits_added_by_team_write,
        parse_model_quota_setting,
    )

    policy: Final = parse_model_quota_setting(setting)
    router: Final = litellm.Router(
        model_list=[
            {"model_name": public_name, "litellm_params": dict(proxy_params)},
            *(_team_deployment(public_name, model_id, params) for model_id, params in team_routes),
        ]
    )

    assert policy is not None
    assert limits_added_by_team_write(
        policy, router, "media-team", public_name, replaced_id, written_params, public_name
    ) == frozenset(added)


def test_quota_route_of_an_alias_reads_the_team_deployments_its_target_routes_to():
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "media-latest", "litellm_params": dict(_RUNWAY_PARAMS)},
            _team_deployment("media-latest", "t1", _VERTEX_PARAMS),
        ],
        model_group_alias={"media": "media-latest"},
    )
    route_of: Final = router_model_routes(router, "media-team")

    assert route_of("media") == route_of("media-latest")
    assert TeamDeployment(provider="vertex_ai", called_model="gemini-3.8-flash") in route_of("media").team_deployments


_EITHER_HALF_OF_THE_DAY: Final = (
    {"start": "00:00", "end": "12:00", "timezone": "UTC"},
    {"start": "12:00", "end": "00:00", "timezone": "UTC"},
)


def _windows_reserved_for(team_id: str, halves: Sequence[int]) -> list[dict[str, object]]:
    return [{**_EITHER_HALF_OF_THE_DAY[half], "team_ids": [team_id]} for half in halves]


_TEAM_WILDCARD_ROUTE: Final = frozenset({TeamDeployment(provider="runwayml", called_model="google/gemini")})
_BOTH_WILDCARD_ROUTES: Final = ModelRoute(providers=frozenset({"vertex_ai"}), team_deployments=_TEAM_WILDCARD_ROUTE)
_EMBEDDINGS_ONLY: Final = {
    "wildcard_order": 1,
    "supported_endpoints": ["/v1/embeddings"],
    "enforce_supported_endpoints": True,
}


def _team_wildcard_row(model_id: str, member: Mapping[str, object]) -> dict[str, object]:
    return {
        "model_name": f"model_name_media-team_{model_id}",
        "litellm_params": {"model": "runwayml/*"},
        "model_info": {"id": model_id, "team_id": "media-team", "team_public_model_name": "or/*", **member},
    }


def _team_and_proxy_wide_wildcard_router(
    team_members: Sequence[Mapping[str, object]], shared_info: Mapping[str, object]
) -> "litellm.Router":
    return litellm.Router(
        model_list=[
            *(_team_wildcard_row(f"t{index}", member) for index, member in enumerate(team_members)),
            {
                "model_name": "or/google/*",
                "litellm_params": {"model": "vertex_ai/*", "vertex_project": "qa-project"},
                "model_info": dict(shared_info),
            },
        ]
    )


@pytest.mark.parametrize(
    ("team_members", "shared_info", "expected"),
    [
        pytest.param(({},), {"wildcard_order": 1}, _BOTH_WILDCARD_ROUTES, id="ordered-ahead-of-the-team-route"),
        pytest.param(
            ({"wildcard_order": 0},), {"wildcard_order": 1}, _BOTH_WILDCARD_ROUTES, id="ordered-behind-the-team-route"
        ),
        pytest.param(
            ({},),
            {"wildcard_order": 1, "access_windows": _windows_reserved_for("another-team", halves=(0,))},
            _BOTH_WILDCARD_ROUTES,
            id="reserved-for-another-team-one-half-of-the-day",
        ),
        pytest.param(
            ({},),
            {"wildcard_order": 1, "access_windows": _windows_reserved_for("another-team", halves=(1,))},
            _BOTH_WILDCARD_ROUTES,
            id="reserved-for-another-team-the-other-half-of-the-day",
        ),
        pytest.param(
            ({},),
            {"wildcard_order": 1, "access_windows": _windows_reserved_for("another-team", halves=(0, 1))},
            _BOTH_WILDCARD_ROUTES,
            id="reserved-for-another-team-around-the-clock",
        ),
        pytest.param(
            ({},),
            {"wildcard_order": 1, "access_windows": _windows_reserved_for("media-team", halves=(0,))},
            _BOTH_WILDCARD_ROUTES,
            id="reserved-for-the-team-half-of-the-day",
        ),
        pytest.param(
            (_EMBEDDINGS_ONLY, {"wildcard_order": 3}),
            {"wildcard_order": 2},
            _BOTH_WILDCARD_ROUTES,
            id="ordered-between-the-team-members-of-two-endpoints",
        ),
        pytest.param(
            ({},),
            {"wildcard_order": 1, "team_id": "another-team"},
            ModelRoute(team_deployments=_TEAM_WILDCARD_ROUTE),
            id="ordered-and-owned-by-another-team",
        ),
        pytest.param(
            ({},),
            {"access_windows": _windows_reserved_for("another-team", halves=(0,))},
            ModelRoute(team_deployments=_TEAM_WILDCARD_ROUTE),
            id="no-orders",
        ),
        pytest.param(
            ({"wildcard_order": 1},),
            {},
            ModelRoute(team_deployments=_TEAM_WILDCARD_ROUTE),
            id="an-order-on-the-team-route-alone",
        ),
    ],
)
def test_quota_route_of_a_team_wildcard_model_counts_the_proxy_wide_wildcard_the_team_may_use_when_it_carries_an_order(
    team_members: Sequence[Mapping[str, object]], shared_info: Mapping[str, object], expected: ModelRoute
):
    router: Final = _team_and_proxy_wide_wildcard_router(team_members, shared_info)

    assert router_model_routes(router, "media-team")("or/google/gemini") == expected


@pytest.mark.parametrize(
    ("limited_provider", "shared_info"),
    [
        pytest.param("runwayml", {"wildcard_order": 1}, id="team-route-of-a-key-without-the-proxy-wide-grant"),
        pytest.param("vertex_ai", {"wildcard_order": 1}, id="proxy-wide-route-ordered-ahead"),
        pytest.param(
            "runwayml",
            {"wildcard_order": 1, "access_windows": _windows_reserved_for("another-team", halves=(0,))},
            id="team-route-while-the-proxy-wide-one-is-reserved",
        ),
        pytest.param(
            "vertex_ai",
            {"wildcard_order": 1, "access_windows": _windows_reserved_for("another-team", halves=(1,))},
            id="proxy-wide-route-once-its-reservation-ends",
        ),
    ],
)
def test_project_without_limits_is_refused_when_either_wildcard_route_that_can_serve_it_requires_them(
    limited_provider: str, shared_info: Mapping[str, object]
):
    router: Final = _team_and_proxy_wide_wildcard_router(({},), shared_info)

    error: Final = _quota_error(
        ["or/google/gemini"],
        setting={"default": [], "providers": {limited_provider: ["rpm", "tpm"]}},
        route_of=router_model_routes(router, "media-team"),
    )

    assert error is not None and "or/google/gemini (model_rpm_limit and model_tpm_limit)" in error


_SHARED_NAME_QUOTA_POLICY: Final = {"default": [], "models": {"or/google/*": ["rpm", "tpm"], "gemini": ["rpm"]}}
_TEAM_GEMINI: Final = frozenset({TeamDeployment(provider="runwayml", called_model="gemini")})


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        pytest.param(
            ModelRoute(providers=frozenset({"vertex_ai"}), team_deployments=_TEAM_WILDCARD_ROUTE),
            "or/google/gemini (model_rpm_limit and model_tpm_limit)",
            id="proxy-wide-part-follows-the-public-name-entry",
        ),
        pytest.param(
            ModelRoute(providers=frozenset({"vertex_ai"}), team_deployments=_TEAM_GEMINI),
            "or/google/gemini (model_rpm_limit and model_tpm_limit)",
            id="both-parts-combine",
        ),
        pytest.param(ModelRoute(team_deployments=_TEAM_WILDCARD_ROUTE), None, id="team-route-alone-is-exempt"),
        pytest.param(
            ModelRoute(team_deployments=_TEAM_GEMINI),
            "or/google/gemini (model_rpm_limit)",
            id="team-route-alone-follows-the-called-model-entry",
        ),
    ],
)
def test_quota_of_a_route_shared_by_team_and_proxy_wide_deployments_reads_the_public_name_entry_for_the_proxy_wide_part(
    route: ModelRoute, expected: str | None
):
    error: Final = _quota_error(["or/google/gemini"], setting=_SHARED_NAME_QUOTA_POLICY, route_of=lambda _model: route)

    assert (error is None) if expected is None else (error is not None and expected in error)


@pytest.mark.parametrize(
    "shared_info",
    [
        pytest.param({"wildcard_order": 1}, id="always-open"),
        pytest.param(
            {"wildcard_order": 1, "access_windows": _windows_reserved_for("another-team", halves=(0,))},
            id="reserved-for-another-team-half-of-the-day",
        ),
        pytest.param(
            {"wildcard_order": 1, "access_windows": _windows_reserved_for("another-team", halves=(0, 1))},
            id="reserved-for-another-team-around-the-clock",
        ),
    ],
)
def test_team_wildcard_write_behind_a_proxy_wide_wildcard_order_adds_the_limits_of_the_team_route(
    shared_info: Mapping[str, object],
):
    from litellm.proxy.management_helpers.model_quota_policy import (
        TeamRouteWrite,
        limits_added_by_team_write,
        parse_model_quota_setting,
        team_write_serves,
    )

    router: Final = _team_and_proxy_wide_wildcard_router((), shared_info)
    policy: Final = parse_model_quota_setting({"default": [], "providers": {"runwayml": ["rpm", "tpm"]}})
    write: Final = TeamRouteWrite(replaced_id=None, model_info={})

    assert policy is not None
    assert team_write_serves(router, "media-team", "or/*", "or/google/gemini", write) is True
    assert limits_added_by_team_write(
        policy, router, "media-team", "or/*", None, {"model": "runwayml/*"}, "or/google/gemini", write
    ) == frozenset({"rpm", "tpm"})


def test_project_quota_check_reads_the_route_of_a_repeated_model_once():
    route_of: Final = mock.Mock(side_effect=_customer_route_of)

    error: Final = _quota_error(["gemini-3.8-flash"] * 50 + ["runway-gen4-turbo"], route_of=route_of)

    assert error is not None and error.count("gemini-3.8-flash") == 1
    assert [call.args for call in route_of.call_args_list] == [("gemini-3.8-flash",), ("runway-gen4-turbo",)]


def _team_pattern_router() -> "litellm.Router":
    return litellm.Router(
        model_list=[
            {"model_name": "media-latest", "litellm_params": dict(_VERTEX_PARAMS)},
            {"model_name": "video-named", "litellm_params": dict(_VERTEX_PARAMS)},
            _team_deployment("video-*", "t1", {"model": "runwayml/*"}),
            _team_deployment("video-veo-*", "t2", {"model": "vertex_ai/veo-*", "vertex_project": "qa-project"}),
            _team_deployment("clip-*x", "t3", {"model": "runwayml/*"}),
            _team_deployment("clip-x*", "t4", {"model": "vertex_ai/*", "vertex_project": "qa-project"}),
            {
                "model_name": "audio-hd-*",
                "litellm_params": {"model": "runwayml/*"},
                "model_info": {"wildcard_order": 1},
            },
            {"model_name": "sound-hd-*", "litellm_params": {"model": "runwayml/*"}},
            {
                "model_name": "audio-4k-*",
                "litellm_params": {"model": "runwayml/*"},
                "model_info": {"team_id": "another-team", "wildcard_order": 1},
            },
            {
                "model_name": "voice-hd-*",
                "litellm_params": {"model": "runwayml/*"},
                "model_info": {
                    "wildcard_order": 1,
                    "access_windows": [
                        {"start": "00:00", "end": "12:00", "timezone": "UTC", "team_ids": ["another-team"]},
                        {"start": "12:00", "end": "00:00", "timezone": "UTC", "team_ids": ["another-team"]},
                    ],
                },
            },
        ],
        model_group_alias={"media": "media-latest"},
    )


@pytest.mark.parametrize(
    ("public_name", "model", "served"),
    [
        pytest.param("media-latest", "media-latest", True, id="the-name-itself"),
        pytest.param("media-latest", "media", True, id="an-alias-of-the-name"),
        pytest.param("media-latest", "video-named", False, id="another-name"),
        pytest.param("video-*", "video-gen-1", True, id="a-name-the-pattern-matches"),
        pytest.param("video-*", "video-veo-3", False, id="a-more-specific-team-pattern-takes-it"),
        pytest.param("video-veo-*", "video-veo-3", True, id="the-most-specific-team-pattern"),
        pytest.param("video-*", "video-named", False, id="a-named-deployment-shadows-the-pattern"),
        pytest.param("video-*", "image-gen-1", False, id="a-name-the-pattern-misses"),
        pytest.param("audio-*", "audio-gen-1", True, id="a-pattern-the-write-adds"),
        pytest.param("clip-*x", "clip-xx", True, id="the-first-registered-of-two-tied-team-patterns"),
        pytest.param("clip-x*", "clip-xx", False, id="a-tied-team-pattern-registered-first-takes-it"),
        pytest.param("cli*-xx", "clip-xx", False, id="a-new-pattern-tied-with-a-registered-one"),
        pytest.param("audio-*", "audio-hd-1", True, id="a-proxy-wide-pattern-with-a-wildcard-order-shares-it"),
        pytest.param("sound-*", "sound-hd-1", True, id="a-proxy-wide-pattern-without-a-wildcard-order-leaves-it"),
        pytest.param("audio-*", "audio-4k-1", True, id="a-wildcard-order-of-another-team-leaves-it"),
        pytest.param("voice-*", "voice-hd-1", True, id="a-wildcard-order-reserved-for-another-team-leaves-it"),
    ],
)
def test_team_write_serves_the_project_names_a_team_request_routes_through_it(
    public_name: str, model: str, served: bool
):
    from litellm.proxy.management_helpers.model_quota_policy import TeamRouteWrite, team_write_serves

    write: Final = TeamRouteWrite(replaced_id=None, model_info={})
    assert team_write_serves(_team_pattern_router(), "media-team", public_name, model, write) is served


_ALL_DAY_FOR_ANOTHER_TEAM: Final = [
    {"start": "00:00", "end": "12:00", "timezone": "UTC", "team_ids": ["another-team"]},
    {"start": "12:00", "end": "00:00", "timezone": "UTC", "team_ids": ["another-team"]},
]


@pytest.mark.parametrize(
    ("team_orders", "replaced_id", "written_model_info"),
    [
        pytest.param({}, None, {}, id="a-created-route-without-an-order"),
        pytest.param({}, None, {"wildcard_order": 0}, id="a-created-route-ordered-before-the-proxy-wide-one"),
        pytest.param({}, None, {"wildcard_order": 2}, id="a-created-route-ordered-after-the-proxy-wide-one"),
        pytest.param(
            {},
            None,
            {"wildcard_order": 0, "access_windows": _ALL_DAY_FOR_ANOTHER_TEAM},
            id="a-created-route-reserved-for-another-team",
        ),
        pytest.param({"t5": 0}, "t5", {"wildcard_order": 5}, id="an-update-replacing-an-earlier-order"),
        pytest.param({"t5": 0, "t6": None}, "t5", None, id="removing-the-ordered-member"),
        pytest.param({"t5": 5}, "t5", None, id="removing-the-only-member-of-a-route-ordered-after"),
    ],
)
def test_team_write_serves_a_model_whatever_order_its_route_has_against_the_proxy_wide_one(
    team_orders: Mapping[str, int | None], replaced_id: str | None, written_model_info: Mapping[str, object] | None
):
    from litellm.proxy.management_helpers.model_quota_policy import TeamRouteWrite, team_write_serves

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "audio-hd-*",
                "litellm_params": {"model": "runwayml/*"},
                "model_info": {"wildcard_order": 1},
            },
            *(
                {
                    "model_name": f"model_name_media-team_{model_id}",
                    "litellm_params": {"model": "runwayml/*"},
                    "model_info": {
                        "id": model_id,
                        "team_id": "media-team",
                        "team_public_model_name": "audio-*",
                        **({} if order is None else {"wildcard_order": order}),
                    },
                }
                for model_id, order in team_orders.items()
            ),
        ]
    )
    write: Final = TeamRouteWrite(replaced_id=replaced_id, model_info=written_model_info)

    assert team_write_serves(router, "media-team", "audio-*", "audio-hd-1", write) is True


def _bare_and_prefixed_router(team_id: str) -> "litellm.Router":
    return litellm.Router(
        model_list=[
            {
                "model_name": f"model_name_{team_id}_t1",
                "litellm_params": {"model": "runwayml/*"},
                "model_info": {"id": "t1", "team_id": team_id, "team_public_model_name": "gpt-*"},
            },
            {
                "model_name": "openai/gpt-*",
                "litellm_params": {"model": "openai/gpt-*"},
                "model_info": {"id": "shared", "wildcard_order": 1},
            },
        ]
    )


@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize(
    ("model", "served_by", "limited_provider", "expectation"),
    [
        pytest.param(
            "gpt-4o-mini",
            "t1",
            "runwayml",
            pytest.raises(HTTPException, match="gpt-4o-mini"),
            id="bare-name-needs-the-team-routes-limits",
        ),
        pytest.param(
            "gpt-4o-mini", "t1", "openai", contextlib.nullcontext(), id="bare-name-skips-the-shared-routes-limits"
        ),
        pytest.param(
            "openai/gpt-4o-mini",
            "shared",
            "openai",
            pytest.raises(HTTPException, match="openai/gpt-4o-mini"),
            id="prefixed-name-needs-the-shared-routes-limits",
        ),
        pytest.param(
            "openai/gpt-4o-mini",
            "shared",
            "runwayml",
            contextlib.nullcontext(),
            id="prefixed-name-skips-the-team-routes-limits",
        ),
    ],
)
def test_project_quota_reads_a_wildcard_model_from_the_route_that_serves_the_team(
    operation: str,
    model: str,
    served_by: str,
    limited_provider: str,
    expectation: contextlib.AbstractContextManager[object],
):
    import types

    from litellm.proxy.management_helpers.model_quota_policy import (
        TeamRouteWrite,
        parse_model_quota_setting,
        team_write_serves,
    )
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import (
        _raise_on_missing_project_model_quota,
        _raise_on_missing_project_model_quota_on_update,
    )

    router: Final = _bare_and_prefixed_router("media-team")
    policy: Final = parse_model_quota_setting({"default": [], "providers": {limited_provider: ["rpm", "tpm"]}})
    assert policy is not None
    route_of: Final = router_model_routes(router, "media-team")
    picked: Final = router.get_available_deployment(
        model=model, request_kwargs={"metadata": {"user_api_key_team_id": "media-team"}}
    )
    unchanged: Final = TeamRouteWrite(replaced_id="t1", model_info={"id": "t1", "team_id": "media-team"})

    assert (picked["model_info"]["id"], team_write_serves(router, "media-team", "gpt-*", model, unchanged)) == (
        served_by,
        served_by == "t1",
    )
    with expectation:
        if operation == "create":
            _raise_on_missing_project_model_quota(
                NewProjectRequest(team_id="media-team", models=[model]), frozenset(), policy, route_of
            )
        else:
            _raise_on_missing_project_model_quota_on_update(
                UpdateProjectRequest(project_id="p", models=[model]),
                types.SimpleNamespace(models=[], metadata={}),
                frozenset(),
                policy,
                route_of,
            )


@pytest.mark.asyncio
async def test_new_project_requires_the_limits_of_the_team_wildcard_serving_a_bare_model_name(
    monkeypatch: pytest.MonkeyPatch,
):
    _enforced_new_project_mocks(
        monkeypatch,
        team_models=["gpt-4o-mini"],
        llm_router=_bare_and_prefixed_router("test-team"),
        quota_setting={"default": [], "providers": {"runwayml": ["rpm", "tpm"]}},
    )

    with pytest.raises(ProxyException) as exc_info:
        await _run_new_project(NewProjectRequest(team_id="test-team", models=["gpt-4o-mini"]))

    assert exc_info.value.code == "400"
    assert "gpt-4o-mini (model_rpm_limit and model_tpm_limit)" in str(exc_info.value.message)


_PausableRow: TypeAlias = tuple[str, str, str | None, str, int | None, bool]


def _pausable_router(rows: Iterable[_PausableRow]) -> "litellm.Router":
    return litellm.Router(
        model_list=[
            {
                "model_name": pattern if owner is None else f"model_name_{owner}_{model_id}",
                "litellm_params": {"model": f"{provider}/*"},
                "model_info": {
                    "id": model_id,
                    "team_id": owner,
                    "team_public_model_name": None if owner is None else pattern,
                    "wildcard_order": order,
                    "blocked": paused,
                },
            }
            for pattern, model_id, owner, provider, order, paused in rows
        ]
    )


@pytest.mark.parametrize(
    ("rows", "replaced_id", "written_model_info", "served"),
    [
        pytest.param(
            (
                ("audio-hd-*", "shared", None, "runwayml", None, False),
                ("audio-*", "t5", "media-team", "vertex_ai", None, False),
            ),
            "t5",
            {},
            True,
            id="no-order-anywhere",
        ),
        pytest.param(
            (
                ("audio-hd-*", "shared", None, "runwayml", None, False),
                ("audio-*", "t5", "media-team", "vertex_ai", None, True),
            ),
            "t5",
            {"blocked": True},
            True,
            id="no-order-anywhere-and-the-only-member-paused",
        ),
        pytest.param(
            (
                ("audio-hd-*", "shared", None, "runwayml", 1, True),
                ("audio-*", "t5", "media-team", "vertex_ai", 5, False),
            ),
            "t5",
            {"wildcard_order": 5},
            True,
            id="a-paused-proxy-wide-winner-keeps-its-order",
        ),
        pytest.param(
            (
                ("audio-hd-*", "shared", None, "runwayml", 1, False),
                ("audio-*", "t5", "media-team", "vertex_ai", 0, True),
                ("audio-*", "t6", "media-team", "vertex_ai", None, False),
            ),
            "t6",
            {},
            True,
            id="a-paused-team-winner-keeps-its-order",
        ),
        pytest.param(
            (
                ("video-*", "shared", None, "runwayml", 1, False),
                ("audio-*", "other", "other-team", "vertex_ai", 1, False),
                ("audio-*", "t5", "media-team", "vertex_ai", None, False),
            ),
            "t5",
            {},
            True,
            id="orders-on-another-pattern-and-another-team",
        ),
        pytest.param(
            (
                ("audio-hd-*", "shared", None, "runwayml", 1, False),
                ("audio-*", "t5", "media-team", "vertex_ai", 0, False),
                ("audio-*", "t6", "media-team", "vertex_ai", None, False),
            ),
            "t5",
            {"wildcard_order": 5},
            True,
            id="moving-the-route-behind-the-proxy-wide-order",
        ),
        pytest.param(
            (
                ("audio-hd-*", "shared", None, "runwayml", 1, False),
                ("audio-*", "t5", "media-team", "vertex_ai", 0, False),
            ),
            "t5",
            {},
            True,
            id="clearing-the-last-order",
        ),
        pytest.param(
            (
                ("audio-hd-*", "shared", None, "runwayml", 1, False),
                ("audio-*", "t5", "media-team", "vertex_ai", 5, False),
                ("audio-*", "t6", "media-team", "vertex_ai", None, False),
            ),
            "t6",
            {},
            True,
            id="a-route-the-proxy-wide-order-outranks-before-and-after",
        ),
    ],
)
def test_team_write_serves_reads_a_wildcard_order_from_paused_and_active_deployments_alike(
    rows: tuple[_PausableRow, ...], replaced_id: str, written_model_info: Mapping[str, object], served: bool
):
    from litellm.proxy.management_helpers.model_quota_policy import TeamRouteWrite, team_write_serves

    write: Final = TeamRouteWrite(replaced_id=replaced_id, model_info=written_model_info)

    assert team_write_serves(_pausable_router(rows), "media-team", "audio-*", "audio-hd-1", write) is served


_PROVIDER_SPELLED_SHARED: Final[_PausableRow] = ("openai/gpt-*", "shared", None, "openai", 1, False)


def _provider_spelled_rows(shared: _PausableRow, orders: Mapping[str, int | None]) -> tuple[_PausableRow, ...]:
    return (
        shared,
        *(("openai/gpt-*", model_id, "media-team", "azure", order, False) for model_id, order in orders.items()),
    )


@pytest.mark.parametrize(
    ("stored_orders", "written_order"),
    [
        pytest.param({"t9": 0}, 5, id="moved-behind-the-proxy-wide-order"),
        pytest.param({"t9": 0}, None, id="its-last-order-cleared"),
        pytest.param({"t9": 5}, 0, id="moved-ahead-of-the-proxy-wide-order"),
        pytest.param({"t9": None}, 0, id="given-its-first-order"),
        pytest.param({"t9": 0, "t8": 0}, 5, id="moved-behind-with-a-member-keeping-the-order"),
        pytest.param({"t9": 0, "t8": None}, 5, id="moved-behind-with-an-unordered-member-left"),
    ],
)
def test_a_wildcard_order_write_checks_a_bare_model_the_route_serves_under_its_provider(
    stored_orders: Mapping[str, int | None], written_order: int | None
):
    from litellm.proxy.management_helpers.model_quota_policy import (
        TeamRouteWrite,
        team_route_after_write,
        team_write_serves,
    )

    router: Final = _pausable_router(_provider_spelled_rows(_PROVIDER_SPELLED_SHARED, stored_orders))
    written: Final = _pausable_router(
        _provider_spelled_rows(_PROVIDER_SPELLED_SHARED, {**stored_orders, "t9": written_order})
    )
    write: Final = TeamRouteWrite(
        replaced_id="t9", model_info={} if written_order is None else {"wildcard_order": written_order}
    )

    after: Final = team_route_after_write(
        router, "media-team", "openai/gpt-*", "t9", {"model": "azure/*"}, "gpt-4o-mini", write
    )

    assert team_write_serves(router, "media-team", "openai/gpt-*", "gpt-4o-mini", write) is True
    assert after == router_model_routes(written, "media-team")("gpt-4o-mini")


@pytest.mark.parametrize(
    "shared",
    [
        pytest.param(("openai/gpt-*", "shared", None, "openai", None, False), id="no-order-anywhere"),
        pytest.param(("openai/o-*", "shared", None, "openai", 1, False), id="an-order-on-another-pattern"),
    ],
)
def test_a_write_without_a_wildcard_order_at_stake_leaves_a_bare_model_under_its_provider_unchecked(
    shared: _PausableRow,
):
    from litellm.proxy.management_helpers.model_quota_policy import TeamRouteWrite, team_write_serves

    router: Final = _pausable_router(_provider_spelled_rows(shared, {"t9": None}))
    write: Final = TeamRouteWrite(replaced_id="t9", model_info={})

    assert team_write_serves(router, "media-team", "openai/gpt-*", "gpt-4o-mini", write) is False
    assert team_write_serves(router, "media-team", "openai/gpt-*", "openai/gpt-4o-mini", write) is True


_TEAM_AUDIO_DEPLOYMENTS: Final = frozenset({TeamDeployment(provider="runwayml", called_model="hd-1")})
_BOTH_AUDIO_ROUTES: Final = ModelRoute(providers=frozenset({"openai"}), team_deployments=_TEAM_AUDIO_DEPLOYMENTS)


@pytest.mark.parametrize(
    ("shared_order", "written_model_info", "route"),
    [
        pytest.param(
            1, {"wildcard_order": 0, "blocked": True}, _BOTH_AUDIO_ROUTES, id="pausing-the-best-ranked-member"
        ),
        pytest.param(1, {}, _BOTH_AUDIO_ROUTES, id="clearing-the-last-order"),
        pytest.param(1, {"wildcard_order": 5}, _BOTH_AUDIO_ROUTES, id="an-order-behind-the-proxy-wide-one"),
        pytest.param(1, {"wildcard_order": 0}, _BOTH_AUDIO_ROUTES, id="an-order-ahead-of-the-proxy-wide-one"),
        pytest.param(
            None,
            {"wildcard_order": 5},
            ModelRoute(team_deployments=_TEAM_AUDIO_DEPLOYMENTS),
            id="no-order-on-the-proxy-wide-route",
        ),
    ],
)
def test_team_route_after_a_wildcard_write_counts_the_proxy_wide_route_that_carries_an_order(
    shared_order: int | None, written_model_info: Mapping[str, object], route: ModelRoute
):
    from litellm.proxy.management_helpers.model_quota_policy import TeamRouteWrite, team_route_after_write

    router: Final = _pausable_router(
        (
            ("audio-hd-*", "shared", None, "openai", shared_order, False),
            ("audio-*", "t5", "media-team", "runwayml", 0, False),
            ("audio-*", "t6", "media-team", "runwayml", None, False),
        )
    )
    write: Final = TeamRouteWrite(replaced_id="t5", model_info=written_model_info)

    after: Final = team_route_after_write(
        router, "media-team", "audio-*", "t5", {"model": "runwayml/*"}, "audio-hd-1", write
    )

    assert after == route


def test_team_route_after_a_wildcard_write_counts_every_ordered_proxy_wide_deployment_the_team_may_use():
    from litellm.proxy.management_helpers.model_quota_policy import TeamRouteWrite, team_route_after_write

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "audio-hd-*",
                "litellm_params": {"model": "openai/*"},
                "model_info": {"id": "open", "wildcard_order": 1},
            },
            {
                "model_name": "audio-hd-*",
                "litellm_params": {"model": "anthropic/*"},
                "model_info": {"id": "reserved", "wildcard_order": 1, "access_windows": _ALL_DAY_FOR_ANOTHER_TEAM},
            },
            {
                "model_name": "audio-hd-*",
                "litellm_params": {"model": "mistral/*"},
                "model_info": {"id": "owned", "wildcard_order": 1, "team_id": "another-team"},
            },
            *(
                {
                    "model_name": f"model_name_media-team_{model_id}",
                    "litellm_params": {"model": "runwayml/*"},
                    "model_info": {
                        "id": model_id,
                        "team_id": "media-team",
                        "team_public_model_name": "audio-*",
                        "wildcard_order": order,
                    },
                }
                for model_id, order in (("t5", 0), ("t6", None))
            ),
        ]
    )
    write: Final = TeamRouteWrite(replaced_id="t5", model_info={"wildcard_order": 5})

    after: Final = team_route_after_write(
        router, "media-team", "audio-*", "t5", {"model": "runwayml/*"}, "audio-hd-1", write
    )

    assert after == ModelRoute(providers=frozenset({"openai", "anthropic"}), team_deployments=_TEAM_AUDIO_DEPLOYMENTS)


@pytest.mark.parametrize(
    ("model", "added"),
    [
        pytest.param("video-gen-1", {"rpm", "tpm"}, id="vertex-requires-both"),
        pytest.param("video-veo-3", {"rpm"}, id="the-called-veo-model-entry-wins"),
    ],
)
def test_team_pattern_write_reads_each_served_name_by_the_model_it_calls(model: str, added: set[str]):
    from litellm.proxy.management_helpers.model_quota_policy import (
        limits_added_by_team_write,
        parse_model_quota_setting,
    )

    policy: Final = parse_model_quota_setting(
        {"default": [], "providers": {"vertex_ai": ["rpm", "tpm"]}, "models": {"veo-*": ["rpm"]}}
    )

    assert policy is not None
    assert limits_added_by_team_write(
        policy,
        litellm.Router(model_list=[]),
        "media-team",
        "video-*",
        None,
        {"model": "vertex_ai/*", "vertex_project": "qa-project"},
        model,
    ) == frozenset(added)


@pytest.mark.asyncio
async def test_new_project_quota_policy_reads_providers_from_router_deployments(monkeypatch: pytest.MonkeyPatch):
    team_models: Final = ["gemini-3.8-flash", "veo-3.1-lite-generate-001", "runway-gen4-turbo", "jev-latest"]
    _enforced_new_project_mocks(
        monkeypatch, team_models=team_models, llm_router=_customer_router(), quota_setting=_CUSTOMER_QUOTA_POLICY
    )

    with pytest.raises(ProxyException) as exc_info:
        await _run_new_project(NewProjectRequest(team_id="test-team", models=team_models))

    assert exc_info.value.code == "400"
    assert (
        "gemini-3.8-flash (model_rpm_limit and model_tpm_limit), veo-3.1-lite-generate-001 (model_rpm_limit)."
        in str(exc_info.value.message)
    )
    assert "runway-gen4-turbo" not in str(exc_info.value.message)
    assert "jev-latest" not in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_new_project_rejects_malformed_quota_setting_instead_of_skipping_it(monkeypatch: pytest.MonkeyPatch):
    _enforced_new_project_mocks(
        monkeypatch,
        team_models=["runway-gen4-turbo"],
        llm_router=_customer_router(),
        quota_setting={"providers": {"runwayml": []}, "model": {"jev-latest": []}},
    )

    with pytest.raises(ProxyException) as exc_info:
        await _run_new_project(NewProjectRequest(team_id="test-team", models=["runway-gen4-turbo"]))

    assert exc_info.value.code == "500"
    assert "general_settings.enforce_project_model_quota is invalid" in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_new_project_checks_permission_before_reading_the_quota_setting(monkeypatch: pytest.MonkeyPatch):
    from litellm_enterprise.proxy.management_endpoints import project_endpoints as pe

    _enforced_new_project_mocks(
        monkeypatch,
        team_models=["runway-gen4-turbo"],
        llm_router=_customer_router(),
        quota_setting={"providers": {"runwayml": []}, "model": {"jev-latest": []}},
    )
    monkeypatch.setattr(pe, "_check_user_permission_for_project", mock.AsyncMock(return_value=False))

    with pytest.raises(ProxyException) as exc_info:
        await _run_new_project(NewProjectRequest(team_id="test-team", models=["runway-gen4-turbo"]))

    assert exc_info.value.code == "403"
    assert "enforce_project_model_quota" not in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_new_project_quota_policy_ignores_model_entries_for_a_team_model_name(monkeypatch: pytest.MonkeyPatch):
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "model_name_test-team_qa",
                "litellm_params": {"model": "vertex_ai/gemini-3.8-flash", "vertex_project": "qa-project"},
                "model_info": {"team_id": "test-team", "team_public_model_name": "jev-latest"},
            },
        ]
    )
    _enforced_new_project_mocks(
        monkeypatch, team_models=["jev-latest"], llm_router=router, quota_setting=_CUSTOMER_QUOTA_POLICY
    )

    with pytest.raises(ProxyException) as exc_info:
        await _run_new_project(NewProjectRequest(team_id="test-team", models=["jev-latest"]))

    assert exc_info.value.code == "400"
    assert "jev-latest (model_rpm_limit and model_tpm_limit)" in str(exc_info.value.message)


_ACCESS_NOW: Final = datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class _ProjectRow:
    project_id: str
    team_id: str | None


def _membership(user_id: str, org_id: str, role: LitellmUserRoles) -> LiteLLM_OrganizationMembershipTable:
    return LiteLLM_OrganizationMembershipTable(
        user_id=user_id, organization_id=org_id, user_role=role.value, created_at=_ACCESS_NOW, updated_at=_ACCESS_NOW
    )


def _user(user_id: str, teams: tuple[str, ...] = (), admin_of: tuple[str, ...] = ()) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(
        user_id=user_id,
        teams=list(teams),
        organization_memberships=[_membership(user_id, "org-a", LitellmUserRoles.INTERNAL_USER)]
        + [_membership(user_id, org_id, LitellmUserRoles.ORG_ADMIN) for org_id in admin_of],
    )


_TEAMS: Final = {
    team.team_id: team
    for team in (
        LiteLLM_TeamTable(
            team_id="team-a1",
            organization_id="org-a",
            members_with_roles=[Member(user_id="member", role="user"), Member(user_id="team-admin", role="admin")],
        ),
        LiteLLM_TeamTable(team_id="team-a2", organization_id="org-a"),
        LiteLLM_TeamTable(
            team_id="team-b1",
            organization_id="org-b",
            members_with_roles=[Member(user_id="org-admin-a-member-b1", role="user")],
        ),
        LiteLLM_TeamTable(team_id="team-orgless"),
    )
}
_PROJECTS: Final = (
    _ProjectRow("p-a1", "team-a1"),
    _ProjectRow("p-a2", "team-a2"),
    _ProjectRow("p-b1", "team-b1"),
    _ProjectRow("p-orgless", "team-orgless"),
    _ProjectRow("p-teamless", None),
    _ProjectRow("p-deleted-team", "team-deleted"),
)
_USERS: Final = {
    user.user_id: user
    for user in (
        _user("member", teams=("team-a1",)),
        _user("team-admin", teams=("team-a1",)),
        _user("org-admin-a", admin_of=("org-a",)),
        _user("org-admin-b", admin_of=("org-b",)),
        _user("org-admin-a-member-b1", teams=("team-b1",), admin_of=("org-a",)),
    )
}


def _row_matches(row: object, where: Mapping[str, object]) -> bool:
    return all(_condition_holds(row, key, condition) for key, condition in where.items())


def _condition_holds(row: object, key: str, condition) -> bool:
    if key == "OR":
        return any(_row_matches(row, branch) for branch in condition)
    if key == "litellm_team_table":
        team = _TEAMS.get(getattr(row, "team_id"))
        return team is not None and _row_matches(team, condition["is"])
    value = getattr(row, key)
    return value in condition["in"] if isinstance(condition, dict) else value == condition


class _FakeTeamTable:
    async def find_unique(self, where: Mapping[str, str], include: object = None) -> LiteLLM_TeamTable | None:
        return _TEAMS.get(where["team_id"])


class _FakeProjectTable:
    async def find_unique(self, where: Mapping[str, str], include: object = None) -> _ProjectRow | None:
        return next((p for p in _PROJECTS if p.project_id == where["project_id"]), None)

    async def find_many(self, where: Mapping[str, object] | None = None, include: object = None) -> list[_ProjectRow]:
        return [p for p in _PROJECTS if where is None or _row_matches(p, where)]


class _FakeUserTable:
    async def find_unique(
        self, where: Mapping[str, str], include: Mapping[str, bool] | None = None
    ) -> LiteLLM_UserTable | None:
        user = _USERS.get(where["user_id"])
        if user is None or (include or {}).get("organization_memberships"):
            return user
        return user.model_copy(update={"organization_memberships": None})


@pytest.fixture
def project_access_db(monkeypatch):
    db = mock.MagicMock(
        litellm_teamtable=_FakeTeamTable(), litellm_projecttable=_FakeProjectTable(), litellm_usertable=_FakeUserTable()
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", mock.MagicMock(db=db))


async def _team_access_over_cached_users() -> TeamAccess:
    cache = UserApiKeyCache()
    for user in _USERS.values():
        await cache.async_set_cache(key=AuthObject.user(user.user_id), value=user)
    return TeamAccess(org_roles=PrismaOrgRoles(None, cache, proxy_logging_obj))


def _caller(user_id: str, role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_role=role, api_key="sk-caller", user_id=user_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_id", "expected"),
    [
        ("member", {"p-a1"}),
        ("team-admin", {"p-a1"}),
        ("org-admin-a", {"p-a1", "p-a2"}),
        ("org-admin-b", {"p-b1"}),
        ("org-admin-a-member-b1", {"p-a1", "p-a2", "p-b1"}),
        ("unknown-user", set()),
    ],
)
async def test_list_projects_scopes_to_teams_the_caller_can_view(project_access_db, user_id, expected):
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import list_projects

    projects = await list_projects(user_api_key_dict=_caller(user_id))

    assert {p.project_id for p in projects} == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
async def test_list_projects_admin_view_sees_every_project(project_access_db, role):
    from litellm_enterprise.proxy.management_endpoints.project_endpoints import list_projects

    projects = await list_projects(user_api_key_dict=_caller("someone", role))

    assert {p.project_id for p in projects} == {p.project_id for p in _PROJECTS}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_id", "project_id"),
    [
        ("member", "p-a1"),
        ("team-admin", "p-a1"),
        ("org-admin-a", "p-a1"),
        ("org-admin-a", "p-a2"),
        ("org-admin-a-member-b1", "p-b1"),
    ],
)
async def test_project_info_allows_team_members_and_org_admins_of_the_team_org(project_access_db, user_id, project_id):
    project = await project_info(
        project_id=project_id,
        user_api_key_dict=_caller(user_id),
        team_access=await _team_access_over_cached_users(),
    )

    assert project.project_id == project_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_id", "project_id"),
    [
        ("member", "p-a2"),
        ("team-admin", "p-b1"),
        ("org-admin-b", "p-a2"),
        ("org-admin-a", "p-b1"),
        ("org-admin-a", "p-orgless"),
        ("org-admin-a", "p-teamless"),
        ("member", "p-deleted-team"),
    ],
)
async def test_project_info_denies_callers_who_cannot_view_the_team(project_access_db, user_id, project_id):
    with pytest.raises(ProxyException) as exc_info:
        await project_info(
            project_id=project_id,
            user_api_key_dict=_caller(user_id),
            team_access=await _team_access_over_cached_users(),
        )

    assert str(exc_info.value.code) == "403"
    assert "You don't have access to this project" in exc_info.value.message


@pytest.mark.asyncio
async def test_project_info_missing_project_is_404_even_for_org_admins(project_access_db):
    with pytest.raises(ProxyException) as exc_info:
        await project_info(
            project_id="p-missing",
            user_api_key_dict=_caller("org-admin-a"),
            team_access=await _team_access_over_cached_users(),
        )

    assert str(exc_info.value.code) == "404"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("create", "update"))
async def test_project_writes_reject_an_unregistered_guardrail(monkeypatch, operation):
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import ProxyException

    team_row = MagicMock()
    team_row.model_dump = lambda: {"team_id": "team-1"}
    existing_row = MagicMock(team_id="team-1", budget_id=None, object_permission_id=None)
    existing_row.metadata = {"guardrails": ["stale"]}

    mock_prisma = MagicMock()
    mock_prisma.jsonify_object = lambda data: data
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    mock_prisma.db.litellm_projecttable.find_unique = AsyncMock(return_value=existing_row)
    mock_prisma.db.litellm_projecttable.create = AsyncMock()
    mock_prisma.db.litellm_projecttable.update = AsyncMock()
    mock_prisma.writer_db.litellm_guardrailstable.find_many = AsyncMock(return_value=[])

    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", mock_prisma)
    admin = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key=MASTER_KEY, user_id="1234")

    write: Final = (
        new_project(
            data=NewProjectRequest(team_id="team-1", guardrails=["typo"]),
            http_request=Request(scope={"type": "http"}),
            user_api_key_dict=admin,
        )
        if operation == "create"
        else update_project(
            data=UpdateProjectRequest(project_id="project-1", guardrails=["stale", "typo"]),
            http_request=Request(scope={"type": "http"}),
            user_api_key_dict=admin,
        )
    )
    with pytest.raises((HTTPException, ProxyException)) as exc:
        await write

    message: Final = str(getattr(exc.value, "message", None) or getattr(exc.value, "detail", ""))
    assert "typo" in message
    assert "stale" not in message
    assert str(getattr(exc.value, "code", None) or getattr(exc.value, "status_code", "")) == "400"
    mock_prisma.db.litellm_projecttable.create.assert_not_awaited()
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()


_TEAM_ADMIN: Final = UserAPIKeyAuth(
    user_role=LitellmUserRoles.INTERNAL_USER, api_key="hashed-team-admin-key", user_id="team-admin"
)
_PROXY_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key=MASTER_KEY, user_id="1234")
_PROJECT_BATCH_LIMIT_REFUSAL: Final = "Only proxy admins can set model_batch_enqueued_token_limit on a project"


def _stored_project_metadata() -> dict[str, object]:
    return {"owner": "platform", "model_batch_enqueued_token_limit": {"gpt-5.5": 1000}}


def _team_admins_manage_projects(monkeypatch: pytest.MonkeyPatch, prisma: mock.MagicMock) -> None:
    team: Final = LiteLLM_TeamTable(
        team_id="test-team", members_with_roles=[Member(user_id=_TEAM_ADMIN.user_id, role="admin")]
    )
    prisma.db.litellm_teamtable.find_unique = mock.AsyncMock(return_value=team)
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "general_settings", {"team_admin_editable_team_fields": ["projects"]}
    )


@pytest.mark.asyncio
async def test_team_admin_cannot_put_a_model_batch_enqueued_token_limit_on_a_new_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = mock.MagicMock()
    _team_admins_manage_projects(monkeypatch, prisma)
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", None)

    with pytest.raises(ProxyException) as exc:
        await new_project(
            data=NewProjectRequest(
                team_id="test-team", metadata={"model_batch_enqueued_token_limit": {"gpt-5.5": 1000}}
            ),
            http_request=Request(scope={"type": "http"}),
            user_api_key_dict=_TEAM_ADMIN,
        )

    assert exc.value.code == "403"
    assert _PROJECT_BATCH_LIMIT_REFUSAL in exc.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_metadata",
    [{"owner": "platform", "model_batch_enqueued_token_limit": {"gpt-5.5": 999_999}}, {"owner": "platform"}],
    ids=["raises the limit", "drops the limit"],
)
async def test_team_admin_cannot_change_a_project_model_batch_enqueued_token_limit(
    monkeypatch: pytest.MonkeyPatch, requested_metadata: dict[str, object]
) -> None:
    mock_prisma: Final = _project_update_mocks(monkeypatch, _stored_project_metadata(), team_id="test-team")
    _team_admins_manage_projects(monkeypatch, mock_prisma)

    with pytest.raises(ProxyException) as exc:
        await update_project(
            data=UpdateProjectRequest(project_id=f"project-{uuid.uuid4()}", metadata=requested_metadata),
            http_request=Request(scope={"type": "http"}),
            user_api_key_dict=_TEAM_ADMIN,
        )

    assert exc.value.code == "403"
    assert _PROJECT_BATCH_LIMIT_REFUSAL in exc.value.message
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "requested_limit"),
    [(_TEAM_ADMIN, {"gpt-5.5": 1000}), (_PROXY_ADMIN, {"gpt-5.5": 5000})],
    ids=["team admin resends the stored limit", "proxy admin changes the limit"],
)
async def test_project_update_keeps_an_allowed_model_batch_enqueued_token_limit(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, requested_limit: dict[str, int]
) -> None:
    mock_prisma: Final = _project_update_mocks(monkeypatch, _stored_project_metadata(), team_id="test-team")
    _team_admins_manage_projects(monkeypatch, mock_prisma)

    await update_project(
        data=UpdateProjectRequest(
            project_id=f"project-{uuid.uuid4()}",
            metadata={"owner": "renamed", "model_batch_enqueued_token_limit": requested_limit},
        ),
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=caller,
    )

    written_metadata: Final = _written_project_data(mock_prisma)["metadata"]
    assert written_metadata["owner"] == "renamed"
    assert written_metadata["model_batch_enqueued_token_limit"] == requested_limit


@pytest.mark.asyncio
async def test_team_admin_can_write_batch_keys_a_project_does_not_enforce(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_prisma: Final = _project_update_mocks(monkeypatch, _stored_project_metadata(), team_id="test-team")
    _team_admins_manage_projects(monkeypatch, mock_prisma)
    requested_metadata: Final = {
        **_stored_project_metadata(),
        "batch_enqueued_token_limit": 50,
        "max_batch_file_records": 10,
        "allowed_s3_buckets": ["team-bucket"],
    }

    await update_project(
        data=UpdateProjectRequest(project_id=f"project-{uuid.uuid4()}", metadata=requested_metadata),
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=_TEAM_ADMIN,
    )

    assert _written_project_data(mock_prisma)["metadata"] == requested_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_limit",
    [{"gpt-5.5": 1000, "gpt-5.4": 0}, {"gpt-5.5": "lots"}, [1000], {"gpt-5.5": True}, {"gpt-5.5": "2000"}],
    ids=["one model at zero", "a non-numeric limit", "not a model map", "a boolean limit", "a numeric string limit"],
)
async def test_project_update_rejects_a_model_batch_enqueued_token_limit_it_cannot_enforce(
    monkeypatch: pytest.MonkeyPatch, requested_limit: object
) -> None:
    mock_prisma: Final = _project_update_mocks(monkeypatch, _stored_project_metadata(), team_id="test-team")
    _team_admins_manage_projects(monkeypatch, mock_prisma)

    with pytest.raises(ProxyException) as exc:
        await update_project(
            data=UpdateProjectRequest(
                project_id=f"project-{uuid.uuid4()}", metadata={"model_batch_enqueued_token_limit": requested_limit}
            ),
            http_request=Request(scope={"type": "http"}),
            user_api_key_dict=_PROXY_ADMIN,
        )

    assert exc.value.code == "400"
    assert "model_batch_enqueued_token_limit must map each model name to a positive integer" in exc.value.message
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()


def _pooled_project_update_mocks(
    monkeypatch: pytest.MonkeyPatch, stored_allocation: Mapping[str, int] | None
) -> mock.MagicMock:
    import json

    mock_prisma: Final = _project_update_mocks(
        monkeypatch,
        {"owner": "platform"}
        if stored_allocation is None
        else {"owner": "platform", "model_batch_enqueued_token_limit": dict(stored_allocation)},
    )
    mock_prisma.writer_db.query_raw = mock.AsyncMock(
        return_value=[{"allocations": json.dumps({"gpt-5.5": 1000})}, {"allocations": json.dumps({"gpt-5.5": 500})}]
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-5.5",
                    "litellm_params": {"model": "openai/gpt-5.5", "api_key": "sk-fake"},
                    "model_info": {"id": "pooled-gpt-5.5", "batch_enqueued_token_limit": 2000},
                }
            ]
        ),
    )
    return mock_prisma


@pytest.mark.asyncio
async def test_project_update_refuses_an_allocation_that_would_overcommit_the_models_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_prisma: Final = _pooled_project_update_mocks(monkeypatch, None)

    with pytest.raises(ProxyException) as exc:
        await _run_project_update("project-pooled", metadata={"model_batch_enqueued_token_limit": {"gpt-5.5": 1000}})

    assert exc.value.code == "400"
    assert exc.value.message.startswith(
        "Project allocations in model_batch_enqueued_token_limit for model gpt-5.5 would add up to 2500 enqueued tokens"
    )
    assert "pool of 2000" in exc.value.message
    assert mock_prisma.writer_db.query_raw.await_args.args[1:] == ("model_batch_enqueued_token_limit", "project-pooled")
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_allocation", "requested_allocation"),
    [(None, {"gpt-5.5": 500}), ({"gpt-5.5": 1000}, {"gpt-5.5": 800})],
    ids=["fills the pool exactly", "lowers an already overcommitted allocation"],
)
async def test_project_update_saves_an_allocation_the_models_pool_allows(
    monkeypatch: pytest.MonkeyPatch,
    stored_allocation: Mapping[str, int] | None,
    requested_allocation: Mapping[str, int],
) -> None:
    mock_prisma: Final = _pooled_project_update_mocks(monkeypatch, stored_allocation)

    await _run_project_update(
        "project-pooled", metadata={"model_batch_enqueued_token_limit": dict(requested_allocation)}
    )

    assert _written_project_data(mock_prisma)["metadata"]["model_batch_enqueued_token_limit"] == requested_allocation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "top_level_fields",
    [{"model_tpm_limit": {"gpt-5.5": 2000}}, {"tags": ["batch"]}],
    ids=["a per-model limit", "a premium metadata field"],
)
@pytest.mark.parametrize("caller", [_TEAM_ADMIN, _PROXY_ADMIN], ids=["team admin", "proxy admin"])
async def test_project_update_with_only_top_level_fields_keeps_the_stored_metadata(
    monkeypatch: pytest.MonkeyPatch, top_level_fields: dict[str, object], caller: UserAPIKeyAuth
) -> None:
    mock_prisma: Final = _project_update_mocks(monkeypatch, _stored_project_metadata(), team_id="test-team")
    _team_admins_manage_projects(monkeypatch, mock_prisma)

    await update_project(
        data=UpdateProjectRequest(project_id=f"project-{uuid.uuid4()}", **top_level_fields),
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=caller,
    )

    assert _written_project_data(mock_prisma)["metadata"] == {**_stored_project_metadata(), **top_level_fields}


def _project_budget_reassignment_mocks(monkeypatch: pytest.MonkeyPatch, budget_exists: bool) -> mock.MagicMock:
    mock_prisma: Final = _project_update_mocks(monkeypatch, {})
    mock_prisma.db.litellm_projecttable.find_unique.return_value.budget_id = "budget-old"
    mock_prisma.db.litellm_budgettable.update = mock.AsyncMock()
    mock_prisma.writer_db.litellm_budgettable.find_unique = mock.AsyncMock(
        return_value=mock.MagicMock(model_dump=lambda: {"budget_id": "budget-new"}) if budget_exists else None
    )
    return mock_prisma


@pytest.mark.asyncio
async def test_update_project_points_the_project_at_a_different_existing_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_prisma: Final = _project_budget_reassignment_mocks(monkeypatch, budget_exists=True)

    await _run_project_update("project-budget-reassign", budget_id="budget-new")

    assert _written_project_data(mock_prisma)["budget_id"] == "budget-new"
    mock_prisma.db.litellm_budgettable.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_project_writes_limits_sent_with_a_new_budget_id_to_that_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_prisma: Final = _project_budget_reassignment_mocks(monkeypatch, budget_exists=True)

    await _run_project_update("project-budget-reassign", budget_id="budget-new", max_budget=25)

    budget_write: Final = mock_prisma.db.litellm_budgettable.update.await_args.kwargs
    assert budget_write["where"] == {"budget_id": "budget-new"}
    assert "budget_id" not in budget_write["data"]
    assert budget_write["data"]["max_budget"] == 25


@pytest.mark.asyncio
async def test_update_project_rejects_a_budget_id_that_does_not_exist(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_prisma: Final = _project_budget_reassignment_mocks(monkeypatch, budget_exists=False)

    with pytest.raises(ProxyException) as error:
        await _run_project_update("project-budget-reassign", budget_id="budget-new")

    assert error.value.code == "400"
    mock_prisma.db.litellm_projecttable.update.assert_not_awaited()
