"""
Tests for access group management endpoints.
"""

import types
from collections.abc import Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from hashlib import sha256
from typing import Final, TypeAlias
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from prisma.errors import PrismaError

import litellm
import litellm.proxy.proxy_server as ps
from litellm.proxy._types import (
    CommonProxyErrors,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.proxy_server import app
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.agents import AgentResponse
from litellm.vector_stores.vector_store_registry import VectorStoreRegistry


_ClientAndMocks: TypeAlias = tuple[TestClient, MagicMock, MagicMock, MagicMock, MagicMock]


def _make_access_group_record(
    access_group_id: str = "ag-123",
    access_group_name: str = "test-group",
    description: str | None = "Test description",
    access_model_names: list | None = None,
    access_mcp_server_ids: list | None = None,
    access_agent_ids: list | None = None,
    access_skill_names: list | None = None,
    access_vector_store_ids: Sequence[str] = (),
    assigned_team_ids: list | None = None,
    assigned_key_ids: list | None = None,
    created_by: str | None = "admin-user",
    updated_by: str | None = "admin-user",
    created_at: datetime | None = None,
) -> MagicMock:
    created_at_val = created_at or datetime.now()
    updated_at_val = datetime.now()
    data = {
        "access_group_id": access_group_id,
        "access_group_name": access_group_name,
        "description": description,
        "access_model_names": access_model_names or [],
        "access_mcp_server_ids": access_mcp_server_ids or [],
        "access_agent_ids": access_agent_ids or [],
        "access_skill_names": access_skill_names or [],
        "access_vector_store_ids": list(access_vector_store_ids),
        "assigned_team_ids": assigned_team_ids or [],
        "assigned_key_ids": assigned_key_ids or [],
        "created_at": created_at_val,
        "created_by": created_by,
        "updated_at": updated_at_val,
        "updated_by": updated_by,
    }
    record = MagicMock()
    for k, v in data.items():
        setattr(record, k, v)
    record.dict = lambda: data
    record.model_dump = lambda: data
    return record


def _make_team_record(team_id: str, access_group_ids: list[str] | None = None, team_alias: str | None = None):
    return types.SimpleNamespace(team_id=team_id, access_group_ids=access_group_ids or [], team_alias=team_alias)


def _make_mcp_server_record(server_id: str, alias: str | None = None, server_name: str | None = None):
    return types.SimpleNamespace(server_id=server_id, alias=alias, server_name=server_name)


def _make_agent_record(agent_id: str, agent_name: str):
    return types.SimpleNamespace(agent_id=agent_id, agent_name=agent_name)


def _make_key_record(token: str, key_alias: str | None = None):
    return types.SimpleNamespace(token=token, key_alias=key_alias)


@pytest.fixture
def client_and_mocks(monkeypatch: pytest.MonkeyPatch) -> Iterator[_ClientAndMocks]:
    """Setup mock prisma and admin auth for access group endpoints."""
    mock_access_group_table = MagicMock()
    mock_prisma = MagicMock()

    def _create_side_effect(*, data: Mapping[str, object]) -> MagicMock:
        return _make_access_group_record(
            access_group_id="ag-new",
            access_group_name=data.get("access_group_name", "new"),
            description=data.get("description"),
            access_model_names=data.get("access_model_names", []),
            access_mcp_server_ids=data.get("access_mcp_server_ids", []),
            access_agent_ids=data.get("access_agent_ids", []),
            access_skill_names=data.get("access_skill_names", []),
            access_vector_store_ids=data.get("access_vector_store_ids", []),
            assigned_team_ids=data.get("assigned_team_ids", []),
            assigned_key_ids=data.get("assigned_key_ids", []),
            created_by=data.get("created_by"),
            updated_by=data.get("updated_by"),
        )

    mock_access_group_table.create = AsyncMock(side_effect=_create_side_effect)
    mock_access_group_table.find_unique = AsyncMock(return_value=None)
    mock_access_group_table.find_many = AsyncMock(return_value=[])
    mock_access_group_table.update = AsyncMock(
        side_effect=lambda *, where, data: _make_access_group_record(
            access_group_id=where.get("access_group_id", "ag-123"),
            access_group_name=data.get("access_group_name", "updated"),
            description=data.get("description"),
            access_model_names=data.get("access_model_names", []),
            access_mcp_server_ids=data.get("access_mcp_server_ids", []),
            access_agent_ids=data.get("access_agent_ids", []),
            access_skill_names=data.get("access_skill_names", []),
            access_vector_store_ids=data.get("access_vector_store_ids", []),
            assigned_team_ids=data.get("assigned_team_ids", []),
            assigned_key_ids=data.get("assigned_key_ids", []),
            updated_by=data.get("updated_by"),
        )
    )
    mock_access_group_table.delete = AsyncMock(return_value=None)

    mock_team_table = MagicMock()
    mock_team_table.find_many = AsyncMock(return_value=[])
    mock_team_table.find_unique = AsyncMock(return_value=None)
    mock_team_table.update = AsyncMock(return_value=None)

    mock_key_table = MagicMock()
    mock_key_table.find_many = AsyncMock(return_value=[])
    mock_key_table.find_unique = AsyncMock(return_value=None)
    mock_key_table.update = AsyncMock(return_value=None)

    mock_mcp_server_table = MagicMock()
    mock_mcp_server_table.find_many = AsyncMock(return_value=[])

    mock_agents_table = MagicMock()
    mock_agents_table.find_many = AsyncMock(return_value=[])
    mock_agents_table.update = AsyncMock(return_value=None)

    mock_vector_store_table = MagicMock()
    mock_vector_store_table.find_many = AsyncMock(return_value=[])

    async def read_transaction_rows(query: str, value: object, *args: Sequence[str]) -> Sequence[Mapping[str, object]]:
        if "AS assigned_key_ids" in query:
            record: Final = await mock_access_group_table.find_unique(where={"access_group_id": value})
            return [record.dict()] if record else []
        if "owner.access_group_name" in query:
            return []
        if "LiteLLM_VerificationToken" in query:
            keys: Final = mock_key_table.find_many.return_value
            return [{"token": key.token} for key in keys]
        teams: Final = mock_team_table.find_many.return_value
        if "AS attached" in query:
            return [
                {"team_id": team.team_id, "attached": team.team_id in args[0] or value in team.access_group_ids}
                for team in teams
            ]
        return [{"team_id": team.team_id} for team in teams]

    @asynccontextmanager
    async def mock_tx():
        tx = types.SimpleNamespace(
            query_raw=AsyncMock(side_effect=read_transaction_rows),
            litellm_accessgrouptable=mock_access_group_table,
            litellm_teamtable=mock_team_table,
            litellm_verificationtoken=mock_key_table,
            litellm_agentstable=mock_agents_table,
        )
        yield tx

    mock_db = types.SimpleNamespace(
        litellm_accessgrouptable=mock_access_group_table,
        litellm_teamtable=mock_team_table,
        litellm_verificationtoken=mock_key_table,
        litellm_mcpservertable=mock_mcp_server_table,
        litellm_agentstable=mock_agents_table,
        litellm_managedvectorstorestable=mock_vector_store_table,
        tx=mock_tx,
    )
    mock_prisma.db = mock_db

    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    # Mock user_api_key_cache and proxy_logging_obj for cache operations (create/update/delete)
    mock_cache = MagicMock()
    mock_cache.async_set_cache = AsyncMock(return_value=None)
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.delete_cache = MagicMock(return_value=None)
    monkeypatch.setattr(ps, "user_api_key_cache", mock_cache)

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.internal_usage_cache = MagicMock()
    mock_proxy_logging.internal_usage_cache.dual_cache = MagicMock()
    mock_proxy_logging.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock(return_value=None)
    mock_proxy_logging.internal_usage_cache.dual_cache.async_get_cache = AsyncMock(return_value=None)
    mock_proxy_logging.internal_usage_cache.dual_cache.async_set_cache = AsyncMock(return_value=None)
    monkeypatch.setattr(ps, "proxy_logging_obj", mock_proxy_logging)

    admin_user = UserAPIKeyAuth(
        user_id="admin_user",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )
    app.dependency_overrides[ps.user_api_key_auth] = lambda: admin_user

    client = TestClient(app)

    yield client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging

    app.dependency_overrides.clear()
    monkeypatch.setattr(ps, "prisma_client", ps.prisma_client)


# Paths for primary and alias endpoints (alias: /v1/unified_access_group)
ACCESS_GROUP_PATHS = ["/v1/access_group", "/v1/unified_access_group"]


# ---------------------------------------------------------------------------
# CREATE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
@pytest.mark.parametrize(
    "payload",
    [
        {"access_group_name": "group-a"},
        {
            "access_group_name": "group-b",
            "description": "Group B description",
            "access_model_names": ["model-1"],
            "access_mcp_server_ids": ["mcp-1"],
            "assigned_team_ids": ["team-1"],
        },
    ],
)
def test_create_access_group_success(client_and_mocks, base_path, payload):
    """Create access group with various payloads returns 201."""
    client, mock_prisma, mock_table, *_ = client_and_mocks
    mock_prisma.db.litellm_teamtable.find_many = AsyncMock(return_value=[_make_team_record("team-1")])

    resp = client.post(base_path, json=payload)
    assert resp.status_code == 201
    body = resp.json()
    assert body["access_group_name"] == payload["access_group_name"]
    assert body.get("access_group_id") is not None
    mock_table.create.assert_awaited_once()


def test_create_access_group_duplicate_name_conflict(client_and_mocks):
    """Create with duplicate name returns 409."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_name="existing-group")
    mock_table.find_unique = AsyncMock(return_value=existing)

    resp = client.post("/v1/access_group", json={"access_group_name": "existing-group"})
    assert resp.status_code == 409
    assert "already exists" in resp.json()["detail"]


@pytest.mark.parametrize(
    "error_message",
    [
        "Unique constraint failed on the fields: (`access_group_name`)",
        "P2002: Unique constraint failed",
        "unique constraint violation",
    ],
)
def test_create_access_group_race_condition_returns_409(client_and_mocks, error_message):
    """Create race condition: Prisma unique constraint surfaces as 409, not 500."""
    client, _, mock_table, *_ = client_and_mocks

    mock_table.find_unique = AsyncMock(return_value=None)
    mock_table.create = AsyncMock(side_effect=Exception(error_message))

    resp = client.post("/v1/access_group", json={"access_group_name": "race-group"})
    assert resp.status_code == 409
    assert "already exists" in resp.json()["detail"]


@pytest.mark.parametrize(
    "user_role",
    [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY],
)
def test_create_access_group_forbidden_non_admin(client_and_mocks, user_role):
    """Non-admin users cannot create access groups."""
    client, *_ = client_and_mocks

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="regular_user",
        user_role=user_role,
    )

    resp = client.post("/v1/access_group", json={"access_group_name": "forbidden"})
    assert resp.status_code == 403
    assert resp.json()["detail"]["error"] == CommonProxyErrors.not_allowed_access.value


def test_create_access_group_validation_missing_name(client_and_mocks):
    """Create with missing access_group_name returns 422."""
    client, *_ = client_and_mocks

    resp = client.post("/v1/access_group", json={})
    assert resp.status_code == 422


def test_create_access_group_500_on_non_constraint_prisma_error(client_and_mocks):
    """Create with non-unique-constraint Prisma error returns 500."""
    client, _, mock_table, *_ = client_and_mocks

    mock_table.find_unique = AsyncMock(return_value=None)
    mock_table.create = AsyncMock(side_effect=Exception("Some other database error"))

    # Use raise_server_exceptions=False so unhandled exceptions become 500 responses
    test_client = TestClient(app, raise_server_exceptions=False)
    resp = test_client.post("/v1/access_group", json={"access_group_name": "test-group"})
    assert resp.status_code == 500


# ---------------------------------------------------------------------------
# LIST
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
def test_list_access_groups_success_empty(client_and_mocks, base_path):
    """List access groups returns empty list when none exist, without querying teams."""
    client, mock_prisma, mock_table, *_ = client_and_mocks

    resp = client.get(base_path)
    assert resp.status_code == 200
    assert resp.json() == []
    mock_table.find_many.assert_awaited_once()
    mock_prisma.db.litellm_teamtable.find_many.assert_not_awaited()


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
def test_list_access_groups_attributes_teams_per_group_with_one_query(client_and_mocks, base_path):
    """List derives each group's teams from the team table in a single query, attributed per group."""
    client, mock_prisma, mock_table, *_ = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    records = [
        _make_access_group_record(access_group_id="ag-1", access_group_name="group-1"),
        _make_access_group_record(access_group_id="ag-2", access_group_name="group-2"),
    ]
    mock_table.find_many = AsyncMock(return_value=records)
    mock_team_table.find_many = AsyncMock(
        return_value=[
            _make_team_record("team-x", ["ag-1"]),
            _make_team_record("team-y", ["ag-2"]),
            _make_team_record("team-z", ["ag-1", "ag-2"]),
        ]
    )

    resp = client.get(base_path)
    assert resp.status_code == 200
    body = resp.json()
    assert body[0]["assigned_team_ids"] == ["team-x", "team-z"]
    assert body[1]["assigned_team_ids"] == ["team-y", "team-z"]

    mock_team_table.find_many.assert_awaited_once()
    carrying, listed = mock_team_table.find_many.call_args.kwargs["where"]["OR"]
    assert list(carrying["access_group_ids"]["hasSome"]) == ["ag-1", "ag-2"]
    assert list(listed["team_id"]["in"]) == []


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
def test_list_access_groups_success_with_items(client_and_mocks, base_path):
    """List access groups returns items when they exist."""
    client, _, mock_table, *_ = client_and_mocks

    records = [
        _make_access_group_record(access_group_id="ag-1", access_group_name="group-1"),
        _make_access_group_record(access_group_id="ag-2", access_group_name="group-2"),
    ]
    mock_table.find_many = AsyncMock(return_value=records)

    resp = client.get(base_path)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == 2
    assert body[0]["access_group_name"] == "group-1"
    assert body[1]["access_group_name"] == "group-2"


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
def test_list_access_groups_ordered_by_created_at_desc(client_and_mocks, base_path):
    """List access groups calls find_many with created_at desc order."""
    client, _, mock_table, *_ = client_and_mocks

    older = datetime(2025, 1, 1, 12, 0, 0)
    newer = datetime(2025, 1, 2, 12, 0, 0)
    records = [
        _make_access_group_record(
            access_group_id="ag-newer",
            access_group_name="newer-group",
            created_at=newer,
        ),
        _make_access_group_record(
            access_group_id="ag-older",
            access_group_name="older-group",
            created_at=older,
        ),
    ]
    mock_table.find_many = AsyncMock(return_value=records)

    resp = client.get(base_path)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) == 2
    # Mock returns newest first (simulating Prisma order desc)
    assert body[0]["access_group_name"] == "newer-group"
    assert body[1]["access_group_name"] == "older-group"
    mock_table.find_many.assert_awaited_once_with(order={"created_at": "desc"})


@pytest.mark.parametrize(
    "user_role",
    [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY],
)
def test_list_access_groups_forbidden_non_admin(client_and_mocks, user_role):
    """Non-admin users cannot list access groups."""
    client, *_ = client_and_mocks

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="regular_user",
        user_role=user_role,
    )

    resp = client.get("/v1/access_group")
    assert resp.status_code == 403
    assert resp.json()["detail"]["error"] == CommonProxyErrors.not_allowed_access.value


# ---------------------------------------------------------------------------
# GET
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
@pytest.mark.parametrize("access_group_id", ["ag-123", "ag-other-id"])
def test_get_access_group_success(client_and_mocks, base_path, access_group_id):
    """Get access group by id returns record when found."""
    client, _, mock_table, *_ = client_and_mocks

    record = _make_access_group_record(access_group_id=access_group_id)
    mock_table.find_unique = AsyncMock(return_value=record)

    resp = client.get(f"{base_path}/{access_group_id}")
    assert resp.status_code == 200
    assert resp.json()["access_group_id"] == access_group_id


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
def test_get_access_group_derives_assigned_teams_from_team_table(client_and_mocks, base_path):
    """Get drops ghost ids from the stored column and adds teams that carry the group but were never mirrored."""
    client, mock_prisma, mock_table, *_ = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    record = _make_access_group_record(access_group_id="ag-123", assigned_team_ids=["team-a", "ghost-team"])
    mock_table.find_unique = AsyncMock(return_value=record)
    mock_team_table.find_many = AsyncMock(
        return_value=[
            _make_team_record("team-a", ["ag-123"]),
            _make_team_record("team-b", ["ag-123"]),
            _make_team_record("team-c", ["ag-123"]),
        ]
    )

    resp = client.get(f"{base_path}/ag-123")
    assert resp.status_code == 200
    assert resp.json()["assigned_team_ids"] == ["team-a", "team-b", "team-c"]

    carrying, listed = mock_team_table.find_many.call_args.kwargs["where"]["OR"]
    assert list(carrying["access_group_ids"]["hasSome"]) == ["ag-123"]
    assert list(listed["team_id"]["in"]) == ["team-a", "ghost-team"]


def test_get_access_group_empty_column_and_no_teams_returns_empty(client_and_mocks):
    """Get returns [] when the column is empty and no team carries the group."""
    client, mock_prisma, mock_table, *_ = client_and_mocks

    mock_table.find_unique = AsyncMock(return_value=_make_access_group_record(access_group_id="ag-123"))
    mock_prisma.db.litellm_teamtable.find_many = AsyncMock(return_value=[])

    resp = client.get("/v1/access_group/ag-123")
    assert resp.status_code == 200
    assert resp.json()["assigned_team_ids"] == []


def test_get_access_group_not_found(client_and_mocks):
    """Get access group returns 404 when not found."""
    client, _, mock_table, *_ = client_and_mocks

    mock_table.find_unique = AsyncMock(return_value=None)

    resp = client.get("/v1/access_group/nonexistent-id")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]


@pytest.mark.parametrize(
    "user_role",
    [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY],
)
def test_get_access_group_forbidden_non_admin(client_and_mocks, user_role):
    """Non-admin users cannot get access group."""
    client, *_ = client_and_mocks

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="regular_user",
        user_role=user_role,
    )

    resp = client.get("/v1/access_group/ag-123")
    assert resp.status_code == 403
    assert resp.json()["detail"]["error"] == CommonProxyErrors.not_allowed_access.value


# ---------------------------------------------------------------------------
# UPDATE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
@pytest.mark.parametrize(
    "update_payload",
    [
        {"description": "Updated description"},
        {"access_model_names": ["model-1", "model-2"]},
        {"assigned_team_ids": [], "assigned_key_ids": ["key-1"]},
    ],
)
def test_update_access_group_success(client_and_mocks, base_path, update_payload):
    """Update access group with various payloads returns 200."""
    client, mock_prisma, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id="ag-update")
    mock_table.find_unique = AsyncMock(return_value=existing)
    mock_prisma.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[_make_key_record("key-1")])

    resp = client.put(f"{base_path}/ag-update", json=update_payload)
    assert resp.status_code == 200
    mock_table.update.assert_awaited_once()


def test_update_access_group_not_found(client_and_mocks):
    """Update access group returns 404 when not found."""
    client, _, mock_table, *_ = client_and_mocks

    mock_table.find_unique = AsyncMock(return_value=None)

    resp = client.put(
        "/v1/access_group/nonexistent-id",
        json={"description": "Updated"},
    )
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]
    mock_table.update.assert_not_awaited()


@pytest.mark.parametrize(
    "user_role",
    [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY],
)
def test_update_access_group_forbidden_non_admin(client_and_mocks, user_role):
    """Non-admin users cannot update access groups."""
    client, *_ = client_and_mocks

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="regular_user",
        user_role=user_role,
    )

    resp = client.put("/v1/access_group/ag-123", json={"description": "Updated"})
    assert resp.status_code == 403
    assert resp.json()["detail"]["error"] == CommonProxyErrors.not_allowed_access.value


def test_update_access_group_empty_body(client_and_mocks):
    """Update with empty body succeeds; only updated_by is set."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id="ag-update", access_group_name="unchanged")
    mock_table.find_unique = AsyncMock(return_value=existing)

    resp = client.put("/v1/access_group/ag-update", json={})
    assert resp.status_code == 200
    mock_table.update.assert_awaited_once()
    call_kwargs = mock_table.update.call_args.kwargs
    assert call_kwargs["where"] == {"access_group_id": "ag-update"}
    assert "updated_by" in call_kwargs["data"]
    assert call_kwargs["data"]["updated_by"] == "admin_user"


def test_update_access_group_name_success(client_and_mocks):
    """Update access_group_name succeeds when new name is unique."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id="ag-update", access_group_name="old-name")
    mock_table.find_unique = AsyncMock(return_value=existing)

    resp = client.put("/v1/access_group/ag-update", json={"access_group_name": "new-name"})
    assert resp.status_code == 200
    mock_table.update.assert_awaited_once()
    call_kwargs = mock_table.update.call_args.kwargs
    assert call_kwargs["data"]["access_group_name"] == "new-name"


def test_update_access_group_name_duplicate_conflict(client_and_mocks):
    """Update access_group_name to existing name returns 409 (unique constraint)."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id="ag-update", access_group_name="old-name")
    mock_table.find_unique = AsyncMock(return_value=existing)
    mock_table.update = AsyncMock(
        side_effect=Exception("Unique constraint failed on the fields: (`access_group_name`)")
    )

    resp = client.put("/v1/access_group/ag-update", json={"access_group_name": "taken-name"})
    assert resp.status_code == 409
    assert "already exists" in resp.json()["detail"]
    mock_table.update.assert_awaited_once()


@pytest.mark.parametrize(
    "error_message",
    [
        "Unique constraint failed on the fields: (`access_group_name`)",
        "P2002: Unique constraint failed",
        "unique constraint violation",
    ],
)
def test_update_access_group_name_unique_constraint_returns_409(client_and_mocks, error_message):
    """Update access_group_name: Prisma unique constraint surfaces as 409."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id="ag-update", access_group_name="old-name")
    mock_table.find_unique = AsyncMock(return_value=existing)
    mock_table.update = AsyncMock(side_effect=Exception(error_message))

    resp = client.put("/v1/access_group/ag-update", json={"access_group_name": "race-name"})
    assert resp.status_code == 409
    assert "already exists" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# DELETE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
@pytest.mark.parametrize("access_group_id", ["ag-123", "ag-delete-me"])
def test_delete_access_group_success(client_and_mocks, base_path, access_group_id):
    """Delete access group returns 204 when found."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id=access_group_id)
    mock_table.find_unique = AsyncMock(return_value=existing)

    resp = client.delete(f"{base_path}/{access_group_id}")
    assert resp.status_code == 204
    mock_table.delete.assert_awaited_once()


def test_delete_access_group_not_found(client_and_mocks):
    """Delete access group returns 404 when not found."""
    client, _, mock_table, *_ = client_and_mocks

    mock_table.find_unique = AsyncMock(return_value=None)

    resp = client.delete("/v1/access_group/nonexistent-id")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]
    mock_table.delete.assert_not_awaited()


@pytest.mark.parametrize(
    "user_role",
    [LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.INTERNAL_USER_VIEW_ONLY],
)
def test_delete_access_group_forbidden_non_admin(client_and_mocks, user_role):
    """Non-admin users cannot delete access groups."""
    client, *_ = client_and_mocks

    app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="regular_user",
        user_role=user_role,
    )

    resp = client.delete("/v1/access_group/ag-123")
    assert resp.status_code == 403
    assert resp.json()["detail"]["error"] == CommonProxyErrors.not_allowed_access.value


def test_delete_access_group_cleans_up_teams_and_keys(client_and_mocks):
    """Delete removes access_group_id from teams and keys before deleting the group."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    existing = _make_access_group_record(access_group_id="ag-to-delete")
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    team_with_group = MagicMock()
    team_with_group.team_id = "team-1"
    team_with_group.access_group_ids = ["ag-to-delete", "ag-other"]
    mock_team_table.find_many = AsyncMock(return_value=[team_with_group])
    mock_team_table.find_unique = AsyncMock(return_value=team_with_group)

    key_with_group = MagicMock()
    key_with_group.token = "key-token-1"
    key_with_group.access_group_ids = ["ag-to-delete"]
    mock_key_table.find_many = AsyncMock(return_value=[key_with_group])
    mock_key_table.find_unique = AsyncMock(return_value=key_with_group)

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 204

    mock_team_table.update.assert_awaited_once_with(
        where={"team_id": "team-1"},
        data={"access_group_ids": ["ag-other"]},
    )
    mock_key_table.update.assert_awaited_once_with(
        where={"token": "key-token-1"},
        data={"access_group_ids": []},
    )
    mock_access_group_table.delete.assert_awaited_once_with(where={"access_group_id": "ag-to-delete"})


def test_delete_access_group_detaches_group_from_agents(client_and_mocks):
    """Delete strips the group from every agent that had it attached, so agents are not left
    pointing at a group that no longer exists (which would deny them every model, server and agent)."""
    client, mock_prisma, mock_access_group_table, _mock_cache, _mock_proxy_logging = client_and_mocks
    mock_agents_table = mock_prisma.db.litellm_agentstable

    existing = _make_access_group_record(access_group_id="ag-to-delete")
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    agent_with_group = MagicMock()
    agent_with_group.agent_id = "agent-1"
    agent_with_group.access_group_ids = ["ag-keep", "ag-to-delete"]
    mock_agents_table.find_many = AsyncMock(return_value=[agent_with_group])
    global_agent_registry.register_agent(
        AgentResponse(
            agent_id="agent-1",
            agent_name="detach-test-agent",
            agent_card_params={"name": "detach-test-agent", "url": "http://localhost:9", "version": "1"},
            access_group_ids=["ag-keep", "ag-to-delete"],
        )
    )

    try:
        resp = client.delete("/v1/access_group/ag-to-delete")
        assert resp.status_code == 204

        mock_agents_table.update.assert_awaited_once_with(
            where={"agent_id": "agent-1"},
            data={"access_group_ids": ("ag-keep",)},
        )
        mock_access_group_table.delete.assert_awaited_once_with(where={"access_group_id": "ag-to-delete"})
        registered = global_agent_registry.get_agent_by_id("agent-1")
        assert registered is not None
        assert tuple(registered.access_group_ids or ()) == ("ag-keep",)
    finally:
        global_agent_registry.deregister_agent("detach-test-agent")


def test_delete_access_group_without_attached_agents_leaves_agents_untouched(client_and_mocks):
    client, mock_prisma, mock_access_group_table, _mock_cache, _mock_proxy_logging = client_and_mocks
    mock_agents_table = mock_prisma.db.litellm_agentstable

    mock_access_group_table.find_unique = AsyncMock(
        return_value=_make_access_group_record(access_group_id="ag-to-delete")
    )

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 204

    mock_agents_table.find_many.assert_awaited_once_with(where={"access_group_ids": {"hasSome": ("ag-to-delete",)}})
    mock_agents_table.update.assert_not_awaited()


@pytest.mark.parametrize(
    "team_cache_group_ids,key_cache_group_ids,expected_team_ids_after,expected_key_ids_after",
    [
        # Team and key both cached with the deleted group
        (
            ["ag-to-delete", "ag-keep"],
            ["ag-to-delete", "ag-stay"],
            ["ag-keep"],
            ["ag-stay"],
        ),
        # Only team cached; key not in cache
        (
            ["ag-to-delete"],
            None,
            [],
            None,
        ),
        # Only key cached; team not in cache
        (
            None,
            ["ag-to-delete"],
            None,
            [],
        ),
        # Neither cached — nothing to patch
        (
            None,
            None,
            None,
            None,
        ),
        # Cached team has only the deleted group
        (
            ["ag-to-delete"],
            ["ag-to-delete"],
            [],
            [],
        ),
        # Cached objects have multiple groups, only the deleted one is removed
        (
            ["ag-alpha", "ag-to-delete", "ag-beta"],
            ["ag-to-delete", "ag-gamma"],
            ["ag-alpha", "ag-beta"],
            ["ag-gamma"],
        ),
    ],
    ids=[
        "both_cached",
        "only_team_cached",
        "only_key_cached",
        "neither_cached",
        "single_group_removed",
        "multi_group_partial_removal",
    ],
)
def test_delete_access_group_patches_cached_team_and_key(
    client_and_mocks,
    team_cache_group_ids,
    key_cache_group_ids,
    expected_team_ids_after,
    expected_key_ids_after,
):
    """Delete patches cached team/key objects to remove the deleted access_group_id."""
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    existing = _make_access_group_record(access_group_id="ag-to-delete")
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    # Set up a team and key in the DB that reference the group
    team_with_group = MagicMock()
    team_with_group.team_id = "team-1"
    team_with_group.access_group_ids = ["ag-to-delete", "ag-keep"]
    mock_team_table.find_many = AsyncMock(return_value=[team_with_group])
    mock_team_table.find_unique = AsyncMock(return_value=team_with_group)

    key_with_group = MagicMock()
    key_with_group.token = "hashed-key-1"
    key_with_group.access_group_ids = ["ag-to-delete"]
    mock_key_table.find_many = AsyncMock(return_value=[key_with_group])
    mock_key_table.find_unique = AsyncMock(return_value=key_with_group)

    # Build cached team object (returned from proxy_logging dual cache)
    if team_cache_group_ids is not None:
        cached_team = LiteLLM_TeamTableCachedObj(
            team_id="team-1",
            access_group_ids=list(team_cache_group_ids),
        )
        mock_proxy_logging.internal_usage_cache.dual_cache.async_get_cache = AsyncMock(return_value=cached_team)
    else:
        mock_proxy_logging.internal_usage_cache.dual_cache.async_get_cache = AsyncMock(return_value=None)

    # user_api_key_cache is queried both for teams (fallback after dual_cache) and
    # hashed keys — return the right stub per ``key``. A single AsyncMock(return_value=key)
    # would wrongly serve the key blob for ``team_id:team-1`` and trigger team patching.
    # Use a synchronous side_effect (not async def): AsyncMock awaits coroutine side_effects
    # inconsistently across Python/unittest versions; sync returns are awaited as immediate results.
    def user_cache_get_side_effect(*args, **kwargs):
        cache_key = kwargs.get("key") if "key" in kwargs else (args[0] if args else None)
        if cache_key == AuthObject.team("team-1"):
            if team_cache_group_ids is None:
                return None
            return LiteLLM_TeamTableCachedObj(
                team_id="team-1",
                access_group_ids=list(team_cache_group_ids),
            )
        if cache_key == AuthObject.virtual_key("hashed-key-1"):
            if key_cache_group_ids is None:
                return None
            return UserAPIKeyAuth(
                token="hashed-key-1",
                access_group_ids=list(key_cache_group_ids),
            )
        return None

    mock_cache.async_get_cache = AsyncMock(side_effect=user_cache_get_side_effect)

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 204

    # Verify DB cleanup always happens
    mock_team_table.update.assert_awaited_once()
    mock_key_table.update.assert_awaited_once()

    # Verify cache patching
    if expected_team_ids_after is not None:
        # _cache_team_object writes via _cache_management_object -> async_set_cache
        team_set_calls = [
            c
            for c in mock_cache.async_set_cache.call_args_list
            if c.kwargs.get("key") == AuthObject.team("team-1")
            or (len(c.args) >= 1 and c.args[0] == AuthObject.team("team-1"))
        ]
        assert len(team_set_calls) >= 1, "Expected team cache to be patched"
        # The cached team object should have the updated access_group_ids
        written_team = team_set_calls[0].kwargs.get("value") or team_set_calls[0].args[1]
        if isinstance(written_team, LiteLLM_TeamTableCachedObj):
            assert written_team.access_group_ids == expected_team_ids_after
    else:
        # No team in cache — async_set_cache should not be called for team_id key
        team_set_calls = [
            c
            for c in mock_cache.async_set_cache.call_args_list
            if c.kwargs.get("key") == AuthObject.team("team-1")
            or (len(c.args) >= 1 and c.args[0] == AuthObject.team("team-1"))
        ]
        assert len(team_set_calls) == 0, "Should not patch team cache when not cached"

    if expected_key_ids_after is not None:
        key_set_calls = [
            c
            for c in mock_cache.async_set_cache.call_args_list
            if c.kwargs.get("key") == AuthObject.virtual_key("hashed-key-1")
            or (len(c.args) >= 1 and c.args[0] == AuthObject.virtual_key("hashed-key-1"))
        ]
        assert len(key_set_calls) >= 1, "Expected key cache to be patched"
        written_key = key_set_calls[0].kwargs.get("value") or key_set_calls[0].args[1]
        if isinstance(written_key, UserAPIKeyAuth):
            assert written_key.access_group_ids == expected_key_ids_after
    else:
        key_set_calls = [
            c
            for c in mock_cache.async_set_cache.call_args_list
            if c.kwargs.get("key") == AuthObject.virtual_key("hashed-key-1")
            or (len(c.args) >= 1 and c.args[0] == AuthObject.virtual_key("hashed-key-1"))
        ]
        assert len(key_set_calls) == 0, "Should not patch key cache when not cached"


def test_delete_access_group_patches_key_cached_as_dict(client_and_mocks):
    """Delete patches key cache — mock returns UserAPIKeyAuth (what UserApiKeyCache emits after deserialize)."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    existing = _make_access_group_record(access_group_id="ag-to-delete")
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    mock_team_table.find_many = AsyncMock(return_value=[])

    key_with_group = MagicMock()
    key_with_group.token = "hashed-key-dict"
    key_with_group.access_group_ids = ["ag-to-delete", "ag-other"]
    mock_key_table.find_many = AsyncMock(return_value=[key_with_group])
    mock_key_table.find_unique = AsyncMock(return_value=key_with_group)

    # No team in cache
    mock_proxy_logging.internal_usage_cache.dual_cache.async_get_cache = AsyncMock(return_value=None)

    # Serialized shape from Redis dict; UserApiKeyCache.async_get_cache(model_type=...) yields a model — simulate that.
    cached_key_payload = {
        "token": "hashed-key-dict",
        "access_group_ids": ["ag-to-delete", "ag-other"],
    }

    def user_cache_get_dict_when_key_matches(*args, **kwargs):
        cache_key = kwargs.get("key") if "key" in kwargs else (args[0] if args else None)
        if cache_key == AuthObject.team("team-1"):
            return None
        if cache_key == AuthObject.virtual_key("hashed-key-dict"):
            return UserAPIKeyAuth.model_validate(cached_key_payload)
        return None

    mock_cache.async_get_cache = AsyncMock(side_effect=user_cache_get_dict_when_key_matches)

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 204

    # The key should have been re-cached with the deleted group removed
    key_set_calls = [
        c
        for c in mock_cache.async_set_cache.call_args_list
        if c.kwargs.get("key") == AuthObject.virtual_key("hashed-key-dict")
        or (len(c.args) >= 1 and c.args[0] == AuthObject.virtual_key("hashed-key-dict"))
    ]
    assert len(key_set_calls) >= 1, "Expected key cache to be patched"
    written_key = key_set_calls[0].kwargs.get("value") or key_set_calls[0].args[1]
    if isinstance(written_key, UserAPIKeyAuth):
        assert written_key.access_group_ids == ["ag-other"]


def test_delete_access_group_503_on_db_connection_error(client_and_mocks):
    """Delete returns 503 when DB connection error occurs during transaction."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id="ag-to-delete")
    mock_table.find_unique = AsyncMock(return_value=existing)
    mock_table.delete = AsyncMock(side_effect=PrismaError())

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 503
    assert resp.json()["detail"] == CommonProxyErrors.db_not_connected_error.value


def test_delete_access_group_404_on_p2025_or_record_not_found(client_and_mocks):
    """Delete returns 404 when Prisma raises P2025 or record-not-found error."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id="ag-to-delete")
    mock_table.find_unique = AsyncMock(return_value=existing)
    mock_table.delete = AsyncMock(side_effect=Exception("P2025: Record to delete does not exist"))

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 404
    assert "not found" in resp.json()["detail"]


def test_delete_access_group_500_on_generic_exception(client_and_mocks):
    """Delete returns 500 when generic exception occurs during transaction."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(access_group_id="ag-to-delete")
    mock_table.find_unique = AsyncMock(return_value=existing)
    mock_table.delete = AsyncMock(side_effect=RuntimeError("Unexpected error"))

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 500
    assert "Failed to delete access group" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# DB NOT CONNECTED
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,url,factory",
    [
        ("post", "/v1/access_group", lambda: {"json": {"access_group_name": "test"}}),
        ("get", "/v1/access_group", lambda: {}),
        ("get", "/v1/access_group/ag-123", lambda: {}),
        ("put", "/v1/access_group/ag-123", lambda: {"json": {"description": "x"}}),
        ("delete", "/v1/access_group/ag-123", lambda: {}),
        # Alias: /v1/unified_access_group
        (
            "post",
            "/v1/unified_access_group",
            lambda: {"json": {"access_group_name": "test"}},
        ),
        ("get", "/v1/unified_access_group", lambda: {}),
        ("get", "/v1/unified_access_group/ag-123", lambda: {}),
        (
            "put",
            "/v1/unified_access_group/ag-123",
            lambda: {"json": {"description": "x"}},
        ),
        ("delete", "/v1/unified_access_group/ag-123", lambda: {}),
    ],
)
def test_access_group_endpoints_db_not_connected(client_and_mocks, monkeypatch, method, url, factory):
    """All endpoints return 500 when DB is not connected."""
    client, *_ = client_and_mocks

    monkeypatch.setattr(ps, "prisma_client", None)

    resp = getattr(client, method)(url, **factory())
    assert resp.status_code == 500
    assert resp.json()["detail"]["error"] == CommonProxyErrors.db_not_connected_error.value


# ---------------------------------------------------------------------------
# Unit tests for cache helpers (_record_to_access_group_table)
# ---------------------------------------------------------------------------


def test_record_to_access_group_table():
    """Test _record_to_access_group_table converts Prisma-like record to LiteLLM_AccessGroupTable."""
    from litellm.proxy.management_endpoints.access_group_endpoints import (
        _record_to_access_group_table,
    )

    record = _make_access_group_record(
        access_group_id="ag-unit-test",
        access_group_name="unit-test-group",
        access_model_names=["gpt-4", "claude-3"],
        access_agent_ids=["agent-1"],
    )
    result = _record_to_access_group_table(record)
    assert result.access_group_id == "ag-unit-test"
    assert result.access_group_name == "unit-test-group"
    assert result.access_model_names == ["gpt-4", "claude-3"]
    assert result.access_agent_ids == ["agent-1"]


def test_attached_team_ids_by_group_keeps_column_order_then_appends_unmirrored_teams():
    """Stored ids that resolve keep their order, ghosts drop, carriers the mirror missed append once, per group."""
    from litellm.proxy.management_endpoints.access_group_endpoints import (
        _attached_team_ids_by_group,
    )

    records = [
        _make_access_group_record(access_group_id="ag-1", assigned_team_ids=["team-b", "ghost", "team-a"]),
        _make_access_group_record(access_group_id="ag-2", assigned_team_ids=[]),
    ]
    teams = [
        _make_team_record("team-a", ["ag-1"]),
        _make_team_record("team-b", []),
        _make_team_record("team-c", ["ag-1"]),
        _make_team_record("team-d", ["ag-2"]),
    ]

    result = _attached_team_ids_by_group(records, teams)

    assert dict(result) == {"ag-1": ("team-b", "team-a", "team-c"), "ag-2": ("team-d",)}


# ---------------------------------------------------------------------------
# Sync tests: CREATE
# ---------------------------------------------------------------------------


def test_create_access_group_syncs_assigned_teams(client_and_mocks):
    """Create adds access_group_id to each assigned team's access_group_ids in DB."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    team_record = _make_team_record("team-1")
    mock_team_table.find_many = AsyncMock(return_value=[team_record])
    mock_team_table.find_unique = AsyncMock(return_value=team_record)

    resp = client.post(
        "/v1/access_group",
        json={"access_group_name": "new-group", "assigned_team_ids": ["team-1"]},
    )
    assert resp.status_code == 201

    mock_team_table.find_unique.assert_awaited_once_with(where={"team_id": "team-1"})
    mock_team_table.update.assert_awaited_once()
    call_kwargs = mock_team_table.update.call_args.kwargs
    assert call_kwargs["where"] == {"team_id": "team-1"}
    # The newly created access group id ("ag-new") should be in the updated list
    assert "ag-new" in call_kwargs["data"]["access_group_ids"]


def test_create_access_group_syncs_assigned_keys(client_and_mocks):
    """Create adds access_group_id to each assigned key's access_group_ids in DB."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    key_record = MagicMock()
    key_record.token = "hashed-token-1"
    key_record.key_alias = None
    key_record.access_group_ids = []
    mock_key_table.find_many = AsyncMock(return_value=[key_record])
    mock_key_table.find_unique = AsyncMock(return_value=key_record)

    resp = client.post(
        "/v1/access_group",
        json={"access_group_name": "new-group", "assigned_key_ids": ["hashed-token-1"]},
    )
    assert resp.status_code == 201

    mock_key_table.find_unique.assert_awaited_once_with(where={"token": "hashed-token-1"})
    mock_key_table.update.assert_awaited_once()
    call_kwargs = mock_key_table.update.call_args.kwargs
    assert call_kwargs["where"] == {"token": "hashed-token-1"}
    assert "ag-new" in call_kwargs["data"]["access_group_ids"]


def test_create_access_group_rejects_nonexistent_key(client_and_mocks: _ClientAndMocks) -> None:
    """Create refuses to store a key id that does not resolve to a key row."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken
    mock_key_table.find_many = AsyncMock(return_value=[_make_key_record("key-real")])

    resp = client.post(
        "/v1/access_group",
        json={
            "access_group_name": "new-group",
            "assigned_key_ids": ["key-real", "nonexistent-key", "also-missing"],
        },
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Unknown key ids: also-missing, nonexistent-key"
    mock_access_group_table.create.assert_not_awaited()
    mock_key_table.update.assert_not_awaited()


def test_create_access_group_hashes_raw_assigned_key_ids(client_and_mocks: _ClientAndMocks) -> None:
    """Create hashes raw sk- key values, deduplicates them against their hash, and syncs the hashed token."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    raw_key = "-".join(("sk", "live", "raw", "123"))
    hashed_key = sha256(raw_key.encode()).hexdigest()
    key_record = types.SimpleNamespace(token=hashed_key, access_group_ids=[], key_alias="raw-alias")
    mock_key_table.find_many = AsyncMock(return_value=[key_record])
    mock_key_table.find_unique = AsyncMock(return_value=key_record)

    resp = client.post(
        "/v1/access_group",
        json={"access_group_name": "new-group", "assigned_key_ids": [raw_key, hashed_key]},
    )
    assert resp.status_code == 201
    assert resp.json()["assigned_key_ids"] == [hashed_key]
    assert mock_access_group_table.create.call_args.kwargs["data"]["assigned_key_ids"] == [hashed_key]
    mock_key_table.find_unique.assert_awaited_once_with(where={"token": hashed_key})
    mock_key_table.update.assert_awaited_once()
    assert mock_key_table.update.call_args.kwargs["where"] == {"token": hashed_key}


def test_create_access_group_rejects_nonexistent_raw_key_without_echoing_raw_value(
    client_and_mocks: _ClientAndMocks,
) -> None:
    """Create rejects an unknown raw sk- key with HTTP 400 using its hash so the raw key is not echoed."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken
    mock_key_table.find_many = AsyncMock(return_value=[])

    raw_key = "-".join(("sk", "missing", "secret", "456"))
    hashed_key = sha256(raw_key.encode()).hexdigest()

    resp = client.post(
        "/v1/access_group",
        json={"access_group_name": "new-group", "assigned_key_ids": [raw_key]},
    )
    assert resp.status_code == 400
    assert raw_key not in resp.text
    assert resp.json()["detail"] == f"Unknown key ids: {hashed_key}"
    mock_access_group_table.create.assert_not_awaited()
    mock_key_table.update.assert_not_awaited()


def test_create_access_group_rejects_nonexistent_team(client_and_mocks):
    """Create refuses to store a team id that does not resolve to a team row."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable
    mock_team_table.find_many = AsyncMock(return_value=[_make_team_record("team-real")])

    resp = client.post(
        "/v1/access_group",
        json={
            "access_group_name": "new-group",
            "assigned_team_ids": ["team-real", "nonexistent-team", "also-missing"],
        },
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Unknown team ids: also-missing, nonexistent-team"
    mock_access_group_table.create.assert_not_awaited()
    mock_team_table.update.assert_not_awaited()


def test_create_access_group_idempotent_team_sync(client_and_mocks):
    """Create skips updating a team that already has the access_group_id."""
    client, mock_prisma, _, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    team_record = _make_team_record("team-1", ["ag-new"])
    mock_team_table.find_many = AsyncMock(return_value=[team_record])
    mock_team_table.find_unique = AsyncMock(return_value=team_record)

    resp = client.post(
        "/v1/access_group",
        json={"access_group_name": "new-group", "assigned_team_ids": ["team-1"]},
    )
    assert resp.status_code == 201
    mock_team_table.update.assert_not_awaited()


# ---------------------------------------------------------------------------
# Sync tests: UPDATE
# ---------------------------------------------------------------------------


def test_update_access_group_syncs_added_teams(client_and_mocks):
    """Update adds access_group_id to newly assigned teams."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    existing = _make_access_group_record(access_group_id="ag-update", assigned_team_ids=["team-existing"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    team_record = _make_team_record("team-new")
    mock_team_table.find_many = AsyncMock(return_value=[_make_team_record("team-existing", ["ag-update"]), team_record])
    mock_team_table.find_unique = AsyncMock(return_value=team_record)

    resp = client.put(
        "/v1/access_group/ag-update",
        json={"assigned_team_ids": ["team-existing", "team-new"]},
    )
    assert resp.status_code == 200

    mock_team_table.find_unique.assert_awaited_once_with(where={"team_id": "team-new"})
    mock_team_table.update.assert_awaited_once()
    call_kwargs = mock_team_table.update.call_args.kwargs
    assert call_kwargs["where"] == {"team_id": "team-new"}
    assert "ag-update" in call_kwargs["data"]["access_group_ids"]


def test_update_access_group_rejects_nonexistent_team(client_and_mocks):
    """Update refuses to store a team id that does not resolve to a team row and leaves the group untouched."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    existing = _make_access_group_record(access_group_id="ag-update", assigned_team_ids=["team-existing"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)
    mock_team_table.find_many = AsyncMock(return_value=[_make_team_record("team-existing", ["ag-update"])])

    resp = client.put(
        "/v1/access_group/ag-update",
        json={"assigned_team_ids": ["team-existing", "team-ghost"]},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Unknown team ids: team-ghost"
    mock_access_group_table.update.assert_not_awaited()
    mock_team_table.update.assert_not_awaited()


def test_update_access_group_syncs_removed_teams(client_and_mocks):
    """Update removes access_group_id from de-assigned teams."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    existing = _make_access_group_record(access_group_id="ag-update", assigned_team_ids=["team-keep", "team-remove"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    team_to_remove = _make_team_record("team-remove", ["ag-update"])
    mock_team_table.find_many = AsyncMock(return_value=[_make_team_record("team-keep", ["ag-update"]), team_to_remove])
    mock_team_table.find_unique = AsyncMock(return_value=team_to_remove)

    resp = client.put(
        "/v1/access_group/ag-update",
        json={"assigned_team_ids": ["team-keep"]},
    )
    assert resp.status_code == 200

    mock_team_table.find_unique.assert_awaited_once_with(where={"team_id": "team-remove"})
    mock_team_table.update.assert_awaited_once()
    call_kwargs = mock_team_table.update.call_args.kwargs
    assert call_kwargs["where"] == {"team_id": "team-remove"}
    assert "ag-update" not in call_kwargs["data"]["access_group_ids"]


def test_update_access_group_detaches_team_the_mirror_missed(client_and_mocks):
    """Update removes the group from a team that carries it but was never written to the stored column."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    existing = _make_access_group_record(access_group_id="ag-update", assigned_team_ids=["team-keep"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    unmirrored = _make_team_record("team-unmirrored", ["ag-update", "ag-other"])
    mock_team_table.find_many = AsyncMock(return_value=[_make_team_record("team-keep", ["ag-update"]), unmirrored])
    mock_team_table.find_unique = AsyncMock(return_value=unmirrored)

    resp = client.put("/v1/access_group/ag-update", json={"assigned_team_ids": ["team-keep"]})
    assert resp.status_code == 200

    mock_team_table.find_unique.assert_awaited_once_with(where={"team_id": "team-unmirrored"})
    mock_team_table.update.assert_awaited_once()
    call_kwargs = mock_team_table.update.call_args.kwargs
    assert call_kwargs["where"] == {"team_id": "team-unmirrored"}
    assert tuple(call_kwargs["data"]["access_group_ids"]) == ("ag-other",)


def test_update_access_group_no_team_sync_when_ids_not_in_payload(client_and_mocks):
    """Update does not sync teams when assigned_team_ids is absent from the payload."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    existing = _make_access_group_record(access_group_id="ag-update", assigned_team_ids=["team-1"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    resp = client.put("/v1/access_group/ag-update", json={"description": "new desc"})
    assert resp.status_code == 200

    mock_team_table.find_unique.assert_not_awaited()
    mock_team_table.update.assert_not_awaited()


def test_update_access_group_syncs_added_keys(client_and_mocks):
    """Update adds access_group_id to newly assigned keys."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    existing = _make_access_group_record(access_group_id="ag-update", assigned_key_ids=["old-token"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    key_record = MagicMock()
    key_record.token = "new-token"
    key_record.key_alias = None
    key_record.access_group_ids = []
    mock_key_table.find_many = AsyncMock(return_value=[_make_key_record("old-token"), key_record])
    mock_key_table.find_unique = AsyncMock(return_value=key_record)

    resp = client.put(
        "/v1/access_group/ag-update",
        json={"assigned_key_ids": ["old-token", "new-token"]},
    )
    assert resp.status_code == 200

    mock_key_table.find_unique.assert_awaited_once_with(where={"token": "new-token"})
    mock_key_table.update.assert_awaited_once()
    call_kwargs = mock_key_table.update.call_args.kwargs
    assert call_kwargs["where"] == {"token": "new-token"}
    assert "ag-update" in call_kwargs["data"]["access_group_ids"]


def test_update_access_group_rejects_nonexistent_key(client_and_mocks: _ClientAndMocks) -> None:
    """Update refuses to store a key id that does not resolve to a key row and leaves the group untouched."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    existing = _make_access_group_record(access_group_id="ag-update", assigned_key_ids=["old-token"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)
    mock_key_table.find_many = AsyncMock(return_value=[_make_key_record("old-token")])

    resp = client.put(
        "/v1/access_group/ag-update",
        json={"assigned_key_ids": ["old-token", "key-ghost"]},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Unknown key ids: key-ghost"
    mock_access_group_table.update.assert_not_awaited()
    mock_key_table.update.assert_not_awaited()


def test_update_access_group_returns_404_when_group_missing_even_with_nonexistent_key(
    client_and_mocks: _ClientAndMocks,
) -> None:
    """Update reports 404 for a missing group before rejecting unknown key ids."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_access_group_table.find_unique = AsyncMock(return_value=None)
    mock_prisma.db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])

    resp = client.put(
        "/v1/access_group/missing-ag",
        json={"assigned_key_ids": ["key-ghost"]},
    )
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Access group 'missing-ag' not found"
    mock_access_group_table.update.assert_not_awaited()


def test_update_access_group_hashes_raw_assigned_key_ids(client_and_mocks: _ClientAndMocks) -> None:
    """Update hashes raw sk- keys before storing and syncing key membership."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    raw_key = "-".join(("sk", "update", "raw", "789"))
    hashed_key = sha256(raw_key.encode()).hexdigest()
    existing = _make_access_group_record(access_group_id="ag-update", assigned_key_ids=[])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)
    key_record = types.SimpleNamespace(token=hashed_key, access_group_ids=[], key_alias=None)
    mock_key_table.find_many = AsyncMock(return_value=[key_record])
    mock_key_table.find_unique = AsyncMock(return_value=key_record)

    resp = client.put(
        "/v1/access_group/ag-update",
        json={"assigned_key_ids": [raw_key]},
    )
    assert resp.status_code == 200
    assert resp.json()["assigned_key_ids"] == [hashed_key]
    assert mock_access_group_table.update.call_args.kwargs["data"]["assigned_key_ids"] == [hashed_key]
    mock_key_table.find_unique.assert_awaited_once_with(where={"token": hashed_key})
    mock_key_table.update.assert_awaited_once()
    assert mock_key_table.update.call_args.kwargs["where"] == {"token": hashed_key}


def test_update_access_group_locks_group_before_all_touched_keys_in_sorted_order(
    client_and_mocks: _ClientAndMocks,
) -> None:
    """Update locks the access group before locking both added and removed keys in COLLATE C order."""
    client, mock_prisma, mock_access_group_table, *_ = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    existing = _make_access_group_record(access_group_id="ag-lock", assigned_key_ids=["key-a"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)
    key_a = types.SimpleNamespace(token="key-a", access_group_ids=["ag-lock"], key_alias=None)
    key_b = types.SimpleNamespace(token="key-b", access_group_ids=[], key_alias=None)
    mock_key_table.find_many = AsyncMock(return_value=[key_a, key_b])
    mock_key_table.find_unique = AsyncMock(side_effect=lambda *, where: key_a if where["token"] == "key-a" else key_b)

    recorded_queries: list[tuple[str, tuple[object, ...]]] = []
    orig_tx = mock_prisma.db.tx

    @asynccontextmanager
    async def recording_tx():
        async with orig_tx() as tx:
            orig_query_raw = tx.query_raw

            async def wrapped_query_raw(sql: str, *args: object) -> object:
                recorded_queries.append((sql, args))
                return await orig_query_raw(sql, *args)

            tx.query_raw = wrapped_query_raw
            yield tx

    mock_prisma.db.tx = recording_tx

    resp = client.put("/v1/access_group/ag-lock", json={"assigned_key_ids": ["key-b"]})
    assert resp.status_code == 200

    for_update_calls = [(sql, args) for sql, args in recorded_queries if "FOR UPDATE" in sql]
    tables_locked = [
        "group" if "LiteLLM_AccessGroupTable" in sql else "key"
        for sql, _ in for_update_calls
        if "LiteLLM_AccessGroupTable" in sql or "LiteLLM_VerificationToken" in sql
    ]
    assert tables_locked == ["group", "key"], f"Expected group locked before keys, got {tables_locked}"
    key_lock_sql, key_lock_args = next(
        (sql, args) for sql, args in for_update_calls if "LiteLLM_VerificationToken" in sql
    )
    assert 'ORDER BY token COLLATE "C" FOR UPDATE' in key_lock_sql
    assert set(key_lock_args[0]) == {"key-a", "key-b"}


def test_update_access_group_syncs_removed_keys(client_and_mocks):
    """Update removes access_group_id from de-assigned keys."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    existing = _make_access_group_record(access_group_id="ag-update", assigned_key_ids=["keep-token", "remove-token"])
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    key_to_remove = MagicMock()
    key_to_remove.token = "remove-token"
    key_to_remove.access_group_ids = ["ag-update"]
    mock_key_table.find_many = AsyncMock(return_value=[_make_key_record("keep-token"), key_to_remove])
    mock_key_table.find_unique = AsyncMock(return_value=key_to_remove)

    resp = client.put(
        "/v1/access_group/ag-update",
        json={"assigned_key_ids": ["keep-token"]},
    )
    assert resp.status_code == 200

    mock_key_table.find_unique.assert_awaited_once_with(where={"token": "remove-token"})
    mock_key_table.update.assert_awaited_once()
    call_kwargs = mock_key_table.update.call_args.kwargs
    assert call_kwargs["where"] == {"token": "remove-token"}
    assert "ag-update" not in call_kwargs["data"]["access_group_ids"]


# ---------------------------------------------------------------------------
# Sync tests: DELETE (out-of-sync data handling)
# ---------------------------------------------------------------------------


def test_delete_access_group_handles_out_of_sync_assigned_teams(client_and_mocks):
    """Delete includes teams from assigned_team_ids even when not found by hasSome query."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_team_table = mock_prisma.db.litellm_teamtable

    # Access group has assigned_team_ids but the team's access_group_ids is not synced
    existing = _make_access_group_record(
        access_group_id="ag-to-delete",
        assigned_team_ids=["team-out-of-sync"],
    )
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    out_of_sync_team = MagicMock()
    out_of_sync_team.team_id = "team-out-of-sync"
    out_of_sync_team.access_group_ids = []  # already clean, no update needed
    mock_team_table.find_many = AsyncMock(return_value=[out_of_sync_team])
    mock_team_table.find_unique = AsyncMock(return_value=out_of_sync_team)

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 204

    # find_unique is called for the out-of-sync team (included via union with assigned_team_ids)
    mock_team_table.find_unique.assert_awaited_once_with(where={"team_id": "team-out-of-sync"})
    # No update needed since team's access_group_ids doesn't contain "ag-to-delete"
    mock_team_table.update.assert_not_awaited()


def test_delete_access_group_handles_out_of_sync_assigned_keys(client_and_mocks):
    """Delete includes keys from assigned_key_ids even when not found by hasSome query."""
    client, mock_prisma, mock_access_group_table, mock_cache, mock_proxy_logging = client_and_mocks
    mock_key_table = mock_prisma.db.litellm_verificationtoken

    existing = _make_access_group_record(
        access_group_id="ag-to-delete",
        assigned_key_ids=["token-out-of-sync"],
    )
    mock_access_group_table.find_unique = AsyncMock(return_value=existing)

    mock_key_table.find_many = AsyncMock(return_value=[])

    out_of_sync_key = MagicMock()
    out_of_sync_key.token = "token-out-of-sync"
    out_of_sync_key.access_group_ids = []
    mock_key_table.find_unique = AsyncMock(return_value=out_of_sync_key)

    resp = client.delete("/v1/access_group/ag-to-delete")
    assert resp.status_code == 204

    mock_key_table.find_unique.assert_awaited_once_with(where={"token": "token-out-of-sync"})
    mock_key_table.update.assert_not_awaited()


def test_update_access_group_null_assigned_ids_treated_as_empty(client_and_mocks):
    """Update with explicit null for assigned_*_ids clears the list and writes [] to DB."""
    client, _, mock_table, *_ = client_and_mocks

    existing = _make_access_group_record(
        access_group_id="ag-update",
        assigned_team_ids=["team-1"],
        assigned_key_ids=["key-1"],
    )
    mock_table.find_unique = AsyncMock(return_value=existing)

    # Sending null for assigned_team_ids and assigned_key_ids
    resp = client.put(
        "/v1/access_group/ag-update",
        json={"assigned_team_ids": None, "assigned_key_ids": None},
    )
    assert resp.status_code == 200

    # Verify the DB update was called with [] (not null) for list fields
    update_call_kwargs = mock_table.update.call_args.kwargs
    assert update_call_kwargs["data"]["assigned_team_ids"] == []
    assert update_call_kwargs["data"]["assigned_key_ids"] == []


# ---------------------------------------------------------------------------
# Resolved resource names (LIT-6594)
# ---------------------------------------------------------------------------


def _make_vector_store_record(vector_store_id: str, vector_store_name: str | None = None) -> types.SimpleNamespace:
    return types.SimpleNamespace(vector_store_id=vector_store_id, vector_store_name=vector_store_name)


def _mock_resource_tables(
    mock_prisma: MagicMock,
    *,
    mcp_servers: Sequence[object] = (),
    agents: Sequence[object] = (),
    vector_stores: Sequence[object] = (),
    teams: Sequence[object] = (),
    keys: Sequence[object] = (),
) -> None:
    mock_prisma.db.litellm_mcpservertable.find_many = AsyncMock(return_value=list(mcp_servers))
    mock_prisma.db.litellm_agentstable.find_many = AsyncMock(return_value=list(agents))
    mock_prisma.db.litellm_managedvectorstorestable.find_many = AsyncMock(return_value=list(vector_stores))
    mock_prisma.db.litellm_teamtable.find_many = AsyncMock(return_value=list(teams))
    mock_prisma.db.litellm_verificationtoken.find_many = AsyncMock(return_value=list(keys))


@pytest.mark.parametrize("base_path", ACCESS_GROUP_PATHS)
def test_get_access_group_resolves_resource_names(client_and_mocks, base_path):
    """Every id list gets a sibling list of {id, name}; name is null when the id has no alias or no longer resolves."""
    client, mock_prisma, mock_table, *_ = client_and_mocks
    mock_table.find_unique = AsyncMock(
        return_value=_make_access_group_record(
            access_group_id="ag-123",
            access_mcp_server_ids=["mcp-a", "mcp-b", "mcp-ghost"],
            access_agent_ids=["agent-a", "agent-ghost"],
            access_vector_store_ids=["store-a", "store-unnamed", "store-ghost"],
            assigned_team_ids=["team-a", "team-b"],
            assigned_key_ids=["key-a", "key-b"],
        )
    )
    _mock_resource_tables(
        mock_prisma,
        mcp_servers=[
            _make_mcp_server_record("mcp-a", alias="GitHub"),
            _make_mcp_server_record("mcp-b", server_name="jira_tools"),
        ],
        agents=[_make_agent_record("agent-a", "support-bot")],
        vector_stores=[
            _make_vector_store_record("store-a", "Parks knowledge base"),
            _make_vector_store_record("store-unnamed"),
        ],
        teams=[
            _make_team_record("team-a", ["ag-123"], team_alias="Platform"),
            _make_team_record("team-b", ["ag-123"]),
        ],
        keys=[_make_key_record("key-a", key_alias="ci-key"), _make_key_record("key-b")],
    )

    resp = client.get(f"{base_path}/ag-123")
    assert resp.status_code == 200
    body = resp.json()
    assert body["access_mcp_servers"] == [
        {"id": "mcp-a", "name": "GitHub"},
        {"id": "mcp-b", "name": "jira_tools"},
        {"id": "mcp-ghost", "name": None},
    ]
    assert body["access_agents"] == [{"id": "agent-a", "name": "support-bot"}, {"id": "agent-ghost", "name": None}]
    assert body["access_vector_stores"] == [
        {"id": "store-a", "name": "Parks knowledge base"},
        {"id": "store-unnamed", "name": None},
        {"id": "store-ghost", "name": None},
    ]
    assert body["access_vector_store_ids"] == ["store-a", "store-unnamed", "store-ghost"]
    assert body["assigned_teams"] == [{"id": "team-a", "name": "Platform"}, {"id": "team-b", "name": None}]
    assert body["assigned_keys"] == [{"id": "key-a", "name": "ci-key"}, {"id": "key-b", "name": None}]
    assert body["access_mcp_server_ids"] == ["mcp-a", "mcp-b", "mcp-ghost"]
    assert body["assigned_team_ids"] == ["team-a", "team-b"]

    mcp_where = mock_prisma.db.litellm_mcpservertable.find_many.call_args.kwargs["where"]
    assert sorted(mcp_where["server_id"]["in"]) == ["mcp-a", "mcp-b", "mcp-ghost"]
    agent_where = mock_prisma.db.litellm_agentstable.find_many.call_args.kwargs["where"]
    assert sorted(agent_where["agent_id"]["in"]) == ["agent-a", "agent-ghost"]
    store_where = mock_prisma.db.litellm_managedvectorstorestable.find_many.call_args.kwargs["where"]
    assert sorted(store_where["vector_store_id"]["in"]) == ["store-a", "store-ghost", "store-unnamed"]
    key_where = mock_prisma.db.litellm_verificationtoken.find_many.call_args.kwargs["where"]
    assert sorted(key_where["token"]["in"]) == ["key-a", "key-b"]


def test_list_access_groups_resolves_names_with_one_query_per_table(client_and_mocks):
    """List batches every group's ids into one lookup per table and attributes names back to the right group."""
    client, mock_prisma, mock_table, *_ = client_and_mocks
    mock_table.find_many = AsyncMock(
        return_value=[
            _make_access_group_record(
                access_group_id="ag-1",
                access_mcp_server_ids=["mcp-a"],
                access_agent_ids=["agent-a"],
                access_vector_store_ids=["store-a"],
                assigned_key_ids=["key-a"],
            ),
            _make_access_group_record(
                access_group_id="ag-2",
                access_mcp_server_ids=["mcp-b"],
                access_agent_ids=["agent-b"],
                access_vector_store_ids=["store-b"],
                assigned_key_ids=["key-b"],
            ),
        ]
    )
    _mock_resource_tables(
        mock_prisma,
        mcp_servers=[_make_mcp_server_record("mcp-a", alias="A"), _make_mcp_server_record("mcp-b", alias="B")],
        agents=[_make_agent_record("agent-a", "Agent A"), _make_agent_record("agent-b", "Agent B")],
        vector_stores=[
            _make_vector_store_record("store-a", "Store A"),
            _make_vector_store_record("store-b", "Store B"),
        ],
        keys=[_make_key_record("key-a", key_alias="Key A"), _make_key_record("key-b", key_alias="Key B")],
    )

    resp = client.get("/v1/access_group")
    assert resp.status_code == 200
    first, second = resp.json()
    assert first["access_mcp_servers"] == [{"id": "mcp-a", "name": "A"}]
    assert first["access_agents"] == [{"id": "agent-a", "name": "Agent A"}]
    assert first["access_vector_stores"] == [{"id": "store-a", "name": "Store A"}]
    assert first["assigned_keys"] == [{"id": "key-a", "name": "Key A"}]
    assert second["access_mcp_servers"] == [{"id": "mcp-b", "name": "B"}]
    assert second["access_agents"] == [{"id": "agent-b", "name": "Agent B"}]
    assert second["access_vector_stores"] == [{"id": "store-b", "name": "Store B"}]
    assert second["assigned_keys"] == [{"id": "key-b", "name": "Key B"}]

    for table, column in (
        (mock_prisma.db.litellm_mcpservertable, "server_id"),
        (mock_prisma.db.litellm_agentstable, "agent_id"),
        (mock_prisma.db.litellm_managedvectorstorestable, "vector_store_id"),
        (mock_prisma.db.litellm_verificationtoken, "token"),
    ):
        table.find_many.assert_awaited_once()
        assert len(table.find_many.call_args.kwargs["where"][column]["in"]) == 2


def test_list_access_groups_skips_lookups_when_nothing_to_resolve(client_and_mocks):
    """Groups with no MCP servers, agents or keys must not trigger an empty IN () query per table."""
    client, mock_prisma, mock_table, *_ = client_and_mocks
    mock_table.find_many = AsyncMock(
        return_value=[
            _make_access_group_record(access_group_id="ag-1"),
            _make_access_group_record(access_group_id="ag-2"),
        ]
    )

    resp = client.get("/v1/access_group")
    assert resp.status_code == 200
    assert all(group["access_mcp_servers"] == [] and group["assigned_keys"] == [] for group in resp.json())
    assert all(group["access_vector_stores"] == [] for group in resp.json())

    mock_prisma.db.litellm_mcpservertable.find_many.assert_not_awaited()
    mock_prisma.db.litellm_agentstable.find_many.assert_not_awaited()
    mock_prisma.db.litellm_managedvectorstorestable.find_many.assert_not_awaited()
    mock_prisma.db.litellm_verificationtoken.find_many.assert_not_awaited()


def test_create_access_group_response_carries_resolved_names(client_and_mocks):
    """The create response already shows names so the UI never has to refetch to label what it just saved."""
    client, mock_prisma, *_ = client_and_mocks
    team_record = _make_team_record("team-1", team_alias="Platform")
    mock_prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_record)
    _mock_resource_tables(
        mock_prisma,
        mcp_servers=[_make_mcp_server_record("mcp-a", alias="GitHub")],
        agents=[_make_agent_record("agent-a", "support-bot")],
        vector_stores=[_make_vector_store_record("store-a", "Parks knowledge base")],
        teams=[team_record],
    )

    resp = client.post(
        "/v1/access_group",
        json={
            "access_group_name": "new-group",
            "access_mcp_server_ids": ["mcp-a"],
            "access_agent_ids": ["agent-a"],
            "access_vector_store_ids": ["store-a"],
            "assigned_team_ids": ["team-1"],
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["access_mcp_servers"] == [{"id": "mcp-a", "name": "GitHub"}]
    assert body["access_agents"] == [{"id": "agent-a", "name": "support-bot"}]
    assert body["access_vector_stores"] == [{"id": "store-a", "name": "Parks knowledge base"}]
    assert body["assigned_teams"] == [{"id": "team-1", "name": "Platform"}]


def test_update_access_group_response_carries_resolved_names(client_and_mocks):
    """The update response reflects the new ids with their names, not the pre-update state."""
    client, mock_prisma, mock_table, *_ = client_and_mocks
    mock_table.find_unique = AsyncMock(
        return_value=_make_access_group_record(access_group_id="ag-update", access_mcp_server_ids=["mcp-old"])
    )
    _mock_resource_tables(
        mock_prisma,
        mcp_servers=[_make_mcp_server_record("mcp-new", alias="Linear")],
        agents=[_make_agent_record("agent-a", "support-bot")],
        vector_stores=[_make_vector_store_record("store-new", "HR policies")],
    )

    resp = client.put(
        "/v1/access_group/ag-update",
        json={
            "access_mcp_server_ids": ["mcp-new"],
            "access_agent_ids": ["agent-a"],
            "access_vector_store_ids": ["store-new"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["access_mcp_servers"] == [{"id": "mcp-new", "name": "Linear"}]
    assert body["access_agents"] == [{"id": "agent-a", "name": "support-bot"}]
    assert body["access_vector_stores"] == [{"id": "store-new", "name": "HR policies"}]
    assert body["access_mcp_server_ids"] == ["mcp-new"]


def test_get_access_group_names_a_vector_store_declared_in_the_config_file(
    client_and_mocks: _ClientAndMocks, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A config-declared store has no row, so its name comes from the registry the config file filled."""
    client, _, mock_table, *_ = client_and_mocks
    mock_table.find_unique = AsyncMock(
        return_value=_make_access_group_record(access_vector_store_ids=["store-config", "store-loaded"])
    )
    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            [
                {
                    "vector_store_id": "store-config",
                    "custom_llm_provider": "openai",
                    "vector_store_name": "Config store",
                    "is_config": True,
                },
                {"vector_store_id": "store-loaded", "custom_llm_provider": "openai", "vector_store_name": "stale"},
            ]
        ),
    )

    resp = client.get("/v1/access_group/ag-123")
    assert resp.status_code == 200
    assert resp.json()["access_vector_stores"] == [
        {"id": "store-config", "name": "Config store"},
        {"id": "store-loaded", "name": None},
    ]


def test_create_access_group_persists_mcp_tool_permissions_as_json(client_and_mocks):
    """Tool allowlists are stored on the group as JSON, an explicit [] survives as a deny-all entry."""
    client, _, mock_table, *_ = client_and_mocks
    tool_permissions = {"mcp-1": ["read_file"], "mcp-2": []}

    resp = client.post(
        "/v1/access_group",
        json={
            "access_group_name": "tools",
            "access_mcp_server_ids": ["mcp-1", "mcp-2"],
            "mcp_tool_permissions": tool_permissions,
        },
    )

    assert resp.status_code == 201, resp.text
    written = mock_table.create.await_args.kwargs["data"]
    assert written["mcp_tool_permissions"].data == tool_permissions


def test_create_access_group_without_tool_permissions_writes_null(client_and_mocks):
    client, _, mock_table, *_ = client_and_mocks

    resp = client.post("/v1/access_group", json={"access_group_name": "servers-only", "access_mcp_server_ids": ["m"]})

    assert resp.status_code == 201, resp.text
    assert mock_table.create.await_args.kwargs["data"]["mcp_tool_permissions"].data is None


@pytest.mark.parametrize("tool_permissions", [{"mcp-1": ["a", "b"]}, {"mcp-1": []}, None])
def test_update_access_group_writes_mcp_tool_permissions(client_and_mocks, tool_permissions):
    client, _, mock_table, *_ = client_and_mocks
    mock_table.find_unique = AsyncMock(return_value=_make_access_group_record(access_group_id="ag-update"))

    resp = client.put("/v1/access_group/ag-update", json={"mcp_tool_permissions": tool_permissions})

    assert resp.status_code == 200, resp.text
    written = mock_table.update.await_args.kwargs["data"]["mcp_tool_permissions"]
    assert written.data == tool_permissions


def test_update_access_group_leaves_tool_permissions_alone_when_not_sent(client_and_mocks):
    client, _, mock_table, *_ = client_and_mocks
    mock_table.find_unique = AsyncMock(return_value=_make_access_group_record(access_group_id="ag-update"))

    resp = client.put("/v1/access_group/ag-update", json={"description": "x"})

    assert resp.status_code == 200, resp.text
    assert "mcp_tool_permissions" not in mock_table.update.await_args.kwargs["data"]


def test_get_access_group_returns_mcp_tool_permissions(client_and_mocks):
    client, _, mock_table, *_ = client_and_mocks
    record = _make_access_group_record(access_group_id="ag-tools", access_mcp_server_ids=["mcp-1"])
    record.dict = lambda: {**record.model_dump(), "mcp_tool_permissions": {"mcp-1": []}}
    mock_table.find_unique = AsyncMock(return_value=record)

    resp = client.get("/v1/access_group/ag-tools")

    assert resp.status_code == 200, resp.text
    assert resp.json()["mcp_tool_permissions"] == {"mcp-1": []}


def test_create_access_group_persists_and_returns_skill_names(client_and_mocks):
    client, _, mock_table, *_ = client_and_mocks

    resp = client.post(
        "/v1/access_group",
        json={"access_group_name": "skills-group", "access_skill_names": ["private-plugin", "other-plugin"]},
    )

    assert resp.status_code == 201
    assert resp.json()["access_skill_names"] == ["private-plugin", "other-plugin"]
    assert mock_table.create.await_args.kwargs["data"]["access_skill_names"] == ["private-plugin", "other-plugin"]


def test_create_access_group_without_skills_stores_empty_list(client_and_mocks):
    client, _, mock_table, *_ = client_and_mocks

    resp = client.post("/v1/access_group", json={"access_group_name": "plain-group"})

    assert resp.status_code == 201
    assert resp.json()["access_skill_names"] == []
    assert mock_table.create.await_args.kwargs["data"]["access_skill_names"] == []


@pytest.mark.parametrize(
    ("update_payload", "expected_skills"),
    [
        ({"access_skill_names": ["private-plugin"]}, ["private-plugin"]),
        ({"access_skill_names": []}, []),
        ({"access_skill_names": None}, []),
    ],
)
def test_update_access_group_writes_skill_names(client_and_mocks, update_payload, expected_skills):
    client, _, mock_table, *_ = client_and_mocks
    mock_table.find_unique = AsyncMock(
        return_value=_make_access_group_record(access_group_id="ag-skills", access_skill_names=["old-plugin"])
    )

    resp = client.put("/v1/access_group/ag-skills", json=update_payload)

    assert resp.status_code == 200
    assert resp.json()["access_skill_names"] == expected_skills
    assert mock_table.update.await_args.kwargs["data"]["access_skill_names"] == expected_skills


def test_create_access_group_persists_and_returns_vector_store_ids(client_and_mocks: _ClientAndMocks) -> None:
    client, _, mock_table, *_ = client_and_mocks

    resp: Final = client.post(
        "/v1/access_group", json={"access_group_name": "stores", "access_vector_store_ids": ["store-a"]}
    )

    assert resp.status_code == 201
    assert resp.json()["access_vector_store_ids"] == ["store-a"]
    assert mock_table.create.await_args.kwargs["data"]["access_vector_store_ids"] == ["store-a"]


@pytest.mark.parametrize(
    ("update_payload", "expected_stores"),
    [
        ({"access_vector_store_ids": ["store-a"]}, ["store-a"]),
        ({"access_vector_store_ids": []}, []),
        ({"access_vector_store_ids": None}, []),
    ],
)
def test_update_access_group_writes_vector_store_ids(
    client_and_mocks: _ClientAndMocks, update_payload: Mapping[str, object], expected_stores: Sequence[str]
) -> None:
    client, _, mock_table, *_ = client_and_mocks
    mock_table.find_unique = AsyncMock(
        return_value=_make_access_group_record(access_group_id="ag-stores", access_vector_store_ids=["old-store"])
    )

    resp: Final = client.put("/v1/access_group/ag-stores", json=update_payload)

    assert resp.status_code == 200
    assert resp.json()["access_vector_store_ids"] == expected_stores
    assert mock_table.update.await_args.kwargs["data"]["access_vector_store_ids"] == expected_stores


def test_update_access_group_without_skill_field_leaves_skills_untouched(client_and_mocks):
    client, _, mock_table, *_ = client_and_mocks
    mock_table.find_unique = AsyncMock(
        return_value=_make_access_group_record(access_group_id="ag-skills", access_skill_names=["old-plugin"])
    )

    resp = client.put("/v1/access_group/ag-skills", json={"description": "renamed"})

    assert resp.status_code == 200
    assert "access_skill_names" not in mock_table.update.await_args.kwargs["data"]


def test_get_and_list_access_group_return_skill_names(client_and_mocks):
    client, _, mock_table, *_ = client_and_mocks
    record = _make_access_group_record(access_group_id="ag-skills", access_skill_names=["private-plugin"])
    mock_table.find_unique = AsyncMock(return_value=record)
    mock_table.find_many = AsyncMock(return_value=[record])

    assert client.get("/v1/access_group/ag-skills").json()["access_skill_names"] == ["private-plugin"]
    assert client.get("/v1/access_group").json()[0]["access_skill_names"] == ["private-plugin"]
