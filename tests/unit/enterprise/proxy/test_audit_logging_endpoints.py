import asyncio
import json
from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from litellm_enterprise.proxy.audit_logging_endpoints import _require_audit_log_admin
from litellm_enterprise.proxy.audit_logging_endpoints import router as audit_router
from litellm_enterprise.types.proxy.audit_logging_endpoints import AuditLogResponse
from pydantic import BaseModel, ConfigDict

import litellm.proxy.proxy_server as _proxy_server_mod
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustUserRepository
from tests.unit.proxy.auth.test_user_api_key_auth_request_flow import (
    _proxy_attrs_for_db_lookup,
    prisma_with_empty_config,
)
from tests.unit.proxy.rust_auth_stores import FakeUserStore

# Create an app with just the audit router for testing
app = FastAPI()
app.include_router(audit_router)
app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role="proxy_admin")
client = TestClient(app)

# Mock data for testing
MOCK_AUDIT_LOG = {
    "id": "test-audit-log-1",
    "updated_at": datetime.utcnow(),
    "changed_by": "test-user",
    "changed_by_api_key": "test-api-key-hash",
    "action": "create",
    "table_name": "test_table",
    "object_id": "test-object-1",
    "before_value": None,
    "updated_values": {"name": "test", "value": 123},
}


@pytest.fixture
def mock_prisma_client():
    with patch("litellm.proxy.proxy_server.prisma_client") as mock:
        mock.db.litellm_auditlog.find_many = AsyncMock()
        mock.db.litellm_auditlog.find_unique = AsyncMock()
        mock.db.litellm_auditlog.count = AsyncMock()
        yield mock


@pytest.mark.asyncio
async def test_get_audit_logs(mock_prisma_client):
    """Test successful retrieval of audit logs with pagination"""
    # Mock the database responses
    mock_prisma_client.db.litellm_auditlog.find_many.return_value = [
        AuditLogResponse(**MOCK_AUDIT_LOG)
    ]
    mock_prisma_client.db.litellm_auditlog.count.return_value = 1

    # Mock the auth dependency
    with patch("litellm.proxy.auth.user_api_key_auth.user_api_key_auth") as mock_auth:
        mock_auth.return_value = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id=None,
            organization_id=None,
            user_role="proxy_admin",
        )

        # Make the request
        response = client.get("/audit?page=1&page_size=10")

        # Assert response
        assert response.status_code == 200
        data = response.json()
        assert "audit_logs" in data
        assert len(data["audit_logs"]) == 1
        assert data["total"] == 1
        assert data["page"] == 1
        assert data["page_size"] == 10
        assert data["total_pages"] == 1

        # Verify the audit log data
        audit_log = data["audit_logs"][0]
        assert audit_log["id"] == MOCK_AUDIT_LOG["id"]
        assert audit_log["action"] == MOCK_AUDIT_LOG["action"]
        assert audit_log["table_name"] == MOCK_AUDIT_LOG["table_name"]


@pytest.mark.asyncio
async def test_get_audit_log_by_id(mock_prisma_client):
    """Test successful retrieval of a specific audit log by ID"""
    # Mock the database response
    mock_prisma_client.db.litellm_auditlog.find_unique.return_value = AuditLogResponse(
        **MOCK_AUDIT_LOG
    )

    # Mock the auth dependency
    with patch("litellm.proxy.auth.user_api_key_auth.user_api_key_auth") as mock_auth:
        mock_auth.return_value = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id=None,
            organization_id=None,
            user_role="proxy_admin",
        )

        # Make the request
        response = client.get(f"/audit/{MOCK_AUDIT_LOG['id']}")

        # Assert response
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == MOCK_AUDIT_LOG["id"]
        assert data["action"] == MOCK_AUDIT_LOG["action"]
        assert data["table_name"] == MOCK_AUDIT_LOG["table_name"]
        assert data["object_id"] == MOCK_AUDIT_LOG["object_id"]


@pytest.mark.asyncio
async def test_get_audit_log_by_id_not_found(mock_prisma_client):
    """Test error handling when audit log is not found"""
    # Mock the database response to return None
    mock_prisma_client.db.litellm_auditlog.find_unique.return_value = None

    # Mock the auth dependency
    with patch("litellm.proxy.auth.user_api_key_auth.user_api_key_auth") as mock_auth:
        mock_auth.return_value = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            team_id=None,
            organization_id=None,
            user_role="proxy_admin",
        )

        # Make the request
        response = client.get("/audit/non-existent-id")

        # Assert response
        assert response.status_code == 404
        data = response.json()
        assert "message" in data["detail"]
        assert "not found" in data["detail"]["message"].lower()


def _list_audit_logs_where(mock_prisma_client: MagicMock, query: str) -> dict[str, object]:
    mock_prisma_client.db.litellm_auditlog.find_many.return_value = []
    mock_prisma_client.db.litellm_auditlog.count.return_value = 0

    response: Final = client.get(f"/audit?{query}")

    assert response.status_code == 200, response.text
    find_many_where: Final = mock_prisma_client.db.litellm_auditlog.find_many.call_args.kwargs["where"]
    assert mock_prisma_client.db.litellm_auditlog.count.call_args.kwargs["where"] == find_many_where
    return find_many_where


def test_search_matches_any_id_column_alongside_the_other_filters(mock_prisma_client):
    where: Final = _list_audit_logs_where(mock_prisma_client, "search=abc-123&action=create&object_team_id=team-1")

    assert where == {
        "action": "create",
        "AND": (
            {
                "OR": [
                    {"before_value": {"path": ["team_id"], "string_contains": "team-1"}},
                    {"updated_values": {"path": ["team_id"], "string_contains": "team-1"}},
                ]
            },
            {
                "OR": (
                    {"id": "abc-123"},
                    {"changed_by": "abc-123"},
                    {"object_id": "abc-123"},
                    {"changed_by_api_key": "abc-123"},
                )
            },
        ),
    }


def test_an_empty_search_leaves_the_where_clause_unchanged(mock_prisma_client):
    where: Final = _list_audit_logs_where(mock_prisma_client, "action=create&search=")

    assert where == {"action": "create"}


class _StoredAuditRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = "old-row-1"
    updated_at: datetime = datetime(2026, 1, 1)
    changed_by: str = "admin"
    changed_by_api_key: str = "hash"
    action: str = "updated"
    table_name: str = "LiteLLM_TeamTable"
    object_id: str = "team-1"
    before_value: object = None
    updated_values: object = None


STORED_SECRET: Final = "-".join(("sk", "abcdef1234567890"))
OLD_TEAM_STATE: Final = {"team_id": "team-1", "max_budget": 5.0, "metadata": {"api_key": STORED_SECRET}}


@pytest.mark.parametrize("field", ["before_value", "updated_values"])
def test_a_row_stored_as_json_text_is_listed_as_an_object_with_keys_masked(
    mock_prisma_client: MagicMock, field: str
) -> None:
    mock_prisma_client.db.litellm_auditlog.find_many.return_value = [
        _StoredAuditRow.model_validate({field: json.dumps(OLD_TEAM_STATE)})
    ]
    mock_prisma_client.db.litellm_auditlog.count.return_value = 1

    response: Final = client.get("/audit?object_id=team-1")

    assert response.status_code == 200, response.text
    listed: Final = response.json()["audit_logs"][0][field]
    assert {name: listed[name] for name in ("team_id", "max_budget")} == {"team_id": "team-1", "max_budget": 5.0}
    assert STORED_SECRET not in response.text


def test_a_row_stored_as_json_text_is_fetched_by_id_as_an_object(mock_prisma_client: MagicMock) -> None:
    mock_prisma_client.db.litellm_auditlog.find_unique.return_value = _StoredAuditRow(
        before_value=json.dumps(OLD_TEAM_STATE)
    )

    response: Final = client.get("/audit/old-row-1")

    assert response.status_code == 200, response.text
    assert response.json()["before_value"]["team_id"] == "team-1"
    assert STORED_SECRET not in response.text


WARNING_IGNORE_ENTRIES: Final = [
    {"id": "debug_logging", "ignore": None},
    {"id": "env_credential_login", "ignore": {"ignored_by": "admin", "ignored_until": "2026-12-10T00:00:00Z"}},
]
NON_OBJECT_STORED_VALUES: Final = (WARNING_IGNORE_ENTRIES, [], 0.5, False, "5m", "true", "null", "0", "")


@pytest.mark.parametrize("field", ["before_value", "updated_values"])
@pytest.mark.parametrize("stored", NON_OBJECT_STORED_VALUES)
def test_a_row_stored_as_a_list_or_scalar_is_listed_with_the_stored_value(
    mock_prisma_client: MagicMock, field: str, stored: object
) -> None:
    mock_prisma_client.db.litellm_auditlog.find_many.return_value = [
        _StoredAuditRow.model_validate({"before_value": {"team_id": "team-1"}}),
        _StoredAuditRow.model_validate({"id": "non-object-row", field: stored}),
    ]
    mock_prisma_client.db.litellm_auditlog.count.return_value = 2

    response: Final = client.get("/audit")

    assert response.status_code == 200, response.text
    assert [log[field] for log in response.json()["audit_logs"] if log["id"] == "non-object-row"] == [stored]


@pytest.mark.parametrize("field", ["before_value", "updated_values"])
@pytest.mark.parametrize("stored", NON_OBJECT_STORED_VALUES)
def test_a_row_stored_as_a_list_or_scalar_is_fetched_by_id_with_the_stored_value(
    mock_prisma_client: MagicMock, field: str, stored: object
) -> None:
    mock_prisma_client.db.litellm_auditlog.find_unique.return_value = _StoredAuditRow.model_validate({field: stored})

    response: Final = client.get("/audit/old-row-1")

    assert response.status_code == 200, response.text
    assert response.json()[field] == stored


@pytest.mark.parametrize("field", ["before_value", "updated_values"])
def test_a_row_stored_as_json_list_text_is_returned_as_the_list(mock_prisma_client: MagicMock, field: str) -> None:
    mock_prisma_client.db.litellm_auditlog.find_unique.return_value = _StoredAuditRow.model_validate(
        {field: json.dumps(WARNING_IGNORE_ENTRIES)}
    )

    response: Final = client.get("/audit/old-row-1")

    assert response.status_code == 200, response.text
    assert response.json()[field] == WARNING_IGNORE_ENTRIES


NATIVE_VALUES_HOLDING_A_SECRET: Final = (
    [{"id": "provider", "api_key": STORED_SECRET}],
    {"team_id": "team-1", "metadata": {"api_key": STORED_SECRET}},
    [[{"api_key": STORED_SECRET}]],
)


@pytest.mark.parametrize("field", ["before_value", "updated_values"])
@pytest.mark.parametrize("stored", NATIVE_VALUES_HOLDING_A_SECRET)
def test_a_row_stored_as_a_native_list_or_object_is_listed_with_keys_masked(
    mock_prisma_client: MagicMock, field: str, stored: object
) -> None:
    mock_prisma_client.db.litellm_auditlog.find_many.return_value = [_StoredAuditRow.model_validate({field: stored})]
    mock_prisma_client.db.litellm_auditlog.count.return_value = 1

    response: Final = client.get("/audit")

    assert response.status_code == 200, response.text
    assert STORED_SECRET not in response.text
    assert type(response.json()["audit_logs"][0][field]) is type(stored)


@pytest.mark.parametrize("field", ["before_value", "updated_values"])
@pytest.mark.parametrize("stored", NATIVE_VALUES_HOLDING_A_SECRET)
def test_a_row_stored_as_a_native_list_or_object_is_fetched_by_id_with_keys_masked(
    mock_prisma_client: MagicMock, field: str, stored: object
) -> None:
    mock_prisma_client.db.litellm_auditlog.find_unique.return_value = _StoredAuditRow.model_validate({field: stored})

    response: Final = client.get("/audit/old-row-1")

    assert response.status_code == 200, response.text
    assert STORED_SECRET not in response.text
    assert type(response.json()[field]) is type(stored)


def _audit_client(role: str | None) -> TestClient:
    role_app: Final = FastAPI()
    role_app.include_router(audit_router)
    role_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role)
    return TestClient(role_app)


@pytest.mark.parametrize("role", ["org_admin", "internal_user", "internal_user_viewer", "team", None])
@pytest.mark.parametrize("path", ["/audit", "/audit/test-audit-log-1"])
def test_non_proxy_admin_roles_cannot_read_audit_logs(
    mock_prisma_client: MagicMock, role: str | None, path: str
) -> None:
    response: Final = _audit_client(role).get(path)

    assert response.status_code == 403, response.text
    mock_prisma_client.db.litellm_auditlog.find_many.assert_not_called()
    mock_prisma_client.db.litellm_auditlog.find_unique.assert_not_called()


@pytest.mark.parametrize("role", ["proxy_admin", "proxy_admin_viewer"])
def test_proxy_admin_and_viewer_roles_can_read_audit_logs(mock_prisma_client: MagicMock, role: str) -> None:
    mock_prisma_client.db.litellm_auditlog.find_many.return_value = [AuditLogResponse(**MOCK_AUDIT_LOG)]
    mock_prisma_client.db.litellm_auditlog.count.return_value = 1
    mock_prisma_client.db.litellm_auditlog.find_unique.return_value = AuditLogResponse(**MOCK_AUDIT_LOG)
    role_client: Final = _audit_client(role)

    list_response: Final = role_client.get("/audit")
    detail_response: Final = role_client.get("/audit/test-audit-log-1")

    assert list_response.status_code == 200, list_response.text
    assert detail_response.status_code == 200, detail_response.text


def _oauth2_audit_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    user_row: LiteLLM_UserTable | None,
    lookup_error: BaseException | None = None,
    database_connected: bool = True,
    settings: Mapping[str, object] = MappingProxyType({}),
    auth_override: UserAPIKeyAuth | None = None,
) -> tuple[TestClient, MagicMock]:
    pending_errors: Final = [lookup_error] if lookup_error is not None else []

    class _UserStore(FakeUserStore):
        async def resolve(
            self,
            user_id: str,
            *,
            sso_user_id: str | None = None,
            user_email: str | None = None,
            email_verified: bool | None = None,
            links_any_user: bool = False,
            use_writer: bool = False,
        ) -> str | None:
            if pending_errors:
                raise pending_errors.pop()
            if user_row is None:
                return None
            return user_row.model_dump_json()

    user_store: Final = _UserStore()
    other_stores: Final = rust_database.repository
    monkeypatch.setattr(
        rust_database,
        "repository",
        lambda kind: user_store if kind is RustUserRepository else other_stores(kind),
    )

    prisma: Final = prisma_with_empty_config()
    row: Final = AuditLogResponse(**MOCK_AUDIT_LOG)
    prisma.db.litellm_auditlog.find_many = AsyncMock(return_value=[row])
    prisma.db.litellm_auditlog.count = AsyncMock(return_value=1)
    prisma.db.litellm_auditlog.find_unique = AsyncMock(return_value=row)

    proxy_attrs: Final = _proxy_attrs_for_db_lookup()
    proxy_attrs["proxy_logging_obj"].service_logging_obj.async_service_success_hook = AsyncMock()
    for name, value in proxy_attrs.items():
        monkeypatch.setattr(_proxy_server_mod, name, value)
    monkeypatch.setattr(_proxy_server_mod, "prisma_client", prisma if database_connected else None)
    monkeypatch.setattr(
        _proxy_server_mod,
        "general_settings",
        {
            "enable_oauth2_proxy_auth": True,
            "trusted_proxy_ranges": ["127.0.0.1/32"],
            "oauth2_config_mappings": {"user_id": "X-User"},
            **settings,
        },
    )

    oauth2_app: Final = FastAPI()
    oauth2_app.include_router(audit_router)

    @oauth2_app.exception_handler(ProxyException)
    async def _handle_proxy_exception(_request: Request, exc: ProxyException) -> JSONResponse:
        return JSONResponse(status_code=int(exc.code), content=exc.to_dict())

    if auth_override is not None:
        oauth2_app.dependency_overrides[user_api_key_auth] = lambda: auth_override
    return TestClient(oauth2_app, client=("127.0.0.1", 12345)), prisma


@pytest.mark.parametrize("role", [LitellmUserRoles.PROXY_ADMIN.value, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value])
@pytest.mark.parametrize("resolve_setting", [{}, {"oauth2_proxy_resolve_user_role": False}])
@pytest.mark.parametrize("path", ["/audit", "/audit/test-audit-log-1"])
def test_oauth2_proxy_db_admins_can_read_audit_logs(
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    resolve_setting: Mapping[str, object],
    path: str,
) -> None:
    test_client, _ = _oauth2_audit_client(
        monkeypatch,
        user_row=LiteLLM_UserTable(user_id="admin-user", user_role=role),
        settings=resolve_setting,
    )

    response: Final = test_client.get(path, headers={"X-User": "admin-user"})

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("user_row", "lookup_error", "database_connected", "auth_override", "expected_status"),
    [
        (LiteLLM_UserTable(user_id="u-1", user_role=LitellmUserRoles.INTERNAL_USER.value), None, True, None, 401),
        (
            LiteLLM_UserTable(user_id="u-1", user_role=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value),
            None,
            True,
            None,
            401,
        ),
        (LiteLLM_UserTable(user_id="u-1", user_role=LitellmUserRoles.ORG_ADMIN.value), None, True, None, 401),
        (LiteLLM_UserTable(user_id="u-1", user_role=None), None, True, None, 401),
        (LiteLLM_UserTable(user_id="u-1", user_role="unknown_role"), None, True, None, 401),
        (None, None, True, None, 401),
        (
            LiteLLM_UserTable(user_id="u-1", user_role=LitellmUserRoles.INTERNAL_USER.value),
            None,
            True,
            UserAPIKeyAuth(user_id="u-1", user_role=None),
            403,
        ),
        (
            LiteLLM_UserTable(user_id="u-1", user_role=LitellmUserRoles.ORG_ADMIN.value),
            None,
            True,
            UserAPIKeyAuth(user_id="u-1", user_role=None),
            403,
        ),
        (
            LiteLLM_UserTable(user_id="u-1", user_role=None),
            None,
            True,
            UserAPIKeyAuth(user_id="u-1", user_role=None),
            403,
        ),
        (
            LiteLLM_UserTable(user_id="u-1", user_role="unknown_role"),
            None,
            True,
            UserAPIKeyAuth(user_id="u-1", user_role=None),
            403,
        ),
        (
            None,
            None,
            True,
            UserAPIKeyAuth(user_id="u-1", user_role=None),
            403,
        ),
        (
            LiteLLM_UserTable(user_id="different-user", user_role=LitellmUserRoles.PROXY_ADMIN.value),
            None,
            True,
            UserAPIKeyAuth(user_id="u-1", user_role=None),
            403,
        ),
        (
            LiteLLM_UserTable(user_id="u-1", user_role=LitellmUserRoles.PROXY_ADMIN.value),
            RuntimeError("db down"),
            True,
            UserAPIKeyAuth(user_id="u-1", user_role=None),
            403,
        ),
        (
            LiteLLM_UserTable(user_id="u-1", user_role=LitellmUserRoles.PROXY_ADMIN.value),
            None,
            False,
            UserAPIKeyAuth(user_id="u-1", user_role=None),
            403,
        ),
        (
            LiteLLM_UserTable(user_id="u-1", user_role=LitellmUserRoles.PROXY_ADMIN.value),
            None,
            True,
            UserAPIKeyAuth(user_id="u-1", user_role=LitellmUserRoles.INTERNAL_USER),
            403,
        ),
    ],
)
@pytest.mark.parametrize("path", ["/audit", "/audit/test-audit-log-1"])
def test_non_admin_and_unresolved_oauth2_proxy_callers_cannot_read_audit_logs(
    monkeypatch: pytest.MonkeyPatch,
    user_row: LiteLLM_UserTable | None,
    lookup_error: BaseException | None,
    database_connected: bool,
    auth_override: UserAPIKeyAuth | None,
    expected_status: int,
    path: str,
) -> None:
    test_client, prisma = _oauth2_audit_client(
        monkeypatch,
        user_row=user_row,
        lookup_error=lookup_error,
        database_connected=database_connected,
        auth_override=auth_override,
    )

    response: Final = test_client.get(path, headers={"X-User": "u-1"})

    assert response.status_code == expected_status, response.text
    prisma.db.litellm_auditlog.find_many.assert_not_called()
    prisma.db.litellm_auditlog.find_unique.assert_not_called()


@pytest.mark.asyncio
async def test_cancelled_audit_log_role_lookup_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    _oauth2_audit_client(monkeypatch, user_row=None, lookup_error=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await _require_audit_log_admin(UserAPIKeyAuth(user_id="u-cancelled", user_role=None))
