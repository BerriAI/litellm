from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import MCPApprovalStatus, NewMCPServerRequest
from litellm.proxy.mcp_server.audit import (
    MCP_SERVER_AUDIT_TABLE,
    build_mcp_server_audit_payload,
    build_prisma_audit_create_data,
    get_mcp_audit_log_by_id,
    project_audit_row_to_v1,
    query_mcp_audit_logs,
    sanitize_server_for_audit,
)
from litellm.proxy.mcp_server.db import (
    approve_mcp_server,
    create_mcp_server_if_identifier_free,
    delete_mcp_server,
    reject_mcp_server,
)
from litellm.types.mcp import MCPAuth, MCPTransport


def test_sanitize_server_for_audit_strips_secrets_and_url_credentials() -> None:
    server = LiteLLM_MCPServerTable(
        server_id="srv-1",
        server_name="payments_mcp",
        alias="payments",
        transport=MCPTransport.http,
        url="https://user:secret@mcp.corp.example.com/v1?api_key=leak",
        auth_type=MCPAuth.bearer_token,
        static_headers={"Authorization": "Bearer secret"},
        credentials={"auth_value": "topsecret", "client_secret": "oauth-secret"},
        env={"API_TOKEN": "env-secret"},
    )
    sanitized = sanitize_server_for_audit(server)
    assert sanitized is not None
    assert sanitized["server_id"] == "srv-1"
    assert sanitized["url_origin"] == "https://mcp.corp.example.com"
    assert "static_headers" not in sanitized
    assert "credentials" not in sanitized
    assert "client_secret" not in sanitized
    assert "env" not in sanitized
    assert "topsecret" not in json.dumps(sanitized)
    assert "leak" not in json.dumps(sanitized)


def test_project_audit_row_rejects_non_mcp_tables() -> None:
    non_mcp_row = SimpleNamespace(
        id="audit-1",
        updated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        changed_by="admin-1",
        action="created",
        table_name="LiteLLM_VerificationToken",
        object_id="key-1",
        before_value=None,
        updated_values=json.dumps({"token": "secret-token"}),
    )
    assert project_audit_row_to_v1(non_mcp_row) is None

    mcp_row = SimpleNamespace(
        id="audit-2",
        updated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        changed_by="mcp-admin-1",
        action="created",
        table_name=MCP_SERVER_AUDIT_TABLE,
        object_id="srv-1",
        before_value=None,
        updated_values=json.dumps({"server_id": "srv-1", "client_secret": "must-not-leak"}),
    )
    projected = project_audit_row_to_v1(mcp_row)
    assert projected is not None
    assert projected.object_id == "srv-1"
    assert projected.after_value == {"server_id": "srv-1"}


@pytest.mark.asyncio
async def test_query_and_get_mcp_audit_logs_enforce_mcp_table_allowlist() -> None:
    mcp_row = SimpleNamespace(
        id="audit-mcp-1",
        updated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        changed_by="reviewer-1",
        action="approved",
        table_name=MCP_SERVER_AUDIT_TABLE,
        object_id="srv-42",
        before_value=json.dumps({"approval_status": "pending_review"}),
        updated_values=json.dumps({"approval_status": "active"}),
    )
    non_mcp_row = SimpleNamespace(
        id="audit-key-1",
        updated_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        changed_by="admin-1",
        action="created",
        table_name="LiteLLM_VerificationToken",
        object_id="key-99",
        before_value=None,
        updated_values=None,
    )

    prisma = MagicMock()
    prisma.db.litellm_auditlog.count = AsyncMock(return_value=1)
    prisma.db.litellm_auditlog.find_many = AsyncMock(return_value=[mcp_row, non_mcp_row])
    prisma.db.litellm_auditlog.find_first = AsyncMock(side_effect=[mcp_row, non_mcp_row])

    result = await query_mcp_audit_logs(prisma, object_id="srv-42")
    assert result.total == 1
    assert len(result.audit_logs) == 1
    assert result.audit_logs[0].id == "audit-mcp-1"
    where_arg = prisma.db.litellm_auditlog.find_many.call_args.kwargs["where"]
    assert "table_name" in where_arg
    assert MCP_SERVER_AUDIT_TABLE in where_arg["table_name"]["in"]

    found = await get_mcp_audit_log_by_id(prisma, "audit-mcp-1")
    assert found is not None
    assert found.id == "audit-mcp-1"

    blocked = await get_mcp_audit_log_by_id(prisma, "audit-key-1")
    assert blocked is None


@pytest.mark.asyncio
async def test_strict_audit_write_failure_rolls_back_server_mutation() -> None:
    committed_rows: list[str] = []

    class _FakeTx:
        def __init__(self) -> None:
            self._staged: list[str] = []
            self.execute_raw = AsyncMock(return_value=0)
            self.litellm_mcpservertable = MagicMock()
            self.litellm_mcpservertable.find_first = AsyncMock(return_value=None)
            self.litellm_mcpservertable.find_unique = AsyncMock(
                return_value=LiteLLM_MCPServerTable(
                    server_id="srv-tx",
                    server_name="tx_server",
                    transport=MCPTransport.http,
                    approval_status=MCPApprovalStatus.pending_review,
                )
            )
            self.litellm_mcpservertable.create = AsyncMock(side_effect=self._create_server)
            self.litellm_mcpservertable.delete = AsyncMock(side_effect=self._delete_server)
            self.litellm_mcpservertable.update = AsyncMock(side_effect=self._update_server)
            self.litellm_auditlog = MagicMock()
            self.litellm_auditlog.create = AsyncMock(side_effect=RuntimeError("audit write failed"))

        async def _create_server(self, data: dict[str, object]) -> LiteLLM_MCPServerTable:
            self._staged.append("create")
            return LiteLLM_MCPServerTable(
                server_id=str(data["server_id"]),
                server_name=str(data.get("server_name") or "tx_server"),
                transport=MCPTransport.http,
                approval_status=MCPApprovalStatus.active,
            )

        async def _delete_server(self, where: dict[str, object]) -> LiteLLM_MCPServerTable:
            self._staged.append("delete")
            return LiteLLM_MCPServerTable(
                server_id=str(where["server_id"]),
                server_name="tx_server",
                transport=MCPTransport.http,
                approval_status=MCPApprovalStatus.active,
            )

        async def _update_server(self, where: dict[str, object], data: dict[str, object]) -> LiteLLM_MCPServerTable:
            self._staged.append("update")
            return LiteLLM_MCPServerTable(
                server_id=str(where["server_id"]),
                server_name="tx_server",
                transport=MCPTransport.http,
                approval_status=MCPApprovalStatus.active,
            )

        async def __aenter__(self) -> _FakeTx:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            if exc_type is None:
                committed_rows.extend(self._staged)
            else:
                self._staged.clear()

    prisma = MagicMock()
    prisma.db.tx = MagicMock(side_effect=lambda: _FakeTx())

    # Create rolls back when audit fails
    with pytest.raises(RuntimeError, match="audit write failed"):
        await create_mcp_server_if_identifier_free(
            prisma,
            NewMCPServerRequest(
                server_id="srv-tx",
                server_name="tx_server",
                transport=MCPTransport.http,
                url="https://mcp.allowed.example.com/mcp",
                auth_type=MCPAuth.none,
            ),
            touched_by="mcp-admin",
            strict_audit_actor="mcp-admin",
        )
    assert committed_rows == []

    # Delete rolls back when audit fails
    with pytest.raises(RuntimeError, match="audit write failed"):
        await delete_mcp_server(
            prisma,
            "srv-tx",
            strict_audit_actor="mcp-admin",
        )
    assert committed_rows == []

    # Approve rolls back when audit fails
    with pytest.raises(RuntimeError, match="audit write failed"):
        await approve_mcp_server(
            prisma,
            "srv-tx",
            touched_by="reviewer-1",
            strict_audit_actor="reviewer-1",
        )
    assert committed_rows == []

    # Reject rolls back when audit fails
    with pytest.raises(RuntimeError, match="audit write failed"):
        await reject_mcp_server(
            prisma,
            "srv-tx",
            touched_by="reviewer-1",
            review_notes="unsafe",
            strict_audit_actor="reviewer-1",
        )
    assert committed_rows == []


def test_build_prisma_audit_create_data_serializes_json_snapshots() -> None:
    payload = build_mcp_server_audit_payload(
        verified_actor="mcp-admin-1",
        action="create",
        object_id="srv-99",
        before=None,
        after=LiteLLM_MCPServerTable(
            server_id="srv-99",
            server_name="docs",
            transport=MCPTransport.http,
            url="https://mcp.allowed.example.com/docs",
        ),
    )
    data = build_prisma_audit_create_data(payload)
    assert data["table_name"] == MCP_SERVER_AUDIT_TABLE
    assert data["object_id"] == "srv-99"
    assert data["action"] == "create"
    assert data["changed_by"] == "mcp-admin-1"
    assert "before_value" not in data
    assert "updated_values" in data
