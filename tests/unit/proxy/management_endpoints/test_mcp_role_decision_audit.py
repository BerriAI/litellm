"""A role's decision on a submission is written to the audit log and announced to the other proxies."""

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

import pytest

import litellm
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_AuditLogs, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management_endpoints.mcp_management_endpoints import (
    RejectMCPServerRequest,
    reject_mcp_server_submission,
)
from litellm.proxy.management_helpers import audit_logs
from litellm.proxy.management_helpers.audit_logs import drain_audit_tasks
from tests.unit.proxy.management.roles.role_switch import switch_roles

pytestmark = pytest.mark.usefixtures("row_stores")

NOW: Final = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


class _Servers:
    """The server table, holding one submission."""

    def __init__(self) -> None:
        self.row = LiteLLM_MCPServerTable(
            server_id="s",
            transport="http",
            url="https://mcp.example.com/mcp",
            approval_status="pending_review",
            submitted_by="author",
            updated_at=NOW,
        )

    async def find_unique(self, **_query: object) -> LiteLLM_MCPServerTable:
        return self.row

    async def update_many(self, *, data: dict[str, object], **_query: object) -> int:
        self.row = self.row.model_copy(update=data)
        return 1


@pytest.mark.asyncio
async def test_a_rejection_through_a_role_is_audited_and_published(monkeypatch: pytest.MonkeyPatch) -> None:
    written: Final[list[LiteLLM_AuditLogs]] = []

    async def record(request_data: LiteLLM_AuditLogs) -> None:
        written.append(request_data)

    table: Final = SimpleNamespace(litellm_mcpservertable=_Servers())
    published: Final[list[str]] = []

    async def publish(_channel: str, message: str) -> int:
        published.append(json.loads(message)["object_type"])
        return 1

    redis: Final = SimpleNamespace(namespace=None, init_pubsub_client=lambda: SimpleNamespace(publish=publish))

    @asynccontextmanager
    async def transaction(**_limits: object):
        yield table

    monkeypatch.setattr(audit_logs, "create_audit_log_for_update", record)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", redis)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    switch_roles(monkeypatch, True)
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(tx=transaction), writer_db=table)
    )
    reviewer: Final = UserAPIKeyAuth(user_id="reviewer", user_role=LitellmUserRoles.INTERNAL_USER)

    await reject_mcp_server_submission(
        "s",
        RejectMCPServerRequest(review_notes="no"),
        user_api_key_dict=reviewer.with_role_permissions(
            frozenset({Permission.MCP_SUBMISSION_READ, Permission.MCP_SUBMISSION_APPROVE})
        ),
        expected_updated_at=NOW.isoformat(),
    )
    await drain_audit_tasks()

    (row,) = written
    assert (row.action, row.object_id, row.changed_by) == ("updated", "s", "reviewer")
    assert json.loads(row.updated_values)["approval_status"] == "rejected"
    assert published == ["litellm_mcpservertable"]
