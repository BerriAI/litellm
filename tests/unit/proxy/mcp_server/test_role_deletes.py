from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.mcp_server.role_writes import check_role_deletes

ADMIN_ONLY: Final = (403, {"error": "Only a proxy admin can do this. No role includes it."})
HOLDER: Final = UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(
    frozenset({Permission.MCP_SERVER_DELETE})
)


def _row(**fields: object) -> SimpleNamespace:
    stored: Final = {"server_id": "s", "transport": "http", "url": "https://example.com/mcp", **fields}
    return SimpleNamespace(server_id="s", model_dump=lambda: stored)


def test_a_holder_may_delete_a_remote_server() -> None:
    assert check_role_deletes(_row(), HOLDER) is None


@pytest.mark.parametrize(
    "fields",
    [
        {"transport": "stdio", "command": "npx"},
        {"spec_path": "https://example.com/spec.json"},
        {"auth_type": "aws_sigv4"},
        {"auth_type": "oauth2", "oauth2_flow": "client_credentials"},
        {"transport": "carrier-pigeon"},
    ],
    ids=["program", "spec", "gateway-identity", "gateway-sign-in", "unreadable"],
)
def test_only_a_proxy_admin_deletes_a_server_that_acts_as_the_gateway_or_cannot_be_read(
    fields: dict[str, str],
) -> None:
    row: Final = _row(**fields)

    with pytest.raises(HTTPException) as refused:
        check_role_deletes(row, HOLDER)
    check_role_deletes(row, UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN))

    assert (refused.value.status_code, refused.value.detail) == ADMIN_ONLY


@pytest.mark.parametrize(
    "submitted_by, permissions, refused",
    [
        ("author", (), "Your roles do not include this. Missing: mcp.submission.approve, mcp.submission.read"),
        (
            "author",
            (Permission.MCP_SUBMISSION_APPROVE,),
            "Your roles do not include this. Missing: mcp.submission.read",
        ),
        ("author", (Permission.MCP_SUBMISSION_APPROVE, Permission.MCP_SUBMISSION_READ), None),
        (
            "u",
            (Permission.MCP_SUBMISSION_APPROVE, Permission.MCP_SUBMISSION_READ),
            "Only a proxy admin can do this. No role includes it.",
        ),
        (
            None,
            (Permission.MCP_SUBMISSION_APPROVE, Permission.MCP_SUBMISSION_READ),
            "Only a proxy admin can do this. No role includes it.",
        ),
    ],
    ids=["without-decide", "without-read", "someone-elses", "their-own", "unknown-submitter"],
)
def test_deleting_a_waiting_submission_takes_what_rejecting_it_does(
    submitted_by: str | None, permissions: tuple[Permission, ...], refused: str | None
) -> None:
    caller: Final = HOLDER.with_role_permissions(frozenset((Permission.MCP_SERVER_DELETE, *permissions)))
    row: Final = _row(approval_status="pending_review", submitted_by=submitted_by)
    if refused is None:
        assert check_role_deletes(row, caller) is None
        return

    with pytest.raises(HTTPException) as answered:
        check_role_deletes(row, caller)

    assert answered.value.detail == {"error": refused}


def test_a_holder_without_a_user_does_not_delete_a_waiting_submission() -> None:
    key: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(
        frozenset({Permission.MCP_SERVER_DELETE, Permission.MCP_SUBMISSION_APPROVE, Permission.MCP_SUBMISSION_READ})
    )

    with pytest.raises(HTTPException) as refused:
        check_role_deletes(_row(approval_status="pending_review", submitted_by="author"), key)

    assert (refused.value.status_code, refused.value.detail) == ADMIN_ONLY
