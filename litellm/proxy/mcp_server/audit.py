"""Who changed MCP servers and toolsets. A row is also sent to audit callbacks, so it holds no stored secret."""

import json
from collections.abc import Mapping
from typing import Final

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import AUDIT_ACTIONS, LitellmTableNames, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management_helpers.audit_logs import create_object_audit_log
from litellm.proxy.mcp_server.db import decrypt_credentials
from litellm.proxy.mcp_server.role_view import server_for_role
from litellm.types.mcp_server.mcp_toolset import MCPToolset

_MEASURED: Final = frozenset({"status", "last_health_check", "health_check_error", "connected_app_reachable"})
_STAMPED: Final = frozenset({"updated_at", "updated_by"})


def _server_values(server: LiteLLM_MCPServerTable) -> Mapping[str, object]:
    shown: Final = server_for_role(server, frozenset({Permission.MCP_SERVER_CONFIG_READ}))
    return shown.model_dump(
        mode="json",
        exclude={
            **dict.fromkeys(_MEASURED | {"source_url", "byok_api_key_help_url"}, True),
            "mcp_info": {"logo_url"},
        },
        exclude_none=True,
    )


def _compared_values(server: LiteLLM_MCPServerTable) -> Mapping[str, object]:
    """Saving a credential again encrypts it to another text, so credentials are compared decrypted."""
    values: Final = server.model_dump(exclude=set(_MEASURED))
    credentials: Final = decrypt_credentials(server.credentials.copy()) if server.credentials else None
    return {**values, "credentials": credentials}


def _toolset_values(toolset: MCPToolset) -> Mapping[str, object]:
    return toolset.model_dump(mode="json", exclude_none=True)


def _changed_fields(before: Mapping[str, object], after: Mapping[str, object]) -> tuple[str, ...]:
    """Names only, from the stored values: a key rotated inside a URL changes no shown value but is listed here."""
    changed: Final = (name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
    return tuple(sorted(name for name in changed if name not in _STAMPED))


def _named_author(caller: UserAPIKeyAuth, changed_by: str | None) -> str | None:
    """Only a proxy admin may act in someone else's name. Anyone else is recorded as themselves."""
    return changed_by if caller.user_role == LitellmUserRoles.PROXY_ADMIN else None


def _author_without_user(caller: UserAPIKeyAuth) -> str:
    """A team's key may belong to no user, and it still must not be recorded as the proxy admin."""
    return caller.team_id or LITELLM_PROXY_ADMIN_NAME


def _row(values: Mapping[str, object] | None, changed: tuple[str, ...] | None = None) -> str | None:
    if values is None:
        return None
    return json.dumps(values if changed is None else {**values, "changed_fields": changed})


async def audit_mcp_server_change(
    action: AUDIT_ACTIONS,
    server_id: str,
    caller: UserAPIKeyAuth,
    *,
    before: LiteLLM_MCPServerTable | None = None,
    after: LiteLLM_MCPServerTable | None = None,
    changed_by: str | None = None,
) -> None:
    await create_object_audit_log(
        object_id=server_id,
        action=action,
        litellm_changed_by=_named_author(caller, changed_by),
        user_api_key_dict=caller,
        litellm_proxy_admin_name=_author_without_user(caller),
        table_name=LitellmTableNames.MCP_SERVER_TABLE_NAME,
        before_value=_row(_server_values(before) if before else None),
        after_value=_row(
            _server_values(after) if after else None,
            _changed_fields(_compared_values(before), _compared_values(after)) if before and after else None,
        ),
    )


async def audit_mcp_toolset_change(
    action: AUDIT_ACTIONS,
    caller: UserAPIKeyAuth,
    *,
    before: MCPToolset | None = None,
    after: MCPToolset | None = None,
    changed_by: str | None = None,
) -> None:
    subject: Final = after or before
    if subject is None:
        return
    old: Final = _toolset_values(before) if before else None
    new: Final = _toolset_values(after) if after else None
    await create_object_audit_log(
        object_id=subject.toolset_id,
        action=action,
        litellm_changed_by=_named_author(caller, changed_by),
        user_api_key_dict=caller,
        litellm_proxy_admin_name=_author_without_user(caller),
        table_name=LitellmTableNames.MCP_TOOLSET_TABLE_NAME,
        before_value=_row(old),
        after_value=_row(new, _changed_fields(old, new) if old and new else None),
    )
