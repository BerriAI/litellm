"""Who changed MCP servers and toolsets. Entries also go to audit callbacks, so none holds a stored secret."""

import asyncio
import json
from collections.abc import Mapping
from typing import Final

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import AUDIT_ACTIONS, LitellmTableNames, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management.roles.feature_flag import roles_enabled
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management_helpers.audit_logs import (
    create_object_audit_log,
    is_audit_logging_enabled,
    role_author,
    track_audit_task,
)
from litellm.proxy.mcp_server.auth_profile_store import AccountsWrite
from litellm.proxy.mcp_server.db import ServerChange, decrypt_credentials
from litellm.proxy.mcp_server.role_view import NEVER, server_shown
from litellm.types.mcp_server.mcp_toolset import MCPToolset

_STAMPED: Final = frozenset({"updated_at", "updated_by"})
# What a health check found, which nobody set and whose error text can quote a credential.
_MEASURED: Final = frozenset({"status", "last_health_check", "health_check_error", "connected_app_reachable"})
# Left out of an entry. A field server_for_role hides holds its default, and teams is not stored on the server, so
# either would read as "it had none". Free-form links can carry a key in their query.
_UNRECORDED: Final = {
    **dict.fromkeys(NEVER | _MEASURED | {"teams", "source_url", "byok_api_key_help_url"}, True),
    "mcp_info": {"logo_url"},
}


def _toolset_values(toolset: MCPToolset) -> Mapping[str, object]:
    return toolset.model_dump(mode="json", exclude_none=True, exclude={"is_config"})


def _changed_fields(before: Mapping[str, object], after: Mapping[str, object]) -> tuple[str, ...]:
    changed: Final = (name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
    return tuple(sorted(name for name in changed if name not in _STAMPED))


def _named_author(caller: UserAPIKeyAuth, changed_by: str | None) -> str | None:
    """Only a proxy admin may act in someone else's name. Anyone else is recorded as themselves."""
    return changed_by if caller.user_role == LitellmUserRoles.PROXY_ADMIN else None


def _author_without_user(caller: UserAPIKeyAuth) -> str:
    """A team's key may belong to no user, and it still must not be recorded as the proxy admin."""
    return role_author(caller) or caller.team_id or LITELLM_PROXY_ADMIN_NAME


def _row(values: Mapping[str, object] | None, changed: tuple[str, ...] | None = None) -> str | None:
    if values is None:
        return None
    return json.dumps(values if changed is None else {**values, "changed_fields": changed})


def _write(
    table: LitellmTableNames,
    object_id: str,
    action: AUDIT_ACTIONS,
    caller: UserAPIKeyAuth,
    changed_by: str | None,
    before: str | None,
    after: str | None,
) -> None:
    """Writes the entry in the background, so a slow audit table never delays the change."""
    track_audit_task(
        asyncio.create_task(
            create_object_audit_log(
                object_id=object_id,
                action=action,
                litellm_changed_by=_named_author(caller, changed_by),
                user_api_key_dict=caller,
                litellm_proxy_admin_name=_author_without_user(caller),
                table_name=table,
                before_value=before,
                after_value=after,
            )
        )
    )


def audit_mcp_toolset_change(
    action: AUDIT_ACTIONS,
    caller: UserAPIKeyAuth,
    *,
    before: MCPToolset | None = None,
    after: MCPToolset | None = None,
    changed_by: str | None = None,
) -> None:
    subject: Final = after or before
    if subject is None or not is_audit_logging_enabled():
        return
    old: Final = _toolset_values(before) if before else None
    new: Final = _toolset_values(after) if after else None
    _write(
        LitellmTableNames.MCP_TOOLSET_TABLE_NAME,
        subject.toolset_id,
        action,
        caller,
        changed_by,
        _row(old),
        _row(new, _changed_fields(old, new) if old and new else None),
    )


def _server_values(server: LiteLLM_MCPServerTable) -> Mapping[str, object]:
    # Read as a role reads it, so that an address saved as a name is left out of the entry too.
    shown: Final = server_shown(server, frozenset({Permission.MCP_SERVER_READ, Permission.MCP_SERVER_CONFIG_READ}))
    values: Final = shown.model_dump(mode="json", exclude=_UNRECORDED, exclude_none=True)
    return {name: value for name, value in values.items() if name != "mcp_info" or value}


def _compared_values(server: LiteLLM_MCPServerTable) -> Mapping[str, object]:
    """Every stored value, hidden ones included. Only the names of those that differ are written."""
    credentials: Final = decrypt_credentials(server.credentials.copy()) if server.credentials else None
    return {**server.model_dump(exclude=set(_MEASURED)), "credentials": credentials}


def audit_mcp_server(
    action: AUDIT_ACTIONS,
    caller: UserAPIKeyAuth,
    changed_by: str | None = None,
    accounts: AccountsWrite | None = None,
) -> ServerChange | None:
    """Hand this to the database write. None while nothing is recorded, so the write reads nothing extra."""
    if not (roles_enabled() and is_audit_logging_enabled()):
        return None

    def record(server_id: str, before: LiteLLM_MCPServerTable | None, after: LiteLLM_MCPServerTable | None) -> None:
        compared: Final = (
            _changed_fields(_compared_values(before), _compared_values(after)) if before and after else None
        )
        # The rows never carry the accounts column, so the write says whether it changed.
        named: Final = ("auth_profiles",) if accounts is not None and accounts.changed else ()
        changed: Final = tuple(sorted((*compared, *named))) if compared is not None else named or None
        _write(
            LitellmTableNames.MCP_SERVER_TABLE_NAME,
            server_id,
            action,
            caller,
            changed_by,
            _row(_server_values(before) if before else None),
            _row(_server_values(after) if after else None, changed),
        )

    return record
