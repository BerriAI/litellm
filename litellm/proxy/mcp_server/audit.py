"""Who changed MCP toolsets. A toolset names servers and tools and holds no credential."""

import asyncio
import json
from collections.abc import Mapping
from typing import Final

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy._types import AUDIT_ACTIONS, LitellmTableNames, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_helpers.audit_logs import (
    create_object_audit_log,
    is_audit_logging_enabled,
    track_audit_task,
)
from litellm.types.mcp_server.mcp_toolset import MCPToolset

_STAMPED: Final = frozenset({"updated_at", "updated_by"})


def _toolset_values(toolset: MCPToolset) -> Mapping[str, object]:
    return toolset.model_dump(mode="json", exclude_none=True)


def _changed_fields(before: Mapping[str, object], after: Mapping[str, object]) -> tuple[str, ...]:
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


def audit_mcp_toolset_change(
    action: AUDIT_ACTIONS,
    caller: UserAPIKeyAuth,
    *,
    before: MCPToolset | None = None,
    after: MCPToolset | None = None,
    changed_by: str | None = None,
) -> None:
    """Writes the entry in the background, so a slow audit table never delays the change."""
    subject: Final = after or before
    if subject is None or not is_audit_logging_enabled():
        return
    old: Final = _toolset_values(before) if before else None
    new: Final = _toolset_values(after) if after else None
    track_audit_task(
        asyncio.create_task(
            create_object_audit_log(
                object_id=subject.toolset_id,
                action=action,
                litellm_changed_by=_named_author(caller, changed_by),
                user_api_key_dict=caller,
                litellm_proxy_admin_name=_author_without_user(caller),
                table_name=LitellmTableNames.MCP_TOOLSET_TABLE_NAME,
                before_value=_row(old),
                after_value=_row(new, _changed_fields(old, new) if old and new else None),
            )
        )
    )
