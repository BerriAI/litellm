"""What a role must hold to change an MCP server. Anything not listed here needs a proxy admin. No I/O."""

import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy.management.roles.permissions import Needs, NeedsPermissions, NeedsProxyAdmin, Permission

_LIMITS: Final = frozenset({"rpm", "max_concurrent_requests"})
_METADATA: Final = frozenset({"description", "tool_name_to_description"})
# The endpoint overwrites these whatever the caller sends.
SERVER_MANAGED: Final = frozenset({"server_id", "approval_status", "submitted_by", "submitted_at"})

EDIT_PERMISSION: Final[Mapping[str, Permission]] = MappingProxyType(
    {
        **dict.fromkeys(_LIMITS, Permission.MCP_SERVER_LIMITS_UPDATE),
        **dict.fromkeys(_METADATA, Permission.MCP_SERVER_METADATA_UPDATE),
    }
)
_TEXT_INFO: Final = ("server_name", "description", "logo_url")  # the server lists expect text in these
INFO_PERMISSION: Final[Mapping[str, Permission]] = MappingProxyType(
    dict.fromkeys(_TEXT_INFO, Permission.MCP_SERVER_METADATA_UPDATE)
)


def _needs(names: frozenset[str], table: Mapping[str, Permission]) -> frozenset[Permission] | None:
    """None when a name is in no permission's list."""
    return frozenset(table[name] for name in names) if names <= table.keys() else None


def fields_need(fields: frozenset[str]) -> Needs | None:
    """What the sent fields ask for by name. None when they name nothing, leaving ``mcp_info`` to decide."""
    needed: Final = _needs(fields - SERVER_MANAGED - {"mcp_info"}, EDIT_PERMISSION)
    if needed is None:
        return NeedsProxyAdmin()
    return NeedsPermissions(needed) if needed else None


def _number(written: str) -> float:
    """A browser writes 1.0 back as 1, so a whole float is read as its integer."""
    value: Final = float(written)
    return int(value) if value.is_integer() else value


def written_as(info: Mapping[str, object], key: str) -> str | None:
    """As saved, so that an absent key differs from null and ``0`` from ``false``."""
    if key not in info:
        return None
    return json.dumps(json.loads(json.dumps(info[key]), parse_float=_number), sort_keys=True)


def info_needs(keys: frozenset[str]) -> Needs:
    """What it takes to change these ``mcp_info`` keys."""
    needed: Final = _needs(keys, INFO_PERMISSION)
    return NeedsProxyAdmin() if needed is None else NeedsPermissions(needed)


def not_text(info: Mapping[str, object]) -> Sequence[str]:
    """The keys a role may change whose value the server lists could not show: they expect text."""
    return tuple(
        sorted(name for name in info.keys() & set(_TEXT_INFO) if not isinstance(info[name], (str, type(None))))
    )


def edit_needs(
    fields: frozenset[str],
    *,
    stored: LiteLLM_MCPServerTable,
    merged: LiteLLM_MCPServerTable,
    sent: frozenset[str] = frozenset(),
) -> Needs:
    """``fields`` are the ones the caller sent. A key of ``mcp_info`` counts when the save would change it.

    ``sent`` are the keys that differ from what the caller read. Those count even if they match what is
    stored, so that the answer does not tell whether a guess was right.
    """
    before: Final = stored.mcp_info or {}
    after: Final = merged.mcp_info or {}
    changed: Final = sent | {
        key for key in before.keys() | after.keys() if written_as(before, key) != written_as(after, key)
    }
    by_field: Final = _needs(fields - SERVER_MANAGED - {"mcp_info"}, EDIT_PERMISSION)
    by_info: Final = _needs(changed, INFO_PERMISSION)
    if by_field is None or by_info is None or not by_field | by_info:
        return NeedsProxyAdmin()
    return NeedsPermissions(by_field | by_info)
