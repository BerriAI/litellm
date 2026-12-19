"""What a role can contain, which roles ship with LiteLLM, and which routes a role can open. No I/O."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Final


class Permission(str, Enum):
    """One operation. A released name never changes meaning: new power is a new name."""

    MCP_SERVER_READ = "mcp.server.read"
    MCP_SERVER_CONFIG_READ = "mcp.server.config.read"


@dataclass(frozen=True, slots=True)
class PermissionInfo:
    description: str
    trusted: bool = False


@dataclass(frozen=True, slots=True)
class BuiltInRole:
    role_id: str
    name: str
    description: str
    permissions: frozenset[Permission]


PERMISSIONS: Final[Mapping[Permission, PermissionInfo]] = MappingProxyType(
    {
        Permission.MCP_SERVER_READ: PermissionInfo("See every MCP server and its tools, without connection settings"),
        Permission.MCP_SERVER_CONFIG_READ: PermissionInfo("See a server's host, header names and sign-in settings"),
    }
)

_VIEWER: Final = frozenset({Permission.MCP_SERVER_READ})

BUILT_IN_ROLES: Final[Mapping[str, BuiltInRole]] = MappingProxyType(
    {
        role.role_id: role
        for role in (BuiltInRole("mcp-viewer", "MCP Viewer", "Sees every MCP server and its tools", _VIEWER),)
    }
)


_BY_NAME: Final = MappingProxyType({permission.value: permission for permission in Permission})


def known_permissions(names: Iterable[str]) -> frozenset[Permission]:
    """A name this version does not know grants nothing: a newer release may have stored it."""
    return frozenset(_BY_NAME[name] for name in names if name in _BY_NAME)
