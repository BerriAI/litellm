"""What a role can contain, which templates a role can start from, and what an operation asks of a caller. No I/O."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Final, TypeAlias


class Permission(str, Enum):
    """One operation. A released name never changes meaning: new power is a new name."""

    MCP_SERVER_READ = "mcp.server.read"
    MCP_SERVER_CONFIG_READ = "mcp.server.config.read"
    MCP_TOOLSET_READ = "mcp.toolset.read"
    MCP_SERVER_HEALTH_RUN = "mcp.server.health.run"
    MCP_SERVER_LIMITS_UPDATE = "mcp.server.limits.update"
    MCP_SERVER_METADATA_UPDATE = "mcp.server.metadata.update"
    MCP_SERVER_CONNECTION_UPDATE = "mcp.server.connection.update"
    MCP_SERVER_CREATE = "mcp.server.create"
    MCP_SERVER_DELETE = "mcp.server.delete"
    MCP_TOOLSET_CREATE = "mcp.toolset.create"
    MCP_TOOLSET_UPDATE = "mcp.toolset.update"
    MCP_TOOLSET_DELETE = "mcp.toolset.delete"
    MCP_SUBMISSION_READ = "mcp.submission.read"
    MCP_SUBMISSION_APPROVE = "mcp.submission.approve"
    MCP_LOGS_READ = "mcp.logs.read"
    MCP_AUDIT_READ = "mcp.audit.read"
    GUARDRAIL_READ = "guardrail.read"
    GUARDRAIL_TEST = "guardrail.test"
    GUARDRAIL_CREATE = "guardrail.create"
    GUARDRAIL_UPDATE = "guardrail.update"
    GUARDRAIL_DELETE = "guardrail.delete"
    GUARDRAIL_SUBMISSION_READ = "guardrail.submission.read"
    GUARDRAIL_SUBMISSION_APPROVE = "guardrail.submission.approve"


@dataclass(frozen=True, slots=True)
class PermissionInfo:
    description: str
    sensitive: bool = False


@dataclass(frozen=True, slots=True)
class RoleTemplate:
    name: str
    description: str
    permissions: frozenset[Permission]


@dataclass(frozen=True, slots=True)
class NeedsPermissions:
    """The caller needs every one of these. Naming none is a caller bug, because nothing would be checked."""

    permissions: frozenset[Permission]

    def __post_init__(self) -> None:
        if not self.permissions:
            raise ValueError("name at least one permission, or use NeedsProxyAdmin")


@dataclass(frozen=True, slots=True)
class NeedsProxyAdmin:
    pass


Needs: TypeAlias = NeedsPermissions | NeedsProxyAdmin


PERMISSIONS: Final[Mapping[Permission, PermissionInfo]] = MappingProxyType(
    {
        Permission.MCP_SERVER_READ: PermissionInfo("See every MCP server and its tools, without connection settings"),
        Permission.MCP_SERVER_CONFIG_READ: PermissionInfo("See a server's host, header names and sign-in settings"),
        Permission.MCP_TOOLSET_READ: PermissionInfo("See every toolset"),
        Permission.MCP_SERVER_HEALTH_RUN: PermissionInfo("Run a health check on any server"),
        Permission.MCP_SERVER_LIMITS_UPDATE: PermissionInfo("Change a server's rate and concurrency limits"),
        Permission.MCP_SERVER_METADATA_UPDATE: PermissionInfo("Change a server's description, logo and tool labels"),
        Permission.MCP_SERVER_CONNECTION_UPDATE: PermissionInfo(
            "Change a server's allowed tools, instructions, timeout and protocol settings", sensitive=True
        ),
        Permission.MCP_SERVER_CREATE: PermissionInfo(
            "Add and import remote servers, and test any address the gateway can reach", sensitive=True
        ),
        Permission.MCP_SERVER_DELETE: PermissionInfo("Delete a server"),
        Permission.MCP_TOOLSET_CREATE: PermissionInfo("Create a toolset", sensitive=True),
        Permission.MCP_TOOLSET_UPDATE: PermissionInfo("Change a toolset's name, description and tools", sensitive=True),
        Permission.MCP_TOOLSET_DELETE: PermissionInfo("Delete a toolset"),
        Permission.MCP_SUBMISSION_READ: PermissionInfo("See submitted servers and their addresses"),
        Permission.MCP_SUBMISSION_APPROVE: PermissionInfo("Approve or reject a server someone else submitted"),
        Permission.MCP_LOGS_READ: PermissionInfo("See everyone's tool calls, without arguments or results"),
        Permission.MCP_AUDIT_READ: PermissionInfo("See who changed MCP servers and toolsets"),
        Permission.GUARDRAIL_READ: PermissionInfo("See every guardrail, without settings"),
        Permission.GUARDRAIL_TEST: PermissionInfo("Run any saved guardrail", sensitive=True),
        Permission.GUARDRAIL_CREATE: PermissionInfo("Add guardrails that run inside the gateway", sensitive=True),
        Permission.GUARDRAIL_UPDATE: PermissionInfo("Change when a guardrail runs and what it blocks", sensitive=True),
        Permission.GUARDRAIL_DELETE: PermissionInfo("Delete a guardrail"),
        Permission.GUARDRAIL_SUBMISSION_READ: PermissionInfo("See submitted guardrails and their addresses"),
        Permission.GUARDRAIL_SUBMISSION_APPROVE: PermissionInfo("Approve or reject a guardrail someone else submitted"),
    }
)

_VIEWER: Final = frozenset({Permission.MCP_SERVER_READ})
_INSPECTOR: Final = _VIEWER | {
    Permission.MCP_SERVER_CONFIG_READ,
    Permission.MCP_TOOLSET_READ,
    Permission.MCP_SERVER_HEALTH_RUN,
}

ROLE_TEMPLATES: Final = (
    RoleTemplate("MCP Viewer", "Sees every MCP server and its tools", _VIEWER),
    RoleTemplate(
        "MCP Operator", "Watches servers and tunes their limits", _INSPECTOR | {Permission.MCP_SERVER_LIMITS_UPDATE}
    ),
    RoleTemplate(
        "MCP Auditor",
        "Reads tool calls and the history of changes",
        _INSPECTOR | {Permission.MCP_LOGS_READ, Permission.MCP_AUDIT_READ},
    ),
    RoleTemplate(
        "MCP Security Reviewer",
        "Approves or rejects submitted servers",
        _INSPECTOR | {Permission.MCP_SUBMISSION_READ, Permission.MCP_SUBMISSION_APPROVE},
    ),
    RoleTemplate(
        "MCP Admin",
        "Manages everything in MCP that does not need a proxy admin",
        frozenset(permission for permission in Permission if permission.value.startswith("mcp.")),
    ),
)

_BY_NAME: Final = MappingProxyType({permission.value: permission for permission in Permission})


def known_permissions(names: Iterable[str]) -> frozenset[Permission]:
    """A name this version does not know grants nothing: a newer release may have stored it."""
    return frozenset(_BY_NAME[name] for name in names if name in _BY_NAME)
