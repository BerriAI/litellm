"""What a role can contain, which roles ship with LiteLLM, and what an operation asks of a caller. No I/O."""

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
    MCP_TOOLSET_WRITE = "mcp.toolset.write"
    MCP_SUBMISSION_READ = "mcp.submission.read"
    MCP_SUBMISSION_DECIDE = "mcp.submission.decide"
    MCP_LOGS_READ = "mcp.logs.read"
    MCP_AUDIT_READ = "mcp.audit.read"
    GUARDRAIL_READ = "guardrail.read"
    GUARDRAIL_TEST = "guardrail.test"
    GUARDRAIL_CREATE = "guardrail.create"
    GUARDRAIL_UPDATE = "guardrail.update"
    GUARDRAIL_DELETE = "guardrail.delete"
    GUARDRAIL_APPROVE = "guardrail.approve"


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
            "Change where a server connects, how it signs in and who can use it", trusted=True
        ),
        Permission.MCP_SERVER_CREATE: PermissionInfo(
            "Add and import remote servers, and test any address the gateway can reach", trusted=True
        ),
        Permission.MCP_SERVER_DELETE: PermissionInfo("Delete a server"),
        Permission.MCP_TOOLSET_WRITE: PermissionInfo("Create, change and delete toolsets", trusted=True),
        Permission.MCP_SUBMISSION_READ: PermissionInfo("See submitted servers, with their full URL"),
        Permission.MCP_SUBMISSION_DECIDE: PermissionInfo("Approve or reject a server someone else submitted"),
        Permission.MCP_LOGS_READ: PermissionInfo("See everyone's tool calls, without arguments or results"),
        Permission.MCP_AUDIT_READ: PermissionInfo("See who changed MCP servers and toolsets"),
        Permission.GUARDRAIL_READ: PermissionInfo("See every guardrail and submission, without settings"),
        Permission.GUARDRAIL_TEST: PermissionInfo("Run any guardrail, or sandboxed guardrail code", trusted=True),
        Permission.GUARDRAIL_CREATE: PermissionInfo("Add guardrails that run inside the gateway", trusted=True),
        Permission.GUARDRAIL_UPDATE: PermissionInfo("Change when a guardrail runs and what it blocks", trusted=True),
        Permission.GUARDRAIL_DELETE: PermissionInfo("Delete a guardrail"),
        Permission.GUARDRAIL_APPROVE: PermissionInfo("Approve or reject a guardrail someone else submitted"),
    }
)

_VIEWER: Final = frozenset({Permission.MCP_SERVER_READ})
_INSPECTOR: Final = _VIEWER | {
    Permission.MCP_SERVER_CONFIG_READ,
    Permission.MCP_TOOLSET_READ,
    Permission.MCP_SERVER_HEALTH_RUN,
}

BUILT_IN_ROLES: Final[Mapping[str, BuiltInRole]] = MappingProxyType(
    {
        role.role_id: role
        for role in (
            BuiltInRole("mcp-viewer", "MCP Viewer", "Sees every MCP server and its tools", _VIEWER),
            BuiltInRole(
                "mcp-operator",
                "MCP Operator",
                "Watches servers and tunes their limits",
                _INSPECTOR | {Permission.MCP_SERVER_LIMITS_UPDATE},
            ),
            BuiltInRole(
                "mcp-auditor",
                "MCP Auditor",
                "Reads tool calls and the history of changes",
                _INSPECTOR | {Permission.MCP_LOGS_READ, Permission.MCP_AUDIT_READ},
            ),
            BuiltInRole(
                "mcp-security-reviewer",
                "MCP Security Reviewer",
                "Approves or rejects submitted servers",
                _INSPECTOR | {Permission.MCP_SUBMISSION_READ, Permission.MCP_SUBMISSION_DECIDE},
            ),
            BuiltInRole(
                "mcp-admin",
                "MCP Admin",
                "Manages everything in MCP that does not need a proxy admin",
                frozenset(permission for permission in Permission if permission.value.startswith("mcp.")),
            ),
        )
    }
)

_BY_NAME: Final = MappingProxyType({permission.value: permission for permission in Permission})


def known_permissions(names: Iterable[str]) -> frozenset[Permission]:
    """A name this version does not know grants nothing: a newer release may have stored it."""
    return frozenset(_BY_NAME[name] for name in names if name in _BY_NAME)
