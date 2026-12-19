from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypeAlias

Servers: TypeAlias = frozenset[str]

NO_SERVERS: Final[Servers] = frozenset()


@dataclass(frozen=True, slots=True)
class ServerGrants:
    """Each level's MCP servers, already read. An empty level places no limit; the flags name every other case."""

    key: Servers = NO_SERVERS
    team: Servers = NO_SERVERS
    groups: Servers = NO_SERVERS
    end_user: Servers = NO_SERVERS
    agent: Servers = NO_SERVERS
    agent_groups: Servers = NO_SERVERS
    caller_team: Servers = NO_SERVERS
    caller_user: Servers = NO_SERVERS
    user: Servers = NO_SERVERS
    org: Servers = NO_SERVERS
    opted_out: bool = False
    declares_toolsets: bool = False
    key_must_declare: bool = False
    end_user_must_declare: bool = False
    agent_groups_declared: bool = False
    keyless: bool = False
    org_unreadable: bool = False


def settled(grants: ServerGrants) -> bool:
    """Nothing read after this point can change the answer, which is no servers."""
    return grants.opted_out or (grants.end_user_must_declare and not grants.end_user)


def _granted(grants: ServerGrants) -> Servers:
    if not grants.team:
        return grants.key | grants.groups
    if grants.key:
        return (grants.key & grants.team) | grants.groups
    if grants.key_must_declare and not grants.keyless:
        return grants.groups
    return grants.team | grants.groups


def _narrowing(grants: ServerGrants) -> tuple[Servers, ...]:
    levels: Final = (grants.end_user, grants.agent, grants.caller_team, grants.caller_user, grants.user)
    named: Final = tuple(level for level in levels if level)
    return (*named, grants.agent_groups) if grants.agent_groups_declared else named


def reachable_servers(grants: ServerGrants) -> tuple[Servers, bool]:
    """The servers a caller may use, and whether any level limited them."""
    if settled(grants):
        return NO_SERVERS, True
    narrowing: Final = _narrowing(grants)
    within: Final = _granted(grants).intersection(*narrowing)
    limited: Final = bool(grants.key or grants.team or grants.groups or grants.declares_toolsets or narrowing)
    if grants.org_unreadable:
        return (NO_SERVERS if grants.keyless else within), limited
    if not grants.org:
        return within, limited
    # An org list caps a limited caller but becomes the list of an unlimited key.
    return (within & grants.org if limited or grants.keyless else grants.org), True
