from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from typing import Final, TypeAlias

from pydantic import StrictStr, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.mcp_server.auth_profile import RESERVED_PROFILE_ID, MCPAuthProfile, profile_id_key

_MAX_GRANTS: Final = 256
_GRANTS: Final[TypeAdapter[Mapping[str, str]]] = TypeAdapter(Mapping[StrictStr, StrictStr])


@dataclass(frozen=True, slots=True)
class MalformedGrants:
    pass


@dataclass(frozen=True, slots=True)
class TooManyGrants:
    count: int


@dataclass(frozen=True, slots=True)
class UnreachableServer:
    server_id: str


@dataclass(frozen=True, slots=True)
class UnknownServer:
    server_id: str


@dataclass(frozen=True, slots=True)
class UnknownProfile:
    server_id: str
    profile_id: str


@dataclass(frozen=True, slots=True)
class AmbiguousProfile:
    server_id: str
    profile_id: str


GrantError: TypeAlias = TooManyGrants | UnreachableServer | UnknownServer | UnknownProfile | AmbiguousProfile


def parse_grants(raw: object) -> Mapping[str, str] | MalformedGrants | TooManyGrants:
    entries: Final = as_str_mapping(raw)
    if entries is None:
        return MalformedGrants()
    count: Final = len(entries)
    if count > _MAX_GRANTS:
        return TooManyGrants(count)
    try:
        return _GRANTS.validate_python(entries)
    except ValidationError:
        return MalformedGrants()


def _canonical_profile(
    server_id: str, profile_id: str, profiles: Sequence[MCPAuthProfile] | None
) -> str | UnknownServer | UnknownProfile | AmbiguousProfile:
    if profiles is None:
        return UnknownServer(server_id)
    key: Final = profile_id_key(profile_id)
    if key == RESERVED_PROFILE_ID:
        return RESERVED_PROFILE_ID
    matches: Final = tuple(profile.id for profile in profiles if profile_id_key(profile.id) == key)
    match matches:
        case (canonical,):
            return canonical
        case ():
            return UnknownProfile(server_id, profile_id)
        case _:
            return AmbiguousProfile(server_id, profile_id)


def canonicalize_grants(
    requested: Mapping[str, str],
    profiles_by_server: Mapping[str, Sequence[MCPAuthProfile]],
    *,
    reachable: Set[str] | None,
) -> Mapping[str, str] | GrantError:
    if len(requested) > _MAX_GRANTS:
        return TooManyGrants(len(requested))
    if reachable is not None:
        for server in requested:
            if server not in reachable:
                return UnreachableServer(server)
    resolved: Final = {
        server: _canonical_profile(server, profile_id, profiles_by_server.get(server))
        for server, profile_id in requested.items()
    }
    for result in resolved.values():
        if not isinstance(result, str):
            return result
    return {server: profile_id for server, profile_id in resolved.items() if isinstance(profile_id, str)}


_MAX_ECHO: Final = 64


def _quoted(value: str) -> str:
    return repr(value) if len(value) <= _MAX_ECHO else f"{value[:_MAX_ECHO]!r}..."


def describe_grant_error(error: GrantError | MalformedGrants) -> str:
    """A write refusal names the server and profile it refused. Only a proxy admin can send grants, so this echoes
    their own input back to them and no one else."""
    match error:
        case MalformedGrants():
            return "mcp_auth_profiles must map each MCP server id to an auth profile id."
        case TooManyGrants():
            return f"mcp_auth_profiles can name at most {_MAX_GRANTS} MCP servers."
        case UnreachableServer(server_id):
            return f"mcp_auth_profiles names an MCP server this key, team or agent cannot reach: {_quoted(server_id)}."
        case UnknownServer(server_id):
            return f"mcp_auth_profiles names an MCP server that does not exist: {_quoted(server_id)}."
        case UnknownProfile(server_id, profile_id):
            return (
                f"mcp_auth_profiles names an auth profile the MCP server does not define: {_quoted(profile_id)} on "
                f"{_quoted(server_id)}."
            )
        case AmbiguousProfile(server_id, profile_id):
            return (
                f"mcp_auth_profiles names an auth profile id that matches more than one profile of the MCP server: "
                f"{_quoted(profile_id)} on {_quoted(server_id)}."
            )
        case _:
            assert_never(error)
