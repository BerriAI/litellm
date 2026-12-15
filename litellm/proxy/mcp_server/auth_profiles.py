import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import SecretStr, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm.types.mcp import MCPAuth, MCPAuthType, MCPTransport, MCPTransportType
from litellm.types.mcp_server.auth_profile import (
    ClientCredentialsAuthProfile,
    MCPAuthProfile,
    StaticAuthProfile,
    profile_id_key,
)

_MAX_PROFILES: Final = 256
_PROFILES: Final[TypeAdapter[tuple[MCPAuthProfile, ...]]] = TypeAdapter(tuple[MCPAuthProfile, ...])
_ITEMS: Final = TypeAdapter(tuple[object, ...])


@dataclass(frozen=True, slots=True)
class InvalidAuthProfiles:
    message: str


def parse_auth_profiles(server: str, raw: object) -> tuple[MCPAuthProfile, ...] | InvalidAuthProfiles:
    if not isinstance(raw, (tuple, list)):
        return InvalidAuthProfiles(f"additional_auth of MCP server '{server}' must be a list")
    items: Final = _ITEMS.validate_python(raw)
    if len(items) > _MAX_PROFILES:
        return InvalidAuthProfiles(f"additional_auth of MCP server '{server}' has more than {_MAX_PROFILES} profiles")

    try:
        profiles: Final = _PROFILES.validate_python(items)
    except ValidationError as exc:
        error: Final = exc.errors(include_input=False, include_context=False)[0]
        index, *path_parts = error["loc"]
        path: Final = "".join(f".{part}" for part in path_parts[1:])
        return InvalidAuthProfiles(
            f"additional_auth[{index}]{path} of MCP server '{server}' is invalid: {error['msg']}"
        )

    keys: Final = tuple(profile_id_key(profile.id) for profile in profiles)
    for position, key in enumerate(keys):
        first = keys.index(key)
        if first != position:
            return InvalidAuthProfiles(
                f"additional_auth[{position}] of MCP server '{server}' repeats profile id '{profiles[position].id}'"
                f" (first '{profiles[first].id}' at additional_auth[{first}])"
            )
    return profiles


def supports_profile_transport(*, transport: MCPTransportType | None, is_byok: bool, spec_path: str | None) -> bool:
    return transport != MCPTransport.stdio and not is_byok and not spec_path


def takes_profiles(
    *, transport: MCPTransportType | None, is_byok: bool, spec_path: str | None, auth_type: MCPAuthType, delegated: bool
) -> bool:
    return (
        supports_profile_transport(transport=transport, is_byok=is_byok, spec_path=spec_path)
        and auth_type not in (MCPAuth.true_passthrough, MCPAuth.oauth_delegate)
        and not delegated
    )


def profile_host_error(
    server: str,
    *,
    transport: MCPTransportType | None,
    is_byok: bool,
    spec_path: str | None,
    auth_type: MCPAuthType,
    delegated: bool,
) -> InvalidAuthProfiles | None:
    if takes_profiles(
        transport=transport, is_byok=is_byok, spec_path=spec_path, auth_type=auth_type, delegated=delegated
    ):
        return None
    return InvalidAuthProfiles(
        f"MCP server '{server}' cannot have additional_auth with stdio, BYOK or OpenAPI, or client-managed authentication"
    )


def _missing_credentials(profile: MCPAuthProfile) -> tuple[str, ...]:
    match profile:
        case StaticAuthProfile():
            token: Final = profile.authentication_token
            return () if token and token.get_secret_value().strip() else ("authentication_token",)
        case ClientCredentialsAuthProfile():
            fields: Final = (
                ("client_id", profile.client_id),
                ("client_secret", profile.client_secret),
                ("token_url", (profile.token_url or "").strip()),
            )
            return tuple(name for name, value in fields if not value)
        case _:  # pragma: no cover - exhaustiveness guard, unreachable while the union holds
            assert_never(profile)  # pragma: no cover


def profile_credentials_error(server: str, profiles: Iterable[MCPAuthProfile]) -> InvalidAuthProfiles | None:
    for profile in profiles:
        missing = _missing_credentials(profile)
        if missing:
            return InvalidAuthProfiles(f"Profile '{profile.id}' of MCP server '{server}' requires {', '.join(missing)}")
    return None


def profile_secrets(profile: MCPAuthProfile) -> Mapping[str, SecretStr | None]:
    match profile:
        case ClientCredentialsAuthProfile():
            return {"client_id": profile.client_id, "client_secret": profile.client_secret}
        case StaticAuthProfile():
            return {"authentication_token": profile.authentication_token}
        case _:  # pragma: no cover - exhaustiveness guard, unreachable while the union holds
            assert_never(profile)  # pragma: no cover


def _revealed_secrets(profile: MCPAuthProfile) -> tuple[str, Mapping[str, str | None]]:
    return profile.id, {
        field: secret.get_secret_value() if secret else None for field, secret in profile_secrets(profile).items()
    }


def profile_secrets_digest(profiles: Iterable[MCPAuthProfile]) -> str:
    material: Final = json.dumps([_revealed_secrets(profile) for profile in profiles], sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()
