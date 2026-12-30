from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from nacl.exceptions import CryptoError
from pydantic import JsonValue, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import single_log_line
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_if_encrypted_with,
    encrypt_value_helper,
    get_salt_key,
)
from litellm.proxy.mcp_server.auth_profiles import (
    InvalidAuthProfiles,
    parse_auth_profiles,
    profile_credentials_error,
    profile_secrets,
)
from litellm.types.mcp_server.auth_profile import ClientCredentialsAuthProfile, MCPAuthProfile, profile_id_key
from litellm.types.mcp_server.mcp_server_manager import MCPServer

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, JsonValue])
# The column is additional_auth; the API, YAML and code call it auth_profiles.
# to_jsonb, so a database without the column reads as holding no accounts instead of failing
_SELECT_STORED: Final = (
    "SELECT server_id, to_jsonb(s) -> 'additional_auth' AS auth_profiles, updated_at "
    'FROM "LiteLLM_MCPServerTable" s '
    "WHERE server_id = ANY($1::text[]) AND to_jsonb(s) ->> 'additional_auth' IS NOT NULL"
)


class _StoredColumn(TypedDict):
    server_id: ReadOnly[str]
    auth_profiles: ReadOnly[JsonValue]
    updated_at: ReadOnly[datetime | None]


_STORED_COLUMNS: Final = TypeAdapter(tuple[_StoredColumn, ...])


@dataclass(frozen=True, slots=True)
class MissingSigningKey:
    pass


@dataclass(frozen=True, slots=True)
class ProfileEncryptionFailed:
    pass


def _seal(value: str, signing_key: str) -> str:
    return encrypt_value_helper(value, new_encryption_key=signing_key)


def _can_inherit(profile: MCPAuthProfile, previous: MCPAuthProfile) -> bool:
    if isinstance(profile, ClientCredentialsAuthProfile) and isinstance(previous, ClientCredentialsAuthProfile):
        return "token_url" not in profile.model_fields_set or profile.token_url == previous.token_url
    return profile.auth_type == previous.auth_type


def _is_text(value: str) -> bool:
    try:
        value.encode()
    except UnicodeEncodeError:
        return False
    return True


def _has_unencodable_secret(profile: MCPAuthProfile) -> bool:
    return any(not _is_text(secret.get_secret_value()) for secret in profile_secrets(profile).values() if secret)


def _encrypted_secrets(
    profile: MCPAuthProfile, signing_key: str, encrypt: Callable[[str, str], str]
) -> Mapping[str, str]:
    return {
        field: encrypt(secret.get_secret_value(), signing_key)
        for field, secret in profile_secrets(profile).items()
        if secret
    }


def _readable_ciphertext(previous: MCPAuthProfile, signing_key: str) -> Mapping[str, str]:
    return {
        field: secret.get_secret_value()
        for field, secret in profile_secrets(previous).items()
        if secret and decrypt_if_encrypted_with(secret.get_secret_value(), signing_key) is not None
    }


def _by_id(server: str, stored: object) -> Mapping[str, MCPAuthProfile]:
    """The stored accounts an edit can inherit from, none when the column can't be parsed."""
    existing: Final = parse_auth_profiles(server, () if stored is None else stored)
    return {} if isinstance(existing, InvalidAuthProfiles) else {profile_id_key(p.id): p for p in existing}


def _needs_lost_secret(profile: MCPAuthProfile, previous: MCPAuthProfile, signing_key: str) -> bool:
    sent: Final = profile_secrets(profile)
    return _can_inherit(profile, previous) and any(
        not sent.get(field) and decrypt_if_encrypted_with(secret.get_secret_value(), signing_key) is None
        for field, secret in profile_secrets(previous).items()
        if secret
    )


def ids_with_lost_secrets(server: str, submitted: object, stored: object, *, signing_key: str) -> tuple[str, ...]:
    """The stored ids of listed accounts that would keep a stored secret, had it decrypted."""
    requested: Final = parse_auth_profiles(server, submitted)
    if isinstance(requested, InvalidAuthProfiles):
        return ()
    previous: Final = _by_id(server, stored)
    return tuple(
        previous[key].id
        for key, profile in ((profile_id_key(p.id), p) for p in requested)
        if key in previous and _needs_lost_secret(profile, previous[key], signing_key)
    )


def _stored_entry(
    profile: MCPAuthProfile, previous: MCPAuthProfile | None, ciphertext: Mapping[str, str], signing_key: str
) -> Mapping[str, JsonValue]:
    submitted: Final = _JSON_OBJECT.validate_python(profile.model_dump(mode="json"))
    if previous is None or not _can_inherit(profile, previous):
        return {**submitted, "id": profile.id if previous is None else previous.id, **ciphertext}
    return {
        **_JSON_OBJECT.validate_python(previous.model_dump(mode="json")),
        **submitted,
        "id": previous.id,
        **_readable_ciphertext(previous, signing_key),
        **ciphertext,
    }


def encrypt_auth_profiles(
    server: str,
    submitted: object,
    stored: object,
    *,
    signing_key: str,
    encrypt: Callable[[str, str], str] = _seal,
) -> tuple[Mapping[str, JsonValue], ...] | InvalidAuthProfiles | MissingSigningKey | ProfileEncryptionFailed:
    requested: Final = parse_auth_profiles(server, submitted)
    if isinstance(requested, InvalidAuthProfiles):
        return requested
    if requested and not signing_key:
        return MissingSigningKey()
    previous: Final = _by_id(server, stored)
    for profile in requested:
        if _has_unencodable_secret(profile):
            return InvalidAuthProfiles(
                f"Profile '{profile.id}' of MCP server '{server}' has a credential that is not valid text"
            )
    try:
        ciphertexts: Final = tuple(_encrypted_secrets(profile, signing_key, encrypt) for profile in requested)
    except (CryptoError, OSError, ValueError) as exc:
        verbose_proxy_logger.warning(
            "MCP server %s: profile credentials were not encrypted: %s", single_log_line(server), type(exc).__name__
        )
        return ProfileEncryptionFailed()
    rows: Final = tuple(
        _stored_entry(profile, previous.get(profile_id_key(profile.id)), ciphertext, signing_key)
        for profile, ciphertext in zip(requested, ciphertexts, strict=True)
    )
    merged: Final = parse_auth_profiles(server, rows)
    if isinstance(merged, InvalidAuthProfiles):
        return merged
    return profile_credentials_error(server, merged) or rows


def _decrypted_secrets(profile: MCPAuthProfile, signing_key: str) -> Mapping[str, str | None]:
    return {
        field: decrypt_if_encrypted_with(secret.get_secret_value(), signing_key) if secret and signing_key else None
        for field, secret in profile_secrets(profile).items()
    }


def decrypt_auth_profiles(
    server: str, stored: object, *, signing_key: str
) -> tuple[MCPAuthProfile, ...] | InvalidAuthProfiles:
    profiles: Final = parse_auth_profiles(server, () if stored is None else stored)
    if isinstance(profiles, InvalidAuthProfiles):
        return profiles
    return parse_auth_profiles(
        server,
        tuple(
            {
                **_JSON_OBJECT.validate_python(profile.model_dump(mode="json")),
                **_decrypted_secrets(profile, signing_key),
            }
            for profile in profiles
        ),
    )


@dataclass(frozen=True, slots=True)
class LoadedAuthProfiles:
    """What a registry entry carries. An account whose secret can't be decrypted has none; its calls fail alone."""

    profiles: tuple[MCPAuthProfile, ...] | None  # None never had accounts; () had them all removed
    unreadable: bool  # the stored set cannot be parsed or was never read, so every assigned call fails


class _RowMoved(Exception):
    pass


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is None else moment.astimezone(timezone.utc).replace(tzinfo=None)


def _moved(seen: datetime | None, stored: datetime | None) -> bool:
    return seen is not None and stored is not None and _utc(seen) != _utc(stored)


async def read_stored_auth_profiles(
    client: "PrismaClient", seen: Mapping[str, datetime | None]
) -> Mapping[str, JsonValue]:
    """Each server's raw account column, from the writer. Fails on a row saved since ``seen``, its updated_at."""
    rows: Final = _STORED_COLUMNS.validate_python(await client.writer_db.query_raw(_SELECT_STORED, list(seen)))
    if any(_moved(seen[row["server_id"]], row["updated_at"]) for row in rows):
        raise _RowMoved
    return MappingProxyType({row["server_id"]: row["auth_profiles"] for row in rows})


async def try_read_stored_auth_profiles(
    client: "PrismaClient | None", seen: Mapping[str, datetime | None]
) -> Mapping[str, JsonValue] | None:
    """None when the read failed. Without a database nothing is stored."""
    if client is None:
        return MappingProxyType({})
    try:
        return await read_stored_auth_profiles(client, seen)
    except Exception as exc:  # noqa: BLE001  # a failed account read must not take down servers that have none
        verbose_proxy_logger.warning("MCP server accounts were not read and will be retried: %s", type(exc).__name__)
        return None


def load_auth_profiles(server_id: str, stored: object, *, signing_key: str) -> LoadedAuthProfiles:
    """One server's stored column as the running server uses it."""
    if stored is None:
        return LoadedAuthProfiles(None, unreadable=False)
    profiles: Final = decrypt_auth_profiles(server_id, stored, signing_key=signing_key)
    if isinstance(profiles, InvalidAuthProfiles):
        return LoadedAuthProfiles(None, unreadable=True)
    return LoadedAuthProfiles(profiles, unreadable=False)


def _credential_targets(server: MCPServer) -> tuple[str | None, str | None, str | None]:
    return server.url, server.token_url, server.token_exchange_endpoint


def _kept_auth_profiles(previous: MCPServer | None, server: MCPServer) -> LoadedAuthProfiles:
    if previous is None or (
        previous.auth_profiles is not None and _credential_targets(previous) != _credential_targets(server)
    ):
        return LoadedAuthProfiles(None, unreadable=True)
    return LoadedAuthProfiles(previous.auth_profiles, previous.auth_profiles_unreadable)


def with_stored_auth_profiles(
    server: MCPServer, stored: Mapping[str, JsonValue] | None, previous: MCPServer | None
) -> MCPServer:
    """``server`` with its stored accounts. After a failed read (``stored`` is None) it keeps ``previous``'s, or is
    unreadable if it has none to keep or its URLs changed, so an old secret is never sent somewhere new.
    """
    loaded: Final = (
        _kept_auth_profiles(previous, server)
        if stored is None
        else load_auth_profiles(server.server_id, stored.get(server.server_id), signing_key=get_salt_key() or "")
    )
    profiles: Final = loaded.profiles
    if server.auth_profiles == profiles and server.auth_profiles_unreadable == loaded.unreadable:
        return server
    return server.model_copy(update={"auth_profiles": profiles, "auth_profiles_unreadable": loaded.unreadable})
