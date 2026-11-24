import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol, TypeAlias

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.proxy.mcp_server.auth_profiles import InvalidAuthProfiles
from litellm.proxy.mcp_server.stored_auth_profiles import (
    MissingSigningKey,
    ProfileEncryptionFailed,
    encrypt_auth_profiles,
)
from litellm.repositories.mcp_auth_profile_grant_repository import (
    LockBusy,
    RawQueries,
    StillGranted,
    lock_server_unless_granted,
)
from litellm.types.mcp_server.auth_profile import profile_id_key

ProfileWriteRefusal: TypeAlias = (
    InvalidAuthProfiles | MissingSigningKey | ProfileEncryptionFailed | StillGranted | LockBusy
)

_STORED_SQL: Final = 'SELECT additional_auth FROM "LiteLLM_MCPServerTable" WHERE server_id = $1 FOR UPDATE'
_WRITE_SQL: Final = 'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = $1::jsonb WHERE server_id = $2'
_STORED_SET: Final = TypeAdapter(tuple[Mapping[str, JsonValue], ...])


class ProfileTransaction(RawQueries, Protocol):
    async def execute_raw(self, query: str, *args: object) -> int: ...


@dataclass(frozen=True, slots=True)
class ProfileEdit:
    """The set an admin submitted for a server."""

    submitted: object


@dataclass(frozen=True, slots=True)
class PreparedProfileWrite:
    server_id: str
    rows: tuple[Mapping[str, JsonValue], ...]

    async def apply(self, tx: ProfileTransaction) -> None:
        await tx.execute_raw(_WRITE_SQL, json.dumps(list(self.rows)) if self.rows else None, self.server_id)


def _stored_set(stored: object) -> tuple[Mapping[str, JsonValue], ...]:
    try:
        return _STORED_SET.validate_python(stored)
    except ValidationError:
        return ()


def _ids(profiles: Sequence[Mapping[str, JsonValue]]) -> frozenset[str]:
    return frozenset(profile_id_key(str(profile.get("id", ""))) for profile in profiles)


async def prepare_profile_write(
    tx: ProfileTransaction, server_id: str, edit: ProfileEdit, *, signing_key: str
) -> PreparedProfileWrite | ProfileWriteRefusal | None:
    """Check an edit against the stored profiles under the server row lock. None when the server does not exist."""
    stored_rows: Final = await tx.query_raw(_STORED_SQL, server_id)
    if not stored_rows:
        return None
    stored: Final = _stored_set(stored_rows[0]["additional_auth"])
    written: Final = encrypt_auth_profiles(server_id, edit.submitted, stored, signing_key=signing_key)
    if not isinstance(written, tuple):
        return written
    clearing_unreadable: Final = written == () and stored_rows[0]["additional_auth"] is not None and not stored
    removed: Final = None if clearing_unreadable else (_ids(stored) - _ids(written))
    return await lock_server_unless_granted(tx, server_id, removed) or PreparedProfileWrite(server_id, written)
