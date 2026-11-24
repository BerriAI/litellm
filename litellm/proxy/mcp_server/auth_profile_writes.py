import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.proxy.mcp_server.auth_profiles import InvalidAuthProfiles, profile_host_error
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

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.repositories.prisma_protocols import TableActions

ProfileWriteRefusal: TypeAlias = (
    InvalidAuthProfiles | MissingSigningKey | ProfileEncryptionFailed | StillGranted | LockBusy
)

_STORED_SQL: Final = 'SELECT additional_auth FROM "LiteLLM_MCPServerTable" WHERE server_id = $1 FOR UPDATE'
_WRITE_SQL: Final = 'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = $1::jsonb WHERE server_id = $2'
_STORED_SET: Final = TypeAdapter(tuple[Mapping[str, JsonValue], ...])


class ProfileTransaction(RawQueries, Protocol):
    @property
    def litellm_mcpservertable(self) -> "TableActions[prisma_models.LiteLLM_MCPServerTable]": ...

    async def execute_raw(self, query: str, *args: object) -> int: ...


@dataclass(frozen=True, slots=True)
class ProfileEdit:
    """The set an admin submitted for a server. Nothing submitted keeps the stored set."""

    submitted: object | None = None


@dataclass(frozen=True, slots=True)
class PreparedProfileWrite:
    server_id: str
    rows: tuple[Mapping[str, JsonValue], ...] | None

    async def apply(self, tx: ProfileTransaction) -> None:
        if self.rows is None:
            return
        await tx.execute_raw(_WRITE_SQL, json.dumps(list(self.rows)) if self.rows else None, self.server_id)


def _stored_set(stored: object) -> tuple[Mapping[str, JsonValue], ...]:
    try:
        return _STORED_SET.validate_python(stored)
    except ValidationError:
        return ()


def _ids(profiles: Sequence[Mapping[str, JsonValue]]) -> frozenset[str]:
    return frozenset(profile_id_key(str(profile.get("id", ""))) for profile in profiles)


def prepare_profile_create(
    server_id: str, submitted: object, *, transport: object, is_byok: bool, spec_path: object, signing_key: str
) -> PreparedProfileWrite | ProfileWriteRefusal:
    stored: Final = encrypt_auth_profiles(server_id, submitted, None, signing_key=signing_key)
    if not isinstance(stored, tuple):
        return stored
    return profile_host_error(
        server_id, transport=transport, is_byok=is_byok, spec_path=spec_path
    ) or PreparedProfileWrite(server_id, stored)


async def prepare_profile_write(
    tx: ProfileTransaction, server_id: str, edit: ProfileEdit, changes: Mapping[str, object], *, signing_key: str
) -> PreparedProfileWrite | ProfileWriteRefusal | None:
    """Check an edit against the stored profiles under the server row lock. None when the server does not exist."""
    stored_rows: Final = await tx.query_raw(_STORED_SQL, server_id)
    server: Final = await tx.litellm_mcpservertable.find_unique(where={"server_id": server_id})
    if not stored_rows or server is None:
        return None
    stored: Final = _stored_set(stored_rows[0]["additional_auth"])
    written: Final = (
        None
        if edit.submitted is None
        else encrypt_auth_profiles(server_id, edit.submitted, stored, signing_key=signing_key)
    )
    if written is not None and not isinstance(written, tuple):
        return written
    rows: Final = stored if written is None else written
    host_error: Final = (
        profile_host_error(
            server_id,
            transport=changes.get("transport", server.transport),
            is_byok=bool(changes.get("is_byok", server.is_byok)),
            spec_path=changes.get("spec_path", server.spec_path),
        )
        if rows
        else None
    )
    if host_error is not None:
        return host_error
    clearing_unreadable: Final = written == () and stored_rows[0]["additional_auth"] is not None and not stored
    removed: Final = None if clearing_unreadable else (_ids(stored) - _ids(rows))
    return await lock_server_unless_granted(tx, server_id, removed) or PreparedProfileWrite(server_id, written)
