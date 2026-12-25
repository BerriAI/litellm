"""The named accounts of MCP servers, as the server endpoints save them.

A secret left out of a listed account keeps the stored one, unless its auth type or token_url changed.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, TypeAlias

from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import assert_never

from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.common_utils.encrypt_decrypt_utils import get_salt_key
from litellm.proxy.mcp_server.auth_profile_selection import takes_profiles
from litellm.proxy.mcp_server.auth_profiles import InvalidAuthProfiles
from litellm.proxy.mcp_server.stored_auth_profiles import (
    MissingSigningKey,
    ProfileEncryptionFailed,
    encrypt_auth_profiles,
    ids_with_lost_secrets,
)

if TYPE_CHECKING:
    from prisma import models as prisma_db_models

    from litellm.proxy._types import NewMCPServerRequest, UpdateMCPServerRequest, UserAPIKeyAuth
    from litellm.proxy.db.prisma_client import PrismaTransaction

_JSON: Final = TypeAdapter(object)
_LIST: Final = TypeAdapter(tuple[object, ...])
_OBJECT: Final = TypeAdapter(Mapping[str, object])
_LOCK: Final = 'SELECT additional_auth::text AS stored FROM "LiteLLM_MCPServerTable" WHERE server_id = $1 FOR UPDATE'
_WRITE: Final = 'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = $1::jsonb WHERE server_id = $2'


class AccountsRefused(HTTPException):
    """The request's additional_auth was refused. Raised inside the row write's transaction, so it rolls back."""


def refuse_accounts(sent: object) -> None:
    """For the requests that build a server but can't save its accounts."""
    if sent is not None:
        raise AccountsRefused(
            status_code=400,
            detail={"error": "Accounts can't be set here. Send additional_auth to POST or PUT /v1/mcp/server."},
        )


@dataclass(frozen=True, slots=True)
class ReplacedProfiles:
    changed: bool = field(default=False, compare=False)  # whether the stored set differs, for the audit row


@dataclass(frozen=True, slots=True)
class MissingServer:
    server_id: str


@dataclass(frozen=True, slots=True)
class MalformedProfileSet:
    """The stored set is not a list. A list leaves it alone, as a newer release may have written it."""

    server_id: str


@dataclass(frozen=True, slots=True)
class UndecryptableSecrets:
    """Listed accounts left without a secret whose stored one can't be decrypted. All of their ids, for the 400."""

    account_ids: tuple[str, ...]
    message: str  # names the accounts, never a value


ReplaceRefusal: TypeAlias = (
    InvalidAuthProfiles
    | UndecryptableSecrets
    | MissingSigningKey
    | ProfileEncryptionFailed
    | MissingServer
    | MalformedProfileSet
)


async def replace_auth_profiles(
    tx: "PrismaTransaction", server_id: str, submitted: object, *, signing_key: str
) -> ReplacedProfiles | ReplaceRefusal:
    """Make ``submitted`` the whole stored set under the row's lock. A refusal writes nothing.
    An emptied set stays [], never NULL, so the server can't fall back to its own credential.
    """
    locked: Final = await tx.query_raw(_LOCK, server_id)
    if not locked:
        return MissingServer(server_id)
    stored: Final = _JSON.validate_json(str(locked[0]["stored"] or "null"))
    items: Final[object] = () if submitted is None else submitted
    if stored is not None and not issubclass(type(stored), list) and items not in ((), []):
        return MalformedProfileSet(server_id)
    rows: Final = encrypt_auth_profiles(server_id, items, stored, signing_key=signing_key)
    if isinstance(rows, InvalidAuthProfiles):
        return _undecryptable(server_id, items, stored, signing_key) or rows
    if not isinstance(rows, tuple):
        return rows
    # The merge matches ids without regard to case and keeps the stored spelling. A save keeps the typed one.
    typed: Final = (_OBJECT.validate_python(item)["id"] for item in _LIST.validate_python(items))
    saved: Final = tuple({**row, "id": name} for row, name in zip(rows, typed, strict=True))
    written: Final = _JSON.dump_json(saved)
    if saved or stored is not None:
        await tx.execute_raw(_WRITE, written.decode(), server_id)
    return ReplacedProfiles(changed=_JSON.validate_json(written) != (stored or []))


def _undecryptable(server_id: str, items: object, stored: object, signing_key: str) -> UndecryptableSecrets | None:
    ids: Final = ids_with_lost_secrets(server_id, items, stored, signing_key=signing_key)
    if not ids:
        return None
    return UndecryptableSecrets(
        ids,
        f"The stored secret of profile {', '.join(map(repr, ids))} of MCP server '{server_id}' can't be decrypted: "
        "send it again, or leave the profile out of the list",
    )


def replace_refusal_error(refusal: ReplaceRefusal) -> AccountsRefused:
    """The HTTP error a server endpoint answers for a refused replace."""
    match refusal:
        case InvalidAuthProfiles(message=message):
            return AccountsRefused(status_code=400, detail={"error": message})
        case UndecryptableSecrets(account_ids=account_ids, message=message):
            return AccountsRefused(status_code=400, detail={"error": message, "unreadable_accounts": list(account_ids)})
        case MissingServer(server_id=server_id):
            return AccountsRefused(
                status_code=404, detail={"error": f"MCP Server not found, passed server_id={server_id}"}
            )
        case MalformedProfileSet(server_id=server_id):
            shape: Final = (
                f"The stored accounts of MCP server {server_id} are not a list. Send null or [] to reset them."
            )
            return AccountsRefused(status_code=409, detail={"error": shape})
        case MissingSigningKey():
            return AccountsRefused(status_code=500, detail={"error": "No signing key to encrypt account secrets with."})
        case ProfileEncryptionFailed():
            return AccountsRefused(status_code=500, detail={"error": "Account secrets could not be encrypted."})
        case _:
            assert_never(refusal)


@dataclass(frozen=True, slots=True)
class AccountsWrite:
    """A request's additional_auth, saved with the server row. The write reports what it did."""

    submitted: object = field(repr=False)  # holds secrets
    saved: list[ReplacedProfiles] = field(default_factory=list)  # mutable-ok: the write reports back

    @classmethod
    def asked(
        cls, payload: "NewMCPServerRequest | UpdateMCPServerRequest", caller: "UserAPIKeyAuth"
    ) -> "AccountsWrite | None":
        """None when additional_auth wasn't sent. Only a proxy admin may send it."""
        if "additional_auth" not in payload.model_fields_set:
            return None
        if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise AccountsRefused(status_code=403, detail={"error": "Only a proxy admin can set additional_auth."})
        return cls(payload.additional_auth)

    @property
    def changed(self) -> bool:
        return any(outcome.changed for outcome in self.saved)

    async def save(self, tx: "PrismaTransaction", row: "prisma_db_models.LiteLLM_MCPServerTable") -> None:
        kind_takes: Final = takes_profiles(
            row.transport, spec_path=row.spec_path, is_byok=row.is_byok, auth_type=row.auth_type
        )
        if self.submitted not in (None, []) and not kind_takes:
            needed: Final = "additional_auth needs an HTTP or SSE server that is not BYOK, OpenAPI or true_passthrough"
            raise AccountsRefused(status_code=400, detail={"error": needed})
        outcome: Final = await replace_auth_profiles(
            tx, row.server_id, self.submitted, signing_key=get_salt_key() or ""
        )
        if not isinstance(outcome, ReplacedProfiles):
            raise replace_refusal_error(outcome)
        self.saved.append(outcome)
