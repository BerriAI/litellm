"""The named accounts of MCP servers, as the server endpoints save and show them.

A secret left out of a listed account keeps the stored one, unless its auth type or token_url changed. Answers
never carry a secret or a client id, only an admin view is shown accounts, and only a proxy admin their token_url.
Reads go to the writer.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.models.mcp_server import LiteLLM_MCPServerTable, ProfileView
from litellm.proxy.common_utils.encrypt_decrypt_utils import get_salt_key
from litellm.proxy.mcp_server.auth_profile_selection import takes_profiles
from litellm.proxy.mcp_server.auth_profiles import InvalidAuthProfiles, parse_auth_profiles
from litellm.proxy.mcp_server.stored_auth_profiles import (
    MissingSigningKey,
    ProfileEncryptionFailed,
    encrypt_auth_profiles,
    ids_with_lost_secrets,
)
from litellm.types.mcp_server.auth_profile import MCPAuthProfile
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_has_admin_view
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

if TYPE_CHECKING:
    from prisma import models as prisma_db_models

    from litellm.proxy._types import NewMCPServerRequest, UpdateMCPServerRequest
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

UNREADABLE_PROFILES: Final = "unreadable"
_JSON: Final = TypeAdapter(object)
_LIST: Final = TypeAdapter(tuple[object, ...])
_OBJECT: Final = TypeAdapter(Mapping[str, object])
_VIEW: Final = TypeAdapter(ProfileView)
_LOCK: Final = 'SELECT additional_auth::text AS stored FROM "LiteLLM_MCPServerTable" WHERE server_id = $1 FOR UPDATE'
_WRITE: Final = 'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = $1::jsonb WHERE server_id = $2'
# Names the column, unlike the load: a column that can't be read must never show as "no accounts".
_READ: Final = (
    'SELECT server_id, additional_auth::text AS stored FROM "LiteLLM_MCPServerTable" '
    "WHERE server_id = ANY($1::text[]) AND additional_auth IS NOT NULL"
)
_ROWS: Final = 'SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_id = ANY($1::text[])'


class AccountsRefused(HTTPException):
    """The request's auth_profiles was refused. Raised inside the row write's transaction, so it rolls back."""


def refuse_accounts(sent: object) -> None:
    """For the requests that build a server but can't save its accounts."""
    if sent is not None:
        raise AccountsRefused(
            status_code=400,
            detail={"error": "Accounts can't be set here. Send auth_profiles to POST or PUT /v1/mcp/server."},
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
    """A request's auth_profiles, saved with the server row. The write reports what it did."""

    submitted: object = field(repr=False)  # holds secrets
    saved: list[ReplacedProfiles] = field(default_factory=list)  # mutable-ok: the write reports back

    @classmethod
    def asked(
        cls, payload: "NewMCPServerRequest | UpdateMCPServerRequest", caller: "UserAPIKeyAuth"
    ) -> "AccountsWrite | None":
        """None when auth_profiles wasn't sent. Only a proxy admin may send it."""
        if "auth_profiles" not in payload.model_fields_set:
            return None
        if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise AccountsRefused(status_code=403, detail={"error": "Only a proxy admin can set auth_profiles."})
        return cls(payload.auth_profiles)

    @property
    def changed(self) -> bool:
        return any(outcome.changed for outcome in self.saved)

    async def save(self, tx: "PrismaTransaction", row: "prisma_db_models.LiteLLM_MCPServerTable") -> None:
        kind_takes: Final = takes_profiles(
            row.transport, spec_path=row.spec_path, is_byok=row.is_byok, auth_type=row.auth_type
        )
        if self.submitted not in (None, []) and not kind_takes:
            needed: Final = "auth_profiles needs an HTTP or SSE server that is not BYOK, OpenAPI or true_passthrough"
            raise AccountsRefused(status_code=400, detail={"error": needed})
        outcome: Final = await replace_auth_profiles(
            tx, row.server_id, self.submitted, signing_key=get_salt_key() or ""
        )
        if not isinstance(outcome, ReplacedProfiles):
            raise replace_refusal_error(outcome)
        self.saved.append(outcome)


async def read_auth_profiles(
    client: "PrismaClient", server_ids: Iterable[str]
) -> Mapping[str, tuple[ProfileView, ...] | Literal["unreadable"]]:
    """The accounts of each server with a stored set. An emptied set is (), and a server that never had one is left
    out.
    """
    found: Final = await client.writer_db.query_raw(_READ, list(server_ids))
    return {str(row["server_id"]): _views(str(row["server_id"]), row["stored"]) for row in found}


def _views(server_id: str, column: object) -> tuple[ProfileView, ...] | Literal["unreadable"]:
    profiles: Final = parse_auth_profiles(server_id, _JSON.validate_json(str(column)) or ())
    if isinstance(profiles, InvalidAuthProfiles):
        return UNREADABLE_PROFILES
    return _profile_views(profiles)


def _profile_views(profiles: Iterable[MCPAuthProfile]) -> tuple[ProfileView, ...]:
    return tuple(_VIEW.validate_python(profile.model_dump()) for profile in profiles)


async def show_accounts(
    client: "PrismaClient | None",
    caller: UserAPIKeyAuth,
    servers: Sequence[LiteLLM_MCPServerTable],
    configured: Mapping[str, MCPServer],
) -> Sequence[LiteLLM_MCPServerTable]:
    """The servers with their accounts for an admin view, unchanged for anyone else.

    A server with a database row shows that row's accounts, and one only in ``configured`` shows its YAML entry's.
    """
    if not user_api_key_has_admin_view(caller):
        return servers
    asked: Final = tuple(server.server_id for server in servers)
    accounts: Final = await _accounts_of(client, asked, configured)
    # A view-only admin never sees a server's token_url, so not an account's either.
    full: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN
    shown: Final = accounts if full else {key: _without_token_urls(views) for key, views in accounts.items()}
    return tuple(server.model_copy(update={"auth_profiles": shown.get(server.server_id)}) for server in servers)


def _without_token_urls(
    views: tuple[ProfileView, ...] | Literal["unreadable"],
) -> tuple[ProfileView, ...] | Literal["unreadable"]:
    return views if views == UNREADABLE_PROFILES else tuple(replace(view, token_url=None) for view in views)


async def _accounts_of(
    client: "PrismaClient | None", server_ids: Sequence[str], configured: Mapping[str, MCPServer]
) -> Mapping[str, tuple[ProfileView, ...] | Literal["unreadable"]]:
    from_yaml: Final = {
        server_id: _profile_views(entry.auth_profiles) for server_id, entry in configured.items() if entry.auth_profiles
    }
    if client is None:
        return from_yaml
    try:
        stored: Final = await read_auth_profiles(client, server_ids)
        rows: Final = await client.writer_db.query_raw(_ROWS, list(from_yaml.keys() & set(server_ids)))
    except Exception as exc:  # noqa: BLE001  # an answer never fails for the accounts it shows
        verbose_proxy_logger.warning("MCP server accounts could not be read: %s", type(exc).__name__)
        # Never "no accounts": a save from that answer would delete the stored ones.
        return dict.fromkeys(server_ids, UNREADABLE_PROFILES)
    in_database: Final = frozenset(str(row["server_id"]) for row in rows)
    return {**{key: value for key, value in from_yaml.items() if key not in in_database}, **stored}
