"""The named accounts of MCP servers, as the server endpoints save and show them.

A secret left out of a listed account keeps the stored one, unless its auth type or token_url changed. Answers
never carry a secret or a client id, only an admin view is shown accounts, and only a proxy admin their token_url. Reads go to the writer.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.models.mcp_server import AssignedHolders, Holder, LiteLLM_MCPServerTable, ProfileView
from litellm.proxy.common_utils.encrypt_decrypt_utils import get_salt_key
from litellm.proxy.mcp_server.auth_profile_selection import takes_profiles
from litellm.proxy.mcp_server.auth_profiles import InvalidAuthProfiles, parse_auth_profiles
from litellm.proxy.mcp_server.stored_auth_profiles import (
    MissingSigningKey,
    ProfileEncryptionFailed,
    encrypt_auth_profiles,
    ids_with_lost_secrets,
)
from litellm.types.mcp_server.auth_profile import MCPAuthProfile, profile_id_key
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_has_admin_view
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

if TYPE_CHECKING:
    from prisma import models as prisma_db_models

    from litellm.proxy._types import NewMCPServerRequest, UpdateMCPServerRequest
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient

UNREADABLE_PROFILES: Final = "unreadable"
MAX_LISTED_HOLDERS: Final = 100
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
# Starts from the permission rows that name an account, so the holder tables are only joined to those.
# The join starts from the permission rows that name an account. OFFSET 0 stops the sort and the limit from moving
# into it, where Postgres would walk each holder table in id order looking for those few rows.
_HOLDERS: Final = """SELECT kind, id, count(*) OVER () AS total FROM (
    SELECT kind, id FROM (
        SELECT object_permission_id FROM "LiteLLM_ObjectPermissionTable"
        WHERE lower(mcp_auth_profiles ->> $1) IN (SELECT lower(jsonb_array_elements_text($2::jsonb)))) AS held
    JOIN (
        SELECT 'key' AS kind, token AS id, object_permission_id FROM "LiteLLM_VerificationToken"
        UNION ALL SELECT 'team', team_id, object_permission_id FROM "LiteLLM_TeamTable"
        UNION ALL SELECT 'agent', agent_id, object_permission_id FROM "LiteLLM_AgentsTable") AS holder
    USING (object_permission_id)
    OFFSET 0) AS found
ORDER BY kind, id LIMIT $3"""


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
    removed: tuple[str, ...]  # ids that were stored and are gone, so the caller can list who still uses them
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
    before: Final = _entries(stored)
    if stored is not None and before is None and items not in ((), []):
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
    kept: Final = frozenset(profile_id_key(str(row["id"])) for row in rows)
    ids: Final = (str(row["id"]) for row in map(_fields, before or ()) if row and "id" in row)
    gone: Final = tuple(identity for identity in ids if profile_id_key(identity) not in kept)
    return ReplacedProfiles(gone, changed=_JSON.validate_json(written) != (stored or []))


def _entries(value: object) -> tuple[object, ...] | None:
    return _LIST.validate_python(value) if isinstance(value, list) else None


def _fields(entry: object) -> Mapping[str, object] | None:
    return _OBJECT.validate_python(entry) if isinstance(entry, dict) else None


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
    def removed(self) -> tuple[str, ...]:
        return tuple(chain.from_iterable(outcome.removed for outcome in self.saved))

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


async def read_auth_profiles(
    client: "PrismaClient", server_ids: Iterable[str]
) -> Mapping[str, tuple[ProfileView, ...] | Literal["unreadable"]]:
    """The accounts of each server with a stored set. An emptied set is () and a server that never had one is left out."""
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
    return tuple(server.model_copy(update={"additional_auth": shown.get(server.server_id)}) for server in servers)


def _without_token_urls(
    views: tuple[ProfileView, ...] | Literal["unreadable"],
) -> tuple[ProfileView, ...] | Literal["unreadable"]:
    return views if views == UNREADABLE_PROFILES else tuple(replace(view, token_url=None) for view in views)


async def _accounts_of(
    client: "PrismaClient | None", server_ids: Sequence[str], configured: Mapping[str, MCPServer]
) -> Mapping[str, tuple[ProfileView, ...] | Literal["unreadable"]]:
    from_yaml: Final = {
        server_id: _profile_views(entry.additional_auth)
        for server_id, entry in configured.items()
        if entry.additional_auth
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


async def read_assigned_holders(
    client: "PrismaClient", server_id: str, account_ids: Iterable[str], *, limit: int = MAX_LISTED_HOLDERS
) -> AssignedHolders:
    """The keys, teams and agents assigned to any of these accounts: the first ``limit`` and the total."""
    accounts: Final = _JSON.dump_json(tuple(account_ids)).decode()
    rows: Final = await client.writer_db.query_raw(_HOLDERS, server_id, accounts, limit)
    total: Final = TypeAdapter(int).validate_python(rows[0]["total"]) if rows else 0
    return AssignedHolders(TypeAdapter(tuple[Holder, ...]).validate_python(rows), total)


async def with_assigned_holders(
    client: "PrismaClient", server: LiteLLM_MCPServerTable, removed: Sequence[str]
) -> LiteLLM_MCPServerTable:
    """The answer of an edit, listing who is still assigned to an account it removed."""
    if not removed:
        return server
    try:
        broken: Final = await read_assigned_holders(client, server.server_id, removed)
    except Exception as exc:  # noqa: BLE001  # the edit is saved, so it answers as saved
        verbose_proxy_logger.warning("MCP account holders could not be read: %s", type(exc).__name__)
        return server
    return server.model_copy(update={"broken_assignments": broken}) if broken.total else server
