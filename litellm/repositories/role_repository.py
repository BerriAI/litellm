"""Roles and assignments. Every statement runs on the primary, so a change is seen by the next read on any replica."""

from collections import defaultdict
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from functools import wraps
from typing import Final, Literal, Protocol, TypeAlias
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError
from typing_extensions import LiteralString, ParamSpec

from litellm.models.role import HeldRole, RoleAssignment, StoredRole
from litellm.proxy.db.db_transaction_queue.spend_logs_partition_manager import trusted_sql
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

_UNIQUE_VIOLATION: Final = "23505"
_FOREIGN_KEY_VIOLATION: Final = "23503"
# Longer than Prisma's defaults, because a write here waits its turn on a lock.
_TRANSACTION_TIMEOUT: Final = timedelta(seconds=10)
# Prisma's timeout does not end a wait for a lock, and a waiting write holds a pool connection.
_LOCK_WAIT: Final = timedelta(seconds=5)

# One array parameter however many users. ``to_jsonb`` so a permissions array of any shape reaches its owner's parsing.
_HELD: Final = """
SELECT assignment.user_id, assignment.role_id, to_jsonb(role.permissions) AS permissions
FROM "LiteLLM_RoleAssignment" assignment
LEFT JOIN "LiteLLM_Role" role ON role.role_id = assignment.role_id
WHERE assignment.user_id = ANY($1::text[])
"""

_LIST: Final = """
SELECT role_id, name, description, permissions, version FROM "LiteLLM_Role" ORDER BY name
"""
_GET: Final = """
SELECT role_id, name, description, permissions, version FROM "LiteLLM_Role" WHERE role_id = $1
"""
_CREATE: Final = """
INSERT INTO "LiteLLM_Role" (role_id, name, description, permissions, created_by, updated_by)
VALUES ($1, $2, $3, $4::text[], $5, $5)
RETURNING role_id, name, description, permissions, version
"""
_UPDATE: Final = """
UPDATE "LiteLLM_Role"
SET name = $3, description = $4, permissions = $5::text[], updated_by = $6,
    updated_at = CURRENT_TIMESTAMP, version = version + 1
WHERE role_id = $1 AND version = $2::int
RETURNING role_id, name, description, permissions, version
"""
_DELETE: Final = """
DELETE FROM "LiteLLM_Role"
WHERE role_id = $1 AND NOT EXISTS (SELECT 1 FROM "LiteLLM_RoleAssignment" WHERE role_id = $1)
RETURNING role_id, name, description, permissions, version
"""
# Roles come from a proxy admin, and so does the sign-up link of someone who holds one, so any other open one ends.
# A sign-up under way may open the link again if it fails, so it expires at the epoch: a claim only writes while the
# expiry it read is unchanged, and no server's clock finds the link open. Used links end too.
_ASSIGN: Final = """
WITH ended AS (
    UPDATE "LiteLLM_InvitationLink" link
    SET expires_at = 'epoch', is_accepted = TRUE
    FROM "LiteLLM_UserTable" maker
    WHERE link.user_id = $1 AND (NOT link.is_accepted OR link.expires_at > NOW() AT TIME ZONE 'UTC')
      AND maker.user_id = link.created_by AND maker.user_role IS DISTINCT FROM 'proxy_admin'
      AND maker.user_id <> ALL($4::text[])
)
INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by)
VALUES ($1, $2, $3)
ON CONFLICT (user_id, role_id) DO NOTHING
RETURNING user_id, role_id, assigned_by, created_at
"""
_UNASSIGN: Final = """
DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = $1 AND role_id = $2
RETURNING user_id, role_id, assigned_by, created_at
"""
_ASSIGNMENTS: Final = """
SELECT user_id, role_id, assigned_by, created_at FROM "LiteLLM_RoleAssignment" WHERE user_id = $1 ORDER BY role_id
"""
_USER_ROLE: Final = """
SELECT user_role FROM "LiteLLM_UserTable" WHERE user_id = $1
"""

_HELD_ROWS: Final = TypeAdapter(tuple[HeldRole, ...])
_ROLE_ROWS: Final = TypeAdapter(tuple[StoredRole, ...])
_ASSIGNMENT_ROWS: Final = TypeAdapter(tuple[RoleAssignment, ...])
HeldByUser: TypeAlias = Mapping[str, tuple[HeldRole, ...] | ValidationError]


# Whoever takes both takes the role's first.
_ROLE_LOCK: Final = "litellm.role"
_USER_LOCK: Final = "litellm.role_grant"


class RoleWriteRefusal(str, Enum):
    NOT_FOUND = "not_found"
    STALE_VERSION = "stale_version"
    IN_USE = "in_use"
    NAME_TAKEN = "name_taken"


RoleWrite: TypeAlias = StoredRole | RoleWriteRefusal
NameTaken: TypeAlias = Literal[RoleWriteRefusal.NAME_TAKEN]


class AssignOutcome(str, Enum):
    ALREADY_ASSIGNED = "already_assigned"
    USER_NOT_FOUND = "user_not_found"
    ROLE_NOT_FOUND = "role_not_found"


Assignment: TypeAlias = RoleAssignment | AssignOutcome
_P = ParamSpec("_P")


def _reporting_a_missing_user(give: Callable[_P, Awaitable[Assignment]]) -> Callable[_P, Awaitable[Assignment]]:
    @wraps(give)
    async def reporting(*args: _P.args, **kwargs: _P.kwargs) -> Assignment:  # kwargs-ok: typed by _P
        try:
            return await give(*args, **kwargs)
        except Exception as exc:
            if PrismaDBExceptionHandler.postgres_sqlstate(exc) == _FOREIGN_KEY_VIOLATION:
                return AssignOutcome.USER_NOT_FOUND
            raise

    return reporting


@dataclass(frozen=True, slots=True)
class UserRow:
    user_role: object


def _parsed(rows: Sequence[Mapping[str, object]]) -> tuple[HeldRole, ...] | ValidationError:
    try:
        return _HELD_ROWS.validate_python(rows)
    except ValidationError as exc:
        return exc


class _Transaction(Protocol):
    async def execute_raw(self, query: LiteralString) -> int: ...

    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class _Database(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...

    def tx(self, *, max_wait: timedelta, timeout: timedelta) -> AbstractAsyncContextManager[_Transaction]: ...


class _PrimaryClient(Protocol):
    @property
    def writer_db(self) -> _Database: ...


async def _lock(transaction: _Transaction, kind: str, key: str) -> None:
    """Held to the end of the transaction, so the next statement sees what the holder before committed."""
    await transaction.query_raw("SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtext($1), hashtext($2))", kind, key)


async def may_invite_without_admin(transaction: _Transaction, user_id: str) -> bool:
    """Whether someone other than a proxy admin may invite the user. ``transaction`` is the one that inserts the invitation."""
    # One at a time per user, so a role and an invitation never miss each other.
    await _lock(transaction, _USER_LOCK, user_id)
    # Asked first, since a failed read would end the transaction. No row here: no table, or one that holds nothing.
    stored: Final = await transaction.query_raw(
        """SELECT has_any_column_privilege(rel, 'SELECT') AS readable
        FROM to_regclass('"LiteLLM_RoleAssignment"') AS rel WHERE pg_relation_size(rel) > 0"""
    )
    if not stored:
        return True
    # Unreadable rows may be the user's. Any assignment counts: one that grants nothing today can after an upgrade.
    return bool(stored[0]["readable"]) and not await transaction.query_raw(
        'SELECT 1 FROM "LiteLLM_RoleAssignment" WHERE user_id = $1 LIMIT 1', user_id
    )


async def _unless_name_taken(write: Awaitable[Sequence[Mapping[str, object]]]) -> tuple[StoredRole, ...] | NameTaken:
    try:
        return _ROLE_ROWS.validate_python(await write)
    except Exception as exc:
        if PrismaDBExceptionHandler.postgres_sqlstate(exc) == _UNIQUE_VIOLATION:
            return RoleWriteRefusal.NAME_TAKEN
        raise


async def _give(
    transaction: _Transaction, user_id: str, role_id: str, assigned_by: str, built_in_admins: Sequence[str]
) -> Assignment:
    await _lock(transaction, _USER_LOCK, user_id)
    inserted: Final = _ASSIGNMENT_ROWS.validate_python(
        await transaction.query_raw(_ASSIGN, user_id, role_id, assigned_by, list(built_in_admins))
    )
    return inserted[0] if inserted else AssignOutcome.ALREADY_ASSIGNED


@dataclass(frozen=True, slots=True)
class RoleRepository:
    prisma_client: _PrimaryClient

    @property
    def _db(self) -> _Database:
        return self.prisma_client.writer_db

    async def held_roles(self, user_ids: Sequence[str], limit: timedelta) -> HeldByUser:
        """Each user's roles, or why theirs cannot be read. Postgres ends the read at ``limit``."""
        async with self._db.tx(max_wait=limit, timeout=limit + timedelta(seconds=5)) as transaction:
            # ``SET LOCAL``, not ``set_config(..., true)``: the latter pins the connection behind AWS RDS Proxy.
            await transaction.execute_raw(
                trusted_sql(f"SET LOCAL statement_timeout = {int(limit / timedelta(milliseconds=1))}")
            )
            rows: Final = await transaction.query_raw(_HELD, list(user_ids))
        by_user: Final = defaultdict[object, list[Mapping[str, object]]](list)
        for row in rows:
            by_user[row["user_id"]].append(row)
        return {user_id: _parsed(by_user[user_id]) for user_id in user_ids}

    async def list_roles(self) -> tuple[StoredRole, ...]:
        return _ROLE_ROWS.validate_python(await self._db.query_raw(_LIST))

    async def get(self, role_id: str) -> StoredRole | None:
        found: Final = _ROLE_ROWS.validate_python(await self._db.query_raw(_GET, role_id))
        return found[0] if found else None

    @asynccontextmanager
    async def _locking_write(self) -> AsyncGenerator[_Transaction, None]:
        async with self._db.tx(max_wait=_TRANSACTION_TIMEOUT, timeout=_TRANSACTION_TIMEOUT) as transaction:
            await transaction.execute_raw(
                trusted_sql(f"SET LOCAL lock_timeout = {int(_LOCK_WAIT / timedelta(milliseconds=1))}")
            )
            yield transaction

    async def create(
        self, name: str, description: str, permissions: Sequence[str], created_by: str
    ) -> StoredRole | NameTaken:
        written: Final = await _unless_name_taken(
            self._db.query_raw(_CREATE, str(uuid4()), name, description, list(permissions), created_by)
        )
        return written if written is RoleWriteRefusal.NAME_TAKEN else written[0]

    async def update(
        self, role_id: str, version: int, name: str, description: str, permissions: Sequence[str], updated_by: str
    ) -> RoleWrite:
        written: Final = await _unless_name_taken(
            self._db.query_raw(_UPDATE, role_id, version, name, description, list(permissions), updated_by)
        )
        if written is RoleWriteRefusal.NAME_TAKEN:
            return written
        if written:
            return written[0]
        return RoleWriteRefusal.STALE_VERSION if await self.get(role_id) else RoleWriteRefusal.NOT_FOUND

    async def delete(self, role_id: str) -> RoleWrite:
        async with self._locking_write() as transaction:
            await _lock(transaction, _ROLE_LOCK, role_id)
            deleted: Final = await transaction.query_raw(_DELETE, role_id)
        if deleted:
            return _ROLE_ROWS.validate_python(deleted)[0]
        return RoleWriteRefusal.IN_USE if await self.get(role_id) else RoleWriteRefusal.NOT_FOUND

    @_reporting_a_missing_user
    async def assign_built_in(
        self, user_id: str, role_id: str, assigned_by: str, built_in_admins: Sequence[str]
    ) -> Assignment:
        async with self._locking_write() as transaction:
            return await _give(transaction, user_id, role_id, assigned_by, built_in_admins)

    @_reporting_a_missing_user
    async def assign_custom(
        self, user_id: str, role_id: str, assigned_by: str, built_in_admins: Sequence[str]
    ) -> Assignment:
        async with self._locking_write() as transaction:
            await _lock(transaction, _ROLE_LOCK, role_id)
            if not await transaction.query_raw(_GET, role_id):
                return AssignOutcome.ROLE_NOT_FOUND
            return await _give(transaction, user_id, role_id, assigned_by, built_in_admins)

    async def unassign(self, user_id: str, role_id: str) -> RoleAssignment | None:
        removed: Final = _ASSIGNMENT_ROWS.validate_python(await self._db.query_raw(_UNASSIGN, user_id, role_id))
        return removed[0] if removed else None

    async def assignments(self, user_id: str) -> tuple[RoleAssignment, ...]:
        return _ASSIGNMENT_ROWS.validate_python(await self._db.query_raw(_ASSIGNMENTS, user_id))

    async def user_row(self, user_id: str) -> UserRow | None:
        found: Final = await self._db.query_raw(_USER_ROLE, user_id)
        return UserRow(user_role=found[0].get("user_role")) if found else None
