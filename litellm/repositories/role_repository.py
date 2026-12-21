"""Roles and assignments. Every statement runs on the primary, so a change is seen by the next read on any replica."""

from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from enum import Enum
from typing import Final, Protocol, TypeAlias
from uuid import uuid4

from pydantic import TypeAdapter
from typing_extensions import LiteralString

from litellm.models.role import HeldRole, RoleAssignment, StoredRole
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

_UNIQUE_VIOLATION: Final = "23505"
_FOREIGN_KEY_VIOLATION: Final = "23503"

_HELD: Final = """
SELECT assignment.role_id, role.permissions
FROM "LiteLLM_RoleAssignment" assignment
LEFT JOIN "LiteLLM_Role" role ON role.role_id = assignment.role_id
WHERE assignment.user_id = $1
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
# An open invitation lets whoever made it set this person's password, so it ends when they gain a role,
# unless a proxy admin made it. Accepted, not only expired: a claim already past its expiry check still reads that.
_ASSIGN: Final = """
WITH ended AS (
    UPDATE "LiteLLM_InvitationLink" link
    SET expires_at = LEAST(link.expires_at, NOW() AT TIME ZONE 'UTC'), is_accepted = TRUE
    FROM "LiteLLM_UserTable" maker
    WHERE link.user_id = $1 AND NOT link.is_accepted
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


class RoleWriteRefusal(str, Enum):
    NAME_TAKEN = "name_taken"


class AssignOutcome(str, Enum):
    ALREADY_ASSIGNED = "already_assigned"
    USER_NOT_FOUND = "user_not_found"


@dataclass(frozen=True, slots=True)
class UserRow:
    user_role: object


class _RawDatabase(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class _Writer(_RawDatabase, Protocol):
    def tx(self) -> AbstractAsyncContextManager[_RawDatabase]: ...


class _PrimaryClient(Protocol):
    @property
    def writer_db(self) -> _Writer: ...


async def _lock_grants(transaction: _RawDatabase, user_id: str) -> None:
    # The insert or recheck must get a new snapshot after a concurrent grant or invitation commits.
    await transaction.query_raw(
        "SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtext('litellm.role_grant'), hashtext($1))", user_id
    )


async def may_invite_without_admin(transaction: _RawDatabase, user_id: str) -> bool:
    await _lock_grants(transaction, user_id)
    ready: Final = await transaction.query_raw("""SELECT 1 WHERE to_regclass('"LiteLLM_RoleAssignment"') IS NOT NULL""")
    if not ready:
        return True
    # An assignment can start granting access after a role edit or an upgrade.
    return not await transaction.query_raw('SELECT 1 FROM "LiteLLM_RoleAssignment" WHERE user_id = $1 LIMIT 1', user_id)


RoleWrite: TypeAlias = StoredRole | RoleWriteRefusal


@dataclass(frozen=True, slots=True)
class RoleRepository:
    prisma_client: _PrimaryClient

    @property
    def _db(self) -> _RawDatabase:
        return self.prisma_client.writer_db

    async def held_roles(self, user_id: str) -> tuple[HeldRole, ...]:
        return _HELD_ROWS.validate_python(await self._db.query_raw(_HELD, user_id))

    async def list_roles(self) -> tuple[StoredRole, ...]:
        return _ROLE_ROWS.validate_python(await self._db.query_raw(_LIST))

    async def get(self, role_id: str) -> StoredRole | None:
        found: Final = _ROLE_ROWS.validate_python(await self._db.query_raw(_GET, role_id))
        return found[0] if found else None

    async def create(self, name: str, description: str, permissions: Sequence[str], created_by: str) -> RoleWrite:
        try:
            created: Final = await self._db.query_raw(
                _CREATE, str(uuid4()), name, description, list(permissions), created_by
            )
        except Exception as exc:
            if PrismaDBExceptionHandler.postgres_sqlstate(exc) == _UNIQUE_VIOLATION:
                return RoleWriteRefusal.NAME_TAKEN
            raise
        return _ROLE_ROWS.validate_python(created)[0]

    async def assign(
        self, user_id: str, role_id: str, assigned_by: str, built_in_admins: Sequence[str]
    ) -> RoleAssignment | AssignOutcome:
        try:
            async with self.prisma_client.writer_db.tx() as transaction:
                await _lock_grants(transaction, user_id)
                inserted: Final = _ASSIGNMENT_ROWS.validate_python(
                    await transaction.query_raw(_ASSIGN, user_id, role_id, assigned_by, list(built_in_admins))
                )
        except Exception as exc:
            if PrismaDBExceptionHandler.postgres_sqlstate(exc) == _FOREIGN_KEY_VIOLATION:
                return AssignOutcome.USER_NOT_FOUND
            raise
        return inserted[0] if inserted else AssignOutcome.ALREADY_ASSIGNED

    async def unassign(self, user_id: str, role_id: str) -> RoleAssignment | None:
        removed: Final = _ASSIGNMENT_ROWS.validate_python(await self._db.query_raw(_UNASSIGN, user_id, role_id))
        return removed[0] if removed else None

    async def assignments(self, user_id: str) -> tuple[RoleAssignment, ...]:
        return _ASSIGNMENT_ROWS.validate_python(await self._db.query_raw(_ASSIGNMENTS, user_id))

    async def user_row(self, user_id: str) -> UserRow | None:
        found: Final = await self._db.query_raw(_USER_ROLE, user_id)
        return UserRow(user_role=found[0].get("user_role")) if found else None
