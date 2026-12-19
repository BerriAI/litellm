"""Roles and assignments. Every statement runs on the primary, so a change is seen by the next read on any replica."""

from collections.abc import Mapping, Sequence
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
    NOT_FOUND = "not_found"
    STALE_VERSION = "stale_version"
    IN_USE = "in_use"
    NAME_TAKEN = "name_taken"


class AssignOutcome(str, Enum):
    ALREADY_ASSIGNED = "already_assigned"
    USER_NOT_FOUND = "user_not_found"


@dataclass(frozen=True, slots=True)
class UserRow:
    user_role: object


class _RawDatabase(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class _PrimaryClient(Protocol):
    @property
    def writer_db(self) -> _RawDatabase: ...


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

    async def update(
        self, role_id: str, version: int, name: str, description: str, permissions: Sequence[str], updated_by: str
    ) -> RoleWrite:
        try:
            updated: Final = await self._db.query_raw(
                _UPDATE, role_id, version, name, description, list(permissions), updated_by
            )
        except Exception as exc:
            if PrismaDBExceptionHandler.postgres_sqlstate(exc) == _UNIQUE_VIOLATION:
                return RoleWriteRefusal.NAME_TAKEN
            raise
        if updated:
            return _ROLE_ROWS.validate_python(updated)[0]
        return RoleWriteRefusal.STALE_VERSION if await self.get(role_id) else RoleWriteRefusal.NOT_FOUND

    async def delete(self, role_id: str) -> RoleWrite:
        deleted: Final = await self._db.query_raw(_DELETE, role_id)
        if deleted:
            return _ROLE_ROWS.validate_python(deleted)[0]
        return RoleWriteRefusal.IN_USE if await self.get(role_id) else RoleWriteRefusal.NOT_FOUND

    async def assign(
        self, user_id: str, role_id: str, assigned_by: str, built_in_admins: Sequence[str]
    ) -> RoleAssignment | AssignOutcome:
        try:
            inserted: Final = _ASSIGNMENT_ROWS.validate_python(
                await self._db.query_raw(_ASSIGN, user_id, role_id, assigned_by, list(built_in_admins))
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
