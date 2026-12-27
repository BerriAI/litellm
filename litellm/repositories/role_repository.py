"""Roles and assignments. Every statement runs on the primary, so a change is seen by the next read on any replica."""

from collections import defaultdict
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from functools import wraps
from typing import Final, Literal, TypeAlias
from uuid import uuid4

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ParamSpec

from litellm.models.role import HeldRole, RoleAssignment, StoredRole
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions

_UNIQUE_VIOLATION: Final = "23505"
_FOREIGN_KEY_VIOLATION: Final = "23503"
_TRANSACTION_TIMEOUT_MS: Final = 10_000
_LOCK_WAIT_MS: Final = 5_000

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


async def _lock(transaction: transactions.QueryTransaction, kind: str, key: str) -> None:
    """Held to the end of the transaction, so the next statement sees what the holder before committed."""
    await database_rows.RoleRowsRepository(transaction).lock_role_change(kind, key)


async def may_invite_without_admin(transaction: transactions.QueryTransaction, user_id: str) -> bool:
    """Whether someone other than a proxy admin may invite the user. ``transaction`` is the one that inserts the invitation."""
    # One at a time per user, so a role and an invitation never miss each other.
    await _lock(transaction, _USER_LOCK, user_id)
    ready: Final = await database_rows.RoleAssignmentRowsRepository(transaction).assignments_installed()
    if not ready:
        return True
    # Any assignment counts: one that grants nothing today can grant after an upgrade.
    return not await database_rows.RoleAssignmentRowsRepository(transaction).user_has_assignments(user_id)


async def _unless_name_taken(write: Awaitable[Sequence[Mapping[str, object]]]) -> tuple[StoredRole, ...] | NameTaken:
    try:
        return _ROLE_ROWS.validate_python(await write)
    except Exception as exc:
        if PrismaDBExceptionHandler.postgres_sqlstate(exc) == _UNIQUE_VIOLATION:
            return RoleWriteRefusal.NAME_TAKEN
        raise


async def _give(
    transaction: transactions.QueryTransaction,
    user_id: str,
    role_id: str,
    assigned_by: str,
    built_in_admins: Sequence[str],
) -> Assignment:
    await _lock(transaction, _USER_LOCK, user_id)
    inserted: Final = _ASSIGNMENT_ROWS.validate_python(
        await database_rows.RoleAssignmentRowsRepository(transaction).give_role(
            user_id, role_id, assigned_by, list(built_in_admins)
        )
    )
    return inserted[0] if inserted else AssignOutcome.ALREADY_ASSIGNED


@dataclass(frozen=True, slots=True)
class RoleRepository:
    prisma_client: object

    async def held_roles(self, user_ids: Sequence[str], limit: timedelta) -> HeldByUser:
        """Each user's roles, or why theirs cannot be read. Postgres ends the read at ``limit``."""
        limit_ms: Final = int(limit / timedelta(milliseconds=1))
        async with transactions.transaction(
            self.prisma_client, max_wait_ms=limit_ms, timeout_ms=limit_ms + 5000, statement_timeout_ms=limit_ms
        ) as transaction:
            rows: Final = await database_rows.RoleRowsRepository(transaction).held_roles(list(user_ids))
        by_user: Final = defaultdict[object, list[Mapping[str, object]]](list)
        for row in rows:
            by_user[row["user_id"]].append(row)
        return {user_id: _parsed(by_user[user_id]) for user_id in user_ids}

    async def list_roles(self) -> tuple[StoredRole, ...]:
        return _ROLE_ROWS.validate_python(await database_rows.RoleRowsRepository(self.prisma_client).roles_by_name())

    async def get(self, role_id: str) -> StoredRole | None:
        found: Final = _ROLE_ROWS.validate_python(
            await database_rows.RoleRowsRepository(self.prisma_client).role_by_id(role_id)
        )
        return found[0] if found else None

    @asynccontextmanager
    async def _locking_write(self) -> AsyncGenerator[transactions.QueryTransaction, None]:
        async with transactions.transaction(
            self.prisma_client,
            max_wait_ms=_TRANSACTION_TIMEOUT_MS,
            timeout_ms=_TRANSACTION_TIMEOUT_MS,
            lock_timeout_ms=_LOCK_WAIT_MS,
        ) as transaction:
            yield transaction

    async def create(
        self, name: str, description: str, permissions: Sequence[str], created_by: str
    ) -> StoredRole | NameTaken:
        written: Final = await _unless_name_taken(
            database_rows.RoleRowsRepository(self.prisma_client).create_role(
                str(uuid4()), name, description, list(permissions), created_by
            )
        )
        return written if written is RoleWriteRefusal.NAME_TAKEN else written[0]

    async def update(
        self, role_id: str, version: int, name: str, description: str, permissions: Sequence[str], updated_by: str
    ) -> RoleWrite:
        written: Final = await _unless_name_taken(
            database_rows.RoleRowsRepository(self.prisma_client).update_role(
                role_id, version, name, description, list(permissions), updated_by
            )
        )
        if written is RoleWriteRefusal.NAME_TAKEN:
            return written
        if written:
            return written[0]
        return RoleWriteRefusal.STALE_VERSION if await self.get(role_id) else RoleWriteRefusal.NOT_FOUND

    async def delete(self, role_id: str) -> RoleWrite:
        async with self._locking_write() as transaction:
            await _lock(transaction, _ROLE_LOCK, role_id)
            deleted: Final = await database_rows.RoleRowsRepository(transaction).delete_role_if_unassigned(role_id)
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
            if not await database_rows.RoleRowsRepository(transaction).role_by_id(role_id):
                return AssignOutcome.ROLE_NOT_FOUND
            return await _give(transaction, user_id, role_id, assigned_by, built_in_admins)

    async def unassign(self, user_id: str, role_id: str) -> RoleAssignment | None:
        removed: Final = _ASSIGNMENT_ROWS.validate_python(
            await database_rows.RoleAssignmentRowsRepository(self.prisma_client).unassign_role(user_id, role_id)
        )
        return removed[0] if removed else None

    async def assignments(self, user_id: str) -> tuple[RoleAssignment, ...]:
        return _ASSIGNMENT_ROWS.validate_python(
            await database_rows.RoleAssignmentRowsRepository(self.prisma_client).role_assignments(user_id)
        )

    async def user_row(self, user_id: str) -> UserRow | None:
        found: Final = await database_rows.RoleRowsRepository(self.prisma_client).user_role(user_id)
        return UserRow(user_role=found[0].get("user_role")) if found else None
