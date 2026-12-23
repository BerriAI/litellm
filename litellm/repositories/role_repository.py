"""Roles and assignments. Every statement runs on the primary, so a change is seen by the next read on any replica."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import timedelta
from typing import Final, Protocol, TypeAlias

from pydantic import TypeAdapter, ValidationError
from typing_extensions import LiteralString

from litellm.models.role import HeldRole
from litellm.proxy.db.db_transaction_queue.spend_logs_partition_manager import trusted_sql

# One array parameter however many users. ``to_jsonb`` so a permissions array of any shape reaches its owner's parsing.
_HELD: Final = """
SELECT assignment.user_id, assignment.role_id, to_jsonb(role.permissions) AS permissions
FROM "LiteLLM_RoleAssignment" assignment
LEFT JOIN "LiteLLM_Role" role ON role.role_id = assignment.role_id
WHERE assignment.user_id = ANY($1::text[])
"""

_HELD_ROWS: Final = TypeAdapter(tuple[HeldRole, ...])
HeldByUser: TypeAlias = Mapping[str, tuple[HeldRole, ...] | ValidationError]


def _parsed(rows: Sequence[Mapping[str, object]]) -> tuple[HeldRole, ...] | ValidationError:
    try:
        return _HELD_ROWS.validate_python(rows)
    except ValidationError as exc:
        return exc


class _Transaction(Protocol):
    async def execute_raw(self, query: LiteralString) -> int: ...

    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class _Database(Protocol):
    def tx(self, *, max_wait: timedelta, timeout: timedelta) -> AbstractAsyncContextManager[_Transaction]: ...


class _PrimaryClient(Protocol):
    @property
    def writer_db(self) -> _Database: ...


async def _lock_grants(transaction: _Transaction, user_id: str) -> None:
    """One at a time per user, so a role and an invitation never miss each other. The next statement sees the other."""
    await transaction.query_raw(
        "SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtext('litellm.role_grant'), hashtext($1))", user_id
    )


async def may_invite_without_admin(transaction: _Transaction, user_id: str) -> bool:
    """Whether someone other than a proxy admin may invite the user. ``transaction`` is the one that inserts the invitation."""
    await _lock_grants(transaction, user_id)
    ready: Final = await transaction.query_raw("""SELECT 1 WHERE to_regclass('"LiteLLM_RoleAssignment"') IS NOT NULL""")
    if not ready:
        return True
    # Any assignment counts: one that grants nothing today can grant after an upgrade.
    return not await transaction.query_raw('SELECT 1 FROM "LiteLLM_RoleAssignment" WHERE user_id = $1 LIMIT 1', user_id)


@dataclass(frozen=True, slots=True)
class RoleRepository:
    prisma_client: _PrimaryClient

    async def held_roles(self, user_ids: Sequence[str], limit: timedelta) -> HeldByUser:
        """Each user's roles, or why theirs cannot be read. Postgres ends the read at ``limit``."""
        database: Final = self.prisma_client.writer_db
        async with database.tx(max_wait=limit, timeout=limit + timedelta(seconds=5)) as transaction:
            # ``SET LOCAL``, not ``set_config(..., true)``: the latter pins the connection behind AWS RDS Proxy.
            await transaction.execute_raw(
                trusted_sql(f"SET LOCAL statement_timeout = {int(limit / timedelta(milliseconds=1))}")
            )
            rows: Final = await transaction.query_raw(_HELD, list(user_ids))
        by_user: Final = defaultdict[object, list[Mapping[str, object]]](list)
        for row in rows:
            by_user[row["user_id"]].append(row)
        return {user_id: _parsed(by_user[user_id]) for user_id in user_ids}
