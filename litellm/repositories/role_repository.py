"""Roles and assignments. Every statement runs on the primary, so a change is seen by the next read on any replica."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import TypeAdapter
from typing_extensions import LiteralString

from litellm.models.role import HeldRole

_HELD: Final = """
SELECT assignment.role_id, role.permissions
FROM "LiteLLM_RoleAssignment" assignment
LEFT JOIN "LiteLLM_Role" role ON role.role_id = assignment.role_id
WHERE assignment.user_id = $1
"""
_USER_ROLE: Final = """
SELECT user_role FROM "LiteLLM_UserTable" WHERE user_id = $1
"""

_HELD_ROWS: Final = TypeAdapter(tuple[HeldRole, ...])


@dataclass(frozen=True, slots=True)
class UserRow:
    user_role: object


class _RawDatabase(Protocol):
    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class _PrimaryClient(Protocol):
    @property
    def writer_db(self) -> _RawDatabase: ...


@dataclass(frozen=True, slots=True)
class RoleRepository:
    prisma_client: _PrimaryClient

    @property
    def _db(self) -> _RawDatabase:
        return self.prisma_client.writer_db

    async def held_roles(self, user_id: str) -> tuple[HeldRole, ...]:
        return _HELD_ROWS.validate_python(await self._db.query_raw(_HELD, user_id))

    async def user_row(self, user_id: str) -> UserRow | None:
        found: Final = await self._db.query_raw(_USER_ROLE, user_id)
        return UserRow(user_role=found[0].get("user_role")) if found else None
