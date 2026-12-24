from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final


def problem(response: object) -> tuple[int, str]:
    return response.status_code, response.json()["type"].rsplit(":", 1)[-1]


def _refusal(code: str) -> Exception:
    from prisma.errors import RawQueryError

    return RawQueryError({"user_facing_error": {"meta": {"code": code, "message": "constraint"}}})


@dataclass(slots=True)
class FakeDatabase:
    users: dict[str, str | None] = field(default_factory=lambda: {"ada": "internal_user", "root": "proxy_admin"})
    assignments: dict[tuple[str, str], str] = field(default_factory=dict)
    failure: Exception | None = None

    @property
    def writer_db(self) -> "FakeDatabase":
        return self

    @asynccontextmanager
    async def tx(self, *, max_wait: timedelta, timeout: timedelta) -> AsyncIterator["FakeDatabase"]:
        yield self

    async def execute_raw(self, query: str) -> int:
        return 0

    def _assignment(self, user_id: str, role_id: str) -> Mapping[str, object]:
        return {
            "user_id": user_id,
            "role_id": role_id,
            "assigned_by": self.assignments[(user_id, role_id)],
            "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        }

    def _assign(self, user_id: str, role_id: str, assigned_by: str) -> Sequence[Mapping[str, object]]:
        if user_id not in self.users:
            raise _refusal("23503")
        if (user_id, role_id) in self.assignments:
            return []
        self.assignments[(user_id, role_id)] = assigned_by
        return [self._assignment(user_id, role_id)]

    def _unassign(self, user_id: str, role_id: str) -> Sequence[Mapping[str, object]]:
        if (user_id, role_id) not in self.assignments:
            return []
        removed: Final = self._assignment(user_id, role_id)
        del self.assignments[(user_id, role_id)]
        return [removed]

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        if self.failure is not None:
            raise self.failure
        statement: Final = query.strip()
        first: Final = str(args[0]) if args else ""
        if "pg_advisory_xact_lock" in statement:
            return [{"locked": 1}]
        if statement.startswith("SELECT user_role"):
            return [{"user_role": self.users[first]}] if first in self.users else []
        if 'INSERT INTO "LiteLLM_RoleAssignment"' in statement:
            return self._assign(first, str(args[1]), str(args[2]))
        if statement.startswith("DELETE"):
            return self._unassign(first, str(args[1]))
        return [self._assignment(*key) for key in sorted(self.assignments) if key[0] == first]
