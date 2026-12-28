from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final

from fastapi.testclient import TestClient


def problem(response: object) -> tuple[int, str]:
    return response.status_code, response.json()["type"].rsplit(":", 1)[-1]


def from_template(client: TestClient, template: str) -> str:
    """The id of a new role saved as the template filled it."""
    path: Final = "/management/v1/roles"
    body: Final = next(each for each in client.get(path).json()["templates"] if each["name"] == template)
    created: Final = client.post(path, json=body)
    assert created.status_code == 201, created.text
    return created.json()["role_id"]


def _refusal(code: str) -> Exception:
    from prisma.errors import RawQueryError

    return RawQueryError({"user_facing_error": {"meta": {"code": code, "message": "constraint"}}})


@dataclass(slots=True)
class FakeDatabase:
    users: dict[str, str | None] = field(default_factory=lambda: {"ada": "internal_user", "root": "proxy_admin"})
    assignments: dict[tuple[str, str], str] = field(default_factory=dict)
    roles: dict[str, dict[str, object]] = field(default_factory=dict)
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

    def _refuse_taken(self, name: object, but: str = "") -> None:
        if any(row["name"] == name and role_id != but for role_id, row in self.roles.items()):
            raise _refusal("23505")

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

    def _create(
        self, role_id: str, name: object, description: object, permissions: object
    ) -> Sequence[Mapping[str, object]]:
        self._refuse_taken(name)
        self.roles[role_id] = dict(
            role_id=role_id, name=name, description=description, permissions=permissions, version=1
        )
        return [dict(self.roles[role_id])]

    def _update(
        self, role_id: str, version: object, name: object, description: object, permissions: object
    ) -> Sequence[Mapping[str, object]]:
        row: Final = self.roles.get(role_id)
        if row is None or row["version"] != version:
            return []
        self._refuse_taken(name, but=role_id)
        row.update(name=name, description=description, permissions=permissions, version=int(str(version)) + 1)
        return [dict(row)]

    def _delete(self, role_id: str) -> Sequence[Mapping[str, object]]:
        if role_id not in self.roles or any(held == role_id for _, held in self.assignments):
            return []
        return [self.roles.pop(role_id)]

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
        if statement.startswith('INSERT INTO "LiteLLM_Role"'):
            return self._create(first, *args[1:4])
        if statement.startswith("UPDATE"):
            return self._update(first, *args[1:5])
        if statement.startswith('DELETE FROM "LiteLLM_RoleAssignment"'):
            return self._unassign(first, str(args[1]))
        if statement.startswith("DELETE"):
            return self._delete(first)
        if 'FROM "LiteLLM_RoleAssignment"' in statement:
            return [self._assignment(*key) for key in sorted(self.assignments) if key[0] == first]
        return [dict(row) for role_id, row in self.roles.items() if not args or role_id == first]
