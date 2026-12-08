"""An in-memory artifact table and user table shaped like the Prisma client the artifact service reads."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

from litellm.proxy.artifacts.service import ArtifactSettings
from tests.unit.llms.base_llm.files.fake_s3 import FAKE_S3_ENDPOINT

UPDATED_AT: Final = datetime(2026, 12, 1, tzinfo=timezone.utc)


def db_settings() -> ArtifactSettings:
    return ArtifactSettings()


def settings(*, allow_public_links: bool = False) -> ArtifactSettings:
    return ArtifactSettings(
        storage_backend="s3",
        s3_bucket_name="pages",
        s3_region_name="us-east-1",
        s3_endpoint_url=FAKE_S3_ENDPOINT,
        allow_public_links=allow_public_links,
    )


def _field_matches(value: object, condition: object) -> bool:
    if not isinstance(condition, dict):
        return value == condition
    if "contains" in condition:
        return value is not None and condition["contains"].lower() in str(value).lower()
    if "has" in condition:
        return condition["has"] in value
    if "hasSome" in condition:
        return bool(set(value) & set(condition["hasSome"]))
    if "in" in condition:
        return value in condition["in"]
    raise AssertionError(f"unsupported filter {condition}")


def matches(row: SimpleNamespace, where: Mapping[str, object] | None) -> bool:
    """Evaluate the Prisma ``where`` shapes the artifact service sends, so a wrong filter returns wrong rows."""
    return all(
        all(matches(row, clause) for clause in condition)
        if field == "AND"
        else any(matches(row, clause) for clause in condition)
        if field == "OR"
        else not matches(row, condition)
        if field == "NOT"
        else _field_matches(getattr(row, field), condition)
        for field, condition in (where or {}).items()
    )


class FakeArtifactTable:
    def __init__(self) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.fail_next_update = False

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        return self.rows.get(where["artifact_id"])

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        order: Sequence[Mapping[str, str]] | None = None,
        take: int | None = None,
        skip: int | None = None,
    ) -> list[SimpleNamespace]:
        found = [row for row in self.rows.values() if matches(row, where)][skip or 0 :]
        return found if take is None else found[:take]

    async def count(self, where: Mapping[str, object] | None = None) -> int:
        return len([row for row in self.rows.values() if matches(row, where)])

    async def create(self, data: Mapping[str, object]) -> SimpleNamespace:
        defaults = {
            "description": None,
            "tags": [],
            "shared_with_user_ids": [],
            "shared_by_admin": False,
            "updated_at": UPDATED_AT,
        }
        row = SimpleNamespace(**{**defaults, **data})
        self.rows[row.artifact_id] = row
        return row

    async def update(self, where: Mapping[str, str], data: Mapping[str, object]) -> SimpleNamespace:
        if self.fail_next_update:
            self.fail_next_update = False
            raise RuntimeError("database unavailable")
        row = SimpleNamespace(**{**vars(self.rows[where["artifact_id"]]), **data})
        self.rows[row.artifact_id] = row
        return row

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        if self.fail_next_update:
            self.fail_next_update = False
            raise RuntimeError("database unavailable")
        found = [row for row in self.rows.values() if matches(row, where)]
        for row in found:
            self.rows[row.artifact_id] = SimpleNamespace(**{**vars(row), **data})
        return len(found)

    async def delete(self, where: Mapping[str, str]) -> SimpleNamespace:
        return self.rows.pop(where["artifact_id"])

    async def delete_many(self, where: Mapping[str, Mapping[str, Sequence[str]]]) -> int:
        return len([self.rows.pop(artifact_id) for artifact_id in where["artifact_id"]["in"]])


class FakeTeamTable:
    def __init__(self) -> None:
        self.team_ids = {"team-a", "team-b"}

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        return SimpleNamespace(team_id=where["team_id"]) if where["team_id"] in self.team_ids else None


class FakeTransaction:
    """The transaction the service opens: the locks an insert takes on its team and its owner, the user lookups
    behind an invite list, and the statements that clean up after deleted users."""

    def __init__(self, database: SimpleNamespace) -> None:
        self.litellm_artifacttable = database.litellm_artifacttable
        self.litellm_teamtable = database.litellm_teamtable
        self.locked: list[str] = database.locked
        self.users: dict[str, dict[str, object]] = database.litellm_usertable.users

    async def __aenter__(self) -> "FakeTransaction":
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False

    async def query_raw(self, query: str, *args: Sequence[str] | str | None) -> list[dict[str, object]]:
        if "pg_advisory_xact_lock" in query:
            self.locked.append(args[0])
            return [{"locked": True}]
        if 'FROM "LiteLLM_TeamTable"' in query and "FOR KEY SHARE" in query:
            return [{"found": 1}] if args[0] in self.litellm_teamtable.team_ids else []
        if "ANY($1::text[])" in query and "FOR KEY SHARE" in query:
            return [{"user_id": user_id} for user_id in args[0] if user_id in self.users]
        if 'FROM "LiteLLM_UserTable"' in query and "FOR KEY SHARE" in query:
            return [{"found": 1}] if args[0] in self.users else []
        if query.startswith("DELETE"):
            (user_ids,) = args
            rows = self.litellm_artifacttable.rows
            deleted = [rows.pop(artifact_id) for artifact_id, row in list(rows.items()) if row.user_id in user_ids]
            return [{"storage_url": row.storage_url} for row in deleted]
        if "LiteLLM_OrganizationMembership" not in query:
            (user_ids,) = args
            return [
                {"user_id": user_id, "user_email": self.users[user_id].get("user_email")}
                for user_id in user_ids
                if user_id in self.users
            ]
        user_ids, inviter = args
        orgs = set(self.users.get(inviter, {}).get("orgs", ()))
        return [
            {"user_id": user_id}
            for user_id in user_ids
            if user_id in self.users and (inviter is None or orgs & set(self.users[user_id].get("orgs", ())))
        ]

    async def execute_raw(self, _query: str, user_ids: Sequence[str]) -> int:
        for row in self.litellm_artifacttable.rows.values():
            row.shared_with_user_ids = [kept for kept in row.shared_with_user_ids if kept not in user_ids]
        return 0


class FakeUserTable:
    def __init__(self, users: dict[str, dict[str, object]]) -> None:
        self.users = users

    async def find_unique(self, where: Mapping[str, str]) -> dict[str, object] | None:
        user = self.users.get(where["user_id"])
        return None if user is None else {"user_id": where["user_id"], **user}


class FakeUISettingsTable:
    def __init__(self) -> None:
        self.ui_settings: dict[str, object] = {}

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace:
        return SimpleNamespace(ui_settings=dict(self.ui_settings))


class FakeFileContentTable:
    def __init__(self) -> None:
        self.rows: dict[str, str] = {}

    async def create(self, data: Mapping[str, bytes]) -> SimpleNamespace:
        row_id = f"content-{len(self.rows) + 1}-{id(data)}"
        self.rows[row_id] = data["content"].decode()
        return SimpleNamespace(id=row_id)

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        content = self.rows.get(where["id"])
        return None if content is None else SimpleNamespace(content=SimpleNamespace(decode=lambda: content))

    async def delete(self, where: Mapping[str, str]) -> None:
        self.rows.pop(where["id"], None)


USERS: Final = {
    "owner": {"user_email": "owner@example.com", "teams": ["team-a", "team-b"]},
    "mate": {"user_email": "mate@example.com", "teams": ["team-a"]},
    "out": {"user_email": "out@example.com"},
    "guest": {"user_email": "Guest@Example.com"},
    "root": {"user_role": "proxy_admin"},
}


def fake_prisma(users: dict[str, dict[str, object]] | None = None) -> SimpleNamespace:
    database = SimpleNamespace(
        litellm_artifacttable=FakeArtifactTable(),
        litellm_usertable=FakeUserTable(
            {user_id: dict(user) for user_id, user in (USERS if users is None else users).items()}
        ),
        litellm_managedfilecontenttable=FakeFileContentTable(),
        litellm_teamtable=FakeTeamTable(),
        litellm_uisettings=FakeUISettingsTable(),
        locked=[],
    )
    return SimpleNamespace(db=database, writer_db=database, tx=lambda: FakeTransaction(database))
