"""An in-memory artifact table and user table shaped like the Prisma client the artifact service reads."""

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


class FakeArtifactTable:
    def __init__(self) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.last_where: object = None

    async def find_unique(self, where):
        return self.rows.get(where["artifact_id"])

    async def find_many(self, where=None, order=None, take=None):
        self.last_where = where
        owners = (where or {}).get("user_id", {}).get("in")
        invited = (where or {}).get("shared_with_user_ids", {}).get("hasSome")
        return [
            row
            for row in self.rows.values()
            if (owners is None or row.user_id in owners)
            and (invited is None or set(row.shared_with_user_ids) & set(invited))
        ]

    async def create(self, data):
        defaults = {
            "description": None,
            "tags": [],
            "shared_with": [],
            "shared_with_user_ids": [],
            "updated_at": UPDATED_AT,
        }
        row = SimpleNamespace(**{**defaults, **data})
        self.rows[row.artifact_id] = row
        return row

    async def update(self, where, data):
        row = SimpleNamespace(**{**vars(self.rows[where["artifact_id"]]), **data})
        self.rows[row.artifact_id] = row
        return row

    async def delete(self, where):
        return self.rows.pop(where["artifact_id"])

    async def delete_many(self, where):
        return len([self.rows.pop(artifact_id) for artifact_id in where["artifact_id"]["in"]])


class FakeUserTable:
    def __init__(self, users: dict[str, dict[str, object]]) -> None:
        self.users = users

    async def find_unique(self, where):
        user = self.users.get(where["user_id"])
        return None if user is None else {"user_id": where["user_id"], **user}

    async def find_many(self, where, take=None):
        wanted = {clause["user_email"]["equals"].lower() for clause in where["OR"]}
        return [
            SimpleNamespace(user_id=user_id, user_email=user.get("user_email"))
            for user_id, user in self.users.items()
            if str(user.get("user_email", "")).strip().lower() in wanted
        ]


class FakeFileContentTable:
    def __init__(self) -> None:
        self.rows: dict[str, bytes] = {}

    async def create(self, data):
        row_id = f"content-{len(self.rows) + 1}-{id(data)}"
        self.rows[row_id] = data["content"].decode()
        return SimpleNamespace(id=row_id)

    async def find_unique(self, where):
        content = self.rows.get(where["id"])
        return None if content is None else SimpleNamespace(content=SimpleNamespace(decode=lambda: content))

    async def delete(self, where):
        self.rows.pop(where["id"], None)


USERS: Final = {
    "owner": {"user_email": "owner@example.com", "teams": ["team-a"]},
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
    )
    return SimpleNamespace(db=database, writer_db=database)
