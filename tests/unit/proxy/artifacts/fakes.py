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
        return list(self.rows.values())

    async def create(self, data):
        row = SimpleNamespace(**{"description": None, "tags": [], "shared_with": [], "updated_at": UPDATED_AT, **data})
        self.rows[row.artifact_id] = row
        return row

    async def update(self, where, data):
        row = SimpleNamespace(**{**vars(self.rows[where["artifact_id"]]), **data})
        self.rows[row.artifact_id] = row
        return row

    async def delete(self, where):
        return self.rows.pop(where["artifact_id"])


class FakeUserTable:
    def __init__(self, users: dict[str, dict[str, object]]) -> None:
        self.users = users

    async def find_unique(self, where):
        user = self.users.get(where["user_id"])
        return None if user is None else {"user_id": where["user_id"], **user}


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


def fake_prisma(users: dict[str, dict[str, object]] | None = None) -> SimpleNamespace:
    database = SimpleNamespace(
        litellm_artifacttable=FakeArtifactTable(),
        litellm_usertable=FakeUserTable(users or {}),
        litellm_managedfilecontenttable=FakeFileContentTable(),
    )
    return SimpleNamespace(db=database, writer_db=database)
