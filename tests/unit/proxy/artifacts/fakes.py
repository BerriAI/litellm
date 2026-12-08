"""An in-memory stand-in for the Prisma client the artifact service uses. It keeps the two things the real
database guarantees and the service relies on: a row cannot name a user or team that does not exist, and
deleting a user removes that user's artifacts and invites."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

from prisma.errors import ForeignKeyViolationError

from litellm.proxy.artifacts.service import ArtifactSettings
from tests.unit.llms.base_llm.files.fake_s3 import FAKE_S3_ENDPOINT

UPDATED_AT: Final = datetime(2026, 12, 1, tzinfo=timezone.utc)
USERS: Final = {
    "owner": {"user_email": "owner@example.com", "teams": ["team-a", "team-b"]},
    "mate": {"user_email": "mate@example.com", "teams": ["team-a"]},
    "out": {"user_email": "out@example.com"},
    "guest": {"user_email": "Guest@Example.com"},
    "root": {"user_role": "proxy_admin"},
}


def db_settings(**overrides: object) -> ArtifactSettings:
    return ArtifactSettings.model_validate(overrides)


def s3_settings(**overrides: object) -> ArtifactSettings:
    return ArtifactSettings.model_validate(
        {
            "storage_backend": "s3",
            "s3_bucket_name": "pages",
            "s3_region_name": "us-east-1",
            "s3_endpoint_url": FAKE_S3_ENDPOINT,
            **overrides,
        }
    )


def _field_matches(value: object, condition: object) -> bool:
    if not isinstance(condition, Mapping):
        return value == condition
    if "in" in condition:
        return value in condition["in"]
    if "some" in condition:
        return any(matches(item, condition["some"]) for item in value)
    raise AssertionError(f"unsupported filter {condition}")


def matches(row: SimpleNamespace, where: Mapping[str, object] | None) -> bool:
    """Evaluate the Prisma ``where`` shapes the artifact service sends, so a wrong filter returns wrong rows."""
    return all(
        any(matches(row, clause) for clause in condition)
        if field == "OR"
        else _field_matches(getattr(row, field), condition)
        for field, condition in (where or {}).items()
    )


class FakeArtifacts:
    def __init__(self, users: dict[str, dict[str, object]], team_ids: set[str]) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.users = users
        self.team_ids = team_ids
        self.fail_next_write = False

    def _share(self, user_id: str) -> SimpleNamespace:
        if user_id not in self.users:
            raise ForeignKeyViolationError({"user_facing_error": {"message": "share user", "meta": {}}})
        return SimpleNamespace(user_id=user_id, user=SimpleNamespace(user_email=self.users[user_id].get("user_email")))

    def _shares(self, current: Sequence[SimpleNamespace], nested: Mapping[str, object] | None) -> list[SimpleNamespace]:
        if nested is None:
            return list(current)
        kept = [] if "deleteMany" in nested else list(current)
        return kept + [self._share(share["user_id"]) for share in nested.get("create", ())]

    def _checked(self, row: SimpleNamespace) -> SimpleNamespace:
        if self.fail_next_write:
            self.fail_next_write = False
            raise RuntimeError("database unavailable")
        if row.user_id not in self.users or (row.team_id is not None and row.team_id not in self.team_ids):
            raise ForeignKeyViolationError({"user_facing_error": {"message": "owner or team", "meta": {}}})
        return row

    async def find_unique(self, where: Mapping[str, str], include: object = None) -> SimpleNamespace | None:
        return self.rows.get(where["artifact_id"])

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        include: object = None,
        order: object = None,
        take: int | None = None,
        skip: int | None = None,
    ) -> list[SimpleNamespace]:
        found = [row for row in self.rows.values() if matches(row, where)][skip or 0 :]
        return found if take is None else found[:take]

    async def count(self, where: Mapping[str, object] | None = None) -> int:
        return len([row for row in self.rows.values() if matches(row, where)])

    async def create(self, data: Mapping[str, object], include: object = None) -> SimpleNamespace:
        fields = {key: value for key, value in data.items() if key != "shares"}
        defaults = {
            "team_id": None,
            "visibility": "private",
            "html": None,
            "storage_url": None,
            "updated_at": UPDATED_AT,
        }
        row = self._checked(SimpleNamespace(**{**defaults, **fields}, shares=self._shares((), data.get("shares"))))
        self.rows[row.artifact_id] = row
        return row

    async def update(
        self, where: Mapping[str, str], data: Mapping[str, object], include: object = None
    ) -> SimpleNamespace:
        current = self.rows[where["artifact_id"]]
        fields = {key: value for key, value in data.items() if key != "shares"}
        row = self._checked(
            SimpleNamespace(**{**vars(current), **fields, "shares": self._shares(current.shares, data.get("shares"))})
        )
        self.rows[row.artifact_id] = row
        return row

    async def delete(self, where: Mapping[str, str], include: object = None) -> SimpleNamespace:
        return self.rows.pop(where["artifact_id"])


class FakeUsers:
    def __init__(self, users: dict[str, dict[str, object]]) -> None:
        self.users = users

    async def find_unique(self, where: Mapping[str, str]) -> dict[str, object] | None:
        user = self.users.get(where["user_id"])
        return None if user is None else {"user_id": where["user_id"], **user}


class FakeUISettings:
    def __init__(self) -> None:
        self.ui_settings: dict[str, object] = {}

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace:
        return SimpleNamespace(ui_settings=dict(self.ui_settings))


class FakeTransaction:
    """Answers the one raw query the service sends: which of these users the inviter may invite."""

    def __init__(self, users: dict[str, dict[str, object]]) -> None:
        self.users = users

    async def __aenter__(self) -> "FakeTransaction":
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False

    async def query_raw(self, _query: str, user_ids: Sequence[str], inviter: str | None) -> list[dict[str, object]]:
        orgs = set(self.users.get(inviter or "", {}).get("orgs", ()))
        return [
            {"user_id": user_id}
            for user_id in user_ids
            if user_id in self.users and (inviter is None or orgs & set(self.users[user_id].get("orgs", ())))
        ]


def fake_prisma(users: Mapping[str, Mapping[str, object]] | None = None) -> SimpleNamespace:
    people = {user_id: dict(user) for user_id, user in (USERS if users is None else users).items()}
    database = SimpleNamespace(
        litellm_artifacttable=FakeArtifacts(people, {"team-a", "team-b"}),
        litellm_usertable=FakeUsers(people),
        litellm_uisettings=FakeUISettings(),
    )
    return SimpleNamespace(db=database, writer_db=database, tx=lambda: FakeTransaction(people), users=people)


def delete_user(prisma: SimpleNamespace, user_id: str) -> None:
    """What the database does when a user row is deleted: the user's artifacts and invites go with it."""
    del prisma.users[user_id]
    table = prisma.db.litellm_artifacttable
    table.rows = {artifact_id: row for artifact_id, row in table.rows.items() if row.user_id != user_id}
    for row in table.rows.values():
        row.shares = [share for share in row.shares if share.user_id != user_id]
