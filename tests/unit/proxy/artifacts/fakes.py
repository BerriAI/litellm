"""An in-memory stand-in for the Prisma client the artifact service uses. It keeps the things the real database
guarantees and the service relies on: a row cannot name a user or team that does not exist, deleting a user
removes that user's artifacts and invites, and a read returns an artifact's page only when it asks for it."""

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from functools import partial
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


def _ilike(value: object, pattern: str) -> bool:
    """Postgres ``ILIKE '%pattern%'``: ``_`` and ``%`` stand for other characters unless a backslash precedes them,
    and NULL matches nothing."""
    if not isinstance(value, str):
        return False
    regex = "".join(
        re.escape(part[1:]) if part.startswith("\\") else {"_": ".", "%": ".*"}.get(part, re.escape(part))
        for part in re.split(r"(\\.|_|%)", pattern)
    )
    return re.search(regex, value, re.IGNORECASE | re.DOTALL) is not None


def _field_matches(value: object, condition: object) -> bool:
    if not isinstance(condition, Mapping):
        return value == condition
    if "in" in condition:
        return value in condition["in"]
    if "not" in condition:
        return value != condition["not"]
    if "is" in condition:
        return matches(value, condition["is"])
    if "contains" in condition and condition.get("mode") == "insensitive":
        return _ilike(value, condition["contains"])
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
    """``before_write`` stands for another request that commits after this one's checks and just before its
    write: it runs once, when this request takes its row lock. ``before_page_read`` is one that commits between an
    open's access check and its read of the page. ``fail_next_write`` is a write the database refuses, and
    ``lose_next_answer`` one it commits before the connection drops."""

    def __init__(self, users: dict[str, dict[str, object]], team_ids: set[str]) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.before_write: Callable[[], Awaitable[None]] | None = None
        self.before_page_read: Callable[[], None] | None = None
        self.users = users
        self.team_ids = team_ids
        self.fail_next_write = False
        self.lose_next_answer = False
        self.lookups = 0
        self.page_reads = 0

    async def land_the_other_request(self) -> None:
        landing, self.before_write = self.before_write, None
        if landing is not None:
            await landing()

    def _share(self, user_id: str) -> SimpleNamespace:
        if user_id not in self.users:
            raise ForeignKeyViolationError({"user_facing_error": {"message": "share user", "meta": {}}})
        return SimpleNamespace(user_id=user_id, user=SimpleNamespace(user_email=self.users[user_id].get("user_email")))

    def _shares(self, current: Sequence[SimpleNamespace], nested: Mapping[str, object] | None) -> list[SimpleNamespace]:
        if nested is None:
            return list(current)
        kept = [] if "deleteMany" in nested else list(current)
        return kept + [self._share(share["user_id"]) for share in nested.get("create", ())]

    @staticmethod
    def _pages(current: Sequence[SimpleNamespace], nested: Mapping[str, object] | None) -> list[SimpleNamespace]:
        if nested is None:
            return list(current)
        kept = [] if "deleteMany" in nested else list(current)
        pages = kept + [SimpleNamespace(html=page["html"]) for page in nested.get("create", ())]
        assert len(pages) <= 1, "an artifact has one page row at most"
        return pages

    def _with_owner(self, row: SimpleNamespace) -> SimpleNamespace:
        owner = SimpleNamespace(user_id=row.user_id, user_email=self.users.get(row.user_id, {}).get("user_email"))
        return SimpleNamespace(**vars(row), owner=owner)

    def _read(self, row: SimpleNamespace | None, include: Mapping[str, object] | None) -> SimpleNamespace | None:
        """A relation that was not included comes back as None, as from Prisma."""
        if row is None:
            return None
        with_page = "pages" in (include or {})
        self.page_reads += with_page
        if with_page and self.before_page_read is not None:
            landing, self.before_page_read = self.before_page_read, None
            landing()
            row = self.rows.get(row.artifact_id, row)
        with_owner = "owner" in (include or {})
        owner = (
            SimpleNamespace(user_email=self.users[row.user_id].get("user_email"))
            if with_owner and row.user_id in self.users
            else None
        )
        return SimpleNamespace(**{**vars(row), "owner": owner, "pages": row.pages if with_page else None})

    def _checked(self, row: SimpleNamespace) -> SimpleNamespace:
        if self.fail_next_write:
            self.fail_next_write = False
            raise RuntimeError("database unavailable")
        if row.user_id not in self.users or (row.team_id is not None and row.team_id not in self.team_ids):
            raise ForeignKeyViolationError({"user_facing_error": {"message": "owner or team", "meta": {}}})
        return row

    def _answered(self, row: SimpleNamespace, include: Mapping[str, object] | None) -> SimpleNamespace:
        if self.lose_next_answer:
            self.lose_next_answer = False
            raise RuntimeError("connection lost after the commit")
        return self._read(row, include)

    async def find_unique(
        self, where: Mapping[str, str], include: Mapping[str, object] | None = None
    ) -> SimpleNamespace | None:
        self.lookups += 1
        return self._read(self.rows.get(where["artifact_id"]), include)

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        include: Mapping[str, object] | None = None,
        order: Sequence[Mapping[str, str]] | None = None,
        take: int | None = None,
        skip: int | None = None,
    ) -> list[SimpleNamespace]:
        found = [row for row in self.rows.values() if matches(self._with_owner(row), where)]
        for clause in reversed(order or ()):
            ((field, direction),) = clause.items()
            found.sort(key=lambda row: getattr(row, field), reverse=direction == "desc")
        page = found[skip or 0 :]
        return [self._read(row, include) for row in (page if take is None else page[:take])]

    async def count(self, where: Mapping[str, object] | None = None) -> int:
        return len([row for row in self.rows.values() if matches(row, where)])

    async def create(self, data: Mapping[str, object], include: Mapping[str, object] | None = None) -> SimpleNamespace:
        fields = {key: value for key, value in data.items() if key not in ("shares", "pages")}
        defaults = {"team_id": None, "visibility": "private", "storage_url": None, "updated_at": UPDATED_AT}
        related = {"shares": self._shares((), data.get("shares")), "pages": self._pages((), data.get("pages"))}
        row = self._checked(SimpleNamespace(**{**defaults, **fields, **related}))
        self.rows[row.artifact_id] = row
        return self._answered(row, include)

    async def update(
        self, where: Mapping[str, str], data: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> SimpleNamespace:
        current = self.rows[where["artifact_id"]]
        fields = {key: value for key, value in data.items() if key not in ("shares", "pages")}
        related = {
            "shares": self._shares(current.shares, data.get("shares")),
            "pages": self._pages(current.pages, data.get("pages")),
        }
        row = self._checked(SimpleNamespace(**{**vars(current), **fields, **related}))
        self.rows[row.artifact_id] = row
        return self._answered(row, include)

    async def delete(self, where: Mapping[str, str], include: object = None) -> SimpleNamespace:
        return self.rows.pop(where["artifact_id"])


class FakeUsers:
    def __init__(self, users: dict[str, dict[str, object]]) -> None:
        self.users = users

    async def find_unique(self, where: Mapping[str, str]) -> dict[str, object] | None:
        user = self.users.get(where["user_id"])
        return None if user is None else {"user_id": where["user_id"], **user}


class FakeTeams:
    def __init__(self, organizations: dict[str, str | None]) -> None:
        self.organizations = organizations

    async def find_many(self, where: Mapping[str, object] | None = None) -> list[SimpleNamespace]:
        teams = [SimpleNamespace(team_id=team, organization_id=org) for team, org in self.organizations.items()]
        return [team for team in teams if matches(team, where)]


class FakeMemberships:
    """A user's ``orgs`` are the organizations the user is a member of."""

    def __init__(self, users: dict[str, dict[str, object]]) -> None:
        self.users = users

    async def find_many(self, where: Mapping[str, object] | None = None) -> list[SimpleNamespace]:
        memberships = [
            SimpleNamespace(user_id=user_id, organization_id=org)
            for user_id, user in self.users.items()
            for org in user.get("orgs", ())
        ]
        return [membership for membership in memberships if matches(membership, where)]


class FakeLimits:
    """Sharing limits, each for the gateway or for one organization, team, user or artifact that has to exist."""

    def __init__(self, exists: Callable[[str, str], bool]) -> None:
        self.rows: list[SimpleNamespace] = []
        self.exists = exists

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        order: object = None,
        skip: int | None = None,
        take: int | None = None,
    ) -> list[SimpleNamespace]:
        found = [row for row in self.rows if matches(row, where)][skip or 0 :]
        return found if take is None else found[:take]

    async def upsert(self, where: Mapping[str, str], data: Mapping[str, Mapping[str, object]]) -> SimpleNamespace:
        current = next((row for row in self.rows if matches(row, where)), None)
        if current is not None:
            vars(current).update(data["update"], updated_at=UPDATED_AT)
            return current
        empty = {"limit_id": None, "organization_id": None, "team_id": None, "user_id": None, "artifact_id": None}
        row = SimpleNamespace(**{**empty, **data["create"], "updated_at": UPDATED_AT})
        if any(value is not None and not self.exists(column, value) for column, value in where.items()):
            raise ForeignKeyViolationError({"user_facing_error": {"message": "limit target", "meta": {}}})
        self.rows.append(row)
        return row

    async def delete_many(self, where: Mapping[str, object] | None = None) -> int:
        kept = [row for row in self.rows if not matches(row, where)]
        deleted, self.rows = len(self.rows) - len(kept), kept
        return deleted


class FakeUISettings:
    def __init__(self) -> None:
        self.ui_settings: dict[str, object] = {}

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace:
        return SimpleNamespace(ui_settings=dict(self.ui_settings))


class FakeTransaction:
    """A transaction on the same tables. Of the raw queries the service sends, the two that lock a row let the
    other request land first, and the third says which of these users the inviter may invite."""

    def __init__(self, artifacts: FakeArtifacts, users: dict[str, dict[str, object]]) -> None:
        self.litellm_artifacttable = artifacts
        self.users = users

    async def __aenter__(self) -> "FakeTransaction":
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False

    async def query_raw(self, query: str, *parameters: object) -> list[dict[str, object]]:
        if "FOR NO KEY UPDATE" in query:
            await self.litellm_artifacttable.land_the_other_request()
            return []
        if "FOR UPDATE" in query:
            await self.litellm_artifacttable.land_the_other_request()
            row = self.litellm_artifacttable.rows.get(parameters[0])
            return [] if row is None else [{"storage_url": row.storage_url, "updated_at": row.updated_at}]
        user_ids, inviter = parameters
        orgs = set(self.users.get(inviter or "", {}).get("orgs", ()))
        return [
            {"user_id": user_id, "user_email": self.users[user_id].get("user_email")}
            for user_id in user_ids
            if user_id in self.users and (inviter is None or orgs & set(self.users[user_id].get("orgs", ())))
        ]


def fake_prisma(
    users: Mapping[str, Mapping[str, object]] | None = None, team_organizations: Mapping[str, str] | None = None
) -> SimpleNamespace:
    people = {user_id: dict(user) for user_id, user in (USERS if users is None else users).items()}
    organizations = {"team-a": None, "team-b": None, **(team_organizations or {})}
    artifacts = FakeArtifacts(people, set(organizations))

    def exists(column: str, value: str) -> bool:
        return {
            "limit_id": True,
            "organization_id": value in organizations.values()
            or any(value in user.get("orgs", ()) for user in people.values()),
            "team_id": value in organizations,
            "user_id": value in people,
            "artifact_id": value in artifacts.rows,
        }[column]

    database = SimpleNamespace(
        litellm_artifacttable=artifacts,
        litellm_usertable=FakeUsers(people),
        litellm_uisettings=FakeUISettings(),
        litellm_teamtable=FakeTeams(organizations),
        litellm_organizationmembership=FakeMemberships(people),
        litellm_artifactsharinglimittable=FakeLimits(exists),
    )
    transaction = partial(FakeTransaction, database.litellm_artifacttable, people)
    return SimpleNamespace(db=database, writer_db=database, tx=transaction, users=people)


def delete_user(prisma: SimpleNamespace, user_id: str) -> None:
    """What the database does when a user row is deleted: the user's artifacts, invites and limits go with it."""
    del prisma.users[user_id]
    table = prisma.db.litellm_artifacttable
    table.rows = {artifact_id: row for artifact_id, row in table.rows.items() if row.user_id != user_id}
    limits = prisma.db.litellm_artifactsharinglimittable
    limits.rows = [
        row
        for row in limits.rows
        if row.user_id != user_id and (row.artifact_id is None or row.artifact_id in table.rows)
    ]
    for row in table.rows.values():
        row.shares = [share for share in row.shares if share.user_id != user_id]


def published_minutes_apart(prisma: SimpleNamespace, *artifact_ids: str) -> None:
    """Give the artifacts revisions a minute apart, oldest first, so a listing's order does not depend on how
    fast the test published them."""
    for minutes, artifact_id in enumerate(artifact_ids):
        prisma.db.litellm_artifacttable.rows[artifact_id].updated_at = UPDATED_AT + timedelta(minutes=minutes)


def stored_pages(prisma: SimpleNamespace) -> list[str]:
    """The HTML held in page rows, in the order the artifacts were created."""
    return [page.html for row in prisma.db.litellm_artifacttable.rows.values() for page in row.pages]
