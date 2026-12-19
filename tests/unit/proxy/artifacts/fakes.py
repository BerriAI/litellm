"""An in-memory stand-in for the Prisma client the artifact service uses. It keeps the things the real database
guarantees and the service relies on: a row cannot name a user or team that does not exist, deleting a user
removes that user's artifacts and invites, and a read returns an artifact's page only when it asks for it."""

import json
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace
from typing import Final
from uuid import uuid4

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


def ilike(value: object, pattern: str) -> bool:
    """Postgres ``value ILIKE pattern``: ``_`` and ``%`` stand for other characters unless a backslash precedes them,
    and NULL matches nothing."""
    if not isinstance(value, str):
        return False
    regex = "".join(
        re.escape(part[1:]) if part.startswith("\\") else {"_": ".", "%": ".*"}.get(part, re.escape(part))
        for part in re.split(r"(\\.|_|%)", pattern)
    )
    return re.fullmatch(regex, value, re.IGNORECASE | re.DOTALL) is not None


def _field_matches(value: object, condition: object) -> bool:
    if not isinstance(condition, Mapping):
        return value == condition
    if "in" in condition:
        return value in condition["in"]
    if "not" in condition:
        return value != condition["not"]
    if "is" in condition:
        return value is not None and matches(value, condition["is"])
    if "contains" in condition and condition.get("mode") == "insensitive":
        return ilike(value, f"%{condition['contains']}%")
    if "some" in condition:
        return any(matches(item, condition["some"]) for item in value) and (
            "every" not in condition or all(matches(item, condition["every"]) for item in value)
        )
    raise AssertionError(f"unsupported filter {condition}")


def matches(row: SimpleNamespace, where: Mapping[str, object] | None) -> bool:
    """Evaluate the Prisma ``where`` shapes the artifact service sends, so a wrong filter returns wrong rows."""

    def accepts(field: str, condition: object) -> bool:
        if field == "OR":
            return any(matches(row, clause) for clause in condition)
        if field == "AND":
            return all(matches(row, clause) for clause in condition)
        if field == "NOT":
            return not matches(row, condition)
        return _field_matches(getattr(row, field), condition)

    return all(accepts(field, condition) for field, condition in (where or {}).items())


class FakeArtifacts:
    """``before_write`` stands for another request that commits after this one's checks and just before its
    write: it runs once, when this request takes its row lock. ``before_page_read`` is one that commits between an
    open's access check and its read of the page. ``fail_next_write`` is a write the database refuses, and
    ``lose_next_answer`` one it commits before the connection drops."""

    def __init__(self, users: dict[str, dict[str, object]], team_organizations: Mapping[str, str | None]) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.before_write: Callable[[], Awaitable[None]] | None = None
        self.before_page_read: Callable[[], None] | None = None
        self.users = users
        self.team_organizations = team_organizations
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
        pages = kept + [SimpleNamespace(content=page["content"]) for page in nested.get("create", ())]
        assert len(pages) <= 1, "an artifact has one page row at most"
        return pages

    def _with_owner(self, row: SimpleNamespace) -> SimpleNamespace:
        user = self.users.get(row.user_id, {})
        owner = SimpleNamespace(
            user_id=row.user_id,
            user_email=user.get("user_email"),
            organization_memberships=[SimpleNamespace(organization_id=org) for org in user.get("orgs", ())],
        )
        team = SimpleNamespace(organization_id=self.team_organizations.get(row.team_id)) if row.team_id else None
        return SimpleNamespace(**vars(row), owner=owner, team=team)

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
        return SimpleNamespace(
            **{
                **vars(row),
                "owner": owner,
                "team": SimpleNamespace(team_alias=row.team_id) if row.team_id and "team" in (include or {}) else None,
                "pages": row.pages if with_page else None,
            }
        )

    def _checked(self, row: SimpleNamespace) -> SimpleNamespace:
        if self.fail_next_write:
            self.fail_next_write = False
            raise RuntimeError("database unavailable")
        if row.user_id not in self.users or (row.team_id is not None and row.team_id not in self.team_organizations):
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
        defaults = {
            "team_id": None,
            "visibility": "private",
            "format": "html",
            "storage_url": None,
            "updated_at": UPDATED_AT,
            "created_at": UPDATED_AT,
        }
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


class FakeComments:
    """Comment rows. As with the real foreign keys, a comment must name an artifact, a user, and a parent comment
    that exist, and deleting a comment deletes its replies. Each comment is created a second after the last."""

    def __init__(self, artifacts: FakeArtifacts, users: dict[str, dict[str, object]]) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.artifacts = artifacts
        self.users = users

    def _read(self, row: SimpleNamespace | None, include: Mapping[str, object] | None) -> SimpleNamespace | None:
        if row is None:
            return None
        author = SimpleNamespace(user_email=self.users.get(row.user_id, {}).get("user_email"))
        return SimpleNamespace(**vars(row), author=author if "author" in (include or {}) else None)

    async def find_unique(
        self, where: Mapping[str, str], include: Mapping[str, object] | None = None
    ) -> SimpleNamespace | None:
        return self._read(self.rows.get(where["comment_id"]), include)

    async def find_many(
        self,
        where: Mapping[str, object] | None = None,
        include: Mapping[str, object] | None = None,
        order: Sequence[Mapping[str, str]] | None = None,
        take: int | None = None,
    ) -> list[SimpleNamespace]:
        found = [row for row in self.rows.values() if matches(row, where)]
        for clause in reversed(order or ()):
            ((field, direction),) = clause.items()
            found.sort(key=lambda row: getattr(row, field), reverse=direction == "desc")
        return [self._read(row, include) for row in found[:take]]

    async def count(self, where: Mapping[str, object] | None = None) -> int:
        return len([row for row in self.rows.values() if matches(row, where)])

    async def create(self, data: Mapping[str, object], include: Mapping[str, object] | None = None) -> SimpleNamespace:
        parent = data.get("parent_id")
        if (
            data["artifact_id"] not in self.artifacts.rows
            or data["user_id"] not in self.users
            or (parent is not None and parent not in self.rows)
        ):
            raise ForeignKeyViolationError({"user_facing_error": {"message": "comment", "meta": {}}})
        row = SimpleNamespace(
            comment_id=str(uuid4()),
            resolved_at=None,
            resolved_by=None,
            created_at=UPDATED_AT + timedelta(seconds=len(self.rows)),
            **data,
        )
        self.rows[row.comment_id] = row
        return self._read(row, include)

    async def update(
        self, where: Mapping[str, str], data: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> SimpleNamespace:
        from prisma.errors import RecordNotFoundError

        current = self.rows.get(where["comment_id"])
        if current is None:
            raise RecordNotFoundError({"user_facing_error": {"message": "comment", "meta": {}}})
        self.rows[current.comment_id] = SimpleNamespace(**{**vars(current), **data})
        return self._read(self.rows[current.comment_id], include)

    async def delete_many(self, where: Mapping[str, object] | None = None) -> int:
        doomed = {comment_id for comment_id, row in self.rows.items() if matches(row, where)}
        doomed |= {comment_id for comment_id, row in self.rows.items() if row.parent_id in doomed}
        self.rows = {comment_id: row for comment_id, row in self.rows.items() if comment_id not in doomed}
        return len(doomed)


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

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        return next(iter(await self.find_many(where)), None)


class FakeOrganizations:
    """The organizations some team is in or some user is a member of."""

    def __init__(self, teams: dict[str, str | None], users: dict[str, dict[str, object]]) -> None:
        self.teams = teams
        self.users = users

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        known = {*self.teams.values(), *(org for user in self.users.values() for org in user.get("orgs", ()))}
        wanted = where["organization_id"]
        return SimpleNamespace(organization_id=wanted) if wanted in known else None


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


class FakeConfig:
    """The ``LiteLLM_Config`` rows, by name, and a transaction on them. The lock an edit takes first holds off
    nothing here, since one test is one caller."""

    def __init__(self) -> None:
        self.rows: dict[str, object] = {}
        self.litellm_config = self

    async def __aenter__(self) -> "FakeConfig":
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False

    async def query_raw(self, query: str, *parameters: object) -> list[dict[str, object]]:
        return []

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace | None:
        name = where["param_name"]
        return SimpleNamespace(param_name=name, param_value=json.dumps(self.rows[name])) if name in self.rows else None

    async def upsert(self, where: Mapping[str, str], data: Mapping[str, Mapping[str, str]]) -> None:
        self.rows[where["param_name"]] = json.loads(data["update"]["param_value"])


class FakeUISettings:
    def __init__(self) -> None:
        self.ui_settings: dict[str, object] = {}

    async def find_unique(self, where: Mapping[str, str]) -> SimpleNamespace:
        return SimpleNamespace(ui_settings=dict(self.ui_settings))


class FakeTransaction:
    """A transaction on the same tables. Of the raw queries the service sends, the two that lock a row let the
    other request land first, two say whose exact email address or user id a name is, or whose it is part of,
    among those the inviter may invite, and the last says which of these users the inviter may invite."""

    def __init__(self, database: SimpleNamespace, users: dict[str, dict[str, object]]) -> None:
        self.litellm_artifacttable = database.litellm_artifacttable
        self.litellm_artifactcommenttable = database.litellm_artifactcommenttable
        self.litellm_config = database.litellm_config
        self.litellm_teamtable = database.litellm_teamtable
        self.litellm_organizationmembership = database.litellm_organizationmembership
        self.users = users

    async def execute_raw(self, statement: str) -> int:
        if "REPEATABLE READ" not in statement:
            raise ValueError("Unsupported transaction mode")
        self.litellm_artifacttable, self.litellm_config, self.litellm_teamtable, self.litellm_organizationmembership = (
            deepcopy(
                (
                    self.litellm_artifacttable,
                    self.litellm_config,
                    self.litellm_teamtable,
                    self.litellm_organizationmembership,
                )
            )
        )
        return 0

    async def __aenter__(self) -> "FakeTransaction":
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False

    def _named(self, exactly: bool, name: str, inviter: str | None, asker: str, limit: int) -> list[dict]:
        def is_named(user_id: str, email: str | None) -> bool:
            if exactly:
                return name == user_id or name.lower() == (email or "").lower()
            return ilike(user_id, name) or ilike(email, name)

        orgs = set(self.users.get(inviter or "", {}).get("orgs", ()))
        named = [
            {"user_id": user_id, "user_email": user.get("user_email")}
            for user_id, user in self.users.items()
            if user_id != asker
            and is_named(user_id, user.get("user_email"))
            and (inviter is None or orgs & set(user.get("orgs", ())))
        ]
        return sorted(named, key=lambda row: row["user_id"])[:limit]

    async def query_raw(self, query: str, *parameters: object) -> list[dict[str, object]]:
        if "FOR NO KEY UPDATE" in query:
            await self.litellm_artifacttable.land_the_other_request()
            return []
        if "FOR UPDATE" in query:
            await self.litellm_artifacttable.land_the_other_request()
            row = self.litellm_artifacttable.rows.get(parameters[0])
            return [] if row is None else [{"storage_url": row.storage_url, "updated_at": row.updated_at}]
        if "LIMIT" in query:
            return self._named("ILIKE" not in query, *parameters)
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
    config = FakeConfig()
    artifacts = FakeArtifacts(people, organizations)
    database = SimpleNamespace(
        litellm_artifacttable=artifacts,
        litellm_artifactcommenttable=FakeComments(artifacts, people),
        litellm_usertable=FakeUsers(people),
        litellm_uisettings=FakeUISettings(),
        litellm_teamtable=FakeTeams(organizations),
        litellm_organizationtable=FakeOrganizations(organizations, people),
        litellm_organizationmembership=FakeMemberships(people),
        litellm_config=config,
        tx=lambda: config,
    )
    transaction = partial(FakeTransaction, database, people)
    return SimpleNamespace(db=database, writer_db=database, tx=transaction, users=people)


def delete_user(prisma: SimpleNamespace, user_id: str) -> None:
    """What the database does when a user row is deleted: the user's artifacts and invites go with it."""
    del prisma.users[user_id]
    table = prisma.db.litellm_artifacttable
    table.rows = {artifact_id: row for artifact_id, row in table.rows.items() if row.user_id != user_id}
    for row in table.rows.values():
        row.shares = [share for share in row.shares if share.user_id != user_id]


def published_minutes_apart(prisma: SimpleNamespace, *artifact_ids: str) -> None:
    """Give the artifacts revisions a minute apart, oldest first, so a listing's order does not depend on how
    fast the test published them."""
    for minutes, artifact_id in enumerate(artifact_ids):
        prisma.db.litellm_artifacttable.rows[artifact_id].updated_at = UPDATED_AT + timedelta(minutes=minutes)


def stored_pages(prisma: SimpleNamespace) -> list[str]:
    """The content held in page rows, in the order the artifacts were created."""
    return [page.content for row in prisma.db.litellm_artifacttable.rows.values() for page in row.pages]
