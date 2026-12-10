"""How widely artifact pages may be shared. A proxy admin sets a limit for the gateway and exceptions for one
organization, team, user or artifact. The most specific limit that is set applies, so an exception can widen or
narrow what its scope would inherit. A limit is read from the primary each time it decides something."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, get_args

from pydantic import BaseModel, ConfigDict

from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import (
    ArtifactSharingLimitRepository,
    OrganizationMembershipRepository,
    TeamRepository,
)

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

Audience: TypeAlias = Literal["none", "users", "team", "org", "everyone", "public"]
"""Who a page may reach, from narrowest to widest: nobody but its owner, invited people, its team, its
organization, every signed-in user, anyone with the link."""

LimitLevel: TypeAlias = Literal["gateway", "organization", "team", "user", "artifact"]

AUDIENCES: Final[tuple[Audience, ...]] = get_args(Audience)
GATEWAY_LIMIT_ID: Final = "gateway"
_KNOWN: Final[Mapping[str, Audience]] = {audience: audience for audience in AUDIENCES}
MAX_LISTED_LIMITS: Final = 100
_MOST_SPECIFIC_FIRST: Final[tuple[LimitLevel, ...]] = ("artifact", "user", "team", "organization", "gateway")
_COLUMN: Final[Mapping[LimitLevel, str]] = {
    "organization": "organization_id",
    "team": "team_id",
    "user": "user_id",
    "artifact": "artifact_id",
}


@dataclass(frozen=True, slots=True)
class Scope:
    """The owner, publishing team and organization of an artifact, or of the page a user would publish next."""

    user_id: str
    team_id: str | None = None
    organization_id: str | None = None
    artifact_id: str | None = None

    def target(self, level: LimitLevel) -> str | None:
        match level:
            case "artifact":
                return self.artifact_id
            case "user":
                return self.user_id
            case "team":
                return self.team_id
            case "organization":
                return self.organization_id
            case "gateway":
                return None


@dataclass(frozen=True, slots=True)
class Limit:
    """The widest audience allowed and the level whose limit decided it. ``level`` is None where no admin set one."""

    max_audience: Audience
    level: LimitLevel | None = None
    target_id: str | None = None

    def allows(self, audience: Audience) -> bool:
        return AUDIENCES.index(audience) <= AUDIENCES.index(self.max_audience)


UNLIMITED: Final = Limit("public")


class StoredLimit(BaseModel):
    """One limit an admin set. ``target_id`` is None for the gateway's own."""

    model_config = ConfigDict(frozen=True)

    level: LimitLevel
    target_id: str | None
    max_audience: str
    updated_by: str | None
    updated_at: str | None


@dataclass(frozen=True, slots=True)
class NoSuchTarget:
    """The organization, team, user or artifact a limit was meant for does not exist."""

    level: LimitLevel
    target_id: str


def _table(prisma_client: "PrismaClient") -> TableActions["prisma_models.LiteLLM_ArtifactSharingLimitTable"]:
    return ArtifactSharingLimitRepository(prisma_client, use_writer=True).table


def _level_of(row: "prisma_models.LiteLLM_ArtifactSharingLimitTable") -> tuple[LimitLevel, str | None]:
    if row.artifact_id is not None:
        return "artifact", row.artifact_id
    if row.user_id is not None:
        return "user", row.user_id
    if row.team_id is not None:
        return "team", row.team_id
    if row.organization_id is not None:
        return "organization", row.organization_id
    return "gateway", None


def _as_stored(row: "prisma_models.LiteLLM_ArtifactSharingLimitTable") -> StoredLimit:
    level, target_id = _level_of(row)
    return StoredLimit(
        level=level,
        target_id=target_id,
        max_audience=row.max_audience,
        updated_by=row.updated_by,
        updated_at=row.updated_at.isoformat() if row.updated_at else None,
    )


def _where(level: LimitLevel, target_id: str | None) -> Mapping[str, str]:
    return {"limit_id": GATEWAY_LIMIT_ID} if level == "gateway" or target_id is None else {_COLUMN[level]: target_id}


def _ids(scopes: Sequence[Scope], level: LimitLevel) -> Sequence[str]:
    return sorted({target for scope in scopes if (target := scope.target(level)) is not None})


async def stored_limits(prisma_client: "PrismaClient", scopes: Sequence[Scope]) -> tuple[StoredLimit, ...]:
    """Every limit an admin set that could apply to these scopes, the gateway's included, in one read."""
    rows: Final = await _table(prisma_client).find_many(
        where={
            "OR": [
                {"limit_id": GATEWAY_LIMIT_ID},
                # bounded-ok: the artifacts, owners, teams and organizations of one page of artifacts
                {"artifact_id": {"in": _ids(scopes, "artifact")}},
                # bounded-ok: the artifacts, owners, teams and organizations of one page of artifacts
                {"user_id": {"in": _ids(scopes, "user")}},
                # bounded-ok: the artifacts, owners, teams and organizations of one page of artifacts
                {"team_id": {"in": _ids(scopes, "team")}},
                # bounded-ok: the artifacts, owners, teams and organizations of one page of artifacts
                {"organization_id": {"in": _ids(scopes, "organization")}},
            ]
        }
    )
    return tuple(_as_stored(row) for row in rows)


def limits_applying(scope: Scope, stored: Sequence[StoredLimit]) -> Iterator[StoredLimit]:
    """The limits set for a scope, most specific first: the artifact's own, its owner's, its team's, its
    organization's, and last the gateway's."""
    by_target: Final = {(limit.level, limit.target_id): limit for limit in stored}
    for level in _MOST_SPECIFIC_FIRST:
        target_id = scope.target(level)
        if level != "gateway" and target_id is None:
            continue
        if (found := by_target.get((level, target_id))) is not None:
            yield found


def limit_of(scope: Scope, stored: Sequence[StoredLimit]) -> Limit:
    """The limit that applies to a scope, which is the most specific one set for it. A stored audience this
    version does not know allows nothing."""
    first: Final = next(limits_applying(scope, stored), None)
    if first is None:
        return UNLIMITED
    return Limit(_KNOWN.get(first.max_audience, "none"), first.level, first.target_id)


async def organizations_of(
    prisma_client: "PrismaClient", owners_and_teams: Sequence[tuple[str, str | None]]
) -> Mapping[tuple[str, str | None], str | None]:
    """The organization each owner's page published with each team belongs to: the team's when the team is in
    one, else the owner's when the owner belongs to exactly one."""
    team_ids: Final = sorted({team_id for _, team_id in owners_and_teams if team_id is not None})
    teams: Final = (
        # bounded-ok: the teams of one page of artifacts
        await TeamRepository(prisma_client, use_writer=True).table.find_many(where={"team_id": {"in": team_ids}})
        if team_ids
        else ()
    )
    of_team: Final = {team.team_id: team.organization_id for team in teams if team.organization_id}
    unplaced: Final = sorted({user_id for user_id, team_id in owners_and_teams if of_team.get(team_id or "") is None})
    memberships: Final = (
        await OrganizationMembershipRepository(prisma_client, use_writer=True).table.find_many(
            # bounded-ok: the owners of one page of artifacts
            where={"user_id": {"in": unplaced}}
        )
        if unplaced
        else ()
    )
    joined: Final = Counter(membership.user_id for membership in memberships)
    only: Final = {
        membership.user_id: membership.organization_id for membership in memberships if joined[membership.user_id] == 1
    }
    return {
        (user_id, team_id): of_team.get(team_id or "") or only.get(user_id) for user_id, team_id in owners_and_teams
    }


async def organization_ids_of(prisma_client: "PrismaClient", user_id: str) -> frozenset[str]:
    memberships: Final = await OrganizationMembershipRepository(prisma_client, use_writer=True).table.find_many(
        where={"user_id": user_id}
    )
    return frozenset(membership.organization_id for membership in memberships)


async def set_limit(
    prisma_client: "PrismaClient",
    level: LimitLevel,
    target_id: str | None,
    max_audience: Audience,
    updated_by: str | None,
) -> StoredLimit | NoSuchTarget:
    """Set the gateway's limit, or the exception for one organization, team, user or artifact."""
    from prisma.errors import ForeignKeyViolationError

    target: Final = _where(level, target_id)
    fields: Final = {"max_audience": max_audience, "updated_by": updated_by}
    try:
        row: Final = await _table(prisma_client).upsert(
            where=target, data={"create": {**target, **fields}, "update": fields}
        )
    except ForeignKeyViolationError:
        return NoSuchTarget(level, target_id or GATEWAY_LIMIT_ID)
    return _as_stored(row)


async def clear_limit(prisma_client: "PrismaClient", level: LimitLevel, target_id: str | None) -> bool:
    """Remove a limit, so its scope inherits again. False when none was set there."""
    return await _table(prisma_client).delete_many(where=_where(level, target_id)) > 0


async def list_limits(prisma_client: "PrismaClient", *, offset: int = 0) -> tuple[tuple[StoredLimit, ...], bool]:
    """A page of the limits admins set, the most recently changed first, and whether another page follows."""
    rows: Final = await _table(prisma_client).find_many(
        order=[{"updated_at": "desc"}, {"limit_id": "asc"}], skip=max(offset, 0), take=MAX_LISTED_LIMITS + 1
    )
    return tuple(_as_stored(row) for row in rows[:MAX_LISTED_LIMITS]), len(rows) > MAX_LISTED_LIMITS
