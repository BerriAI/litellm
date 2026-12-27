"""How widely artifact pages may be shared. A proxy admin sets a limit for the gateway and exceptions for one
organization, team, user or artifact. The most specific limit that is set applies, so an exception can widen or
narrow what its scope would inherit.

The limits are one ``LiteLLM_Config`` row, like other features' saved settings, read from the primary each time
they decide something. Nothing ties a limit to its target's row, so one set for a team, user or artifact that is
later deleted stays until an admin removes it."""

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, get_args

from pydantic import BaseModel, ConfigDict

from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.repositories import rows as database_rows
from litellm.repositories.config_repository import ConfigRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.repeatable_read_transaction import RepeatableReadTransaction
from litellm.repositories.table_repositories import (
    OrganizationMembershipRepository,
    TeamRepository,
)
from litellm.repositories.user_repository import UserRepository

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
MAX_SHARING_LIMITS: Final = 500
_MOST_SPECIFIC_FIRST: Final[tuple[LimitLevel, ...]] = ("artifact", "user", "team", "organization", "gateway")
_SAVED_AS: Final = "artifact_sharing_limits"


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

    @property
    def limit(self) -> Limit:
        return Limit(_KNOWN.get(self.max_audience, "none"), self.level, self.target_id)


@dataclass(frozen=True, slots=True)
class NoSuchTarget:
    """The organization, team, user or artifact a limit was meant for does not exist."""

    level: LimitLevel
    target_id: str


@dataclass(frozen=True, slots=True)
class Unsaved:
    """Why a change to the limits was not saved, in words for the admin who asked for it."""

    reason: str


NOT_SET: Final = Unsaved("No sharing limit is set there")
TOO_MANY_LIMITS: Final = Unsaved(
    f"At most {MAX_SHARING_LIMITS} sharing limits can be set. Remove one that is no longer needed."
)


class _SavedLimits(BaseModel):
    """The row's value: every limit, the most recently changed first."""

    model_config = ConfigDict(frozen=True)

    limits: tuple[StoredLimit, ...] = ()


def _saved(value: object) -> tuple[StoredLimit, ...]:
    return () if value is None else _SavedLimits.model_validate(value).limits


class _ConfigTransaction(Protocol):
    @property
    def litellm_config(self) -> object: ...


@dataclass(frozen=True, slots=True)
class ListingSnapshot:
    writer_db: object
    rules: tuple[StoredLimit, ...]

    @classmethod
    async def start(cls, tx: RepeatableReadTransaction) -> "ListingSnapshot":
        await tx.execute_raw("SET TRANSACTION READ ONLY")
        config: Final[TableActions[prisma_models.LiteLLM_Config]] = require_attributes(
            require_attributes(tx, _ConfigTransaction, "litellm_config").litellm_config,
            TableActions["prisma_models.LiteLLM_Config"],
            "find_unique",
        )
        row: Final = await config.find_unique(where={"param_name": _SAVED_AS})
        value: Final = row.param_value if row is not None else None
        rules: Final = _SavedLimits.model_validate_json(value).limits if isinstance(value, str) else _saved(value)
        return cls(tx, rules)


async def stored_limits(prisma_client: "PrismaClient | ListingSnapshot") -> tuple[StoredLimit, ...]:
    """Every limit an admin set, the gateway's included, in one read."""
    if isinstance(prisma_client, ListingSnapshot):
        return prisma_client.rules
    row: Final = await ConfigRepository(prisma_client, use_writer=True).get_param(_SAVED_AS)
    return _saved(None if row is None else row.param_value)


_Edit: TypeAlias = Callable[[tuple[StoredLimit, ...]], tuple[StoredLimit, ...] | Unsaved]


async def _edited(prisma_client: "PrismaClient", edit: _Edit) -> Unsaved | None:
    """Save the limits as ``edit`` leaves them, or say why it left them alone. The row is locked while it is
    read and written, so two admins saving at the same moment both keep their change."""

    def edited(value: object) -> tuple[object, Unsaved | None]:
        after: Final = edit(_saved(value))
        if isinstance(after, Unsaved):
            return None, after
        return _SavedLimits(limits=after).model_dump(mode="json"), None

    return await ConfigRepository(prisma_client, use_writer=True).edit_param(_SAVED_AS, edited)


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
    return first.limit


def _target_filter(level: LimitLevel, ids: Sequence[str]) -> Mapping[str, object]:
    # bounded-ok: set_limit caps all stored targets together at MAX_SHARING_LIMITS
    matching_ids: Final = {"in": ids}
    if level == "organization":
        # A team with an organization decides it. Otherwise exactly one owner membership must match.
        unplaced: Final = {"OR": [{"team_id": None}, {"team": {"is": {"organization_id": None}}}]}
        memberships: Final = [
            {
                "owner": {
                    "is": {
                        "organization_memberships": {
                            "some": {"organization_id": org},
                            "every": {"organization_id": org},
                        }
                    }
                }
            }
            for org in ids
        ]
        return {
            "OR": [
                {"team": {"is": {"organization_id": {**matching_ids, "not": None}}}},
                {**unplaced, "AND": [{"OR": memberships}]},
            ]
        }
    if level == "team":
        return {"team_id": {**matching_ids, "not": None}}
    return {"artifact_id" if level == "artifact" else "user_id": matching_ids}


def list_grant(grant: Mapping[str, object], audience: Audience, stored: Sequence[StoredLimit]) -> Mapping[str, object]:
    """A grant survives each limit that denies it only when a more specific exception allows it."""
    if not stored:
        return grant
    denied: Final = tuple(rule for rule in stored if not rule.limit.allows(audience))
    if not denied:
        return grant

    def targets(rules: Sequence[StoredLimit], level: LimitLevel) -> tuple[str, ...]:
        return tuple(rule.target_id for rule in rules if rule.level == level and rule.target_id is not None)

    allowed: Final = tuple(rule for rule in stored if rule.limit.allows(audience))
    exceptions: Final = {
        level: _target_filter(level, ids) for level in _MOST_SPECIFIC_FIRST if (ids := targets(allowed, level))
    }

    def survives(level: LimitLevel, more_specific: Sequence[LimitLevel]) -> Mapping[str, object] | None:
        if not any(rule.level == level for rule in denied):
            return None
        overrides: Final = [exceptions[higher] for higher in more_specific if higher in exceptions]
        if level == "gateway":
            return {"OR": overrides} if overrides else {"artifact_id": {"in": []}}
        return {"OR": [{"NOT": _target_filter(level, targets(denied, level))}, *overrides]}

    conditions: Final = [
        condition
        for index, level in enumerate(_MOST_SPECIFIC_FIRST)
        if (condition := survives(level, _MOST_SPECIFIC_FIRST[:index])) is not None
    ]
    return {**grant, "AND": conditions}


async def organizations_of(
    prisma_client: "PrismaClient | ListingSnapshot", owners_and_teams: Sequence[tuple[str, str | None]]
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
    memberships: Final = await database_rows.OrganizationMembershipRowsRepository(prisma_client).records_by_user_id(
        user_id, use_writer=True
    )
    return frozenset(membership.organization_id for membership in memberships)


async def _exists(prisma_client: "PrismaClient", level: LimitLevel, target_id: str) -> bool:
    match level:
        case "organization":
            return (
                await database_rows.OrganizationRowsRepository(prisma_client).record_by_organization_id(
                    target_id, use_writer=True
                )
                is not None
            )
        case "team":
            return (
                await database_rows.TeamRowsRepository(prisma_client).record_by_team_id(target_id, use_writer=True)
                is not None
            )
        case "user":
            return await UserRepository(prisma_client, use_writer=True).find_by_id(target_id) is not None
        case "artifact":
            return (
                await database_rows.ArtifactRowsRepository(prisma_client).record_by_artifact_id(
                    target_id, use_writer=True
                )
                is not None
            )
        case "gateway":
            return True


def _is_for(limit: StoredLimit, level: LimitLevel, target_id: str | None) -> bool:
    return (limit.level, limit.target_id) == (level, target_id)


async def set_limit(
    prisma_client: "PrismaClient",
    level: LimitLevel,
    target_id: str | None,
    max_audience: Audience,
    updated_by: str | None,
) -> StoredLimit | NoSuchTarget | Unsaved:
    """Set the gateway's limit, or the exception for one organization, team, user or artifact that exists."""
    target: Final = None if level == "gateway" else target_id
    if target is not None and not await _exists(prisma_client, level, target):
        return NoSuchTarget(level, target)
    limit: Final = StoredLimit(
        level=level,
        target_id=target,
        max_audience=max_audience,
        updated_by=updated_by,
        updated_at=datetime.now(timezone.utc).isoformat(),
    )

    def with_the_limit(saved: tuple[StoredLimit, ...]) -> tuple[StoredLimit, ...] | Unsaved:
        others: Final = tuple(other for other in saved if not _is_for(other, level, target))
        return TOO_MANY_LIMITS if len(others) >= MAX_SHARING_LIMITS else (limit, *others)

    return await _edited(prisma_client, with_the_limit) or limit


async def clear_limit(prisma_client: "PrismaClient", level: LimitLevel, target_id: str | None) -> Unsaved | None:
    """Remove a limit, so its scope inherits again."""
    target: Final = None if level == "gateway" else target_id

    def without_the_limit(saved: tuple[StoredLimit, ...]) -> tuple[StoredLimit, ...] | Unsaved:
        others: Final = tuple(other for other in saved if not _is_for(other, level, target))
        return NOT_SET if len(others) == len(saved) else others

    return await _edited(prisma_client, without_the_limit)


async def list_limits(prisma_client: "PrismaClient", *, offset: int = 0) -> tuple[tuple[StoredLimit, ...], bool]:
    """A page of the limits admins set, the most recently changed first, and whether another page follows."""
    after: Final = (await stored_limits(prisma_client))[max(offset, 0) :]
    return after[:MAX_LISTED_LIMITS], len(after) > MAX_LISTED_LIMITS
