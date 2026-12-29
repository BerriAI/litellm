"""Keeps the keys of a team in the team's organization when the team changes organization."""

from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import ConfigDict, TypeAdapter

from litellm.types.llms.base import LiteLLMBaseModel

_LOCK_DESTINATION_SQL: Final = (
    'SELECT 1 AS locked FROM "LiteLLM_OrganizationTable" WHERE organization_id = $1 FOR KEY SHARE'
)
_LOCK_TEAM_SQL: Final = 'SELECT organization_id FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE'
_LOCK_KEYS_SQL: Final = (
    'SELECT 1 AS locked FROM "LiteLLM_VerificationToken" WHERE team_id = $1 AND organization_id = $2::text '
    'ORDER BY token COLLATE "C" FOR UPDATE'
)

_MOVE_KEYS_SQL: Final = """
WITH moved AS (
    UPDATE "LiteLLM_VerificationToken"
    SET organization_id = $3::text,
        updated_at = (NOW() AT TIME ZONE 'UTC'),
        settings_updated_at = (NOW() AT TIME ZONE 'UTC')
    WHERE team_id = $1 AND organization_id = $2::text
    RETURNING token
), affected AS (
    SELECT token FROM moved
    UNION ALL
    SELECT token FROM "LiteLLM_VerificationToken" WHERE team_id = $1 AND organization_id IS NULL
)
SELECT token FROM affected
UNION ALL
SELECT token FROM "LiteLLM_DeprecatedVerificationToken"
WHERE revoke_at > (NOW() AT TIME ZONE 'UTC') - make_interval(secs => $4::double precision)
  AND active_token_id IN (SELECT token FROM affected)
"""

_MOVE_LATE_KEYS_SQL: Final = """
WITH destination AS (
    SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE organization_id = $3::text FOR KEY SHARE
), team AS (
    SELECT team_id FROM "LiteLLM_TeamTable"
    WHERE team_id = $1 AND organization_id IS NOT DISTINCT FROM $3::text
      AND ($3::text IS NULL OR EXISTS (SELECT 1 FROM destination))
    FOR SHARE
), late AS (
    SELECT token FROM "LiteLLM_VerificationToken"
    WHERE team_id = (SELECT team_id FROM team) AND organization_id = $2::text
    ORDER BY token COLLATE "C" FOR UPDATE
)
UPDATE "LiteLLM_VerificationToken"
SET organization_id = $3::text,
    updated_at = (NOW() AT TIME ZONE 'UTC'),
    settings_updated_at = (NOW() AT TIME ZONE 'UTC')
WHERE token IN (SELECT token FROM late)
RETURNING token
"""


class _TeamOrganization(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    organization_id: str | None


class _KeyToken(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    token: str


_TeamOrganizations: Final = TypeAdapter(tuple[_TeamOrganization, ...])
_KeyTokens: Final = TypeAdapter(tuple[_KeyToken, ...])


class _RawQueries(Protocol):
    async def query_raw(self, query: str, *args: object) -> object: ...


@dataclass(frozen=True, slots=True)
class AuthorizedOrganization:
    organization_id: str | None


@dataclass(frozen=True, slots=True)
class TeamOrganizationChange:
    """``authorized_from`` is the organization the caller's access was checked against, None for a proxy admin,
    whose access does not depend on it."""

    organization_id: str | None
    authorized_from: AuthorizedOrganization | None
    auth_cache_ttl_seconds: float


@dataclass(frozen=True, slots=True)
class TeamOrganizationMoved:
    """The team joined an organization the caller's access was not checked against."""


@dataclass(frozen=True, slots=True)
class TeamKeysMoved:
    """``stale_tokens`` is every token auth may have cached with ``moved_from``."""

    moved_from: str | None
    moved_to: str | None
    stale_tokens: tuple[str, ...]


async def move_team_keys(
    tx: _RawQueries, team_id: str, change: TeamOrganizationChange
) -> TeamKeysMoved | TeamOrganizationMoved | None:
    """Moves the keys that store the team's organization and returns every token auth may have cached with it, which
    includes keys that store none, since auth caches the team's organization for them, and the previous tokens of
    rotated keys that are in their grace period, or left it within the auth cache's TTL.

    Rows are locked organization first, then team, then keys in token order, as the budget tier reset, the model rename,
    and the spend writes lock them, so none of them can deadlock with a move. The reset of keys that have their own
    budget duration updates them in no fixed order, so it can.
    """
    if change.organization_id is not None:
        _ = await tx.query_raw(_LOCK_DESTINATION_SQL, change.organization_id)
    stored: Final = _TeamOrganizations.validate_python(await tx.query_raw(_LOCK_TEAM_SQL, team_id))
    if not stored or stored[0].organization_id == change.organization_id:
        return None
    current: Final = stored[0].organization_id
    if change.authorized_from is not None and change.authorized_from.organization_id != current:
        return TeamOrganizationMoved()
    _ = await tx.query_raw(_LOCK_KEYS_SQL, team_id, current)
    rows: Final = await tx.query_raw(
        _MOVE_KEYS_SQL, team_id, current, change.organization_id, change.auth_cache_ttl_seconds
    )
    return TeamKeysMoved(
        moved_from=current,
        moved_to=change.organization_id,
        stale_tokens=tuple(row.token for row in _KeyTokens.validate_python(rows)),
    )


async def move_late_team_keys(db: _RawQueries, team_id: str, moved: TeamKeysMoved) -> tuple[str, ...]:
    """Moves the keys created from the team's previous organization while ``moved`` was being written, unless the team
    has left its new organization since, and returns their tokens."""
    if moved.moved_from is None:
        return ()
    rows: Final = await db.query_raw(_MOVE_LATE_KEYS_SQL, team_id, moved.moved_from, moved.moved_to)
    return tuple(row.token for row in _KeyTokens.validate_python(rows))
