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
)
SELECT token FROM moved
UNION ALL
SELECT token FROM "LiteLLM_VerificationToken" WHERE team_id = $1 AND organization_id IS NULL
"""

_ROTATED_TOKENS_SQL: Final = """
SELECT rotated.token FROM "LiteLLM_DeprecatedVerificationToken" AS rotated
JOIN "LiteLLM_VerificationToken" AS current ON current.token = rotated.active_token_id
WHERE current.team_id = $1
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


@dataclass(frozen=True, slots=True)
class TeamOrganizationMoved:
    """The team joined an organization the caller's access was not checked against."""


async def move_team_keys(
    tx: _RawQueries, team_id: str, change: TeamOrganizationChange
) -> tuple[str, ...] | TeamOrganizationMoved:
    """Moves the keys that store the team's organization and returns every key whose effective organization changes,
    which includes keys that store none, since auth caches the team's organization for them.

    Rows are locked organization first, then team, then keys, as the budget reset and the model rename lock them. The
    keys are locked by their own statement so that the update sees a key that was rotated while this waited for it.
    """
    if change.organization_id is not None:
        _ = await tx.query_raw(_LOCK_DESTINATION_SQL, change.organization_id)
    stored: Final = _TeamOrganizations.validate_python(await tx.query_raw(_LOCK_TEAM_SQL, team_id))
    if not stored or stored[0].organization_id == change.organization_id:
        return ()
    current: Final = stored[0].organization_id
    if change.authorized_from is not None and change.authorized_from.organization_id != current:
        return TeamOrganizationMoved()
    _ = await tx.query_raw(_LOCK_KEYS_SQL, team_id, current)
    rows: Final = await tx.query_raw(_MOVE_KEYS_SQL, team_id, current, change.organization_id)
    return tuple(row.token for row in _KeyTokens.validate_python(rows))


async def rotated_key_tokens(database: _RawQueries, team_id: str) -> tuple[str, ...]:
    """The previous tokens of the team's rotated keys, which auth caches separately while their grace period lasts."""
    return tuple(
        row.token for row in _KeyTokens.validate_python(await database.query_raw(_ROTATED_TOKENS_SQL, team_id))
    )
