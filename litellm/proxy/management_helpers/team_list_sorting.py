from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.proxy.utils import PrismaClient
from litellm.repositories import directory_values
from litellm.repositories import rows as database_rows

COMPUTED_TEAM_SORTS: Final = frozenset(("keys_count", "organization_alias", "members", "models"))


@dataclass(frozen=True, slots=True)
class UnsupportedTeamFilter:
    field: str


class _TeamId(BaseModel):
    model_config = ConfigDict(frozen=True)
    team_id: str


_TEAM_IDS: Final = TypeAdapter(tuple[_TeamId, ...])


async def sorted_team_ids(
    prisma_client: PrismaClient,
    *,
    where: Mapping[str, object],
    sort_by: str,
    descending: bool,
    skip: int,
    take: int,
) -> Sequence[str] | UnsupportedTeamFilter:
    if sort_by not in COMPUTED_TEAM_SORTS:
        return UnsupportedTeamFilter(sort_by)
    try:
        criteria: Final = directory_values.filter_json(where, "team")
    except ValueError as exc:
        return UnsupportedTeamFilter(str(exc))
    rows: Final = _TEAM_IDS.validate_python(
        await database_rows.TeamRowsRepository(prisma_client).sorted_team_ids(
            criteria, f"-{sort_by}" if descending else sort_by, take, skip
        )
    )
    return tuple(row.team_id for row in rows)
