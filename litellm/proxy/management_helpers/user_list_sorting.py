from collections.abc import Sequence
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.proxy.utils import PrismaClient
from litellm.repositories import rows as database_rows


class _UserId(BaseModel):
    model_config = ConfigDict(frozen=True)
    user_id: str


_USER_IDS: Final = TypeAdapter(tuple[_UserId, ...])


def _csv_values(raw: str | None) -> tuple[str, ...]:
    return tuple(value.strip() for value in (raw or "").split(",") if value.strip())


async def sorted_user_ids(
    prisma_client: PrismaClient,
    *,
    sort_by: Literal["status", "key_count"],
    descending: bool,
    skip: int,
    take: int,
    role: str | None,
    user_ids: str | None,
    user_email: str | None,
    team: str | None,
    sso_user_ids: str | None,
    organization_ids: str | None,
    search: str | None,
) -> Sequence[str]:
    ids: Final = _csv_values(user_ids)
    sso_ids: Final = _csv_values(sso_user_ids)
    org_ids: Final = _csv_values(organization_ids)
    rows: Final = _USER_IDS.validate_python(
        await database_rows.UserRowsRepository(prisma_client).sorted_user_ids(
            role or None,
            ids if user_ids else None,
            user_email,
            team,
            sso_user_ids is None,
            sso_ids,
            org_ids,
            search or None,
            take,
            skip,
            UI_SESSION_TOKEN_TEAM_ID,
            f"-{sort_by}" if descending else sort_by,
        )
    )
    return tuple(row.user_id for row in rows)
