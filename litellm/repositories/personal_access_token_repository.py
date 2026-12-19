from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, JsonValue

from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.table_repositories import PrismaTableRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models


class PersonalAccessTokenRow(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    token_id: str
    token_hash: str
    name: str
    user_id: str
    owner_created_at: datetime | None
    grants: JsonValue
    expires_at: datetime | None
    created_at: datetime


def _row(record: "prisma_models.LiteLLM_PersonalAccessToken | None") -> PersonalAccessTokenRow | None:
    return None if record is None else PersonalAccessTokenRow.model_validate(record)


class PersonalAccessTokenRepository(PrismaTableRepository["prisma_models.LiteLLM_PersonalAccessToken"]):
    table_name = "litellm_personalaccesstoken"

    async def find_by_hash(self, token_hash: str) -> PersonalAccessTokenRow | None:
        return _row(await self.table.find_unique(where={"token_hash": token_hash}))

    async def find_by_hashes(self, token_hashes: Iterable[str]) -> tuple[PersonalAccessTokenRow, ...]:
        return tuple(
            PersonalAccessTokenRow.model_validate(record)
            for record in await find_many_in(self.table, "token_hash", token_hashes)
        )

    async def find_by_id(self, token_id: str) -> PersonalAccessTokenRow | None:
        return _row(await self.table.find_unique(where={"token_id": token_id}))

    async def list_for_user(self, user_id: str) -> tuple[PersonalAccessTokenRow, ...]:
        return tuple(
            PersonalAccessTokenRow.model_validate(record)
            for record in await self.table.find_many(where={"user_id": user_id}, order={"created_at": "desc"})
        )

    async def create(
        self,
        *,
        token_id: str,
        token_hash: str,
        name: str,
        user_id: str,
        owner_created_at: datetime | None,
        grants: JsonValue,
        expires_at: datetime | None,
    ) -> PersonalAccessTokenRow:
        from prisma import Json

        return PersonalAccessTokenRow.model_validate(
            await self.table.create(
                data={
                    "token_id": token_id,
                    "token_hash": token_hash,
                    "name": name,
                    "user_id": user_id,
                    "owner_created_at": owner_created_at,
                    "grants": Json(grants),
                    "expires_at": expires_at,
                }
            )
        )

    async def delete(self, token_id: str) -> None:
        await self.table.delete(where={"token_id": token_id})
