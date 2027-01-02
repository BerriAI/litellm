from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories.table_repositories import PrismaTableRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models  # noqa: F401  # used by quoted base-class subscripts


@dataclass(frozen=True, slots=True)
class PassThroughObject:
    provider: str
    provider_account: str
    kind: str
    object_id: str


@dataclass(frozen=True, slots=True)
class Owner:
    user_id: str | None
    team_id: str | None
    key_hash: str | None


class PassThroughObjectOwnerRepository(PrismaTableRepository["prisma_models.LiteLLM_PassThroughObjectOwner"]):
    table_name = "litellm_passthroughobjectowner"

    async def record_first(self, created: PassThroughObject, owner: Owner) -> None:
        """Stores ``owner`` for ``created``, leaving an owner that is already on record as it is."""
        await self.table.create_many(
            data=(
                {
                    "provider": created.provider,
                    "provider_account": created.provider_account,
                    "kind": created.kind,
                    "object_id": created.object_id,
                    "user_id": owner.user_id,
                    "team_id": owner.team_id,
                    "key_hash": owner.key_hash,
                },
            ),
            skip_duplicates=True,
        )

    async def find_owner(self, used: PassThroughObject) -> Owner | None:
        row: Final = await self.table.find_unique(
            where={
                "provider_provider_account_kind_object_id": {
                    "provider": used.provider,
                    "provider_account": used.provider_account,
                    "kind": used.kind,
                    "object_id": used.object_id,
                }
            }
        )
        return None if row is None else Owner(user_id=row.user_id, team_id=row.team_id, key_hash=row.key_hash)

    async def move_key(self, previous_key_hash: str, new_key_hash: str) -> None:
        await self.table.update_many(where={"key_hash": previous_key_hash}, data={"key_hash": new_key_hash})

    async def delete_created_before(self, cutoff: datetime) -> None:
        await self.table.delete_many(where={"created_at": {"lt": cutoff}})
