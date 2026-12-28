from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustBackgroundResponseCreatorRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_BackgroundResponseCreator


class BackgroundResponseCreatorRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustBackgroundResponseCreatorRepository, client)

    async def response_creator(
        self, response_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_BackgroundResponseCreator | None":
        from prisma.models import LiteLLM_BackgroundResponseCreator

        stored: Final = await self._repository.response_creator(
            response_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_BackgroundResponseCreator, stored)

    async def forget_creator(self, response_id: str) -> int:
        return await self._repository.forget_creator(response_id)

    async def prune_creators(self, created_before: datetime) -> int:
        return await self._repository.prune_creators(rust_database.utc_instant(created_before))

    async def register_creator(
        self, response_id: str, upstream_url: str, create_context: str, poll_lease_expires_at: datetime
    ) -> None:
        await self._repository.register_creator(
            response_id, upstream_url, create_context, rust_database.utc(poll_lease_expires_at)
        )

    async def renew_lease(self, response_id: str, until: datetime) -> int:
        return await self._repository.renew_lease(response_id, rust_database.utc(until))

    async def take_lease(self, response_id: str, now: datetime, until: datetime) -> int:
        return await self._repository.take_lease(response_id, rust_database.utc_instant(now), rust_database.utc(until))

    async def unleased_creators(
        self, created_after: datetime, now: datetime, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_BackgroundResponseCreator]":
        from prisma.models import LiteLLM_BackgroundResponseCreator

        stored: Final = await self._repository.unleased_creators(
            rust_database.utc_instant(created_after),
            rust_database.utc_instant(now),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_BackgroundResponseCreator.model_validate_json(row) for row in stored]
