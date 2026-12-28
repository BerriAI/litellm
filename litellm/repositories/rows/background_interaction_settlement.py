from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustBackgroundInteractionSettlementRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_BackgroundInteractionSettlement


class BackgroundInteractionSettlementRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(
            RustBackgroundInteractionSettlementRepository, client
        )

    async def claim_interaction(
        self, interaction_id: str, claimed_by: str, now: datetime, expired_before: datetime | None
    ) -> int:
        return await self._repository.claim_interaction(
            interaction_id,
            claimed_by,
            rust_database.utc(now),
            rust_database.utc_instant(expired_before) if expired_before is not None else None,
        )

    async def interaction_settlement(
        self, interaction_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_BackgroundInteractionSettlement | None":
        from prisma.models import LiteLLM_BackgroundInteractionSettlement

        stored: Final = await self._repository.interaction_settlement(
            interaction_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_BackgroundInteractionSettlement, stored)

    async def settle_interaction(self, interaction_id: str, now: datetime, outcome: str) -> int:
        return await self._repository.settle_interaction(interaction_id, rust_database.utc(now), outcome)

    async def register_interaction(
        self, interaction_id: str, provider: str, create_context: str, created_at: datetime
    ) -> None:
        await self._repository.register_interaction(
            interaction_id, provider, create_context, rust_database.utc(created_at)
        )

    async def renew_interaction(self, interaction_id: str, claimed_by: str, now: datetime) -> int:
        return await self._repository.renew_interaction(interaction_id, claimed_by, rust_database.utc(now))

    async def unsettled_interactions(
        self, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_BackgroundInteractionSettlement]":
        from prisma.models import LiteLLM_BackgroundInteractionSettlement

        stored: Final = await self._repository.unsettled_interactions(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_BackgroundInteractionSettlement.model_validate_json(row) for row in stored]
