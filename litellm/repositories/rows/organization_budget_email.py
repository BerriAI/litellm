from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustOrganizationBudgetEmailRepository


class OrganizationBudgetEmailRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustOrganizationBudgetEmailRepository, client)

    async def charged_organizations(self, organization_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.charged_organizations(list(organization_ids))
        return rust_database.raw_rows(stored, timestamp_columns=("budget_reset_at",))

    async def clear_pending_recipient(
        self, organization_id: str, period: str, percentage: str, attempt: int, digest: str
    ) -> int:
        return await self._repository.clear_pending_recipient(organization_id, period, percentage, attempt, digest)

    async def record_crossings(self, crossings: str) -> int:
        return await self._repository.record_crossings(crossings)

    async def renew_recipient(
        self, organization_id: str, period: str, percentage: str, attempt: int, digest: str
    ) -> int:
        return await self._repository.renew_recipient(organization_id, period, percentage, attempt, digest)

    async def prune_crossings(self) -> int:
        return await self._repository.prune_crossings()

    async def reserve_crossings(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.reserve_crossings()
        return rust_database.raw_rows(stored, timestamp_columns=("budget_reset_at", "next_attempt_at"))
