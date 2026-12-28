from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyTeamSpendRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DailyTeamSpend


class DailyTeamSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyTeamSpendRepository, client)

    async def records_by_api_key_and_date(
        self, api_key: str, start: str, end: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_DailyTeamSpend"]:
        from prisma.models import LiteLLM_DailyTeamSpend

        rows: Final = await self._repository.records_by_api_key_and_date(
            api_key, start, end, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_DailyTeamSpend.model_validate_json(row) for row in rows]

    async def upsert_daily_team(self, rows: str) -> int:
        return await self._repository.upsert_daily_team(rows)

    async def upsert_daily_team_wide(self, rows: str) -> int:
        return await self._repository.upsert_daily_team_wide(rows)

    async def team_keys_in_window(
        self, teams: Sequence[str], first: str, last: str, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_keys_in_window(
            list(teams), first, last, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def delete_deployment_day(self, day: str, api_key: str, model: str) -> int:
        return await self._repository.delete_deployment_day(day, api_key, model)

    async def prune_unpriced_deployments(
        self, day: str, api_key: str, cutoff: datetime, model_ids: Sequence[str]
    ) -> int:
        return await self._repository.prune_unpriced_deployments(
            day, api_key, rust_database.utc_instant(cutoff), list(model_ids)
        )

    async def insert_deployment_charges(self, day: str, api_key: str, model: str, charges: str) -> int:
        return await self._repository.insert_deployment_charges(day, api_key, model, charges)

    async def upsert_deployment_charges(self, day: str, api_key: str, model: str, charges: str) -> int:
        return await self._repository.upsert_deployment_charges(day, api_key, model, charges)
