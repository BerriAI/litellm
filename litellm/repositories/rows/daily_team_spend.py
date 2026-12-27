from collections.abc import Sequence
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
