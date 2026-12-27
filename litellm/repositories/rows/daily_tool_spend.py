from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_records
from litellm.rust_bridge._rust import RustDailyToolSpendRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DailyToolSpend


class DailyToolSpendRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyToolSpendRepository, client)

    async def add_daily_totals(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.add_daily_totals(
            encode_records(rows, ("date", "tool_name", "spend", "total_tokens", "request_count"))
        )

    async def top_tools(
        self, start: str, end: str, take: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.top_tools(
            start, end, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def daily_for_tools(
        self, start: str, end: str, tools: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_DailyToolSpend]":
        from prisma.models import LiteLLM_DailyToolSpend

        stored: Final = await self._repository.daily_for_tools(
            start, end, list(tools), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_DailyToolSpend.model_validate_json(row) for row in stored]
