from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_records
from litellm.rust_bridge._rust import RustSpendLogToolIndexRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SpendLogToolIndex


class SpendLogToolIndexRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSpendLogToolIndexRepository, client)

    async def count_tool_usage(
        self, tool_name: str, start: datetime | None, end: datetime | None, *, use_writer: bool = False
    ) -> int:
        return await self._repository.count_tool_usage(
            tool_name,
            rust_database.utc_instant(start) if start is not None else None,
            rust_database.utc_instant(end) if end is not None else None,
            use_writer=rust_database.read_from_writer(use_writer),
        )

    async def tool_usage(
        self,
        tool_name: str,
        start: datetime | None,
        end: datetime | None,
        take: int,
        skip: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_SpendLogToolIndex]":
        from prisma.models import LiteLLM_SpendLogToolIndex

        stored: Final = await self._repository.tool_usage(
            tool_name,
            rust_database.utc_instant(start) if start is not None else None,
            rust_database.utc_instant(end) if end is not None else None,
            (take, skip),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return [LiteLLM_SpendLogToolIndex.model_validate_json(row) for row in stored]

    async def index_tools(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.index_tools(encode_records(rows, ("request_id", "tool_name", "start_time")))
