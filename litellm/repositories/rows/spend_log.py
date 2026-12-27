from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSpendLogRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SpendLogs


class SpendLogRowsRepository:
    async def record_by_request_id(self, request_id: str, *, use_writer: bool = False) -> "LiteLLM_SpendLogs | None":
        from prisma.models import LiteLLM_SpendLogs

        row: Final = await rust_database.required_repository(RustSpendLogRepository).record_by_request_id(
            request_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_SpendLogs, row)

    async def records_by_request_id_in(
        self, request_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_SpendLogs"]:
        from prisma.models import LiteLLM_SpendLogs

        rows: Final = await rust_database.required_repository(RustSpendLogRepository).records_by_request_id_in(
            list(request_id_in), use_writer=use_writer
        )
        return [LiteLLM_SpendLogs.model_validate_json(row) for row in rows]

    async def records_by_start_time_desc(self, *, use_writer: bool = False) -> list["LiteLLM_SpendLogs"]:
        from prisma.models import LiteLLM_SpendLogs

        rows: Final = await rust_database.required_repository(RustSpendLogRepository).records_by_start_time_desc(
            use_writer=use_writer
        )
        return [LiteLLM_SpendLogs.model_validate_json(row) for row in rows]
