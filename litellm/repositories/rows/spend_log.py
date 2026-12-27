from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.spend_log_insert import encode_cost_update, encode_spend_logs
from litellm.rust_bridge._rust import RustSpendLogRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SpendLogs


class SpendLogRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSpendLogRepository, client)

    async def record_by_request_id(self, request_id: str, *, use_writer: bool = False) -> "LiteLLM_SpendLogs | None":
        from prisma.models import LiteLLM_SpendLogs

        row: Final = await self._repository.record_by_request_id(
            request_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_SpendLogs, row)

    async def records_by_request_id_in(
        self, request_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_SpendLogs"]:
        from prisma.models import LiteLLM_SpendLogs

        rows: Final = await self._repository.records_by_request_id_in(
            list(request_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_SpendLogs.model_validate_json(row) for row in rows]

    async def records_by_start_time_desc(self, *, use_writer: bool = False) -> Sequence["LiteLLM_SpendLogs"]:
        from prisma.models import LiteLLM_SpendLogs

        rows: Final = await self._repository.records_by_start_time_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_SpendLogs.model_validate_json(row) for row in rows]

    async def branch_spend(
        self, start_date: str, end_date: str, repositories: str, casefold_repo: bool, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.branch_spend(
            start_date, end_date, repositories, casefold_repo, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def interaction_billed(self, interaction_id: str, *, use_writer: bool = False) -> bool:
        return await self._repository.interaction_billed(
            interaction_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def key_window_seed(
        self, entity_id: str, start_at: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_window_seed(
            entity_id, rust_database.utc(start_at), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def key_window_seed_before_batch(
        self, entity_id: str, start_at: datetime, before: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_window_seed_before_batch(
            entity_id,
            rust_database.utc(start_at),
            rust_database.utc(before),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def team_window_seed(
        self, entity_id: str, start_at: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_window_seed(
            entity_id, rust_database.utc(start_at), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def team_window_seed_before_batch(
        self, entity_id: str, start_at: datetime, before: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_window_seed_before_batch(
            entity_id,
            rust_database.utc(start_at),
            rust_database.utc(before),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def user_window_seed(
        self, entity_id: str, start_at: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_window_seed(
            entity_id, rust_database.utc(start_at), use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def user_window_seed_before_batch(
        self, entity_id: str, start_at: datetime, before: datetime, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_window_seed_before_batch(
            entity_id,
            rust_database.utc(start_at),
            rust_database.utc(before),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def insert_spend_log_deliveries(self, payloads: str) -> list[str]:
        return await self._repository.insert_spend_log_deliveries(payloads)

    async def delete_spend_log_deliveries(self, delivery_ids: Sequence[str]) -> None:
        await self._repository.delete_spend_log_deliveries(list(delivery_ids))

    async def insert_spend_log_rows(self, records: Sequence[Mapping[str, object]], legacy: bool = False) -> int:
        return len(await self._repository.insert_spend_log_rows(encode_spend_logs(records, legacy=legacy)))

    async def spend_log_jobs_charged_by_legacy(self, request_ids: Sequence[str]) -> list[str]:
        return await self._repository.spend_log_jobs_charged_by_legacy(list(request_ids))

    async def take_over_zero_cost_log(self, request_id: str, call_type: str, changes: Mapping[str, object]) -> int:
        return await self._repository.take_over_zero_cost_log(request_id, call_type, encode_cost_update(changes))
