from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_records
from litellm.rust_bridge._rust import RustDailyRequestErrorsRepository


class DailyRequestErrorsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDailyRequestErrorsRepository, client)

    async def request_errors_by_date(
        self, start_date: str, end_date: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.request_errors_by_date(
            start_date, end_date, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def request_errors_by_entity(
        self, start_date: str, end_date: str, entity_limit: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.request_errors_by_entity(
            start_date, end_date, entity_limit, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def request_errors_by_status(
        self, start_date: str, end_date: str, entity_limit: int, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.request_errors_by_status(
            start_date, end_date, entity_limit, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.raw_rows(stored)

    async def add_request_errors(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.add_request_errors(
            encode_records(
                rows, ("date", "api_key", "team_id", "user_id", "model_group", "status_code", "failed_requests")
            )
        )
