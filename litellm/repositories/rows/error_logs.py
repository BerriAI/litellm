from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustErrorLogsRepository


class ErrorLogsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustErrorLogsRepository, client)

    async def activity_exceptions(
        self, start: datetime, end: datetime, model_group: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.activity_exceptions(
            rust_database.utc(start),
            rust_database.utc(end),
            model_group,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def deployment_exceptions(
        self, start: datetime, end: datetime, model_group: str, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.deployment_exceptions(
            rust_database.utc(start),
            rust_database.utc(end),
            model_group,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)

    async def model_exception_counts(
        self, start: datetime, end: datetime, model_group: str | None, *, use_writer: bool = False
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.model_exception_counts(
            rust_database.utc_instant(start),
            rust_database.utc_instant(end),
            model_group,
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.raw_rows(stored)
