from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustPerformanceAlertStateRepository


class PerformanceAlertStateRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustPerformanceAlertStateRepository, client)

    async def count_new_alerts(self, cap: int, added: int) -> int:
        return await self._repository.count_new_alerts(cap, added)

    async def start_monitoring(self) -> int:
        return await self._repository.start_monitoring()

    async def initialize_alert_usage(self, cap: int, categories: Sequence[str]) -> int:
        return await self._repository.initialize_alert_usage(cap, list(categories))

    async def advance_sweep(
        self,
        owner: str,
        day: str,
        scope: str,
        cursor: str,
        wrapped: bool,
        checked: int,
        skipped: int,
        completed: bool,
        first_scope: str | None,
        first_cursor: str,
    ) -> int:
        return await self._repository.advance_sweep(
            owner, (day, scope, cursor, wrapped), (checked, skipped, completed), (first_scope, first_cursor)
        )

    async def index_ready(self, index_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.index_ready(index_name)
        return rust_database.raw_rows(stored)

    async def set_monitoring(self, enabled: bool) -> int:
        return await self._repository.set_monitoring(enabled)

    async def claim_sweep(self, owner: str, duration: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.claim_sweep(owner, duration)
        return rust_database.raw_rows(stored)

    async def monitor(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monitor()
        return rust_database.raw_rows(stored)

    async def monitor_lock(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.monitor_lock()
        return rust_database.raw_rows(stored)

    async def gateway_page(self, day: str, start: str, limit: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.gateway_page(day, start, limit)
        return rust_database.raw_rows(stored)

    async def key_page(
        self, day: str, start: str, limit: int, cursor: str, through: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_page(day, start, limit, cursor, through)
        return rust_database.raw_rows(stored)

    async def key_next(
        self, day: str, start: str, limit: int, cursor: str, through: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.key_next(day, start, limit, cursor, through)
        return rust_database.raw_rows(stored)

    async def model_page(
        self, day: str, start: str, limit: int, cursor: str, through: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.model_page(day, start, limit, cursor, through)
        return rust_database.raw_rows(stored)

    async def model_next(
        self, day: str, start: str, limit: int, cursor: str, through: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.model_next(day, start, limit, cursor, through)
        return rust_database.raw_rows(stored)

    async def team_page(
        self, day: str, start: str, limit: int, cursor: str, through: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_page(day, start, limit, cursor, through)
        return rust_database.raw_rows(stored)

    async def team_next(
        self, day: str, start: str, limit: int, cursor: str, through: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.team_next(day, start, limit, cursor, through)
        return rust_database.raw_rows(stored)

    async def user_page(
        self, day: str, start: str, limit: int, cursor: str, through: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_page(day, start, limit, cursor, through)
        return rust_database.raw_rows(stored)

    async def user_next(
        self, day: str, start: str, limit: int, cursor: str, through: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_next(day, start, limit, cursor, through)
        return rust_database.raw_rows(stored)

    async def limit_scan_resources(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.limit_scan_resources()
        return rust_database.raw_rows(stored)
