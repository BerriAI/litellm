from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAutoRouterBaselineObservationRepository


class AutoRouterBaselineObservationRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(
            RustAutoRouterBaselineObservationRepository, client
        )

    async def observation_page(
        self, scope: str, after_revision: int, cursor: float | None, page_size: int, withdraw_from: float | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.observation_page(scope, after_revision, cursor, page_size, withdraw_from)
        return rust_database.raw_rows(stored)

    async def create_comparison(self, scope: str, api_key: str, session_id: str, router_name: str) -> int:
        return await self._repository.create_comparison(scope, api_key, session_id, router_name)

    async def lock_comparison(self, scope: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_comparison(scope)
        return rust_database.raw_rows(stored)

    async def append_observation(self, request_id: str, scope: str, started_at: float, revision: int, data: str) -> int:
        return await self._repository.append_observation(request_id, scope, started_at, revision, data)

    async def flag_conflict(self, request_id: str, scope: str, data: str, revision: int) -> int:
        return await self._repository.flag_conflict(request_id, scope, data, revision)

    async def read_conflict(self, request_id: str, scope: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.read_conflict(request_id, scope)
        return rust_database.raw_rows(stored)

    async def advance_revision(self, scope: str, revision: int) -> int:
        return await self._repository.advance_revision(scope, revision)

    async def unpublished(self, scope: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.unpublished(scope)
        return rust_database.raw_rows(stored)

    async def changed_since(
        self, scope: str, revision: int, started_at: float | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.changed_since(scope, revision, started_at)
        return rust_database.raw_rows(stored)

    async def publish_revision(self, scope: str, history: str) -> int:
        return await self._repository.publish_revision(scope, history)

    async def retire_scopes(self, cutoff: datetime, batch_size: int) -> int:
        return await self._repository.retire_scopes(rust_database.utc_instant(cutoff), batch_size)

    async def remove_observations(self, cutoff: datetime, batch_size: int) -> int:
        return await self._repository.remove_observations(rust_database.utc_instant(cutoff), batch_size)

    async def claim_dirty(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.claim_dirty()
        return rust_database.raw_rows(stored)

    async def publish_logs(self, changes: str, unstored: str) -> int:
        return await self._repository.publish_logs(changes, unstored)

    async def publish_sessions(self, changes: str) -> int:
        return await self._repository.publish_sessions(changes)

    async def publish_user_sessions(self, changes: str) -> int:
        return await self._repository.publish_user_sessions(changes)

    async def publish_days(self, changes: str) -> int:
        return await self._repository.publish_days(changes)

    async def publish_observations(self, changes: str) -> int:
        return await self._repository.publish_observations(changes)
