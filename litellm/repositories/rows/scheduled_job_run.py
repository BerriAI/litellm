from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustScheduledJobRunRepository

if TYPE_CHECKING:
    pass


class ScheduledJobRunRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustScheduledJobRunRepository, client)

    async def finish_run(self, run_id: str, worker_id: str, status: str) -> int:
        return await self._repository.finish_run(run_id, worker_id, status)

    async def prune_run_history(self, job_name: str, history_limit: int) -> int:
        return await self._repository.prune_run_history(job_name, history_limit)

    async def acquire_job_group(self, lock_group: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.acquire_job_group(lock_group)
        return rust_database.raw_rows(stored)

    async def reap_run_leases(self, lock_group: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.reap_run_leases(lock_group)
        return rust_database.raw_rows(stored)

    async def job_state(self, job_name: str, lock_group: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.job_state(job_name, lock_group)
        return rust_database.raw_rows(stored)

    async def pending_runs(self, job_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.pending_runs(job_name)
        return rust_database.raw_rows(stored)

    async def cancel_run(self, run_id: str) -> int:
        return await self._repository.cancel_run(run_id)

    async def claim_run(self, run_id: str, worker_id: str, lease_seconds: float) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.claim_run(run_id, worker_id, lease_seconds)
        return rust_database.raw_rows(stored)

    async def schedule_run(self, run_id: str, job_name: str, lock_group: str, schedule: str, scheduled_for: str) -> int:
        return await self._repository.schedule_run(run_id, job_name, lock_group, schedule, scheduled_for)
