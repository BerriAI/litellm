from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel

from litellm.repositories import rows as database_rows
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.types.utils import LiteLLMBatch

if TYPE_CHECKING:
    from prisma import models as prisma_models


class _LastUpdate(BaseModel, frozen=True, extra="forbid"):
    lt: datetime


class _BatchGuard(BaseModel, frozen=True, extra="forbid"):
    status: str | None
    updated_at: _LastUpdate | None = None


def _batch_of(blob: object) -> LiteLLMBatch:
    return LiteLLMBatch.model_validate_json(blob) if isinstance(blob, str) else LiteLLMBatch.model_validate(blob)


class ManagedBatchRepository(PrismaTableRepository["prisma_models.LiteLLM_ManagedObjectTable"]):
    table_name = "litellm_managedobjecttable"

    async def load_batch(self, unified_batch_id: str) -> LiteLLMBatch | None:
        row: Final = await self._find_row(unified_batch_id)
        return None if row is None or not row.file_object else _batch_of(row.file_object)

    async def load_status(self, unified_batch_id: str) -> str | None:
        row: Final = await self._find_row(unified_batch_id)
        return row.status if row is not None else None

    async def compare_and_set(
        self, batch: LiteLLMBatch, unchanged: Mapping[str, object], updated_by: str | None
    ) -> bool:
        guard: Final = _BatchGuard.model_validate(unchanged)
        updated_rows: Final = await database_rows.ManagedObjectRowsRepository(
            self.prisma_client
        ).advance_batch_if_unchanged(
            batch.id,
            guard.status,
            guard.updated_at.lt if guard.updated_at else None,
            batch.model_dump_json(),
            batch.status,
            updated_by,
        )
        return updated_rows > 0

    async def touch(self, unified_batch_id: str, updated_by: str | None) -> None:
        await database_rows.ManagedObjectRowsRepository(self._prisma_client).touch_object(unified_batch_id, updated_by)

    async def _find_row(self, unified_batch_id: str) -> "prisma_models.LiteLLM_ManagedObjectTable | None":
        return await database_rows.ManagedObjectRowsRepository(self._prisma_client).first_record_by_unified_object_id(
            unified_batch_id, use_writer=self._use_writer
        )
