from typing import TYPE_CHECKING, Final

from litellm.repositories import rows as database_rows
from litellm.repositories.table_repositories import PrismaTableRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models


class ManagedFileContentRepository(PrismaTableRepository["prisma_models.LiteLLM_ManagedFileContentTable"]):
    table_name = "litellm_managedfilecontenttable"

    async def store(self, content: bytes) -> str:
        row: Final = await database_rows.ManagedFileContentRowsRepository(self._prisma_client).insert_record(content)
        return row.id

    async def load(self, row_id: str) -> bytes | None:
        row: Final[
            prisma_models.LiteLLM_ManagedFileContentTable | None
        ] = await database_rows.ManagedFileContentRowsRepository(self._prisma_client).record_by_id(
            row_id, use_writer=self._use_writer
        )
        return None if row is None else row.content.decode()

    async def delete(self, row_id: str) -> None:
        await database_rows.ManagedFileContentRowsRepository(self._prisma_client).delete_by_id(row_id)
