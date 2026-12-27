from typing import TYPE_CHECKING

from litellm.repositories import rows as database_rows
from litellm.repositories.table_repositories import PrismaTableRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models  # noqa: F401  # referenced in the quoted base class


class ManagedFileContentRepository(PrismaTableRepository["prisma_models.LiteLLM_ManagedFileContentTable"]):
    table_name = "litellm_managedfilecontenttable"

    async def store(self, content: bytes) -> str:
        return await database_rows.ManagedFileContentRowsRepository(self._prisma_client).insert_record(content)

    async def load(self, row_id: str) -> bytes | None:
        return await database_rows.ManagedFileContentRowsRepository(self._prisma_client).content_by_id(
            row_id, use_writer=self._use_writer
        )

    async def delete(self, row_id: str) -> None:
        await database_rows.ManagedFileContentRowsRepository(self._prisma_client).delete_by_id(row_id)
