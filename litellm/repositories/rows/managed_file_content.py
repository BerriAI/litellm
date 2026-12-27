from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustManagedFileContentRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ManagedFileContentTable


class ManagedFileContentRowsRepository:
    async def record_by_id(
        self, id_value: str, *, use_writer: bool = False
    ) -> "LiteLLM_ManagedFileContentTable | None":
        from prisma.models import LiteLLM_ManagedFileContentTable

        row: Final = await rust_database.required_repository(RustManagedFileContentRepository).record_by_id(
            id_value, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_ManagedFileContentTable, row)
