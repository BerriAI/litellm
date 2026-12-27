from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustModelRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ModelTable


class ModelRowsRepository:
    async def records_with_team(self, *, use_writer: bool = False) -> list["LiteLLM_ModelTable"]:
        from prisma.models import LiteLLM_ModelTable

        rows: Final = await rust_database.required_repository(RustModelRepository).records_with_team(
            use_writer=use_writer
        )
        return [LiteLLM_ModelTable.model_validate_json(row) for row in rows]
