from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustModelRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ModelTable


class ModelRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustModelRepository, client)

    async def records_with_team(self, *, use_writer: bool = False) -> Sequence["LiteLLM_ModelTable"]:
        from prisma.models import LiteLLM_ModelTable

        rows: Final = await self._repository.records_with_team(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_ModelTable.model_validate_json(row) for row in rows]

    async def update_model_aliases_by_id(self, id_value: int, model_aliases: str | None) -> "LiteLLM_ModelTable | None":
        from prisma.models import LiteLLM_ModelTable

        stored: Final = await self._repository.update_model_aliases_by_id(id_value, model_aliases)
        return rust_database.decode(LiteLLM_ModelTable, stored)

    async def create_team_aliases(self, aliases: str, author: str) -> "LiteLLM_ModelTable":
        from prisma.models import LiteLLM_ModelTable

        stored: Final = await self._repository.create_team_aliases(aliases, author)
        return LiteLLM_ModelTable.model_validate_json(stored)

    async def upsert_team_aliases(self, aliases: str, author: str, model_id: int) -> "LiteLLM_ModelTable":
        from prisma.models import LiteLLM_ModelTable

        stored: Final = await self._repository.upsert_team_aliases(aliases, author, model_id)
        return LiteLLM_ModelTable.model_validate_json(stored)
