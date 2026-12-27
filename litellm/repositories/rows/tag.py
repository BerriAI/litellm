from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustTagRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_TagTable


class TagRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustTagRepository, client)

    async def records_by_tag_name_in_with_budget(
        self, tag_name_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TagTable"]:
        from prisma.models import LiteLLM_TagTable

        rows: Final = await self._repository.records_by_tag_name_in_with_budget(
            list(tag_name_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TagTable.model_validate_json(row) for row in rows]

    async def records_by_tag_name_in(
        self, tag_name_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_TagTable"]:
        from prisma.models import LiteLLM_TagTable

        rows: Final = await self._repository.records_by_tag_name_in(
            list(tag_name_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_TagTable.model_validate_json(row) for row in rows]

    async def delete_by_tag_name(self, tag_name: str) -> "LiteLLM_TagTable | None":
        from prisma.models import LiteLLM_TagTable

        stored: Final = await self._repository.delete_by_tag_name(tag_name)
        return rust_database.decode(LiteLLM_TagTable, stored)

    async def record_by_tag_name(self, tag_name: str, *, use_writer: bool = False) -> "LiteLLM_TagTable | None":
        from prisma.models import LiteLLM_TagTable

        stored: Final = await self._repository.record_by_tag_name(
            tag_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_TagTable, stored)

    async def creation_times(self, tag_names: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.creation_times(list(tag_names))
        return rust_database.raw_rows(stored)

    async def increment_spend(self, tag_name: str, cost: float) -> int:
        return await self._repository.increment_spend(tag_name, cost)
