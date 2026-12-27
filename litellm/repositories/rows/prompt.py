from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustPromptRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_PromptTable


class PromptRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustPromptRepository, client)

    async def records_by_prompt_id_and_environment(
        self, prompt_id: str, environment: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_PromptTable"]:
        from prisma.models import LiteLLM_PromptTable

        rows: Final = await self._repository.records_by_prompt_id_and_environment(
            prompt_id, environment, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PromptTable.model_validate_json(row) for row in rows]

    async def records_by_prompt_id(
        self, prompt_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_PromptTable"]:
        from prisma.models import LiteLLM_PromptTable

        rows: Final = await self._repository.records_by_prompt_id(
            prompt_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PromptTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_PromptTable"]:
        from prisma.models import LiteLLM_PromptTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_PromptTable.model_validate_json(row) for row in rows]

    async def environment_version(
        self, prompt_id: str, environment: str, version: int | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_PromptTable]":
        from prisma.models import LiteLLM_PromptTable

        stored: Final = await self._repository.environment_version(
            prompt_id, environment, version, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PromptTable.model_validate_json(row) for row in stored]

    async def versions_for_environment(
        self, prompt_id: str, environment: str | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_PromptTable]":
        from prisma.models import LiteLLM_PromptTable

        stored: Final = await self._repository.versions_for_environment(
            prompt_id, environment, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PromptTable.model_validate_json(row) for row in stored]

    async def distinct_environments(
        self, prompt_id: str, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_PromptTable]":
        from prisma.models import LiteLLM_PromptTable

        stored: Final = await self._repository.distinct_environments(
            prompt_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PromptTable.model_validate_json(row) for row in stored]
