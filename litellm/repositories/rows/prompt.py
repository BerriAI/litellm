from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustPromptRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_PromptTable


class PromptRowsRepository:
    async def records_by_prompt_id_and_environment(
        self, prompt_id: str, environment: str, *, use_writer: bool = False
    ) -> list["LiteLLM_PromptTable"]:
        from prisma.models import LiteLLM_PromptTable

        rows: Final = await rust_database.required_repository(
            RustPromptRepository
        ).records_by_prompt_id_and_environment(prompt_id, environment, use_writer=use_writer)
        return [LiteLLM_PromptTable.model_validate_json(row) for row in rows]

    async def records_by_prompt_id(self, prompt_id: str, *, use_writer: bool = False) -> list["LiteLLM_PromptTable"]:
        from prisma.models import LiteLLM_PromptTable

        rows: Final = await rust_database.required_repository(RustPromptRepository).records_by_prompt_id(
            prompt_id, use_writer=use_writer
        )
        return [LiteLLM_PromptTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_PromptTable"]:
        from prisma.models import LiteLLM_PromptTable

        rows: Final = await rust_database.required_repository(RustPromptRepository).records(use_writer=use_writer)
        return [LiteLLM_PromptTable.model_validate_json(row) for row in rows]
