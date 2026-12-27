from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def insert_prompt(self, values: Mapping[str, object]) -> "LiteLLM_PromptTable":
        from prisma.models import LiteLLM_PromptTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.insert_prompt(
            encode_fields(
                values,
                (
                    "id",
                    "prompt_id",
                    "version",
                    "environment",
                    "created_by",
                    "litellm_params",
                    "prompt_info",
                    "created_at",
                    "updated_at",
                ),
                ("litellm_params", "prompt_info"),
            )
        )
        result: Final = LiteLLM_PromptTable.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_prompttable")
        return result

    async def remove_versions(self, prompt_id: str, environment: str | None) -> int:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        result: Final = await self._repository.remove_versions(prompt_id, environment)
        await publish_config_change_for_object_type("litellm_prompttable")
        return result

    async def edit_prompt(self, record_id: str, changes: Mapping[str, object]) -> "LiteLLM_PromptTable | None":
        from prisma.models import LiteLLM_PromptTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.edit_prompt(
            record_id,
            encode_fields(changes, ("litellm_params", "prompt_info", "created_by"), ("litellm_params", "prompt_info")),
        )
        result: Final = rust_database.decode(LiteLLM_PromptTable, stored)
        await publish_config_change_for_object_type("litellm_prompttable")
        return result
