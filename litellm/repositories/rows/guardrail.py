from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustGuardrailRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_GuardrailsTable


class GuardrailRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustGuardrailRepository, client)

    async def record_by_guardrail_id(
        self, guardrail_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        row: Final = await self._repository.record_by_guardrail_id(
            guardrail_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_GuardrailsTable, row)

    async def record_by_guardrail_name(
        self, guardrail_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        row: Final = await self._repository.record_by_guardrail_name(
            guardrail_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_GuardrailsTable, row)

    async def records_by_status_by_created_at_desc(
        self, status: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records_by_status_by_created_at_desc(
            status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]

    async def records_by_guardrail_name_in_and_status(
        self, guardrail_name_in: Sequence[str], status: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records_by_guardrail_name_in_and_status(
            list(guardrail_name_in), status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]

    async def delete_by_guardrail_id(self, guardrail_id: str) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.delete_by_guardrail_id(guardrail_id)
        result: Final = rust_database.decode(LiteLLM_GuardrailsTable, stored)
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def update_rows_litellm_params_by_guardrail_id_and_updated_at(
        self, guardrail_id: str, updated_at: datetime, litellm_params: str
    ) -> int:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.update_rows_litellm_params_by_guardrail_id_and_updated_at(
            guardrail_id, rust_database.utc(updated_at), litellm_params
        )
        result: Final = stored
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def first_record_by_guardrail_name_and_status(
        self, guardrail_name: str, status: str, *, use_writer: bool = False
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        stored: Final = await self._repository.first_record_by_guardrail_name_and_status(
            guardrail_name, status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_GuardrailsTable, stored)
