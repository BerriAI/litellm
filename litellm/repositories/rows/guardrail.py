from collections.abc import Sequence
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

        row: Final = await self._repository.record_by_guardrail_id(guardrail_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_GuardrailsTable, row)

    async def record_by_guardrail_name(
        self, guardrail_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        row: Final = await self._repository.record_by_guardrail_name(guardrail_name, use_writer=use_writer)
        return rust_database.decode(LiteLLM_GuardrailsTable, row)

    async def records_by_status_by_created_at_desc(
        self, status: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records_by_status_by_created_at_desc(status, use_writer=use_writer)
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records(use_writer=use_writer)
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]

    async def records_by_guardrail_name_in_and_status(
        self, guardrail_name_in: Sequence[str], status: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records_by_guardrail_name_in_and_status(
            list(guardrail_name_in), status, use_writer=use_writer
        )
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]
