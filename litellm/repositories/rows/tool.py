from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields, encode_records
from litellm.rust_bridge._rust import RustToolRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ToolTable


class ToolRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustToolRepository, client)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_ToolTable"]:
        from prisma.models import LiteLLM_ToolTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_ToolTable.model_validate_json(row) for row in rows]

    async def record_by_tool_name(self, tool_name: str, *, use_writer: bool = False) -> "LiteLLM_ToolTable | None":
        from prisma.models import LiteLLM_ToolTable

        row: Final = await self._repository.record_by_tool_name(
            tool_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ToolTable, row)

    async def records_by_tool_name_in(
        self, tool_name_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ToolTable"]:
        from prisma.models import LiteLLM_ToolTable

        rows: Final = await self._repository.records_by_tool_name_in(
            list(tool_name_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ToolTable.model_validate_json(row) for row in rows]

    async def record_discoveries(self, rows: Sequence[Mapping[str, object]]) -> int:
        return await self._repository.record_discoveries(
            encode_records(
                rows,
                (
                    "tool_id",
                    "tool_name",
                    "origin",
                    "call_count",
                    "created_by",
                    "key_hash",
                    "team_id",
                    "key_alias",
                    "user_agent",
                ),
            )
        )

    async def tools_by_input_policy(
        self, policy: str | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ToolTable]":
        from prisma.models import LiteLLM_ToolTable

        stored: Final = await self._repository.tools_by_input_policy(
            policy, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ToolTable.model_validate_json(row) for row in stored]

    async def set_policies(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> "LiteLLM_ToolTable":
        from prisma.models import LiteLLM_ToolTable

        stored: Final = await self._repository.set_policies(
            encode_fields(
                insert_values,
                (
                    "tool_id",
                    "tool_name",
                    "input_policy",
                    "output_policy",
                    "created_by",
                    "updated_by",
                    "created_at",
                    "updated_at",
                ),
            ),
            encode_fields(changes, ("input_policy", "output_policy", "updated_by", "updated_at")),
        )
        return LiteLLM_ToolTable.model_validate_json(stored)
