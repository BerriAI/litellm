from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpServerRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPServerTable


class McpServerRowsRepository:
    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await rust_database.required_repository(RustMcpServerRepository).records(use_writer=use_writer)
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def record_by_server_id(self, server_id: str, *, use_writer: bool = False) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        row: Final = await rust_database.required_repository(RustMcpServerRepository).record_by_server_id(
            server_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_MCPServerTable, row)

    async def records_by_server_id_in(
        self, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await rust_database.required_repository(RustMcpServerRepository).records_by_server_id_in(
            list(server_id_in), use_writer=use_writer
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_submitted_at_set_by_submitted_at_desc_take(
        self, take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await rust_database.required_repository(
            RustMcpServerRepository
        ).records_by_submitted_at_set_by_submitted_at_desc_take(take, use_writer=use_writer)
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_auth_type_and_oauth2_flow_null(
        self, auth_type: str, *, use_writer: bool = False
    ) -> list["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await rust_database.required_repository(
            RustMcpServerRepository
        ).records_by_auth_type_and_oauth2_flow_null(auth_type, use_writer=use_writer)
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_updated_by_and_auth_type_in(
        self, updated_by: str, auth_type_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await rust_database.required_repository(
            RustMcpServerRepository
        ).records_by_updated_by_and_auth_type_in(updated_by, list(auth_type_in), use_writer=use_writer)
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def first_record_by_auth_type(
        self, auth_type: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        row: Final = await rust_database.required_repository(RustMcpServerRepository).first_record_by_auth_type(
            auth_type, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_MCPServerTable, row)
