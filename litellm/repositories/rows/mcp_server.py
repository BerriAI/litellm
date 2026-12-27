from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustMcpServerRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_MCPServerTable


class McpServerRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustMcpServerRepository, client)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def record_by_server_id(self, server_id: str, *, use_writer: bool = False) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        row: Final = await self._repository.record_by_server_id(
            server_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPServerTable, row)

    async def records_by_server_id_in(
        self, server_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records_by_server_id_in(
            list(server_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_submitted_at_set_by_submitted_at_desc_take(
        self, take: int, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records_by_submitted_at_set_by_submitted_at_desc_take(
            take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_auth_type_and_oauth2_flow_null(
        self, auth_type: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records_by_auth_type_and_oauth2_flow_null(
            auth_type, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def records_by_updated_by_and_auth_type_in(
        self, updated_by: str, auth_type_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_MCPServerTable"]:
        from prisma.models import LiteLLM_MCPServerTable

        rows: Final = await self._repository.records_by_updated_by_and_auth_type_in(
            updated_by, list(auth_type_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in rows]

    async def first_record_by_auth_type(
        self, auth_type: str, *, use_writer: bool = False
    ) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        row: Final = await self._repository.first_record_by_auth_type(
            auth_type, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_MCPServerTable, row)

    async def assign_missing_oauth_flow(
        self, server_id_in: Sequence[str], oauth2_flow: str | None, updated_by: str | None
    ) -> int:
        return await self._repository.assign_missing_oauth_flow(list(server_id_in), oauth2_flow, updated_by)

    async def set_issuer(
        self, server_id: str, issuer: str | None, updated_by: str | None
    ) -> "LiteLLM_MCPServerTable | None":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.set_issuer(server_id, issuer, updated_by)
        return rust_database.decode(LiteLLM_MCPServerTable, stored)

    async def stored_profiles(self, server_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.stored_profiles(list(server_ids))
        return rust_database.raw_rows(stored)

    async def policy_fingerprint(
        self, key_hash: str | None, user_id: str | None, pinned_team_id: str | None, pinned_org_id: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.policy_fingerprint(key_hash, user_id, pinned_team_id, pinned_org_id)
        return rust_database.raw_rows(stored)

    async def matching_identifiers(
        self, identifiers: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_MCPServerTable]":
        from prisma.models import LiteLLM_MCPServerTable

        stored: Final = await self._repository.matching_identifiers(
            list(identifiers), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_MCPServerTable.model_validate_json(row) for row in stored]
