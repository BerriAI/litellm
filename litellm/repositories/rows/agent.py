from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAgentRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AgentsTable


class AgentRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAgentRepository, client)

    async def records_with_object_permission_and_identity_by_created_at_desc(
        self, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_AgentsTable"]:
        from prisma.models import LiteLLM_AgentsTable

        rows: Final = await self._repository.records_with_object_permission_and_identity_by_created_at_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AgentsTable.model_validate_json(row) for row in rows]

    async def record_by_agent_id_with_identity(
        self, agent_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AgentsTable | None":
        from prisma.models import LiteLLM_AgentsTable

        row: Final = await self._repository.record_by_agent_id_with_identity(
            agent_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AgentsTable, row)

    async def records_by_created_by(
        self, created_by: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_AgentsTable"]:
        from prisma.models import LiteLLM_AgentsTable

        rows: Final = await self._repository.records_by_created_by(
            created_by, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AgentsTable.model_validate_json(row) for row in rows]

    async def record_by_agent_id_with_object_permission_and_identity(
        self, agent_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AgentsTable | None":
        from prisma.models import LiteLLM_AgentsTable

        row: Final = await self._repository.record_by_agent_id_with_object_permission_and_identity(
            agent_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AgentsTable, row)

    async def record_by_agent_id(self, agent_id: str, *, use_writer: bool = False) -> "LiteLLM_AgentsTable | None":
        from prisma.models import LiteLLM_AgentsTable

        row: Final = await self._repository.record_by_agent_id(
            agent_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AgentsTable, row)

    async def records_by_agent_id_in(
        self, agent_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_AgentsTable"]:
        from prisma.models import LiteLLM_AgentsTable

        rows: Final = await self._repository.records_by_agent_id_in(
            list(agent_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AgentsTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_AgentsTable"]:
        from prisma.models import LiteLLM_AgentsTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_AgentsTable.model_validate_json(row) for row in rows]

    async def record_by_agent_name_with_object_permission_and_identity(
        self, agent_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_AgentsTable | None":
        from prisma.models import LiteLLM_AgentsTable

        stored: Final = await self._repository.record_by_agent_name_with_object_permission_and_identity(
            agent_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AgentsTable, stored)
