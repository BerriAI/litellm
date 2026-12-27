from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def read_agent_version(self, agent_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.read_agent_version(agent_id)
        return rust_database.raw_rows(stored)

    async def lock_agent_version(self, agent_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_agent_version(agent_id)
        return rust_database.raw_rows(stored)

    async def lock_agent_id(self, agent_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_agent_id(agent_id)
        return rust_database.raw_rows(stored)

    async def set_agent_version(self, agent_id: str, version: int) -> int:
        return await self._repository.set_agent_version(agent_id, version)

    async def stored_agent_versions(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.stored_agent_versions()
        return rust_database.raw_rows(stored)

    async def agents_for_access_groups(
        self, groups: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_AgentsTable]":
        from prisma.models import LiteLLM_AgentsTable

        stored: Final = await self._repository.agents_for_access_groups(
            list(groups), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AgentsTable.model_validate_json(row) for row in stored]

    async def current_version(self, agent_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.current_version(agent_id)
        return rust_database.raw_rows(stored)

    async def create_agent(self, values: Mapping[str, object]) -> "LiteLLM_AgentsTable":
        from prisma.models import LiteLLM_AgentsTable

        stored: Final = await self._repository.create_agent(
            encode_fields(
                values,
                (
                    "agent_id",
                    "agent_name",
                    "litellm_params",
                    "agent_card_params",
                    "static_headers",
                    "extra_headers",
                    "kill_switch",
                    "access_group_ids",
                    "object_permission_id",
                    "identity_managed",
                    "enabled",
                    "execution_mode",
                    "tpm_limit",
                    "rpm_limit",
                    "session_tpm_limit",
                    "session_rpm_limit",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("litellm_params", "agent_card_params", "static_headers", "kill_switch"),
            )
        )
        return LiteLLM_AgentsTable.model_validate_json(stored)

    async def edit_agent(self, agent_id: str, changes: Mapping[str, object]) -> "LiteLLM_AgentsTable | None":
        from prisma.models import LiteLLM_AgentsTable

        stored: Final = await self._repository.edit_agent(
            agent_id,
            encode_fields(
                changes,
                (
                    "agent_name",
                    "litellm_params",
                    "agent_card_params",
                    "static_headers",
                    "extra_headers",
                    "kill_switch",
                    "access_group_ids",
                    "object_permission_id",
                    "identity_managed",
                    "enabled",
                    "execution_mode",
                    "tpm_limit",
                    "rpm_limit",
                    "session_tpm_limit",
                    "session_rpm_limit",
                    "updated_at",
                    "updated_by",
                ),
                ("litellm_params", "agent_card_params", "static_headers", "kill_switch"),
            ),
        )
        return rust_database.decode(LiteLLM_AgentsTable, stored)

    async def delete_agent(self, agent_id: str) -> "LiteLLM_AgentsTable | None":
        from prisma.models import LiteLLM_AgentsTable

        stored: Final = await self._repository.delete_agent(agent_id)
        return rust_database.decode(LiteLLM_AgentsTable, stored)

    async def increment_spend(self, agent_id: str, cost: float) -> int:
        return await self._repository.increment_spend(agent_id, cost)

    async def agents_in_group(self, group_id: str, *, use_writer: bool = False) -> "Sequence[LiteLLM_AgentsTable]":
        from prisma.models import LiteLLM_AgentsTable

        stored: Final = await self._repository.agents_in_group(
            group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AgentsTable.model_validate_json(row) for row in stored]

    async def replace_agent_groups(self, agent_id: str, changes: Mapping[str, object]) -> "LiteLLM_AgentsTable | None":
        from prisma.models import LiteLLM_AgentsTable

        stored: Final = await self._repository.replace_agent_groups(
            agent_id, encode_fields(changes, ("access_group_ids",))
        )
        return rust_database.decode(LiteLLM_AgentsTable, stored)
