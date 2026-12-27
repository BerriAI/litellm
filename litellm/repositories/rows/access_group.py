from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustAccessGroupRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AccessGroupTable


class AccessGroupRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAccessGroupRepository, client)

    async def record_by_access_group_id(
        self, access_group_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AccessGroupTable | None":
        from prisma.models import LiteLLM_AccessGroupTable

        row: Final = await self._repository.record_by_access_group_id(
            access_group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AccessGroupTable, row)

    async def records_by_created_at_desc(self, *, use_writer: bool = False) -> Sequence["LiteLLM_AccessGroupTable"]:
        from prisma.models import LiteLLM_AccessGroupTable

        rows: Final = await self._repository.records_by_created_at_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AccessGroupTable.model_validate_json(row) for row in rows]

    async def records_by_access_group_id_in(
        self, access_group_id_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_AccessGroupTable"]:
        from prisma.models import LiteLLM_AccessGroupTable

        rows: Final = await self._repository.records_by_access_group_id_in(
            list(access_group_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AccessGroupTable.model_validate_json(row) for row in rows]

    async def record_by_access_group_name(
        self, access_group_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_AccessGroupTable | None":
        from prisma.models import LiteLLM_AccessGroupTable

        row: Final = await self._repository.record_by_access_group_name(
            access_group_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AccessGroupTable, row)

    async def existing_groups(self, group_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.existing_groups(list(group_ids))
        return rust_database.raw_rows(stored)

    async def drop_model_name(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.drop_model_name(model_name)
        return rust_database.raw_rows(stored)

    async def replace_model_name(self, previous: str, replacement: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.replace_model_name(previous, replacement)
        return rust_database.raw_rows(stored)

    async def add_model_name(self, previous: str, replacement: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.add_model_name(previous, replacement)
        return rust_database.raw_rows(stored)

    async def drop_agent(self, agent_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.drop_agent(agent_id)
        return rust_database.raw_rows(stored)

    async def drop_mcp_server(self, identifiers: Sequence[str], empty_marker: str) -> Sequence[str]:
        stored: Final = await self._repository.drop_mcp_server(list(identifiers), empty_marker)
        return stored

    async def conflicting_group_name(self, group_id: str, name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.conflicting_group_name(group_id, name)
        return rust_database.raw_rows(stored)

    async def lock_changed_teams(self, requested: Sequence[str], group_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_changed_teams(list(requested), group_id)
        return rust_database.raw_rows(stored)

    async def pin_group_assignment(self, group_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.pin_group_assignment(group_id)
        return rust_database.raw_rows(stored)

    async def insert_group(self, values: Mapping[str, object]) -> "LiteLLM_AccessGroupTable":
        from prisma.models import LiteLLM_AccessGroupTable

        stored: Final = await self._repository.insert_group(
            encode_fields(
                values,
                (
                    "access_group_id",
                    "access_group_name",
                    "description",
                    "access_model_names",
                    "access_mcp_server_ids",
                    "mcp_tool_permissions",
                    "access_agent_ids",
                    "access_skill_names",
                    "access_vector_store_ids",
                    "assigned_team_ids",
                    "assigned_key_ids",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("mcp_tool_permissions",),
            )
        )
        return LiteLLM_AccessGroupTable.model_validate_json(stored)

    async def delete_group(self, access_group_id: str) -> int:
        return await self._repository.delete_group(access_group_id)

    async def change_group(
        self, access_group_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_AccessGroupTable | None":
        from prisma.models import LiteLLM_AccessGroupTable

        stored: Final = await self._repository.change_group(
            access_group_id,
            encode_fields(
                changes,
                (
                    "access_group_name",
                    "description",
                    "access_model_names",
                    "access_mcp_server_ids",
                    "mcp_tool_permissions",
                    "access_agent_ids",
                    "access_skill_names",
                    "access_vector_store_ids",
                    "assigned_team_ids",
                    "assigned_key_ids",
                    "updated_at",
                    "updated_by",
                ),
                ("mcp_tool_permissions",),
            ),
        )
        return rust_database.decode(LiteLLM_AccessGroupTable, stored)

    async def register_new_key(self, key_token: str, group_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.register_new_key(key_token, list(group_ids))
        return rust_database.raw_rows(stored)

    async def assign_key(self, key_token: str, group_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.assign_key(key_token, list(group_ids))
        return rust_database.raw_rows(stored)

    async def unassign_key(self, key_token: str, group_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.unassign_key(key_token, list(group_ids))
        return rust_database.raw_rows(stored)

    async def repoint_key(self, previous_token: str, new_token: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.repoint_key(previous_token, new_token)
        return rust_database.raw_rows(stored)

    async def affected_team_groups(self, team_id: str, desired: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.affected_team_groups(team_id, list(desired))
        return rust_database.raw_rows(stored)

    async def lock_changed_groups(self, group_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_changed_groups(list(group_ids))
        return rust_database.raw_rows(stored)

    async def attach_team(self, team_id: str, group_ids: Sequence[str]) -> int:
        return await self._repository.attach_team(team_id, list(group_ids))

    async def detach_group_team(self, team_id: str, group_ids: Sequence[str]) -> int:
        return await self._repository.detach_group_team(team_id, list(group_ids))
