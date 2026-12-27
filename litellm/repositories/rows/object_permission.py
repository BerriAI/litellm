from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustObjectPermissionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ObjectPermissionTable


class ObjectPermissionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustObjectPermissionRepository, client)

    async def record_by_object_permission_id(
        self, object_permission_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ObjectPermissionTable | None":
        from prisma.models import LiteLLM_ObjectPermissionTable

        row: Final = await self._repository.record_by_object_permission_id(
            object_permission_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ObjectPermissionTable, row)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_ObjectPermissionTable"]:
        from prisma.models import LiteLLM_ObjectPermissionTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in rows]

    async def records_by_blocked_tools_has_with_verification_tokens_and_teams(
        self, blocked_tools_has: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ObjectPermissionTable"]:
        from prisma.models import LiteLLM_ObjectPermissionTable

        rows: Final = await self._repository.records_by_blocked_tools_has_with_verification_tokens_and_teams(
            blocked_tools_has, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in rows]

    async def update_blocked_tools_by_object_permission_id(
        self, object_permission_id: str, blocked_tools: Sequence[str]
    ) -> "LiteLLM_ObjectPermissionTable | None":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.update_blocked_tools_by_object_permission_id(
            object_permission_id, list(blocked_tools)
        )
        return rust_database.decode(LiteLLM_ObjectPermissionTable, stored)

    async def delete_by_object_permission_id(self, object_permission_id: str) -> "LiteLLM_ObjectPermissionTable | None":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.delete_by_object_permission_id(object_permission_id)
        return rust_database.decode(LiteLLM_ObjectPermissionTable, stored)

    async def records_by_object_permission_id_in(
        self, object_permission_id_in: Sequence[str], *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ObjectPermissionTable]":
        from prisma.models import LiteLLM_ObjectPermissionTable

        stored: Final = await self._repository.records_by_object_permission_id_in(
            list(object_permission_id_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in stored]
