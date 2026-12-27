from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustObjectPermissionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ObjectPermissionTable


class ObjectPermissionRowsRepository:
    async def record_by_object_permission_id(
        self, object_permission_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ObjectPermissionTable | None":
        from prisma.models import LiteLLM_ObjectPermissionTable

        row: Final = await rust_database.required_repository(
            RustObjectPermissionRepository
        ).record_by_object_permission_id(object_permission_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ObjectPermissionTable, row)

    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_ObjectPermissionTable"]:
        from prisma.models import LiteLLM_ObjectPermissionTable

        rows: Final = await rust_database.required_repository(RustObjectPermissionRepository).records(
            use_writer=use_writer
        )
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in rows]

    async def records_by_blocked_tools_has_with_verification_tokens_and_teams(
        self, blocked_tools_has: str, *, use_writer: bool = False
    ) -> list["LiteLLM_ObjectPermissionTable"]:
        from prisma.models import LiteLLM_ObjectPermissionTable

        rows: Final = await rust_database.required_repository(
            RustObjectPermissionRepository
        ).records_by_blocked_tools_has_with_verification_tokens_and_teams(blocked_tools_has, use_writer=use_writer)
        return [LiteLLM_ObjectPermissionTable.model_validate_json(row) for row in rows]
