from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustRoleAssignmentRepository


class RoleAssignmentRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustRoleAssignmentRepository, client)

    async def role_assignments(self, user_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.role_assignments(user_id)
        return rust_database.raw_rows(stored, timestamp_columns=("created_at",))

    async def unassign_role(self, user_id: str, role_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.unassign_role(user_id, role_id)
        return rust_database.raw_rows(stored, timestamp_columns=("created_at",))

    async def give_role(
        self, user_id: str, role_id: str, assigned_by: str, built_in_admins: Sequence[str]
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.give_role(user_id, role_id, assigned_by, list(built_in_admins))
        return rust_database.raw_rows(stored, timestamp_columns=("created_at",))

    async def assignments_installed(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.assignments_installed()
        return rust_database.raw_rows(stored)

    async def user_has_assignments(self, user_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_has_assignments(user_id)
        return rust_database.raw_rows(stored)
