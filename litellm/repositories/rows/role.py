from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustRoleRepository

if TYPE_CHECKING:
    pass


class RoleRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustRoleRepository, client)

    async def role_by_id(self, role_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.role_by_id(role_id)
        return rust_database.raw_rows(stored)

    async def create_role(
        self, role_id: str, name: str, description: str, permissions: Sequence[str], created_by: str
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.create_role(role_id, name, description, list(permissions), created_by)
        return rust_database.raw_rows(stored)

    async def delete_role_if_unassigned(self, role_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.delete_role_if_unassigned(role_id)
        return rust_database.raw_rows(stored)

    async def held_roles(self, user_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.held_roles(list(user_ids))
        return rust_database.raw_rows(stored)

    async def roles_by_name(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.roles_by_name()
        return rust_database.raw_rows(stored)

    async def update_role(
        self, role_id: str, version: int, name: str, description: str, permissions: Sequence[str], updated_by: str
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.update_role(
            (role_id, version), name, description, list(permissions), updated_by
        )
        return rust_database.raw_rows(stored)

    async def user_role(self, user_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.user_role(user_id)
        return rust_database.raw_rows(stored)

    async def lock_role_change(self, kind: str, key: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_role_change(kind, key)
        return rust_database.raw_rows(stored)
