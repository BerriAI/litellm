from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustManagedFileContentRepository


class ManagedFileContentRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustManagedFileContentRepository, client)

    async def content_by_id(self, id_value: str, *, use_writer: bool = False) -> bytes | None:
        return await self._repository.content_by_id(id_value, use_writer=rust_database.read_from_writer(use_writer))

    async def delete_by_id(self, id_value: str) -> None:
        await self._repository.delete_by_id(id_value)

    async def insert_record(self, content: bytes) -> str:
        return await self._repository.insert_record(content)
