from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustArtifactRepository


class ArtifactRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustArtifactRepository, client)

    async def count_records_by_user_id(self, user_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_records_by_user_id(user_id, use_writer=use_writer)
