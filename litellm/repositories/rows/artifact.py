from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustArtifactRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ArtifactTable


class ArtifactRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustArtifactRepository, client)

    async def count_records_by_user_id(self, user_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_records_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def delete_by_artifact_id(self, artifact_id: str) -> "LiteLLM_ArtifactTable | None":
        from prisma.models import LiteLLM_ArtifactTable

        stored: Final = await self._repository.delete_by_artifact_id(artifact_id)
        return rust_database.decode(LiteLLM_ArtifactTable, stored)

    async def record_by_artifact_id(
        self, artifact_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ArtifactTable | None":
        from prisma.models import LiteLLM_ArtifactTable

        stored: Final = await self._repository.record_by_artifact_id(
            artifact_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ArtifactTable, stored)
