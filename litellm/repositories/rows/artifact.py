from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustArtifactRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ArtifactTable


class ArtifactRowsRepository:
    async def record_by_artifact_id(
        self, artifact_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ArtifactTable | None":
        from prisma.models import LiteLLM_ArtifactTable

        row: Final = await rust_database.required_repository(RustArtifactRepository).record_by_artifact_id(
            artifact_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_ArtifactTable, row)

    async def count_records_by_user_id(self, user_id: str, *, use_writer: bool = False) -> int:
        return await rust_database.required_repository(RustArtifactRepository).count_records_by_user_id(
            user_id, use_writer=use_writer
        )
