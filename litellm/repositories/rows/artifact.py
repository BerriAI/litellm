from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def lock_artifact(self, artifact_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_artifact(artifact_id)
        return rust_database.raw_rows(stored, timestamp_columns=("updated_at",))

    async def artifact_with_shares(
        self, artifact_id: str, with_page: bool, *, use_writer: bool = False
    ) -> "LiteLLM_ArtifactTable | None":
        from prisma.models import LiteLLM_ArtifactTable

        stored: Final = await self._repository.artifact_with_shares(
            artifact_id, with_page, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ArtifactTable, stored)

    async def publish_artifact(
        self, values: Mapping[str, object], recipients: Sequence[str] | None, content: str | None
    ) -> "LiteLLM_ArtifactTable":
        from prisma.models import LiteLLM_ArtifactTable

        stored: Final = await self._repository.publish_artifact(
            encode_fields(
                values,
                ("artifact_id", "user_id", "team_id", "title", "visibility", "format", "storage_url", "updated_at"),
            ),
            list(recipients) if recipients is not None else None,
            content,
        )
        return LiteLLM_ArtifactTable.model_validate_json(stored)

    async def edit_artifact(
        self, artifact_id: str, changes: Mapping[str, object], recipients: Sequence[str] | None, content: str | None
    ) -> "LiteLLM_ArtifactTable | None":
        from prisma.models import LiteLLM_ArtifactTable

        stored: Final = await self._repository.edit_artifact(
            artifact_id,
            encode_fields(changes, ("title", "visibility", "format", "storage_url", "updated_at")),
            list(recipients) if recipients is not None else None,
            content,
        )
        return rust_database.decode(LiteLLM_ArtifactTable, stored)

    async def visible_artifacts(
        self, filters: str, rules: str, offset: int, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ArtifactTable]":
        from prisma.models import LiteLLM_ArtifactTable

        stored: Final = await self._repository.visible_artifacts(
            filters, rules, offset, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ArtifactTable.model_validate_json(row) for row in stored]
