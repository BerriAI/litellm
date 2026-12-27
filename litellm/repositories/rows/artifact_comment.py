from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustArtifactCommentRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ArtifactCommentTable


class ArtifactCommentRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustArtifactCommentRepository, client)

    async def lock_threads(self, artifact_id: str, comment_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_threads(artifact_id, list(comment_ids))
        return rust_database.raw_rows(stored)

    async def thread(
        self, artifact_id: str, comment_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ArtifactCommentTable | None":
        from prisma.models import LiteLLM_ArtifactCommentTable

        stored: Final = await self._repository.thread(
            artifact_id, comment_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ArtifactCommentTable, stored)

    async def comment(
        self, artifact_id: str, comment_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ArtifactCommentTable | None":
        from prisma.models import LiteLLM_ArtifactCommentTable

        stored: Final = await self._repository.comment(
            artifact_id, comment_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ArtifactCommentTable, stored)

    async def first_reply(
        self, artifact_id: str, parent_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_ArtifactCommentTable | None":
        from prisma.models import LiteLLM_ArtifactCommentTable

        stored: Final = await self._repository.first_reply(
            artifact_id, parent_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ArtifactCommentTable, stored)

    async def comment_count(self, artifact_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.comment_count(artifact_id, use_writer=rust_database.read_from_writer(use_writer))

    async def insert_comment(self, values: Mapping[str, object]) -> "LiteLLM_ArtifactCommentTable":
        from prisma.models import LiteLLM_ArtifactCommentTable

        stored: Final = await self._repository.insert_comment(
            encode_fields(
                values,
                ("artifact_id", "user_id", "parent_id", "body", "content_hash", "quote_start", "quote_end", "quote"),
            )
        )
        return LiteLLM_ArtifactCommentTable.model_validate_json(stored)

    async def discussion(
        self, artifact_id: str, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ArtifactCommentTable]":
        from prisma.models import LiteLLM_ArtifactCommentTable

        stored: Final = await self._repository.discussion(
            artifact_id, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ArtifactCommentTable.model_validate_json(row) for row in stored]

    async def clear_author_and_body(self, artifact_id: str, comment_id: str, user_id: str | None) -> int:
        return await self._repository.clear_author_and_body(artifact_id, comment_id, user_id)

    async def delete_owned_comment(self, artifact_id: str, comment_id: str, user_id: str | None) -> int:
        return await self._repository.delete_owned_comment(artifact_id, comment_id, user_id)

    async def delete_empty_thread(self, artifact_id: str, comment_id: str) -> int:
        return await self._repository.delete_empty_thread(artifact_id, comment_id)

    async def set_resolved(self, artifact_id: str, comment_ids: Sequence[str], resolved: bool) -> int:
        return await self._repository.set_resolved(artifact_id, list(comment_ids), resolved)
