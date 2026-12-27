from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustSkillSubmissionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SkillSubmission


class SkillSubmissionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSkillSubmissionRepository, client)

    async def scan_result(self, submission_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.scan_result(submission_id)
        return rust_database.raw_rows(stored)

    async def lock_submission_quota(self, owner: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_submission_quota(owner)
        return rust_database.raw_rows(stored)

    async def pending_usage(self, owner: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.pending_usage(owner)
        return rust_database.raw_rows(stored)

    async def lock_submission_scan(self, submission_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_submission_scan(submission_id)
        return rust_database.raw_rows(stored)

    async def visible_submission(self, submission_id: str, submitted_by: str | None) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.visible_submission(submission_id, submitted_by)
        return rust_database.raw_rows(stored, timestamp_columns=("created_at", "base_updated_at", "reviewed_at"))

    async def visible_submissions(
        self, submitted_by: str | None, status: str | None, page_size: int, page_offset: int
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.visible_submissions(submitted_by, status, page_size, page_offset)
        return rust_database.raw_rows(stored, timestamp_columns=("created_at", "base_updated_at", "reviewed_at"))

    async def lock_submission(self, submission_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_submission(submission_id)
        return rust_database.raw_rows(stored)

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_SkillSubmission | None":
        from prisma.models import LiteLLM_SkillSubmission

        stored: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_SkillSubmission, stored)

    async def owned_submission(
        self, submission_id: str, submitted_by: str | None, *, use_writer: bool = False
    ) -> "LiteLLM_SkillSubmission | None":
        from prisma.models import LiteLLM_SkillSubmission

        stored: Final = await self._repository.owned_submission(
            submission_id, submitted_by, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_SkillSubmission, stored)

    async def edit_submission(
        self, record_id: str, changes: Mapping[str, object], archive_content: bytes | None
    ) -> "LiteLLM_SkillSubmission | None":
        from prisma.models import LiteLLM_SkillSubmission

        stored: Final = await self._repository.edit_submission(
            record_id, encode_fields(changes, ("proposal_json", "scan_json")), archive_content
        )
        return rust_database.decode(LiteLLM_SkillSubmission, stored)

    async def submit_plugin(
        self, values: Mapping[str, object], archive_content: bytes | None
    ) -> "LiteLLM_SkillSubmission":
        from prisma.models import LiteLLM_SkillSubmission

        stored: Final = await self._repository.submit_plugin(
            encode_fields(
                values,
                ("plugin_name", "operation", "proposal_json", "submitted_by", "base_plugin_id", "base_updated_at"),
            ),
            archive_content,
        )
        return LiteLLM_SkillSubmission.model_validate_json(stored)

    async def withdraw_submission(
        self, record_id: str, changes: Mapping[str, object], archive_content: bytes | None
    ) -> "LiteLLM_SkillSubmission | None":
        from prisma.models import LiteLLM_SkillSubmission

        stored: Final = await self._repository.withdraw_submission(
            record_id, encode_fields(changes, ("status", "proposal_json", "scan_json")), archive_content
        )
        return rust_database.decode(LiteLLM_SkillSubmission, stored)

    async def store_scan(self, record_id: str, changes: Mapping[str, object]) -> None:
        await self._repository.store_scan(record_id, encode_fields(changes, ("scan_json",)))

    async def review_submission(self, record_id: str, changes: Mapping[str, object]) -> None:
        await self._repository.review_submission(
            record_id, encode_fields(changes, ("status", "reviewed_by", "reviewed_at", "rejection_reason"))
        )
