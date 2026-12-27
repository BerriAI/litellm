from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustPolicyAttachmentRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_PolicyAttachmentTable


class PolicyAttachmentRowsRepository:
    async def record_by_attachment_id(
        self, attachment_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_PolicyAttachmentTable | None":
        from prisma.models import LiteLLM_PolicyAttachmentTable

        row: Final = await rust_database.required_repository(RustPolicyAttachmentRepository).record_by_attachment_id(
            attachment_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_PolicyAttachmentTable, row)

    async def records_by_created_at_desc(self, *, use_writer: bool = False) -> list["LiteLLM_PolicyAttachmentTable"]:
        from prisma.models import LiteLLM_PolicyAttachmentTable

        rows: Final = await rust_database.required_repository(
            RustPolicyAttachmentRepository
        ).records_by_created_at_desc(use_writer=use_writer)
        return [LiteLLM_PolicyAttachmentTable.model_validate_json(row) for row in rows]
