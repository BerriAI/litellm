from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustPolicyAttachmentRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_PolicyAttachmentTable


class PolicyAttachmentRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustPolicyAttachmentRepository, client)

    async def record_by_attachment_id(
        self, attachment_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_PolicyAttachmentTable | None":
        from prisma.models import LiteLLM_PolicyAttachmentTable

        row: Final = await self._repository.record_by_attachment_id(
            attachment_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_PolicyAttachmentTable, row)

    async def records_by_created_at_desc(
        self, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_PolicyAttachmentTable"]:
        from prisma.models import LiteLLM_PolicyAttachmentTable

        rows: Final = await self._repository.records_by_created_at_desc(
            use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PolicyAttachmentTable.model_validate_json(row) for row in rows]

    async def delete_by_attachment_id(self, attachment_id: str) -> "LiteLLM_PolicyAttachmentTable | None":
        from prisma.models import LiteLLM_PolicyAttachmentTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.delete_by_attachment_id(attachment_id)
        result: Final = rust_database.decode(LiteLLM_PolicyAttachmentTable, stored)
        await publish_config_change_for_object_type("litellm_policyattachmenttable")
        return result

    async def insert_attachment(self, values: Mapping[str, object]) -> "LiteLLM_PolicyAttachmentTable":
        from prisma.models import LiteLLM_PolicyAttachmentTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.insert_attachment(
            encode_fields(
                values,
                (
                    "attachment_id",
                    "policy_name",
                    "scope",
                    "teams",
                    "keys",
                    "models",
                    "tags",
                    "priority",
                    "is_default",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
            )
        )
        result: Final = LiteLLM_PolicyAttachmentTable.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_policyattachmenttable")
        return result
