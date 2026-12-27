from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustPolicyRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_PolicyTable


class PolicyRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustPolicyRepository, client)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_PolicyTable"]:
        from prisma.models import LiteLLM_PolicyTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_PolicyTable.model_validate_json(row) for row in rows]

    async def record_by_policy_id(self, policy_id: str, *, use_writer: bool = False) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        row: Final = await self._repository.record_by_policy_id(
            policy_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_PolicyTable, row)

    async def first_record_by_policy_name_and_version_status(
        self, policy_name: str, version_status: str, *, use_writer: bool = False
    ) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        row: Final = await self._repository.first_record_by_policy_name_and_version_status(
            policy_name, version_status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_PolicyTable, row)

    async def first_record_by_policy_name_by_version_number_desc(
        self, policy_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        row: Final = await self._repository.first_record_by_policy_name_by_version_number_desc(
            policy_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_PolicyTable, row)

    async def records_by_policy_name_by_version_number_desc(
        self, policy_name: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_PolicyTable"]:
        from prisma.models import LiteLLM_PolicyTable

        rows: Final = await self._repository.records_by_policy_name_by_version_number_desc(
            policy_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PolicyTable.model_validate_json(row) for row in rows]

    async def records_by_version_status_in_by_created_at_desc(
        self, version_status_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_PolicyTable"]:
        from prisma.models import LiteLLM_PolicyTable

        rows: Final = await self._repository.records_by_version_status_in_by_created_at_desc(
            list(version_status_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PolicyTable.model_validate_json(row) for row in rows]

    async def update_rows_is_latest_by_policy_name(self, policy_name: str, is_latest: bool) -> int:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.update_rows_is_latest_by_policy_name(policy_name, is_latest)
        result: Final = stored
        await publish_config_change_for_object_type("litellm_policytable")
        return result

    async def delete_rows_by_policy_name(self, policy_name: str) -> int:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.delete_rows_by_policy_name(policy_name)
        result: Final = stored
        await publish_config_change_for_object_type("litellm_policytable")
        return result

    async def delete_by_policy_id(self, policy_id: str) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.delete_by_policy_id(policy_id)
        result: Final = rust_database.decode(LiteLLM_PolicyTable, stored)
        await publish_config_change_for_object_type("litellm_policytable")
        return result

    async def publish_version(
        self,
        policy_id: str,
        version_status: str,
        published_at: datetime | None,
        updated_at: datetime,
        updated_by: str | None,
    ) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.publish_version(
            policy_id,
            version_status,
            rust_database.utc(published_at) if published_at is not None else None,
            rust_database.utc(updated_at),
            updated_by,
        )
        result: Final = rust_database.decode(LiteLLM_PolicyTable, stored)
        await publish_config_change_for_object_type("litellm_policytable")
        return result

    async def retire_versions(
        self,
        policy_name: str,
        version_status: str,
        new_version_status: str,
        updated_at: datetime,
        updated_by: str | None,
    ) -> int:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.retire_versions(
            policy_name, version_status, new_version_status, rust_database.utc(updated_at), updated_by
        )
        result: Final = stored
        await publish_config_change_for_object_type("litellm_policytable")
        return result

    async def promote_version(
        self,
        policy_id: str,
        version_status: str,
        production_at: datetime | None,
        updated_at: datetime,
        updated_by: str | None,
    ) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.promote_version(
            policy_id,
            version_status,
            rust_database.utc(production_at) if production_at is not None else None,
            rust_database.utc(updated_at),
            updated_by,
        )
        result: Final = rust_database.decode(LiteLLM_PolicyTable, stored)
        await publish_config_change_for_object_type("litellm_policytable")
        return result

    async def insert_policy(self, values: Mapping[str, object]) -> "LiteLLM_PolicyTable":
        from prisma.models import LiteLLM_PolicyTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.insert_policy(
            encode_fields(
                values,
                (
                    "policy_id",
                    "policy_name",
                    "version_number",
                    "version_status",
                    "parent_version_id",
                    "is_latest",
                    "published_at",
                    "production_at",
                    "inherit",
                    "description",
                    "guardrails_add",
                    "guardrails_remove",
                    "condition",
                    "pipeline",
                    "created_at",
                    "created_by",
                    "updated_at",
                    "updated_by",
                ),
                ("condition", "pipeline"),
            )
        )
        result: Final = LiteLLM_PolicyTable.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_policytable")
        return result

    async def policy_versions(self, status: str | None, *, use_writer: bool = False) -> "Sequence[LiteLLM_PolicyTable]":
        from prisma.models import LiteLLM_PolicyTable

        stored: Final = await self._repository.policy_versions(
            status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_PolicyTable.model_validate_json(row) for row in stored]

    async def edit_policy(self, policy_id: str, changes: Mapping[str, object]) -> "LiteLLM_PolicyTable | None":
        from prisma.models import LiteLLM_PolicyTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.edit_policy(
            policy_id,
            encode_fields(
                changes,
                (
                    "policy_name",
                    "inherit",
                    "description",
                    "guardrails_add",
                    "guardrails_remove",
                    "condition",
                    "pipeline",
                    "updated_by",
                    "updated_at",
                ),
                ("condition", "pipeline"),
            ),
        )
        result: Final = rust_database.decode(LiteLLM_PolicyTable, stored)
        await publish_config_change_for_object_type("litellm_policytable")
        return result
