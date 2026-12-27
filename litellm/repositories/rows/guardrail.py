from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustGuardrailRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_GuardrailsTable


class GuardrailRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustGuardrailRepository, client)

    async def record_by_guardrail_id(
        self, guardrail_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        row: Final = await self._repository.record_by_guardrail_id(
            guardrail_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_GuardrailsTable, row)

    async def record_by_guardrail_name(
        self, guardrail_name: str, *, use_writer: bool = False
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        row: Final = await self._repository.record_by_guardrail_name(
            guardrail_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_GuardrailsTable, row)

    async def records_by_status_by_created_at_desc(
        self, status: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records_by_status_by_created_at_desc(
            status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]

    async def records_by_guardrail_name_in_and_status(
        self, guardrail_name_in: Sequence[str], status: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_GuardrailsTable"]:
        from prisma.models import LiteLLM_GuardrailsTable

        rows: Final = await self._repository.records_by_guardrail_name_in_and_status(
            list(guardrail_name_in), status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in rows]

    async def delete_by_guardrail_id(self, guardrail_id: str) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.delete_by_guardrail_id(guardrail_id)
        result: Final = rust_database.decode(LiteLLM_GuardrailsTable, stored)
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def update_rows_litellm_params_by_guardrail_id_and_updated_at(
        self, guardrail_id: str, updated_at: datetime, litellm_params: str
    ) -> int:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.update_rows_litellm_params_by_guardrail_id_and_updated_at(
            guardrail_id, rust_database.utc(updated_at), litellm_params
        )
        result: Final = stored
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def first_record_by_guardrail_name_and_status(
        self, guardrail_name: str, status: str, *, use_writer: bool = False
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        stored: Final = await self._repository.first_record_by_guardrail_name_and_status(
            guardrail_name, status, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_GuardrailsTable, stored)

    async def insert_guardrail(self, values: Mapping[str, object]) -> "LiteLLM_GuardrailsTable":
        from prisma.models import LiteLLM_GuardrailsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.insert_guardrail(
            encode_fields(
                values,
                (
                    "guardrail_id",
                    "guardrail_name",
                    "activated_mounted_class",
                    "litellm_params",
                    "guardrail_info",
                    "team_id",
                    "created_at",
                    "updated_at",
                    "status",
                    "submitted_at",
                    "reviewed_at",
                ),
                ("litellm_params", "guardrail_info"),
            )
        )
        result: Final = LiteLLM_GuardrailsTable.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def review_submission(
        self, guardrail_id: str, changes: Mapping[str, object]
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.review_submission(
            guardrail_id, encode_fields(changes, ("status", "reviewed_at", "updated_at"))
        )
        result: Final = rust_database.decode(LiteLLM_GuardrailsTable, stored)
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def review_if_pending(
        self, guardrail_id: str, changes: Mapping[str, object], expected: datetime
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.review_if_pending(
            guardrail_id, encode_fields(changes, ("status", "reviewed_at", "updated_at")), rust_database.utc(expected)
        )
        result: Final = rust_database.decode(LiteLLM_GuardrailsTable, stored)
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def team_submissions(
        self, teams: Sequence[str] | None, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_GuardrailsTable]":
        from prisma.models import LiteLLM_GuardrailsTable

        stored: Final = await self._repository.team_submissions(
            list(teams) if teams is not None else None, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_GuardrailsTable.model_validate_json(row) for row in stored]

    async def save_if_older(
        self, guardrail_id: str, changes: Mapping[str, object], expected: datetime
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.save_if_older(
            guardrail_id,
            encode_fields(
                changes,
                (
                    "guardrail_name",
                    "activated_mounted_class",
                    "litellm_params",
                    "guardrail_info",
                    "team_id",
                    "updated_at",
                    "status",
                    "submitted_at",
                    "reviewed_at",
                ),
                ("litellm_params", "guardrail_info"),
            ),
            rust_database.utc(expected),
        )
        result: Final = rust_database.decode(LiteLLM_GuardrailsTable, stored)
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def save_if_current(
        self, guardrail_id: str, changes: Mapping[str, object], expected: datetime
    ) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.save_if_current(
            guardrail_id,
            encode_fields(
                changes,
                (
                    "guardrail_name",
                    "activated_mounted_class",
                    "litellm_params",
                    "guardrail_info",
                    "team_id",
                    "updated_at",
                    "status",
                    "submitted_at",
                    "reviewed_at",
                ),
                ("litellm_params", "guardrail_info"),
            ),
            rust_database.utc(expected),
        )
        result: Final = rust_database.decode(LiteLLM_GuardrailsTable, stored)
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result

    async def save_version(self, guardrail_id: str, changes: Mapping[str, object]) -> "LiteLLM_GuardrailsTable | None":
        from prisma.models import LiteLLM_GuardrailsTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.save_version(
            guardrail_id,
            encode_fields(
                changes,
                (
                    "guardrail_name",
                    "activated_mounted_class",
                    "litellm_params",
                    "guardrail_info",
                    "team_id",
                    "updated_at",
                    "status",
                    "submitted_at",
                    "reviewed_at",
                ),
                ("litellm_params", "guardrail_info"),
            ),
        )
        result: Final = rust_database.decode(LiteLLM_GuardrailsTable, stored)
        await publish_config_change_for_object_type("litellm_guardrailstable")
        return result
