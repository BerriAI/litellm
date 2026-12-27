from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustProxyModelRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ProxyModelTable


class ProxyModelRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustProxyModelRepository, client)

    async def record_by_model_id(
        self, model_id: str, *, prefer_writer: bool = False, use_writer: bool = False
    ) -> "LiteLLM_ProxyModelTable | None":
        from prisma.models import LiteLLM_ProxyModelTable

        row: Final = await self._repository.record_by_model_id(
            model_id, prefer_writer=prefer_writer, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_ProxyModelTable, row)

    async def records_by_model_name_in(
        self, model_name_in: Sequence[str], *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await self._repository.records_by_model_name_in(
            list(model_name_in), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def records_by_model_id_in(
        self, model_id_in: Sequence[str], *, prefer_writer: bool = False, use_writer: bool = False
    ) -> Sequence["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await self._repository.records_by_model_id_in(
            list(model_id_in), prefer_writer=prefer_writer, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def records_by_model_id_not(
        self, model_id_not: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await self._repository.records_by_model_id_not(
            model_id_not, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def records_by_model_name(
        self, model_name: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await self._repository.records_by_model_name(
            model_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def delete_by_model_id(self, model_id: str) -> "LiteLLM_ProxyModelTable | None":
        from prisma.models import LiteLLM_ProxyModelTable

        from litellm.proxy.common_utils.config_sync_pubsub import (
            publish_config_change_for_object_type,
            written_model_ids,
        )

        stored: Final = await self._repository.delete_by_model_id(model_id)
        result: Final = rust_database.decode(LiteLLM_ProxyModelTable, stored)
        await publish_config_change_for_object_type(
            "litellm_proxymodeltable", written_model_ids("litellm_proxymodeltable", "delete", result)
        )
        return result

    async def backing_deployments(self, model_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.backing_deployments(model_name)
        return rust_database.raw_rows(stored)

    async def extend_model_allowlists(self, previous: str, replacement: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.extend_model_allowlists(previous, replacement)
        return rust_database.raw_rows(stored)

    async def replace_model_allowlists(self, previous: str, replacement: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.replace_model_allowlists(previous, replacement)
        return rust_database.raw_rows(stored)

    async def change_parameters(self, model_id: str, changes: Mapping[str, object]) -> "LiteLLM_ProxyModelTable | None":
        from prisma.models import LiteLLM_ProxyModelTable

        stored: Final = await self._repository.change_parameters(
            model_id, encode_fields(changes, ("litellm_params",), ("litellm_params",))
        )
        return rust_database.decode(LiteLLM_ProxyModelTable, stored)

    async def lock_tag_models(self, model_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_tag_models(list(model_ids))
        return rust_database.raw_rows(stored)

    async def try_lock_access_group(self, access_group: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.try_lock_access_group(access_group)
        return rust_database.raw_rows(stored)

    async def try_lock_access_group_models(self, model_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.try_lock_access_group_models(list(model_ids))
        return rust_database.raw_rows(stored)

    async def apply_access_group_changes(self, changes: str) -> int:
        return await self._repository.apply_access_group_changes(changes)

    async def insert_deployment(self, values: Mapping[str, object]) -> "LiteLLM_ProxyModelTable":
        from prisma.models import LiteLLM_ProxyModelTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.insert_deployment(
            encode_fields(
                values,
                ("model_name", "litellm_params", "created_by", "updated_by", "blocked", "model_id", "model_info"),
                ("litellm_params", "model_info"),
            )
        )
        result: Final = LiteLLM_ProxyModelTable.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_proxymodeltable")
        return result

    async def change_deployment(self, model_id: str, changes: Mapping[str, object]) -> "LiteLLM_ProxyModelTable | None":
        from prisma.models import LiteLLM_ProxyModelTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.change_deployment(
            model_id,
            encode_fields(
                changes,
                ("model_name", "litellm_params", "updated_by", "blocked", "model_info"),
                ("litellm_params", "model_info"),
            ),
        )
        result: Final = rust_database.decode(LiteLLM_ProxyModelTable, stored)
        await publish_config_change_for_object_type("litellm_proxymodeltable")
        return result
