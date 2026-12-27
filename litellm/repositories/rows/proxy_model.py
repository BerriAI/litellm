from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustProxyModelRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ProxyModelTable


class ProxyModelRowsRepository:
    def __init__(self, client: object) -> None:
        self._publish: Final = not isinstance(client, rust_database.QueryTransaction)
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
        if self._publish:
            await publish_config_change_for_object_type("litellm_proxymodeltable")
        return result

    async def change_deployment(self, model_id: str, changes: Mapping[str, object]) -> "LiteLLM_ProxyModelTable | None":
        from prisma.models import LiteLLM_ProxyModelTable

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.change_deployment(
            model_id,
            encode_fields(
                changes,
                ("model_name", "litellm_params", "updated_by", "blocked", "model_info", "updated_at"),
                ("litellm_params", "model_info"),
            ),
        )
        result: Final = rust_database.decode(LiteLLM_ProxyModelTable, stored)
        if self._publish:
            await publish_config_change_for_object_type("litellm_proxymodeltable")
        return result

    async def lock_capability(self, key: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_capability(key)
        return rust_database.raw_rows(stored)

    async def lock_model(self, model_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_model(model_id)
        return rust_database.raw_rows(stored)

    async def routers_claiming_capability(
        self,
        except_id: str,
        capability: str,
        built_in_tiers: Sequence[str],
        llm_types: Sequence[str],
        operator_fields: Sequence[str],
        default_instructions: str,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.routers_claiming_capability(
            except_id,
            capability,
            (list(built_in_tiers), list(llm_types)),
            (list(operator_fields), default_instructions),
        )
        return rust_database.raw_rows(stored)

    async def team_deployments(self, prefix: str, *, use_writer: bool = False) -> "Sequence[LiteLLM_ProxyModelTable]":
        from prisma.models import LiteLLM_ProxyModelTable

        stored: Final = await self._repository.team_deployments(
            prefix, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in stored]

    async def strategy_router_identities(self, model_name: str | None, model_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.strategy_router_identities(model_name, model_id)
        return rust_database.raw_rows(stored)

    async def delete_team_deployments(self, model_ids: Sequence[str]) -> int:
        return await self._repository.delete_team_deployments(list(model_ids))

    async def count_searched_models(
        self,
        search: str,
        model_name: str | None,
        blocked: bool | None,
        router_ids: Sequence[str],
        *,
        use_writer: bool = False,
    ) -> int:
        return await self._repository.count_searched_models(
            search, model_name, blocked, list(router_ids), use_writer=rust_database.read_from_writer(use_writer)
        )

    async def searched_models(
        self,
        search: str,
        model_name: str | None,
        blocked: bool | None,
        router_ids: Sequence[str],
        take: int,
        *,
        use_writer: bool = False,
    ) -> "Sequence[LiteLLM_ProxyModelTable]":
        from prisma.models import LiteLLM_ProxyModelTable

        stored: Final = await self._repository.searched_models(
            (search, model_name, blocked), list(router_ids), take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in stored]
