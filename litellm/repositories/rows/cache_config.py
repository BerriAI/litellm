from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustCacheConfigRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_CacheConfig


class CacheConfigRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustCacheConfigRepository, client)

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_CacheConfig | None":
        from prisma.models import LiteLLM_CacheConfig

        row: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_CacheConfig, row)

    async def upsert_id_and_cache_settings_with_replacement(
        self, id_value: str, cache_settings: str, new_cache_settings: str
    ) -> "LiteLLM_CacheConfig":
        from prisma.models import LiteLLM_CacheConfig

        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.upsert_id_and_cache_settings_with_replacement(
            id_value, cache_settings, new_cache_settings
        )
        result: Final = LiteLLM_CacheConfig.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_cacheconfig")
        return result
