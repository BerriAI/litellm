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

        row: Final = await self._repository.record_by_id(id_value, use_writer=use_writer)
        return rust_database.decode(LiteLLM_CacheConfig, row)
