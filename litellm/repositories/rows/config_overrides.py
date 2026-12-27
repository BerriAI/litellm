from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustConfigOverridesRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ConfigOverrides


class ConfigOverridesRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustConfigOverridesRepository, client)

    async def record_by_config_type(
        self, config_type: str, *, use_writer: bool = False
    ) -> "LiteLLM_ConfigOverrides | None":
        from prisma.models import LiteLLM_ConfigOverrides

        row: Final = await self._repository.record_by_config_type(config_type, use_writer=use_writer)
        return rust_database.decode(LiteLLM_ConfigOverrides, row)
