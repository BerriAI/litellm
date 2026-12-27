from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSsoConfigRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SSOConfig


class SsoConfigRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSsoConfigRepository, client)

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_SSOConfig | None":
        from prisma.models import LiteLLM_SSOConfig

        row: Final = await self._repository.record_by_id(id_value, use_writer=use_writer)
        return rust_database.decode(LiteLLM_SSOConfig, row)
