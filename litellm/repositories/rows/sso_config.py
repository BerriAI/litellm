from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSsoConfigRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SSOConfig


class SsoConfigRowsRepository:
    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_SSOConfig | None":
        from prisma.models import LiteLLM_SSOConfig

        row: Final = await rust_database.required_repository(RustSsoConfigRepository).record_by_id(
            id_value, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_SSOConfig, row)
