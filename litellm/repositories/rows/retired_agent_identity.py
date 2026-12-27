from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustRetiredAgentIdentityRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_RetiredAgentIdentity


class RetiredAgentIdentityRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustRetiredAgentIdentityRepository, client)

    async def record_by_provider_and_tenant_id_and_client_id(
        self, provider: str, tenant_id: str, client_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_RetiredAgentIdentity | None":
        from prisma.models import LiteLLM_RetiredAgentIdentity

        stored: Final = await self._repository.record_by_provider_and_tenant_id_and_client_id(
            provider, tenant_id, client_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_RetiredAgentIdentity, stored)

    async def remember_agent_identity(self, values: Mapping[str, object]) -> int:
        return await self._repository.remember_agent_identity(
            encode_fields(values, ("agent_id", "provider", "issuer", "client_id", "tenant_id"))
        )
