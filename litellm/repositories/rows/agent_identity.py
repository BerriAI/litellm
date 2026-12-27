from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAgentIdentityRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AgentIdentity


class AgentIdentityRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAgentIdentityRepository, client)

    async def record_by_provider_and_tenant_id_and_client_id(
        self, provider: str, tenant_id: str, client_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AgentIdentity | None":
        from prisma.models import LiteLLM_AgentIdentity

        stored: Final = await self._repository.record_by_provider_and_tenant_id_and_client_id(
            provider, tenant_id, client_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AgentIdentity, stored)

    async def record_by_provider_and_tenant_id_and_workload_principal_id(
        self, provider: str, tenant_id: str, workload_principal_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_AgentIdentity | None":
        from prisma.models import LiteLLM_AgentIdentity

        stored: Final = await self._repository.record_by_provider_and_tenant_id_and_workload_principal_id(
            provider, tenant_id, workload_principal_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_AgentIdentity, stored)
