from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def bind_agent_identity(self, insert_values: Mapping[str, object], changes: Mapping[str, object]) -> int:
        return await self._repository.bind_agent_identity(
            encode_fields(
                insert_values,
                (
                    "agent_id",
                    "active",
                    "provider",
                    "issuer",
                    "tenant_id",
                    "client_id",
                    "service_principal_id",
                    "workload_principal_id",
                    "required_roles",
                    "required_scopes",
                    "revision",
                    "last_authenticated_at",
                ),
            ),
            encode_fields(
                changes,
                (
                    "active",
                    "provider",
                    "issuer",
                    "tenant_id",
                    "client_id",
                    "service_principal_id",
                    "workload_principal_id",
                    "required_roles",
                    "required_scopes",
                    "revision",
                    "last_authenticated_at",
                ),
            ),
        )

    async def deactivate_binding(self, agent_id: str, changes: Mapping[str, object]) -> int:
        return await self._repository.deactivate_binding(
            agent_id, encode_fields(changes, ("active", "revision", "last_authenticated_at"))
        )
