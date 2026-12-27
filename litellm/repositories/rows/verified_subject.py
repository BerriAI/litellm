from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustVerifiedSubjectRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_VerifiedSubject


class VerifiedSubjectRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustVerifiedSubjectRepository, client)

    async def record_by_issuer_and_tenant_id_and_oid(
        self, issuer: str, tenant_id: str, oid: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerifiedSubject | None":
        from prisma.models import LiteLLM_VerifiedSubject

        stored: Final = await self._repository.record_by_issuer_and_tenant_id_and_oid(
            issuer, tenant_id, oid, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_VerifiedSubject, stored)

    async def enroll_interactive_human(self, values: Mapping[str, object]) -> "LiteLLM_VerifiedSubject | None":
        from prisma.models import LiteLLM_VerifiedSubject

        stored: Final = await self._repository.enroll_interactive_human(
            encode_fields(values, ("issuer", "tenant_id", "oid", "user_id", "verified_via"))
        )
        return rust_database.decode(LiteLLM_VerifiedSubject, stored)
