from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSsoIdentityAssertionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SSOIdentityAssertion


class SsoIdentityAssertionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSsoIdentityAssertionRepository, client)

    async def record_by_user_id(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_SSOIdentityAssertion | None":
        from prisma.models import LiteLLM_SSOIdentityAssertion

        row: Final = await self._repository.record_by_user_id(
            user_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_SSOIdentityAssertion, row)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_SSOIdentityAssertion"]:
        from prisma.models import LiteLLM_SSOIdentityAssertion

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_SSOIdentityAssertion.model_validate_json(row) for row in rows]

    async def upsert_user_id_and_assertion_b64(
        self, user_id: str, assertion_b64: str
    ) -> "LiteLLM_SSOIdentityAssertion":
        from prisma.models import LiteLLM_SSOIdentityAssertion

        stored: Final = await self._repository.upsert_user_id_and_assertion_b64(user_id, assertion_b64)
        return LiteLLM_SSOIdentityAssertion.model_validate_json(stored)

    async def update_assertion_b64_by_user_id(
        self, user_id: str, assertion_b64: str
    ) -> "LiteLLM_SSOIdentityAssertion | None":
        from prisma.models import LiteLLM_SSOIdentityAssertion

        stored: Final = await self._repository.update_assertion_b64_by_user_id(user_id, assertion_b64)
        return rust_database.decode(LiteLLM_SSOIdentityAssertion, stored)
