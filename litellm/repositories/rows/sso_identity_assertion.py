from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSsoIdentityAssertionRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_SSOIdentityAssertion


class SsoIdentityAssertionRowsRepository:
    async def record_by_user_id(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_SSOIdentityAssertion | None":
        from prisma.models import LiteLLM_SSOIdentityAssertion

        row: Final = await rust_database.required_repository(RustSsoIdentityAssertionRepository).record_by_user_id(
            user_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_SSOIdentityAssertion, row)

    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_SSOIdentityAssertion"]:
        from prisma.models import LiteLLM_SSOIdentityAssertion

        rows: Final = await rust_database.required_repository(RustSsoIdentityAssertionRepository).records(
            use_writer=use_writer
        )
        return [LiteLLM_SSOIdentityAssertion.model_validate_json(row) for row in rows]
