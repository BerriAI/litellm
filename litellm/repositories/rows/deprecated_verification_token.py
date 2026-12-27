from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDeprecatedVerificationTokenRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DeprecatedVerificationToken


class DeprecatedVerificationTokenRowsRepository:
    async def record_by_token(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeprecatedVerificationToken | None":
        from prisma.models import LiteLLM_DeprecatedVerificationToken

        row: Final = await rust_database.required_repository(RustDeprecatedVerificationTokenRepository).record_by_token(
            token, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_DeprecatedVerificationToken, row)
