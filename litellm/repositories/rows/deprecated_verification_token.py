from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDeprecatedVerificationTokenRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DeprecatedVerificationToken


class DeprecatedVerificationTokenRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustDeprecatedVerificationTokenRepository, client)

    async def record_by_token(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_DeprecatedVerificationToken | None":
        from prisma.models import LiteLLM_DeprecatedVerificationToken

        row: Final = await self._repository.record_by_token(
            token, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_DeprecatedVerificationToken, row)

    async def delete_rows_by_revoke_at_lt(self, revoke_at_lt: datetime) -> int:
        return await self._repository.delete_rows_by_revoke_at_lt(rust_database.utc_instant(revoke_at_lt))

    async def save_grace_period(self, old_token: str, new_token: str, revoke_at: datetime) -> int:
        return await self._repository.save_grace_period(old_token, new_token, rust_database.utc(revoke_at))
