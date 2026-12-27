from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustUserNotificationsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_UserNotifications


class UserNotificationsRowsRepository:
    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_UserNotifications"]:
        from prisma.models import LiteLLM_UserNotifications

        rows: Final = await rust_database.required_repository(RustUserNotificationsRepository).records(
            use_writer=use_writer
        )
        return [LiteLLM_UserNotifications.model_validate_json(row) for row in rows]
