from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustUserNotificationsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_UserNotifications


class UserNotificationsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustUserNotificationsRepository, client)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_UserNotifications"]:
        from prisma.models import LiteLLM_UserNotifications

        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [LiteLLM_UserNotifications.model_validate_json(row) for row in rows]
