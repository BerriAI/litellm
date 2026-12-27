from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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

    async def insert_request_if_new(self, values: Mapping[str, object]) -> "LiteLLM_UserNotifications | None":
        from prisma.models import LiteLLM_UserNotifications

        stored: Final = await self._repository.insert_request_if_new(
            encode_fields(values, ("request_id", "user_id", "models", "justification", "status"))
        )
        return rust_database.decode(LiteLLM_UserNotifications, stored)

    async def record_by_request_id(
        self, request_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserNotifications | None":
        from prisma.models import LiteLLM_UserNotifications

        stored: Final = await self._repository.record_by_request_id(
            request_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(LiteLLM_UserNotifications, stored)
