"""
Repository for the auto-router per-session rollup (LiteLLM_AutoRouterSession).
"""

from typing import TYPE_CHECKING, Final

from litellm.models.autorouter_session import LiteLLM_AutoRouterSession
from litellm.repositories.base_repository import BaseRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.rows.auto_router_session import AutoRouterSessionRowsRepository
from litellm.repositories.table_repositories import PrismaTableRepository

if TYPE_CHECKING:
    from prisma import models as prisma_models


class _AutoRouterSessionTable(PrismaTableRepository["prisma_models.LiteLLM_AutoRouterSession"]):
    table_name = "litellm_autoroutersession"


class AutoRouterSessionRepository(BaseRepository[LiteLLM_AutoRouterSession]):
    @property
    def table(self) -> TableActions["prisma_models.LiteLLM_AutoRouterSession"]:
        return _AutoRouterSessionTable(self._prisma_client).table

    @property
    def model_class(self) -> type[LiteLLM_AutoRouterSession]:
        return LiteLLM_AutoRouterSession

    async def find_latest_for_key(self, api_key: str, session_id: str) -> LiteLLM_AutoRouterSession | None:
        """The session's most recently active router row under exactly this key hash, or None.

        The key is the row's own partition, not a filter over a wider read: the spend writer keyed the
        row under the caller's api_key, so a key can only ever see what it wrote itself.
        """
        record: Final = (
            await AutoRouterSessionRowsRepository().first_record_by_api_key_and_session_id_by_last_turn_at_desc(
                api_key, session_id
            )
        )
        return self._to_model(record)
