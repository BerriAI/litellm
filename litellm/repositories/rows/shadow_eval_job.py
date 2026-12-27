from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.rust_database import utc
from litellm.rust_bridge._rust import RustShadowEvalJobRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ShadowEvalJob


class ShadowEvalJobRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustShadowEvalJobRepository, client)

    async def records_by_stopped_at_null_and_ends_at_gt(
        self, ends_at_gt: datetime, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ShadowEvalJob"]:
        from prisma.models import LiteLLM_ShadowEvalJob

        rows: Final = await self._repository.records_by_stopped_at_null_and_ends_at_gt(
            utc(ends_at_gt), use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ShadowEvalJob.model_validate_json(row) for row in rows]

    async def records_by_group_id(
        self, group_id: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_ShadowEvalJob"]:
        from prisma.models import LiteLLM_ShadowEvalJob

        rows: Final = await self._repository.records_by_group_id(
            group_id, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ShadowEvalJob.model_validate_json(row) for row in rows]
