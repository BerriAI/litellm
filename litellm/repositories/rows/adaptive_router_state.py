from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAdaptiveRouterStateRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AdaptiveRouterState


class AdaptiveRouterStateRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAdaptiveRouterStateRepository, client)

    async def records_by_router_name(
        self, router_name: str, *, use_writer: bool = False
    ) -> Sequence["LiteLLM_AdaptiveRouterState"]:
        from prisma.models import LiteLLM_AdaptiveRouterState

        rows: Final = await self._repository.records_by_router_name(
            router_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_AdaptiveRouterState.model_validate_json(row) for row in rows]

    async def add_signals(
        self, router: str, request_type: str, model: str, alpha: float, beta: float, samples: int
    ) -> int:
        return await self._repository.add_signals((router, request_type, model), (alpha, beta, samples))
