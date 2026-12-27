from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAdaptiveRouterStateRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AdaptiveRouterState


class AdaptiveRouterStateRowsRepository:
    async def records_by_router_name(
        self, router_name: str, *, use_writer: bool = False
    ) -> list["LiteLLM_AdaptiveRouterState"]:
        from prisma.models import LiteLLM_AdaptiveRouterState

        rows: Final = await rust_database.required_repository(RustAdaptiveRouterStateRepository).records_by_router_name(
            router_name, use_writer=use_writer
        )
        return [LiteLLM_AdaptiveRouterState.model_validate_json(row) for row in rows]
