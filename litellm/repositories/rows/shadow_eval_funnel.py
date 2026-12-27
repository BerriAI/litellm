from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustShadowEvalFunnelRepository


class ShadowEvalFunnelRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustShadowEvalFunnelRepository, client)

    async def add_funnel_events(
        self, job_id: str, not_sampled: int, same_model: int, unjudgeable: int, shed: int, withheld: int
    ) -> int:
        return await self._repository.add_funnel_events(job_id, (not_sampled, same_model, unjudgeable, shed, withheld))
