from collections.abc import Mapping, Sequence
from typing import Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAgentRevisionRepository


class AgentRevisionRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustAgentRevisionRepository, client)

    async def open_team_agent_ids(
        self, agent_ids: Sequence[str], team_ids: Sequence[str], user_id: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.open_team_agent_ids(list(agent_ids), list(team_ids), user_id)
        return rust_database.raw_rows(stored)
