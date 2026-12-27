from collections.abc import Mapping, Sequence
from datetime import datetime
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

    async def append_agent_version(
        self,
        revision_id: str,
        agent_id: str,
        kind: str,
        made_from: int | None,
        version: int,
        actor: str,
        saved_at: str | None,
        decision_by: str,
        config: str | None,
        restored_from: int | None,
    ) -> int:
        return await self._repository.append_agent_version(
            (revision_id, agent_id, kind), (made_from, version), (actor, saved_at, decision_by), (config, restored_from)
        )

    async def version_config(self, agent_id: str, version: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.version_config(agent_id, version)
        return rust_database.raw_rows(stored)

    async def deploy_proposal(self, proposal_id: str, version: int, actor: str, note: str | None) -> int:
        return await self._repository.deploy_proposal(proposal_id, version, actor, note)

    async def close_proposal(
        self, proposal_id: str, actor: str, status: str, note: str | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.close_proposal(proposal_id, actor, status, note)
        return rust_database.raw_rows(stored)

    async def get_own_change(self, change_id: str, actor: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.get_own_change(change_id, actor)
        return rust_database.raw_rows(stored)

    async def get_admin_change(self, change_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.get_admin_change(change_id)
        return rust_database.raw_rows(stored)

    async def lock_own_change(self, change_id: str, actor: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_own_change(change_id, actor)
        return rust_database.raw_rows(stored)

    async def lock_admin_change(self, change_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_admin_change(change_id)
        return rust_database.raw_rows(stored)

    async def change_at_version(self, agent_id: str, version: int) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.change_at_version(agent_id, version)
        return rust_database.raw_rows(stored)

    async def propose_change(
        self,
        change_id: str,
        agent_id: str,
        kind: str,
        made_from: int | None,
        team_id: str,
        team_created_at: str,
        actor: str,
        config: str,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.propose_change(
            (change_id, agent_id), (kind, made_from), (team_id, team_created_at), actor, config
        )
        return rust_database.raw_rows(stored)

    async def change_versions(self, agent_id: str, before: int | None) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.change_versions(agent_id, before)
        return rust_database.raw_rows(stored)

    async def recent_changes(
        self,
        kinds: Sequence[str],
        status: str | None,
        agent_id: str | None,
        before: datetime | None,
        change_id: str | None,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.recent_changes(
            list(kinds), status, agent_id, rust_database.utc(before) if before is not None else None, change_id
        )
        return rust_database.raw_rows(stored)

    async def own_change_versions(
        self, agent_id: str, actor: str, before: int | None
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.own_change_versions(agent_id, actor, before)
        return rust_database.raw_rows(stored)

    async def own_recent_changes(
        self,
        kinds: Sequence[str],
        actor: str,
        status: str | None,
        agent_id: str | None,
        before: datetime | None,
        change_id: str | None,
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.own_recent_changes(
            list(kinds),
            actor,
            (status, agent_id),
            (rust_database.utc(before) if before is not None else None, change_id),
        )
        return rust_database.raw_rows(stored)

    async def readable_history_fields(self) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.readable_history_fields()
        return rust_database.raw_rows(stored)

    async def history_page(self, after: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.history_page(after)
        return rust_database.raw_rows(stored)

    async def replace_history_config(self, replacement: str, record_id: str, original: str) -> int:
        return await self._repository.replace_history_config(replacement, record_id, original)
