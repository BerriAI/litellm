from collections.abc import Mapping
from typing import Final
from unittest.mock import MagicMock

import pytest
from prisma.models import LiteLLM_AgentsTable


@pytest.fixture
def registry_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.agent_endpoints.managed_identity import ManagedWriteFields

    async def save(
        client: MagicMock,
        agent_id: str | None,
        data: Mapping[str, object],
        permission: agent_registry.AgentPermissionWrite | None,
        managed: ManagedWriteFields,
    ) -> LiteLLM_AgentsTable:
        table: Final = client.db.litellm_agentstable
        grants: Final = (
            {}
            if permission is None
            else {"object_permission": {"create" if permission.create else "update": permission.values}}
        )
        fields: Final = {**data, **grants, **managed}
        include: Final = {"object_permission": True, "identity": True}
        result: Final = (
            await table.create(data=fields, include=include)
            if agent_id is None
            else await table.update(where={"agent_id": agent_id}, data=fields, include=include)
        )
        if result is None:
            raise ValueError(f"Agent not found, passed agent_id={agent_id}")
        return result

    monkeypatch.setattr(agent_registry, "save_agent_record", save)
