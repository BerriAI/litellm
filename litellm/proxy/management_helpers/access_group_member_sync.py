"""
Drop a deleted agent or MCP server from every unified access group that lists it.

The groups store these ids in plain arrays with no foreign key, so a delete that leaves
them alone keeps granting the id to whatever is created with it next.
"""

from collections.abc import Sequence
from typing import Final

from pydantic import ConfigDict

from litellm.proxy._types import SpecialMCPServerNames
from litellm.repositories import rows as database_rows
from litellm.types.llms.base import LiteLLMBaseModel


class _TouchedGroupRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    access_group_id: str


async def drop_agent_from_access_groups(executor: object, agent_id: str) -> tuple[str, ...]:
    touched: Final = await database_rows.AccessGroupRowsRepository(executor).drop_agent(agent_id)
    return tuple(_TouchedGroupRow.model_validate(row).access_group_id for row in touched)


async def drop_mcp_server_from_access_groups(executor: object, identifiers: Sequence[str]) -> tuple[str, ...]:
    """Runs on the caller's transaction and returns the groups whose caches the caller evicts after commit."""
    if not identifiers:
        return ()
    return tuple(
        await database_rows.AccessGroupRowsRepository(executor).drop_mcp_server(
            identifiers, SpecialMCPServerNames.no_mcp_servers.value
        )
    )
