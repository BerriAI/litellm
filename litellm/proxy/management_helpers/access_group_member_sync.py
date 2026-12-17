"""
Drop a deleted agent or MCP server from every unified access group that lists it.

The groups store these ids in plain arrays with no foreign key, so a delete that leaves
them alone keeps granting the id to whatever is created with it next.
"""

import json
from collections.abc import Sequence
from typing import Final

from pydantic import ConfigDict

from litellm.proxy._types import SpecialMCPServerNames
from litellm.proxy.management_helpers.access_group_model_sync import RawExecutor
from litellm.types.llms.base import LiteLLMBaseModel


class _TouchedGroupRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    access_group_id: str


# Same group lock order as access_group_team_sync.
_REMOVE_AGENT_ID_SQL: Final = (
    'WITH locked AS (SELECT "access_group_id" FROM "LiteLLM_AccessGroupTable" WHERE $1 = ANY("access_agent_ids") '
    'ORDER BY "access_group_id" COLLATE "C" FOR UPDATE) '
    'UPDATE "LiteLLM_AccessGroupTable" SET "access_agent_ids" = array_remove("access_agent_ids", $1) '
    'WHERE $1 = ANY("access_agent_ids") AND "access_group_id" IN (SELECT "access_group_id" FROM locked) '
    'RETURNING "access_group_id"'
)

_GONE_MCP_IDENTIFIERS: Final = "ARRAY(SELECT jsonb_array_elements_text($1::jsonb))"

_LISTS_MCP_SERVER: Final = (
    f'("access_mcp_server_ids" && {_GONE_MCP_IDENTIFIERS} OR '
    f"(jsonb_typeof(\"mcp_tool_permissions\") = 'object' "
    f'AND jsonb_exists_any("mcp_tool_permissions", {_GONE_MCP_IDENTIFIERS})))'
)

_SURVIVING_MCP_SERVERS: Final = (
    'ARRAY(SELECT listed FROM unnest("access_mcp_server_ids") WITH ORDINALITY AS entry(listed, position) '
    f"WHERE listed <> ALL({_GONE_MCP_IDENTIFIERS}) ORDER BY position)"
)

# A team reads a group with no servers as "this group does not restrict MCP", so a group that loses
# its last server keeps the zero-server marker and the team stays scoped to nothing.
_SERVERS_WITHOUT_DELETED: Final = (
    f'CASE WHEN "access_mcp_server_ids" && {_GONE_MCP_IDENTIFIERS} AND cardinality({_SURVIVING_MCP_SERVERS}) = 0 '
    f"THEN ARRAY['{SpecialMCPServerNames.no_mcp_servers.value}']::text[] "
    f"ELSE {_SURVIVING_MCP_SERVERS} END"
)

# One statement for every identifier, so the groups are locked once and in the shared order.
_REMOVE_MCP_SERVER_SQL: Final = (
    f'WITH locked AS (SELECT "access_group_id" FROM "LiteLLM_AccessGroupTable" WHERE {_LISTS_MCP_SERVER} '
    'ORDER BY "access_group_id" COLLATE "C" FOR UPDATE) '
    'UPDATE "LiteLLM_AccessGroupTable" SET "access_mcp_server_ids" = '
    f"{_SERVERS_WITHOUT_DELETED}, "
    '"mcp_tool_permissions" = CASE WHEN jsonb_typeof("mcp_tool_permissions") = \'object\' '
    f'THEN "mcp_tool_permissions" - {_GONE_MCP_IDENTIFIERS} ELSE "mcp_tool_permissions" END '
    f'WHERE {_LISTS_MCP_SERVER} AND "access_group_id" IN (SELECT "access_group_id" FROM locked) '
    'RETURNING "access_group_id"'
)


async def _touched_group_ids(executor: RawExecutor, sql: str, member_id: str) -> tuple[str, ...]:
    touched_rows: Final = await executor.query_raw(sql, member_id)
    return tuple(_TouchedGroupRow.model_validate(row).access_group_id for row in touched_rows)


async def drop_agent_from_access_groups(executor: RawExecutor, agent_id: str) -> tuple[str, ...]:
    """Runs on the caller's transaction and returns the groups whose caches the caller evicts after commit."""
    return await _touched_group_ids(executor, _REMOVE_AGENT_ID_SQL, agent_id)


async def drop_mcp_server_from_access_groups(executor: RawExecutor, identifiers: Sequence[str]) -> tuple[str, ...]:
    """Runs on the caller's transaction and returns the groups whose caches the caller evicts after commit."""
    if not identifiers:
        return ()
    return await _touched_group_ids(executor, _REMOVE_MCP_SERVER_SQL, json.dumps(tuple(identifiers)))
