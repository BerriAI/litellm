"""Deterministic checks of the tool surface an agent gets through LiteLLM, compared with direct connections."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from mcp import ClientSession, types
from mcp_usability.catalogs import SERVERS, SERVERS_BY_NAME
from mcp_usability.connections import ClientTool, Connection

from litellm.litellm_core_utils.token_counter import token_counter
from litellm.litellm_core_utils.tool_fields import OPENAI_MAX_TOOL_NAME_LENGTH

READABLE_NAME_LENGTH: Final = 32
WRAPPER_KEYS: Final = frozenset({"pathParameters", "queryParameters", "body", "params", "arguments", "requestBody"})


@dataclass(frozen=True)
class NameStats:
    tools: int
    truncated: int
    repeated_product: int
    stem_collisions: int
    mean_length: float
    score: float


@dataclass(frozen=True)
class SurfaceReport:
    largest_catalog: int
    catalog_tokens: int
    names: NameStats
    metadata_fidelity: dict[str, float]
    focused_endpoint: float
    flat_schemas: float

    @property
    def metadata_score(self) -> float:
        return sum(self.metadata_fidelity.values()) / len(self.metadata_fidelity)

    @property
    def score(self) -> float:
        return (
            0.4 * self.names.score + 0.4 * self.metadata_score + 0.1 * self.focused_endpoint + 0.1 * self.flat_schemas
        )


def anthropic_tool(tool: ClientTool) -> dict[str, object]:
    return {
        "name": tool.visible_name,
        "description": tool.tool.description or "",
        "input_schema": tool.tool.input_schema,
    }


def catalog_tokens(tools: Sequence[ClientTool]) -> int:
    return token_counter(text=json.dumps([anthropic_tool(tool) for tool in tools]))


def _product_tokens(server: str) -> tuple[str, ...]:
    return tuple(part for part in server.split("_") if len(part) > 3)


def _repeats_product(tool: ClientTool) -> bool:
    if tool.upstream is None:
        return False
    name: Final = tool.visible_name.lower()
    return any(name.count(token) > 1 for token in _product_tokens(tool.upstream[0]))


def _length_quality(name: str) -> float:
    return min(
        1.0, max(0.0, (OPENAI_MAX_TOOL_NAME_LENGTH - len(name)) / (OPENAI_MAX_TOOL_NAME_LENGTH - READABLE_NAME_LENGTH))
    )


def _name_quality(tool: ClientTool) -> float:
    return (float(not tool.truncated) + float(not _repeats_product(tool)) + _length_quality(tool.visible_name)) / 3


def name_stats(tools: Sequence[ClientTool]) -> NameStats:
    truncated: Final = [tool for tool in tools if tool.truncated]
    stems: Final = Counter(tool.visible_name[:55] for tool in truncated)
    repeated: Final = [tool for tool in tools if _repeats_product(tool)]
    return NameStats(
        tools=len(tools),
        truncated=len(truncated),
        repeated_product=len(repeated),
        stem_collisions=sum(count for count in stems.values() if count > 1),
        mean_length=sum(len(tool.visible_name) for tool in tools) / max(len(tools), 1),
        score=sum(_name_quality(tool) for tool in tools) / max(len(tools), 1),
    )


def flat_schema_share(tools: Sequence[ClientTool]) -> float:
    def is_flat(tool: ClientTool) -> bool:
        properties = tool.tool.input_schema.get("properties") or {}
        return not WRAPPER_KEYS.intersection(properties) if isinstance(properties, dict) else False

    return sum(1 for tool in tools if is_flat(tool)) / max(len(tools), 1)


def _fields_match(gateway: types.Tool, upstream: types.Tool, field: str) -> bool:
    return getattr(gateway, field) == getattr(upstream, field)


def _upstream_tools(direct: Sequence[Connection]) -> dict[tuple[str, str], types.Tool]:
    return {(connection.name, tool.mcp_name): tool.tool for connection in direct for tool in connection.tools}


async def _call_text(session: ClientSession, name: str, arguments: dict[str, object]) -> types.CallToolResult:
    return await session.call_tool(name, arguments)


def _visible(gateway: Connection, server: str, tool: str) -> str | None:
    return next(
        (
            item.mcp_name
            for item in gateway.tools
            if item.upstream is not None and item.upstream[0] == server and item.upstream[1].name == tool
        ),
        None,
    )


async def metadata_fidelity(gateway: Connection, direct: Sequence[Connection]) -> dict[str, float]:
    upstream: Final = _upstream_tools(direct)
    mapped: Final = [
        (tool.tool, upstream[(tool.upstream[0], tool.upstream[1].name)])
        for tool in gateway.tools
        if tool.upstream is not None and (tool.upstream[0], tool.upstream[1].name) in upstream
    ]
    total: Final = max(len(upstream), 1)

    def share(field: str) -> float:
        return sum(1 for ours, theirs in mapped if _fields_match(ours, theirs, field)) / total

    instructions: Final = gateway.instructions or ""
    gate_name: Final = _visible(gateway, "statsig", "Get_Gate_Details_by_ID")
    structured = 0.0
    error_detail = 0.0
    if gate_name is not None:
        ok = await _call_text(gateway.session, gate_name, {"pathParameters": {"id": "checkout_v2"}})
        structured = 1.0 if isinstance(ok.structured_content, dict) and ok.structured_content.get("rules") else 0.0
        bad = await _call_text(gateway.session, gate_name, {"id": "checkout_v2"})
        bad_text = " ".join(block.text for block in bad.content if isinstance(block, types.TextContent))
        error_detail = 1.0 if bad.is_error and "pathParameters" in bad_text else 0.0
    return {
        "tools_listed": len(mapped) / total,
        "descriptions": share("description"),
        "input_schemas": share("input_schema"),
        "annotations": share("annotations"),
        "output_schemas": share("output_schema"),
        "server_instructions": sum(1 for server in SERVERS if server.instructions in instructions) / len(SERVERS),
        "structured_content": structured,
        "upstream_errors": error_detail,
    }


def focused_endpoint_score(focused: Connection | None, server: str) -> float:
    if focused is None:
        return 0.0
    expected: Final = {tool.name for tool in SERVERS_BY_NAME[server].tools}
    seen: Final = {tool.upstream[1].name for tool in focused.tools if tool.upstream is not None}
    return 1.0 if seen == expected and len(focused.tools) == len(expected) else 0.0


def direct_report(direct: Sequence[Connection]) -> SurfaceReport:
    tools: Final = [tool for connection in direct for tool in connection.tools]
    return SurfaceReport(
        largest_catalog=max(len(connection.tools) for connection in direct),
        catalog_tokens=catalog_tokens(tools),
        names=name_stats(tools),
        metadata_fidelity={"direct": 1.0},
        focused_endpoint=1.0,
        flat_schemas=flat_schema_share(tools),
    )


async def gateway_report(
    gateway: Connection, focused: Connection | None, direct: Sequence[Connection]
) -> SurfaceReport:
    return SurfaceReport(
        largest_catalog=len(gateway.tools),
        catalog_tokens=catalog_tokens(gateway.tools),
        names=name_stats(gateway.tools),
        metadata_fidelity=await metadata_fidelity(gateway, direct),
        focused_endpoint=focused_endpoint_score(focused, "statsig"),
        flat_schemas=flat_schema_share(gateway.tools),
    )
