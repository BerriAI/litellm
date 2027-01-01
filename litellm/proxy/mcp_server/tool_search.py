from __future__ import annotations

import hashlib
import json
import os
import re
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import chain, islice
from types import EllipsisType, MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, SupportsIndex, SupportsInt, TypedDict, cast, runtime_checkable

import anyio
from anyio import to_process
from anyio.lowlevel import RunVar
from pydantic import JsonValue, SecretStr, ValidationError
from typing_extensions import Buffer, ReadOnly, Required, assert_never

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.llms.litellm_proxy.skills.skill_search import DEFAULT_SKILL_SEARCH_TOP_K
from litellm.proxy.agent_endpoints.agent_search import DEFAULT_AGENT_SEARCH_TOP_K
from litellm.proxy.common_utils.rerank_shortlist import (
    RERANK_SHORTLIST_SIZE,
    Reranker,
    RerankFailed,
    caller_model_gate,
    proxy_rerank_route,
    rerank_order,
    router_reranker,
)
from litellm.proxy.common_utils.semantic_text_index import (
    Embedder,
    EmbeddingFailed,
    SemanticTextIndex,
    router_embedder,
)
from litellm.proxy.mcp_server.result_conversion import WireCompat, complete_call_tool_result
from litellm.types.mcp import MCPToolSearchSettings

if TYPE_CHECKING:
    from fastapi import HTTPException
    from mcp.types import CallToolResult, Tool

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging
    from litellm.router import Router

MCP_TOOL_SEARCH_SETTINGS_KEY: Final[str] = "mcp_tool_search"
MCP_TOOL_SEARCH_TOOL_NAME: Final[str] = "mcp_tool_search"
MCP_TOOL_CALL_TOOL_NAME: Final[str] = "mcp_tool_call"
MCP_PROXY_SEARCH_TOOL_NAME: Final[str] = "search_tools"
MCP_PROXY_SCHEMA_TOOL_NAME: Final[str] = "get_tool_schema"
MCP_PROXY_CALL_TOOL_NAME: Final[str] = "call_tool"
MCP_PROXY_WORKFLOW_TOOL_NAME: Final[str] = "check_workflow"
MCP_PROXY_WORKFLOW_SOURCES_TOOL_NAME: Final[str] = "find_workflow_sources"
MCP_PROXY_TOOL_NAMES: Final = frozenset(
    (
        MCP_PROXY_SEARCH_TOOL_NAME,
        MCP_PROXY_SCHEMA_TOOL_NAME,
        MCP_PROXY_CALL_TOOL_NAME,
    )
)
_MCP_PROXY_WORKFLOW_TOOL_NAMES: Final = frozenset((MCP_PROXY_WORKFLOW_TOOL_NAME, MCP_PROXY_WORKFLOW_SOURCES_TOOL_NAME))
AGENT_SEARCH_TOOL_NAME: Final[str] = "agent_search"
SKILL_SEARCH_TOOL_NAME: Final[str] = "skill_search"
VIRTUAL_TOOL_NAMES: Final = frozenset(
    (MCP_TOOL_SEARCH_TOOL_NAME, MCP_TOOL_CALL_TOOL_NAME, AGENT_SEARCH_TOOL_NAME, SKILL_SEARCH_TOOL_NAME)
)

_SCHEMA_VALIDATION_LIMITER: Final = RunVar[anyio.CapacityLimiter]("mcp_schema_validation_limiter")
_MAX_VALIDATION_DEPTH: Final = 64
_MAX_VALIDATION_NODES: Final = 10_000
_MAX_VALIDATION_CHARACTERS: Final = 1_048_576
_VALIDATION_TIMEOUT_SECONDS: Final = 30
_MAX_VALIDATION_WORKERS: Final = 4


def _validation_nodes(value: JsonValue | Mapping[str, JsonValue]) -> Iterator[tuple[int, int]]:
    pending: Final[deque[Iterator[JsonValue | Mapping[str, JsonValue]]]] = deque((iter((value,)),))
    while pending:
        try:
            node, depth = next(pending[-1]), len(pending) - 1
        except StopIteration:
            pending.pop()
            continue
        yield depth, len(node) if isinstance(node, str) else 0
        if depth > _MAX_VALIDATION_DEPTH:
            continue
        if isinstance(node, Mapping):
            pending.append(chain(node.keys(), node.values()))
        elif isinstance(node, list):
            pending.append(iter(node))


def _validation_limit_error(schema: Mapping[str, JsonValue], arguments: Mapping[str, JsonValue]) -> str | None:
    nodes: Final = tuple(
        islice(chain(_validation_nodes(schema), _validation_nodes(arguments)), _MAX_VALIDATION_NODES + 1)
    )
    if len(nodes) > _MAX_VALIDATION_NODES or any(depth > _MAX_VALIDATION_DEPTH for depth, _ in nodes):
        return "Tool schema or arguments exceed validation size or depth limits"
    if sum(size for _, size in nodes) > _MAX_VALIDATION_CHARACTERS:
        return "Tool schema or arguments exceed validation size or depth limits"
    return None


def _validate_tool_arguments(schema: Mapping[str, JsonValue], arguments: Mapping[str, JsonValue]) -> str | None:
    from jsonschema import validate
    from jsonschema.exceptions import SchemaError
    from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
    from referencing import Registry
    from referencing.exceptions import Unresolvable

    try:
        validate(instance=arguments, schema=dict(schema), registry=Registry())
    except JsonSchemaValidationError as exc:
        return f"Invalid arguments: {exc.message}"
    except (SchemaError, Unresolvable, RecursionError, re.error):
        return "Unable to validate tool arguments against the supplied schema"
    return None


def _schema_validation_worker_count() -> int:
    available: Final = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(_MAX_VALIDATION_WORKERS, available))


async def _tool_argument_validation_error(
    schema: Mapping[str, JsonValue],
    arguments: Mapping[str, JsonValue],
    timeout_seconds: float = _VALIDATION_TIMEOUT_SECONDS,
) -> str | None:
    limit_error: Final = _validation_limit_error(schema, arguments)
    if limit_error is not None:
        return limit_error
    existing: Final = _SCHEMA_VALIDATION_LIMITER.get(None)
    limiter: Final = existing if existing is not None else anyio.CapacityLimiter(_schema_validation_worker_count())
    if existing is None:
        _SCHEMA_VALIDATION_LIMITER.set(limiter)
    try:
        with anyio.fail_after(timeout_seconds):
            return await to_process.run_sync(
                _validate_tool_arguments, schema, arguments, cancellable=True, limiter=limiter
            )
    except TimeoutError:
        return "Tool argument validation exceeded its time limit"
    except anyio.BrokenWorkerProcess:
        return "Tool argument validation worker failed"


@runtime_checkable
class _SupportsTrunc(Protocol):
    def __trunc__(self) -> int: ...


def coerce_top_k(value: object, default: int = 5) -> int:
    if not isinstance(value, (str, Buffer, SupportsInt, SupportsIndex, _SupportsTrunc)):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class ToolSearchResult(TypedDict, total=False):
    name: Required[ReadOnly[str]]
    description: Required[ReadOnly[str]]
    inputSchema: Required[ReadOnly[Mapping[str, object]]]
    score: ReadOnly[float]


class MCPProxySearchResult(TypedDict, total=False):
    tool_id: Required[ReadOnly[str]]
    name: Required[ReadOnly[str]]
    description: Required[ReadOnly[str]]
    score: ReadOnly[float]


class MCPProxySchemaResult(MCPProxySearchResult, total=False):
    inputSchema: Required[ReadOnly[Mapping[str, object]]]
    outputSchema: ReadOnly[Mapping[str, object]]


class MCPProxyToolIdentity(TypedDict):
    server_id: ReadOnly[str]
    tool_name: ReadOnly[str]


@dataclass(frozen=True, slots=True)
class MCPToolSearchHit:
    tool: Tool
    score: float | None = None


@dataclass(frozen=True, slots=True)
class SemanticToolRanker:
    embed: Embedder
    embedding_model: str
    index: SemanticTextIndex


global_mcp_tool_search_index: Final = SemanticTextIndex()


def mcp_tool_search_settings() -> MCPToolSearchSettings | ValidationError:
    try:
        return MCPToolSearchSettings.model_validate(litellm.mcp_tool_search or {})
    except ValidationError as exc:
        return exc


@dataclass(frozen=True, slots=True)
class SearchSettingsRefused:
    reason: str


def _first_set(values: Iterable[str | None]) -> str | None:
    return next((value for value in values if value), None)


def _permission_layers(user_api_key_dict: UserAPIKeyAuth) -> tuple[LiteLLM_ObjectPermissionTable, ...]:
    return tuple(
        permission
        for permission in (user_api_key_dict.object_permission, user_api_key_dict.team_object_permission)
        if permission is not None
    )


def _embedding_override(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    return _first_set(layer.mcp_tool_search_embedding_model for layer in _permission_layers(user_api_key_dict))


def resolved_mcp_tool_search_settings(
    user_api_key_dict: UserAPIKeyAuth, base_settings: MCPToolSearchSettings
) -> MCPToolSearchSettings | SearchSettingsRefused:
    layers: Final = _permission_layers(user_api_key_dict)
    ranking: Final = _first_set(layer.mcp_tool_search_ranking for layer in layers) or (
        "embedding" if base_settings.embedding_model is not None else "keyword"
    )
    match ranking:
        case "keyword":
            return base_settings.model_copy(update={"embedding_model": None})
        case "embedding":
            model: Final = _embedding_override(user_api_key_dict) or base_settings.embedding_model
            if model is None:
                return SearchSettingsRefused(
                    "mcp_tool_search_ranking is embedding but no mcp_tool_search_embedding_model is set "
                    f"on the key, its team or litellm_settings.{MCP_TOOL_SEARCH_SETTINGS_KEY}"
                )
            return base_settings.model_copy(update={"embedding_model": model})
        case _:
            return SearchSettingsRefused(f"mcp_tool_search_ranking {ranking!r} is not 'keyword' or 'embedding'")


async def search_settings_for(
    user_api_key_dict: UserAPIKeyAuth, base_settings: MCPToolSearchSettings
) -> MCPToolSearchSettings | SearchSettingsRefused:
    settings: Final = resolved_mcp_tool_search_settings(user_api_key_dict, base_settings)
    if isinstance(settings, SearchSettingsRefused):
        return settings
    return await _with_checked_override_model(user_api_key_dict, settings)


async def _with_checked_override_model(
    user_api_key_dict: UserAPIKeyAuth, settings: MCPToolSearchSettings
) -> MCPToolSearchSettings | SearchSettingsRefused:
    from litellm.proxy.auth.user_api_key_auth import is_model_allowed_for_key
    from litellm.proxy.proxy_server import llm_router

    override: Final = _embedding_override(user_api_key_dict)
    if override is None or settings.embedding_model != override:
        return settings
    if not await is_model_allowed_for_key(override, user_api_key_dict, llm_router):
        return SearchSettingsRefused(f"mcp_tool_search_embedding_model {override!r} is not a model this key can call")
    return settings


def _tool_result(tool: Tool) -> ToolSearchResult:
    return {
        "name": tool.name,
        "description": tool.description or "",
        "inputSchema": tool.input_schema,
    }


def _scored_result(tool: Tool, score: float) -> ToolSearchResult:
    return {
        "name": tool.name,
        "description": tool.description or "",
        "inputSchema": tool.input_schema,
        "score": score,
    }


_MCP_PROXY_IDENTITY_META_KEY: Final[str] = "litellm.ai/proxy_tool_identity"


def with_mcp_proxy_identity(tool: Tool, server_id: str) -> Tool:
    identity: Final[MCPProxyToolIdentity] = {"server_id": server_id, "tool_name": tool.name}
    return tool.model_copy(update={"meta": {**(tool.meta or {}), _MCP_PROXY_IDENTITY_META_KEY: identity}})


def _mcp_proxy_identity(tool: Tool) -> MCPProxyToolIdentity:
    identity: Final = None if tool.meta is None else tool.meta.get(_MCP_PROXY_IDENTITY_META_KEY)
    if not isinstance(identity, Mapping):
        raise TypeError("MCP proxy tool identity is missing")
    server_id: Final = identity.get("server_id")
    tool_name: Final = identity.get("tool_name")
    if not isinstance(server_id, str) or not isinstance(tool_name, str):
        raise TypeError("MCP proxy tool identity is invalid")
    resolved: Final[MCPProxyToolIdentity] = {"server_id": server_id, "tool_name": tool_name}
    return resolved


def mcp_proxy_tool_id(tool: Tool) -> str:
    identity: Final = _mcp_proxy_identity(tool)
    return hashlib.sha256(f"{identity['server_id']}\0{identity['tool_name']}".encode()).hexdigest()[:32]


def _proxy_search_result(hit: MCPToolSearchHit) -> MCPProxySearchResult:
    base: Final[MCPProxySearchResult] = {
        "tool_id": mcp_proxy_tool_id(hit.tool),
        "name": hit.tool.name,
        "description": hit.tool.description or "",
    }
    return {**base, "score": hit.score} if hit.score is not None else base


def _proxy_schema_result(tool: Tool) -> MCPProxySchemaResult:
    base: Final[MCPProxySchemaResult] = {
        "tool_id": mcp_proxy_tool_id(tool),
        "name": tool.name,
        "description": tool.description or "",
        "inputSchema": tool.input_schema,
    }
    if tool.output_schema is None:
        return base
    return {**base, "outputSchema": tool.output_schema}


def _tool_text(tool: Tool) -> str:
    return "\n".join(part for part in (tool.name, tool.description or "") if part)


def _keyword_score(query: str, tool: Tool) -> float:
    haystack: Final = _tool_text(tool).lower()
    return float(sum(1 for token in query.lower().split() if token in haystack))


def _split_core_tools(tools: Sequence[Tool], core_tools: Sequence[str]) -> tuple[tuple[Tool, ...], tuple[Tool, ...]]:
    by_name: Final = MappingProxyType({tool.name: tool for tool in tools})
    core: Final = tuple(by_name[name] for name in dict.fromkeys(core_tools) if name in by_name)
    rest: Final = tuple(tool for tool in tools if tool.name not in frozenset(core_tools))
    return core, rest


def _top_hits(
    tools: Sequence[Tool], scores: Sequence[float | None], minimum: float, limit: int
) -> tuple[tuple[float, Tool], ...]:
    hits: Final = (
        (score, tool) for score, tool in zip(scores, tools, strict=True) if score is not None and score >= minimum
    )
    return tuple(sorted(hits, key=lambda hit: hit[0], reverse=True)[:limit])


def search_tools(query: str, tools: Sequence[Tool], top_k: int = 5) -> tuple[ToolSearchResult, ...]:
    """Keyword fallback used when no embedding model is configured: one point per query token found in the tool."""
    if not query:
        return ()
    scores: Final = tuple(_keyword_score(query, tool) for tool in tools)
    return tuple(_tool_result(tool) for _, tool in _top_hits(tools, scores, minimum=1.0, limit=top_k))


def _keyword_hits(query: str, tools: Sequence[Tool], minimum: float, size: int) -> tuple[MCPToolSearchHit, ...]:
    scores: Final = tuple(_keyword_score(query, tool) for tool in tools)
    return tuple(MCPToolSearchHit(tool) for _, tool in _top_hits(tools, scores, minimum=minimum, limit=size))


async def _base_hits(
    query: str, tools: Sequence[Tool], settings: MCPToolSearchSettings, ranker: SemanticToolRanker | None, size: int
) -> tuple[MCPToolSearchHit, ...] | EmbeddingFailed:
    if ranker is None:
        return _keyword_hits(query, tools, minimum=1.0, size=size)
    semantic_scores: Final = await ranker.index.scores(
        query, tuple(_tool_text(tool) for tool in tools), ranker.embed, ranker.embedding_model
    )
    if isinstance(semantic_scores, EmbeddingFailed):
        return semantic_scores
    return tuple(
        MCPToolSearchHit(tool, score)
        for score, tool in _top_hits(tools, semantic_scores, settings.similarity_threshold, size)
    )


async def _reranked(
    query: str,
    candidates: tuple[MCPToolSearchHit, ...],
    base: tuple[MCPToolSearchHit, ...],
    limit: int,
    reranker: Reranker | None,
) -> tuple[MCPToolSearchHit, ...]:
    if reranker is None or len(candidates) < 2:
        return base[:limit]
    order: Final = await rerank_order(query, tuple(_tool_text(hit.tool) for hit in candidates), reranker)
    if isinstance(order, RerankFailed):
        verbose_proxy_logger.warning("mcp_tool_search kept the base order: %s", order.reason)
        return base[:limit]
    return tuple(MCPToolSearchHit(candidates[scored.index].tool, scored.score) for scored in order[:limit])


async def rank_mcp_tools(
    query: str,
    tools: Sequence[Tool],
    top_k: int,
    settings: MCPToolSearchSettings,
    ranker: SemanticToolRanker | None,
    reranker: Reranker | None = None,
) -> tuple[MCPToolSearchHit, ...] | EmbeddingFailed:
    core, rest = _split_core_tools(tools, settings.core_tools)
    core_hits: Final = tuple(MCPToolSearchHit(tool) for tool in core)
    if not query:
        return core_hits
    limit: Final = min(top_k, settings.top_k)
    shortlist: Final = await _base_hits(
        query, rest, settings, ranker, limit if reranker is None else max(limit, RERANK_SHORTLIST_SIZE)
    )
    if isinstance(shortlist, EmbeddingFailed):
        return shortlist
    candidates: Final = (
        _keyword_hits(query, rest, minimum=0.0, size=max(limit, RERANK_SHORTLIST_SIZE))
        if ranker is None and reranker is not None
        else shortlist
    )
    return (*core_hits, *await _reranked(query, candidates, shortlist, limit, reranker))


async def search_mcp_tools(
    query: str,
    tools: Sequence[Tool],
    top_k: int,
    settings: MCPToolSearchSettings,
    ranker: SemanticToolRanker | None,
    reranker: Reranker | None = None,
) -> tuple[ToolSearchResult, ...] | EmbeddingFailed:
    hits: Final = await rank_mcp_tools(query, tools, top_k, settings, ranker, reranker)
    if isinstance(hits, EmbeddingFailed):
        return hits
    return tuple(
        _scored_result(hit.tool, hit.score) if hit.score is not None else _tool_result(hit.tool) for hit in hits
    )


def _setting_missing_router(settings: MCPToolSearchSettings, llm_router: Router | None) -> str | None:
    if llm_router is not None:
        return None
    configured: Final = (
        name
        for name, model in (("embedding_model", settings.embedding_model), ("rerank_model", settings.rerank_model))
        if model is not None
    )
    return next(configured, None)


def _missing_router_result(setting: str) -> CallToolResult:
    return _text_tool_result(
        f"litellm_settings.{MCP_TOOL_SEARCH_SETTINGS_KEY}.{setting} needs a model_list so it can be called",
        is_error=True,
    )


def _reranker_for(
    settings: MCPToolSearchSettings,
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    request_headers: Mapping[str, str] | None,
) -> Reranker | None:
    from litellm.proxy.litellm_pre_call_utils import key_and_team_logging_fields
    from litellm.proxy.proxy_server import proxy_config

    if settings.rerank_model is None or llm_router is None:
        return None
    return router_reranker(
        proxy_rerank_route(llm_router, user_api_key_dict),
        caller_model_gate(llm_router, user_api_key_dict),
        settings.rerank_model,
        user_api_key_dict,
        proxy_logging_obj,
        request_headers or {},
        key_and_team_logging_fields(user_api_key_dict=user_api_key_dict, proxy_config=proxy_config),
    )


class _ToolParamSchema(TypedDict, total=False):
    type: Required[ReadOnly[str]]
    description: Required[ReadOnly[str]]
    default: ReadOnly[int]
    items: ReadOnly[Mapping[str, str]]
    minItems: ReadOnly[int]
    maxItems: ReadOnly[int]
    minimum: ReadOnly[int]
    maximum: ReadOnly[int]


class _ToolInputSchema(TypedDict):
    type: ReadOnly[str]
    properties: ReadOnly[Mapping[str, _ToolParamSchema]]
    required: ReadOnly[Sequence[str]]


class VirtualToolDefinition(TypedDict):
    name: ReadOnly[str]
    description: ReadOnly[str]
    inputSchema: ReadOnly[_ToolInputSchema]


def _json_array(*items: str) -> Sequence[str]:
    return list(items)


_MCP_TOOL_SEARCH_DEFINITION: Final[VirtualToolDefinition] = {
    "name": MCP_TOOL_SEARCH_TOOL_NAME,
    "description": (
        "Search for MCP tools by describing what you need. "
        "Returns top matching tools with names, descriptions, and input schemas."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What the tool should do, matched against names and descriptions.",
            },
            "top_k": {"type": "integer", "description": "Maximum number of results to return.", "default": 5},
        },
        "required": _json_array("query"),
    },
}

_MCP_TOOL_CALL_DEFINITION: Final[VirtualToolDefinition] = {
    "name": MCP_TOOL_CALL_TOOL_NAME,
    "description": "Call an MCP tool by name with the given arguments.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "tool_name": {"type": "string", "description": "The exact name of the MCP tool to call."},
            "arguments": {"type": "object", "description": "Arguments to pass to the tool."},
        },
        "required": _json_array("tool_name"),
    },
}

_AGENT_SEARCH_DEFINITION: Final[VirtualToolDefinition] = {
    "name": AGENT_SEARCH_TOOL_NAME,
    "description": "Find A2A agents by describing the task in natural language. Returns the best matching agents you can access, ranked by semantic similarity, each with its agent_id, name, description, skills, and score.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The task the agent should be able to do, in natural language."},
            "top_k": {
                "type": "integer",
                "description": "Maximum number of agents to return.",
                "default": DEFAULT_AGENT_SEARCH_TOP_K,
            },
        },
        "required": _json_array("query"),
    },
}


_SKILL_SEARCH_DEFINITION: Final[VirtualToolDefinition] = {
    "name": SKILL_SEARCH_TOOL_NAME,
    "description": "Find registered skills by describing what you need in natural language. Returns the best "
    "matching skills you can access, ranked by semantic similarity, each with its skill_id, display_title, "
    "description, and score.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What you need the skill to do, in natural language."},
            "top_k": {
                "type": "integer",
                "description": "Maximum number of skills to return.",
                "default": DEFAULT_SKILL_SEARCH_TOP_K,
            },
        },
        "required": _json_array("query"),
    },
}


_MCP_PROXY_SEARCH_DEFINITION: Final[VirtualToolDefinition] = {
    "name": MCP_PROXY_SEARCH_TOOL_NAME,
    "description": "Search accessible MCP tools by describing what you need. Returns opaque tool IDs.",
    "inputSchema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What the tool should do."}},
        "required": _json_array("query"),
    },
}

_MCP_PROXY_SCHEMA_DEFINITION: Final[VirtualToolDefinition] = {
    "name": MCP_PROXY_SCHEMA_TOOL_NAME,
    "description": "Return the complete schema for an accessible MCP tool ID.",
    "inputSchema": {
        "type": "object",
        "properties": {"tool_id": {"type": "string", "description": "Opaque ID from search_tools."}},
        "required": _json_array("tool_id"),
    },
}

_MCP_PROXY_CALL_DEFINITION: Final[VirtualToolDefinition] = {
    "name": MCP_PROXY_CALL_TOOL_NAME,
    "description": "Call an accessible MCP tool by opaque ID with schema-valid arguments.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "tool_id": {"type": "string", "description": "Opaque ID from search_tools."},
            "arguments": {"type": "object", "description": "Arguments validated against the selected tool schema."},
        },
        "required": _json_array("tool_id"),
    },
}

_MCP_PROXY_WORKFLOW_DEFINITION: Final[VirtualToolDefinition] = {
    "name": MCP_PROXY_WORKFLOW_TOOL_NAME,
    "description": "Check whether two accessible tools declare a compatible output-to-input field. Does not call them.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "tool_ids": {
                "type": "array",
                "description": "Two opaque tool IDs from search_tools, in execution order.",
                "items": {"type": "string"},
                "minItems": 2,
                "maxItems": 2,
            }
        },
        "required": _json_array("tool_ids"),
    },
}

_MCP_PROXY_WORKFLOW_SOURCES_DEFINITION: Final[VirtualToolDefinition] = {
    "name": MCP_PROXY_WORKFLOW_SOURCES_TOOL_NAME,
    "description": "Find accessible tools whose declared output can fill a required input of the target tool. Does not call tools.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "target_tool_id": {"type": "string", "description": "Opaque destination tool ID from search_tools."},
            "offset": {
                "type": "integer",
                "description": "Candidate offset for pagination.",
                "default": 0,
                "minimum": 0,
            },
            "limit": {
                "type": "integer",
                "description": "Maximum candidates returned in this page.",
                "default": 10,
                "minimum": 1,
                "maximum": 50,
            },
        },
        "required": _json_array("target_tool_id"),
    },
}


def get_virtual_tool_definitions() -> tuple[VirtualToolDefinition, ...]:
    return (_MCP_TOOL_SEARCH_DEFINITION, _MCP_TOOL_CALL_DEFINITION, _AGENT_SEARCH_DEFINITION, _SKILL_SEARCH_DEFINITION)


def get_mcp_proxy_tool_definitions() -> tuple[VirtualToolDefinition, ...]:
    base: Final = (_MCP_PROXY_SEARCH_DEFINITION, _MCP_PROXY_SCHEMA_DEFINITION, _MCP_PROXY_CALL_DEFINITION)
    settings: Final = mcp_tool_search_settings()
    return (
        (*base, _MCP_PROXY_WORKFLOW_DEFINITION, _MCP_PROXY_WORKFLOW_SOURCES_DEFINITION)
        if isinstance(settings, MCPToolSearchSettings) and settings.enable_workflow_discovery
        else base
    )


def active_mcp_proxy_tool_names() -> frozenset[str]:
    settings: Final = mcp_tool_search_settings()
    return (
        MCP_PROXY_TOOL_NAMES | _MCP_PROXY_WORKFLOW_TOOL_NAMES
        if isinstance(settings, MCPToolSearchSettings) and settings.enable_workflow_discovery
        else MCP_PROXY_TOOL_NAMES
    )


def _text_tool_result(text: str, is_error: bool) -> CallToolResult:
    from mcp.types import CallToolResult, TextContent

    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        is_error=is_error,
    )


async def handle_agent_search(query: str, top_k: int, user_api_key_dict: UserAPIKeyAuth) -> CallToolResult:
    from litellm.proxy.agent_endpoints.agent_search import (
        AgentSearchEmbeddingFailed,
        AgentSearchHits,
        AgentSearchNotConfigured,
        agent_search_result,
        global_agent_search_index,
        search_agents,
    )
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import accessible_agents
    from litellm.proxy.common_utils.rbac_utils import check_feature_access_for_user
    from litellm.proxy.proxy_server import llm_router, proxy_logging_obj

    await check_feature_access_for_user(user_api_key_dict, "agents")
    outcome: Final = await search_agents(
        query=query,
        agents=await accessible_agents(user_api_key_dict),
        top_k=max(top_k, 1),
        router=llm_router,
        embedding_model=litellm.agent_search_embedding_model,
        index=global_agent_search_index,
        user_api_key_dict=user_api_key_dict,
        proxy_logging_obj=proxy_logging_obj,
    )
    match outcome:
        case AgentSearchHits(hits):
            results: Final = tuple(agent_search_result(hit).model_dump() for hit in hits)
            return _text_tool_result(json.dumps(results), is_error=False)
        case AgentSearchNotConfigured(reason) | AgentSearchEmbeddingFailed(reason):
            return _text_tool_result(reason, is_error=True)
        case _:
            assert_never(outcome)


async def handle_skill_search(query: str, top_k: int, user_api_key_dict: UserAPIKeyAuth) -> CallToolResult:
    from litellm.llms.litellm_proxy.skills.handler import LiteLLMSkillsHandler
    from litellm.llms.litellm_proxy.skills.skill_search import (
        MAX_SKILL_SEARCH_TOP_K,
        SkillSearchEmbeddingFailed,
        SkillSearchHits,
        SkillSearchNotConfigured,
        global_skill_search_index,
        search_skills,
        skill_search_result,
    )
    from litellm.proxy.proxy_server import llm_router, proxy_logging_obj

    outcome: Final = await search_skills(
        query=query,
        skills=await LiteLLMSkillsHandler.list_skills_for_search(user_api_key_dict),
        top_k=min(max(top_k, 1), MAX_SKILL_SEARCH_TOP_K),
        router=llm_router,
        embedding_model=litellm.skill_search_embedding_model,
        index=global_skill_search_index,
        user_api_key_dict=user_api_key_dict,
        proxy_logging_obj=proxy_logging_obj,
    )
    match outcome:
        case SkillSearchHits(hits):
            results: Final = tuple(skill_search_result(hit).model_dump() for hit in hits)
            return _text_tool_result(json.dumps(results), is_error=False)
        case SkillSearchNotConfigured(reason) | SkillSearchEmbeddingFailed(reason):
            return _text_tool_result(reason, is_error=True)
        case _:
            assert_never(outcome)


async def handle_mcp_tool_search(
    query: str,
    top_k: int,
    user_api_key_dict: UserAPIKeyAuth,
    client_ip: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_auth_header: str | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
) -> CallToolResult:
    from litellm.proxy.mcp_server.operations import (
        _list_mcp_tools,
    )
    from litellm.proxy.proxy_server import llm_router, proxy_logging_obj

    configured: Final = mcp_tool_search_settings()
    if isinstance(configured, ValidationError):
        return _text_tool_result(
            f"litellm_settings.{MCP_TOOL_SEARCH_SETTINGS_KEY} is invalid: {configured}", is_error=True
        )
    settings: Final = await search_settings_for(user_api_key_dict, configured)
    if isinstance(settings, SearchSettingsRefused):
        return _text_tool_result(settings.reason, is_error=True)
    missing_router: Final = _setting_missing_router(settings, llm_router)
    if missing_router is not None:
        return _missing_router_result(missing_router)
    ranker: Final = (
        SemanticToolRanker(
            embed=router_embedder(llm_router, settings.embedding_model, user_api_key_dict, proxy_logging_obj),
            embedding_model=settings.embedding_model,
            index=global_mcp_tool_search_index,
        )
        if settings.embedding_model is not None and llm_router is not None
        else None
    )
    mcp_listing: Final = await _list_mcp_tools(
        user_api_key_auth=user_api_key_dict,
        mcp_servers=mcp_servers,
        client_ip=client_ip,
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        use_tool_list_cache=False,
    )
    results: Final = await search_mcp_tools(
        query,
        mcp_listing.tools,
        top_k,
        settings,
        ranker,
        _reranker_for(settings, llm_router, user_api_key_dict, proxy_logging_obj, raw_headers),
    )
    if isinstance(results, EmbeddingFailed):
        return _text_tool_result(results.reason, is_error=True)
    return _text_tool_result(json.dumps(results), is_error=False)


async def handle_mcp_proxy_tool(
    name: str,
    arguments: dict[str, JsonValue],  # mutable-ok: MCP dispatcher passes mutable JSON call arguments
    user_api_key_dict: UserAPIKeyAuth,
    client_ip: str | None = None,
    mcp_servers: list[str] | None = None,  # mutable-ok: preserve MCP scope container for existing resolver
    mcp_auth_header: str | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,  # mutable-ok: preserve forwarded headers
    oauth2_headers: dict[str, str] | None = None,  # mutable-ok: preserve forwarded headers
    raw_headers: dict[str, str] | None = None,  # mutable-ok: preserve request headers
    litellm_logging_obj: LiteLLMLoggingObj | None = None,
    incoming_bearer_token: SecretStr | None | EllipsisType = ...,
    guardrail_auth: UserAPIKeyAuth | None = None,
    resolved_tool: Tool | None | EllipsisType = ...,
) -> CallToolResult:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.operations import (
        _list_mcp_tools,
        find_mcp_proxy_tool,
    )

    if name in (MCP_PROXY_WORKFLOW_TOOL_NAME, MCP_PROXY_WORKFLOW_SOURCES_TOOL_NAME):
        from litellm.proxy.mcp_server.tool_workflows import (
            MAX_WORKFLOW_TOOLS,
            WorkflowLimitError,
            check_tool_workflow,
            find_workflow_sources,
        )

        workflow_settings: Final = mcp_tool_search_settings()
        if not isinstance(workflow_settings, MCPToolSearchSettings) or not workflow_settings.enable_workflow_discovery:
            return _text_tool_result("Workflow discovery is not enabled", is_error=True)
        supplied_ids: Final = arguments.get("tool_ids")
        target_id_arg: Final = arguments.get("target_tool_id")
        offset_arg: Final = arguments.get("offset", 0)
        limit_arg: Final = arguments.get("limit", 10)
        if name == MCP_PROXY_WORKFLOW_SOURCES_TOOL_NAME:
            if not isinstance(target_id_arg, str) or not target_id_arg:
                return _text_tool_result("target_tool_id must be a nonempty string", is_error=True)
            if type(offset_arg) is not int or offset_arg < 0 or type(limit_arg) is not int or not 1 <= limit_arg <= 50:
                return _text_tool_result("offset must be nonnegative and limit must be between 1 and 50", is_error=True)
        elif (
            not isinstance(supplied_ids, list)
            or len(supplied_ids) != 2
            or not all(isinstance(item, str) for item in supplied_ids)
        ):
            return _text_tool_result("tool_ids must contain exactly two string IDs", is_error=True)
        workflow_listing: Final = await _list_mcp_tools(
            user_api_key_auth=user_api_key_dict,
            mcp_servers=mcp_servers,
            client_ip=client_ip,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            mcp_proxy_mode=True,
            use_tool_list_cache=False,
        )
        if len(workflow_listing.tools) > MAX_WORKFLOW_TOOLS:
            return _text_tool_result("Workflow catalog exceeds the 1024-tool limit", is_error=True)
        available: Final = MappingProxyType({mcp_proxy_tool_id(tool): tool for tool in workflow_listing.tools})
        if name == MCP_PROXY_WORKFLOW_SOURCES_TOOL_NAME:
            target_id: Final = cast(str, target_id_arg)
            offset: Final = cast(int, offset_arg)
            limit: Final = cast(int, limit_arg)
            target: Final = available.get(target_id)
            if target is None:
                return _text_tool_result("Unknown or unauthorized target_tool_id", is_error=True)
            try:
                sources: Final = find_workflow_sources(workflow_listing.tools, target)
            except WorkflowLimitError as exc:
                return _text_tool_result(str(exc), is_error=True)
            return _text_tool_result(
                json.dumps(
                    {
                        "target_tool_id": target_id,
                        "verification_scope": "declared_schema_only",
                        "total_candidates": len(sources),
                        "offset": offset,
                        "sources": tuple(
                            {
                                "source_tool_id": mcp_proxy_tool_id(source),
                                "source_tool_name": source.name,
                                "binding_fields": check.binding_fields,
                                "source_step_inputs": check.first_step_inputs,
                                "target_step_inputs": check.second_step_inputs,
                            }
                            for source, check in sources[offset : offset + limit]
                        ),
                    }
                ),
                is_error=False,
            )
        tool_ids: Final = cast(list[str], supplied_ids)
        first: Final = available.get(tool_ids[0])
        second: Final = available.get(tool_ids[1])
        if first is None or second is None:
            return _text_tool_result("Unknown or unauthorized tool_id", is_error=True)
        try:
            check: Final = check_tool_workflow(first, second)
        except WorkflowLimitError as exc:
            return _text_tool_result(str(exc), is_error=True)
        return _text_tool_result(
            json.dumps(
                {
                    "first_tool_id": tool_ids[0],
                    "second_tool_id": tool_ids[1],
                    "first_tool_name": first.name,
                    "second_tool_name": second.name,
                    "verification_scope": "declared_schema_only",
                    "has_verified_binding": bool(check.binding_fields),
                    "binding_fields": check.binding_fields,
                    "first_step_inputs": check.first_step_inputs,
                    "second_step_inputs": check.second_step_inputs,
                }
            ),
            is_error=False,
        )

    if name == MCP_PROXY_SEARCH_TOOL_NAME:
        listing: Final = await _list_mcp_tools(
            user_api_key_auth=user_api_key_dict,
            mcp_servers=mcp_servers,
            client_ip=client_ip,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            mcp_proxy_mode=True,
            use_tool_list_cache=False,
        )
        llm_router: Final = proxy_server.llm_router
        proxy_logging_obj: Final = proxy_server.proxy_logging_obj
        configured: Final = mcp_tool_search_settings()
        if isinstance(configured, ValidationError):
            return _text_tool_result(str(configured), is_error=True)
        settings: Final = await search_settings_for(user_api_key_dict, configured)
        if isinstance(settings, SearchSettingsRefused):
            return _text_tool_result(settings.reason, is_error=True)
        missing_router: Final = _setting_missing_router(settings, llm_router)
        if missing_router is not None:
            return _missing_router_result(missing_router)
        ranker: Final = (
            SemanticToolRanker(
                embed=router_embedder(llm_router, settings.embedding_model, user_api_key_dict, proxy_logging_obj),
                embedding_model=settings.embedding_model,
                index=global_mcp_tool_search_index,
            )
            if settings.embedding_model is not None and llm_router is not None
            else None
        )
        results: Final = await rank_mcp_tools(
            str(arguments.get("query", "")),
            listing.tools,
            5,
            settings,
            ranker,
            _reranker_for(settings, llm_router, user_api_key_dict, proxy_logging_obj, raw_headers),
        )
        if isinstance(results, EmbeddingFailed):
            return _text_tool_result(results.reason, is_error=True)
        return _text_tool_result(json.dumps(tuple(_proxy_search_result(hit) for hit in results)), is_error=False)

    tool_id: Final = arguments.get("tool_id")
    tool: Final = (
        resolved_tool
        if resolved_tool is not ...
        else (
            await find_mcp_proxy_tool(
                tool_id,
                user_api_key_auth=user_api_key_dict,
                mcp_servers=mcp_servers,
                client_ip=client_ip,
                mcp_auth_header=mcp_auth_header,
                mcp_server_auth_headers=mcp_server_auth_headers,
                oauth2_headers=oauth2_headers,
                raw_headers=raw_headers,
            )
            if isinstance(tool_id, str)
            else None
        )
    )
    if tool is None:
        return _text_tool_result("Unknown or unauthorized tool_id", is_error=True)

    if name == MCP_PROXY_SCHEMA_TOOL_NAME:
        return _text_tool_result(json.dumps(_proxy_schema_result(tool)), is_error=False)
    if name != MCP_PROXY_CALL_TOOL_NAME:
        raise HTTPException(status_code=400, detail=f"Unknown MCP proxy tool: {name}")

    tool_arguments: Final = arguments.get("arguments", {})
    if not isinstance(tool_arguments, dict):
        return _text_tool_result("arguments must be an object", is_error=True)
    validation_error: Final = await _tool_argument_validation_error(tool.input_schema, tool_arguments)
    if validation_error is not None:
        return _text_tool_result(validation_error, is_error=True)

    return await handle_mcp_tool_call(
        tool_name=_mcp_proxy_identity(tool)["tool_name"],
        arguments=tool_arguments,
        user_api_key_dict=user_api_key_dict,
        requested_server_id=_mcp_proxy_identity(tool)["server_id"],
        client_ip=client_ip,
        mcp_servers=mcp_servers,
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        litellm_logging_obj=litellm_logging_obj,
        incoming_bearer_token=incoming_bearer_token,
        guardrail_auth=guardrail_auth,
    )


def _arguments_not_an_object_error() -> HTTPException:
    from fastapi import HTTPException

    return HTTPException(
        status_code=400,
        detail={"error": "invalid_parameter", "message": "arguments must be an object"},
    )


def non_object_tool_arguments_error(tool_arguments: object) -> HTTPException | None:
    if not tool_arguments or isinstance(tool_arguments, Mapping):
        return None
    return _arguments_not_an_object_error()


async def handle_mcp_tool_call(
    tool_name: str,
    arguments: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    client_ip: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_auth_header: str | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    litellm_logging_obj: LiteLLMLoggingObj | None = None,
    requested_server_id: str | None = None,
    guardrail_context: Mapping[str, object] | None = None,
    incoming_bearer_token: SecretStr | None | EllipsisType = ...,
    guardrail_auth: UserAPIKeyAuth | None = None,
    flatten_url_elicitation: bool = False,
) -> CallToolResult:
    from litellm.proxy.mcp_server.operations import (
        _get_allowed_mcp_servers,
        execute_mcp_tool,
        raise_denied_scoped_mcp_access,
    )

    allowed_mcp_servers: Final = await _get_allowed_mcp_servers(
        user_api_key_auth=user_api_key_dict,
        mcp_servers=mcp_servers,
        client_ip=client_ip,
    )
    if mcp_servers and not allowed_mcp_servers:
        await raise_denied_scoped_mcp_access(
            requested_names=mcp_servers,
            user_api_key_auth=user_api_key_dict,
            client_ip=client_ip,
        )

    # Reject before dispatch when the key has no accessible servers; otherwise an
    # unprefixed local tool name would fall through to the local registry in
    # execute_mcp_tool, which has no server permission check.
    if not allowed_mcp_servers:
        from fastapi import HTTPException

        raise HTTPException(status_code=403, detail="User not allowed to call this tool.")

    try:
        dict(arguments)
    except (TypeError, ValueError) as e:
        raise _arguments_not_an_object_error() from e
    result: Final = await execute_mcp_tool(
        name=tool_name,
        arguments=arguments,
        allowed_mcp_servers=allowed_mcp_servers,
        start_time=datetime.now(),
        user_api_key_auth=user_api_key_dict,
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        client_ip=client_ip,
        litellm_logging_obj=litellm_logging_obj,
        requested_server_id=requested_server_id,
        guardrail_context=guardrail_context,
        guardrail_auth=guardrail_auth,
        incoming_bearer_token=incoming_bearer_token,
        flatten_url_elicitation=flatten_url_elicitation,
    )
    return complete_call_tool_result(result, WireCompat.LEGACY)
