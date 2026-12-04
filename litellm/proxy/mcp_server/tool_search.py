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
from typing import TYPE_CHECKING, Final, Protocol, SupportsIndex, SupportsInt, TypedDict, runtime_checkable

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
MCP_PROXY_TOOL_NAMES: Final = frozenset(
    (MCP_PROXY_SEARCH_TOOL_NAME, MCP_PROXY_SCHEMA_TOOL_NAME, MCP_PROXY_CALL_TOOL_NAME)
)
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
    return next((stripped for value in values if value and (stripped := value.strip())), None)


def _permission_layers(user_api_key_dict: UserAPIKeyAuth) -> tuple[LiteLLM_ObjectPermissionTable, ...]:
    return tuple(
        permission
        for permission in (user_api_key_dict.object_permission, user_api_key_dict.team_object_permission)
        if permission is not None
    )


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
            model: Final = (
                _first_set(layer.mcp_tool_search_embedding_model for layer in layers) or base_settings.embedding_model
            )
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
    return await _authorize_override_model(user_api_key_dict, settings)


async def _authorize_override_model(
    user_api_key_dict: UserAPIKeyAuth, settings: MCPToolSearchSettings
) -> MCPToolSearchSettings | SearchSettingsRefused:
    from collections.abc import Mapping

    from fastapi import HTTPException

    from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import (
        can_agent_call_model,
        can_key_call_resolved_model,
        can_project_access_model,
        get_project_object,
    )
    from litellm.proxy.auth.user_api_key_auth import can_personal_key_owner_call_model
    from litellm.proxy.litellm_pre_call_utils import key_alias_target, team_alias_target
    from litellm.proxy.proxy_server import (
        llm_router,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
        user_api_key_cache,
    )

    override: Final = _first_set(
        layer.mcp_tool_search_embedding_model for layer in _permission_layers(user_api_key_dict)
    )
    if override is None or settings.embedding_model != override:
        return settings
    denied: Final = SearchSettingsRefused(
        f"mcp_tool_search_embedding_model {override!r} is not a model this key can call"
    )
    router_settings: Final = await proxy_config.get_hierarchical_router_settings(
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
        proxy_logging_obj=proxy_logging_obj,
    )
    group_alias: Final[object] = (
        router_settings.get("model_group_alias") if isinstance(router_settings, Mapping) else None
    )
    pre_auth_group_target: Final = resolve_model_group_alias(group_alias, override)
    requested: Final = pre_auth_group_target or override
    team_resolved: Final = team_alias_target(requested, user_api_key_dict, llm_router) or requested
    caller_resolved: Final = key_alias_target(team_resolved, user_api_key_dict)
    global_target: Final = litellm.model_alias_map.get(caller_resolved, caller_resolved)
    after_global: Final = key_alias_target(global_target, user_api_key_dict)
    post_global_group_target: Final = (
        resolve_model_group_alias(group_alias, after_global)
        if pre_auth_group_target is None or after_global != requested
        else None
    )
    pre_router_dispatched: Final = post_global_group_target or after_global
    router_target: Final = (
        llm_router.registry().resolve(pre_router_dispatched, kind="alias")
        if llm_router is not None and pre_router_dispatched in llm_router.registry().aliases()
        else None
    )
    key_alias_applied: Final = caller_resolved != team_resolved or after_global != global_target
    team_alias_only: Final = (
        team_resolved != requested
        and not key_alias_applied
        and after_global == team_resolved
        and post_global_group_target is None
    )
    authorized: Final = (
        requested
        if team_alias_only
        else (pre_router_dispatched if (key_alias_applied or post_global_group_target is not None) else caller_resolved)
    )

    async def _check_access(candidate: str) -> None:
        scoped_team_aliases: Final = (
            {requested: team_resolved}
            if team_alias_only and candidate == requested
            else (
                {
                    alias: target
                    for alias, target in user_api_key_dict.team_model_aliases.items()
                    if target == candidate and alias != candidate
                }
                if user_api_key_dict.team_model_aliases
                else None
            )
        )
        defer_project_check: Final = (
            team_alias_only and candidate == requested and user_api_key_dict.project_id is not None
        )
        resolved_auth: Final = user_api_key_dict.model_copy(
            update={
                "aliases": {},
                "team_model_aliases": scoped_team_aliases or None,
                **({"project_id": None} if defer_project_check else {}),
            }
        )
        await can_key_call_resolved_model(candidate, None, resolved_auth, llm_router)
        if defer_project_check and user_api_key_dict.project_id is not None:
            project_object: Final = await get_project_object(
                project_id=user_api_key_dict.project_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
            if project_object is not None and len(project_object.models) > 0:
                can_project_access_model(
                    model=pre_router_dispatched,
                    project_object=project_object,
                    llm_router=llm_router,
                )
        await can_agent_call_model(
            candidate, resolved_auth, llm_router, prisma_client, user_api_key_cache, proxy_logging_obj
        )
        await can_personal_key_owner_call_model(candidate, resolved_auth, llm_router)

    try:
        await _check_access(authorized)
    except (HTTPException, ProxyException):
        if router_target is None or pre_router_dispatched == authorized:
            return denied
        try:
            await _check_access(pre_router_dispatched)
        except (HTTPException, ProxyException):
            return denied
    return settings.model_copy(update={"embedding_model": pre_router_dispatched})


async def _prepare_search_ranker(
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    proxy_logging_obj: ProxyLogging,
) -> tuple[MCPToolSearchSettings, SemanticToolRanker | None] | SearchSettingsRefused:
    base_settings: Final = mcp_tool_search_settings()
    if isinstance(base_settings, ValidationError):
        return SearchSettingsRefused(f"litellm_settings.{MCP_TOOL_SEARCH_SETTINGS_KEY} is invalid: {base_settings}")
    settings: Final = await search_settings_for(user_api_key_dict, base_settings)
    if isinstance(settings, SearchSettingsRefused):
        return settings
    missing_router: Final = _setting_missing_router(settings, llm_router)
    if missing_router is not None:
        return SearchSettingsRefused(
            f"litellm_settings.{MCP_TOOL_SEARCH_SETTINGS_KEY}.{missing_router} needs a model_list so it can be called"
        )
    if settings.embedding_model is None or llm_router is None:
        return settings, None
    index_model: Final = (
        llm_router.registry().resolve(settings.embedding_model, kind="alias")
        if settings.embedding_model in llm_router.registry().aliases()
        else None
    ) or settings.embedding_model
    ranker: Final = SemanticToolRanker(
        embed=router_embedder(llm_router, settings.embedding_model, user_api_key_dict, proxy_logging_obj),
        embedding_model=index_model,
        index=global_mcp_tool_search_index,
    )
    return settings, ranker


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


def get_virtual_tool_definitions() -> tuple[VirtualToolDefinition, ...]:
    return (_MCP_TOOL_SEARCH_DEFINITION, _MCP_TOOL_CALL_DEFINITION, _AGENT_SEARCH_DEFINITION, _SKILL_SEARCH_DEFINITION)


def get_mcp_proxy_tool_definitions() -> tuple[VirtualToolDefinition, ...]:
    return (_MCP_PROXY_SEARCH_DEFINITION, _MCP_PROXY_SCHEMA_DEFINITION, _MCP_PROXY_CALL_DEFINITION)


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

    prepared: Final = await _prepare_search_ranker(user_api_key_dict, llm_router, proxy_logging_obj)
    if isinstance(prepared, SearchSettingsRefused):
        return _text_tool_result(prepared.reason, is_error=True)
    settings, ranker = prepared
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

    if name == MCP_PROXY_SEARCH_TOOL_NAME:
        prepared_proxy: Final = await _prepare_search_ranker(
            user_api_key_dict, proxy_server.llm_router, proxy_server.proxy_logging_obj
        )
        if isinstance(prepared_proxy, SearchSettingsRefused):
            return _text_tool_result(prepared_proxy.reason, is_error=True)
        settings_proxy, ranker = prepared_proxy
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
        results: Final = await rank_mcp_tools(
            str(arguments.get("query", "")),
            listing.tools,
            5,
            settings_proxy,
            ranker,
            _reranker_for(
                settings_proxy,
                proxy_server.llm_router,
                user_api_key_dict,
                proxy_server.proxy_logging_obj,
                raw_headers,
            ),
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
