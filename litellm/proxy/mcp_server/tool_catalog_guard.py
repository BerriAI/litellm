"""Discovery-time guard for an MCP server's tool catalog."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeVar

from mcp.types import Tool as MCPTool
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_guardrail import (
    MCP_SERVER_GUARDRAILS_KEY,
    MCP_TOOL_CALL_EVENTS,
    CustomGuardrail,
    _sync_guardrail_info_to_logging_obj,  # pyright: ignore[reportPrivateUsage]  # share the guardrail logging bridge
)
from litellm.integrations.otel.runtime import server_span_metadata_keys_listed
from litellm.litellm_core_utils.core_helpers import as_str_mapping, get_metadata_variable_name_from_kwargs
from litellm.proxy.guardrails.guardrail_helpers import (
    reject_unregistered_guardrails_enabled,
    reject_unregistered_request_guardrails,
)
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.mcp_server.utils import logging_safe_mcp_headers, strip_known_server_prefix
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.mcp import MCPPreCallRequestObject
from litellm.types.mcp_server.mcp_server_manager import MCPServer, PinnedMCPTool
from litellm.types.utils import CallTypes

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging


class _ServedCatalogEntry(TypedDict, total=False):
    description: ReadOnly[str | None]
    input_schema: ReadOnly[Mapping[str, object]]


class _ScanRequest(TypedDict):
    tool_name: ReadOnly[str]
    arguments: ReadOnly[Mapping[str, object]]
    server_name: ReadOnly[str]


class _ScanKwargs(TypedDict):
    name: ReadOnly[str]
    arguments: ReadOnly[Mapping[str, object]]
    server_name: ReadOnly[str]
    guardrail_context: ReadOnly[Mapping[str, object] | None]
    mcp_rate_limit_server_name: ReadOnly[str]
    user_api_key_auth: ReadOnly[UserAPIKeyAuth | None]
    user_api_key_user_id: ReadOnly[str | None]
    user_api_key_team_id: ReadOnly[str | None]
    user_api_key_end_user_id: ReadOnly[str | None]
    user_api_key_hash: ReadOnly[str | None]
    headers: ReadOnly[Mapping[str, str]]
    mcp_tool_description: ReadOnly[str]
    mcp_input_schema: ReadOnly[Mapping[str, object]]


_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_OPTIONAL_GUARDED: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)
_ERROR_DETAIL: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_OPTIONAL_TEXT: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
_CATALOG_SCAN_BATCH_SIZE: Final = 8


@dataclass(frozen=True, slots=True)
class CatalogAlert:
    signature: str
    message: str


@dataclass(frozen=True, slots=True)
class BlockedTool:
    name: str
    reason: str


@dataclass(frozen=True, slots=True)
class ToolDescriptionScan:
    served: tuple[MCPTool, ...]
    blocked: tuple[BlockedTool, ...]

    def alert(self, server: MCPServer) -> CatalogAlert | None:
        if not self.blocked:
            return None
        lines: Final = "\n".join(f"- `{tool.name}`: {tool.reason}" for tool in self.blocked)
        return CatalogAlert(
            signature=",".join(sorted(tool.name for tool in self.blocked)),
            message=(
                f"MCP server `{server.name}`: {len(self.blocked)} tool description(s) blocked by a guardrail "
                f"and hidden from tools/list\n{lines}"
            ),
        )


@dataclass(frozen=True, slots=True)
class PinnedCatalogDrift:
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]

    def alert(self, server: MCPServer) -> CatalogAlert:
        parts: Final = tuple(
            f"{label}: {', '.join(f'`{name}`' for name in names)}"
            for label, names in (("added", self.added), ("removed", self.removed), ("changed", self.changed))
            if names
        )
        return CatalogAlert(
            signature="|".join(parts),
            message=(
                f"MCP server `{server.name}`: upstream tool list drifted from the pinned catalog; "
                f"serving the pinned tools and descriptions until an admin re-pins the server\n" + "\n".join(parts)
            ),
        )


def apply_description_overrides(tools: Sequence[MCPTool], server: MCPServer) -> tuple[MCPTool, ...]:
    overrides: Final = server.tool_name_to_description or {}
    if not overrides:
        return tuple(tools)
    return tuple(_described_tool(tool, overrides.get(strip_known_server_prefix(tool.name, server))) for tool in tools)


def _described_tool(tool: MCPTool, description: str | None) -> MCPTool:
    if description is None or description == tool.description:
        return tool
    return tool.model_copy(update={"description": description})


def pin_tool_catalog(
    tools: Sequence[MCPTool], pinned_tools: Mapping[str, PinnedMCPTool]
) -> tuple[tuple[MCPTool, ...], PinnedCatalogDrift | None]:
    upstream: Final = MappingProxyType({tool.name: tool for tool in tools})
    added: Final = tuple(sorted(name for name in upstream if name not in pinned_tools))
    removed: Final = tuple(sorted(name for name in pinned_tools if name not in upstream))
    changed: Final = tuple(
        sorted(name for name, tool in upstream.items() if name in pinned_tools and _drifted(tool, pinned_tools[name]))
    )
    served: Final = tuple(
        _pinned_tool(tool, pinned_tools[tool.name]) if tool.name in changed else tool
        for tool in tools
        if tool.name in pinned_tools
    )
    drift: Final = PinnedCatalogDrift(added, removed, changed) if added or removed or changed else None
    return served, drift


def _drifted(tool: MCPTool, pinned: PinnedMCPTool) -> bool:
    return (tool.description or "") != pinned.description or tool.input_schema != pinned.input_schema


def _pinned_tool(tool: MCPTool, pinned: PinnedMCPTool) -> MCPTool:
    entry: Final[_ServedCatalogEntry] = {
        "description": pinned.description or None,
        "input_schema": pinned.input_schema,
    }
    return _with_served_entry(tool, entry)


_LOCAL_REGISTRY_CALL_EVENTS: Final = MCP_TOOL_CALL_EVENTS - {GuardrailEventHooks.during_mcp_call}


# interface-ok: shared by the config-load warning and its tests
def guardrails_skipped_on_openapi_tools(server: MCPServer) -> tuple[str, ...]:
    """Listed guardrails that /mcp and REST skip on an OpenAPI server's tools, which have no during-call phase there."""
    if not server.spec_path:
        return ()
    return _listed_guardrails_not_run_on(server, _LOCAL_REGISTRY_CALL_EVENTS)


def _listed_guardrails_not_run_on(server: MCPServer, events: frozenset[GuardrailEventHooks]) -> tuple[str, ...]:
    if not server.guardrails:
        return ()
    runnable: Final = frozenset(
        callback.guardrail_name
        for callback in litellm.logging_callback_manager.get_custom_loggers_for_type(callback_type=CustomGuardrail)
        if isinstance(callback, CustomGuardrail) and callback.runs_on_mcp_events(events)
    )
    return tuple(name for name in server.guardrails or () if name not in runnable)


# interface-ok: shared by the tools/list scan, the call-time refusal and the config-load warning
def unresolved_guardrails_reason(server: MCPServer) -> str | None:
    """Why a server's tools can't be served: a guardrail it lists is not loaded or has no MCP mode."""
    unresolved: Final = _listed_guardrails_not_run_on(server, MCP_TOOL_CALL_EVENTS)
    if not unresolved:
        return None
    return (
        f"MCP server {server.name} lists guardrails that are not loaded or do not run on its tool calls: "
        f"{', '.join(unresolved)}"
    )


async def scan_tool_descriptions(
    tools: Sequence[MCPTool],
    server: MCPServer,
    proxy_logging_obj: ProxyLogging,
    user_api_key_auth: UserAPIKeyAuth | None,
    raw_headers: Mapping[str, str] | None,
    *,
    guardrail_context: Mapping[str, object] | None = None,
    litellm_logging_obj: LiteLLMLoggingObj | None = None,
) -> ToolDescriptionScan:
    unresolved_reason: Final = unresolved_guardrails_reason(server)
    if unresolved_reason is not None:
        return ToolDescriptionScan(
            served=(), blocked=tuple(BlockedTool(name=tool.name, reason=unresolved_reason) for tool in tools)
        )
    probe: Final = next((tool for tool in tools if _has_scannable_text(tool)), None)
    if probe is None or not _needs_catalog_scan(
        probe, server, proxy_logging_obj, user_api_key_auth, raw_headers, guardrail_context, litellm_logging_obj
    ):
        return ToolDescriptionScan(served=tuple(tools), blocked=())
    batches: Final = tuple(
        [
            await asyncio.gather(
                *(
                    _scan_tool(
                        tool,
                        server,
                        proxy_logging_obj,
                        user_api_key_auth,
                        raw_headers,
                        guardrail_context,
                        litellm_logging_obj,
                    )
                    for tool in tools[offset : offset + _CATALOG_SCAN_BATCH_SIZE]
                )
            )
            for offset in range(0, len(tools), _CATALOG_SCAN_BATCH_SIZE)
        ]
    )
    return ToolDescriptionScan(
        served=tuple(outcome for batch in batches for outcome in batch if isinstance(outcome, MCPTool)),
        blocked=tuple(outcome for batch in batches for outcome in batch if isinstance(outcome, BlockedTool)),
    )


def _has_scannable_text(tool: MCPTool) -> bool:
    return bool(tool.description) or bool(tool.input_schema)


def _has_catalog_guardrail_metadata(auth: UserAPIKeyAuth | None) -> bool:
    if auth is None:
        return False
    return any(
        isinstance(metadata, Mapping) and ("guardrails" in metadata or "policies" in metadata)
        for metadata in map(auth.__getattribute__, ("metadata", "team_metadata", "project_metadata"))
    )


def _needs_catalog_scan(
    tool: MCPTool,
    server: MCPServer,
    proxy_logging_obj: ProxyLogging,
    user_api_key_auth: UserAPIKeyAuth | None,
    raw_headers: Mapping[str, str] | None,
    guardrail_context: Mapping[str, object] | None,
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> bool:
    from litellm.proxy.proxy_server import current_general_settings

    try:
        capabilities: Final = proxy_logging_obj.callback_capabilities()
        reject_unknown: Final = reject_unregistered_guardrails_enabled(current_general_settings())
        if not (
            capabilities.has_guardrail
            or capabilities.has_content_enforcer
            or server.guardrails
            or guardrail_context
            or reject_unknown
            or _has_catalog_guardrail_metadata(user_api_key_auth)
        ):
            return False
        if any(
            isinstance(callback, CustomGuardrail) and type(callback) not in (CustomGuardrail, ContentFilterGuardrail)
            for callback in capabilities.resolved_callbacks
        ):
            return True
        data: Final = _catalog_guardrail_payload(
            tool, server, proxy_logging_obj, user_api_key_auth, raw_headers, guardrail_context, litellm_logging_obj
        )
        if proxy_logging_obj.request_has_pre_call_guardrails(data, GuardrailEventHooks.pre_mcp_call):
            return True
        if reject_unknown:
            reject_unregistered_request_guardrails(data)
    except Exception:  # noqa: BLE001  # let the existing per-tool failure handling run
        return True
    else:
        return False


async def _scan_tool(
    tool: MCPTool,
    server: MCPServer,
    proxy_logging_obj: ProxyLogging,
    user_api_key_auth: UserAPIKeyAuth | None,
    raw_headers: Mapping[str, str] | None,
    guardrail_context: Mapping[str, object] | None,
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> MCPTool | BlockedTool:
    if not _has_scannable_text(tool):
        return tool
    try:
        guarded: Final = await _guarded_catalog_entry(
            tool, server, proxy_logging_obj, user_api_key_auth, raw_headers, guardrail_context, litellm_logging_obj
        )
    except Exception as e:  # noqa: BLE001  # any guardrail failure hides the tool: fail closed
        return BlockedTool(name=tool.name, reason=_block_reason(e))
    return tool if guarded is None else _masked_tool(tool, guarded)


def _catalog_guardrail_payload(
    tool: MCPTool,
    server: MCPServer,
    proxy_logging_obj: ProxyLogging,
    user_api_key_auth: UserAPIKeyAuth | None,
    raw_headers: Mapping[str, str] | None,
    guardrail_context: Mapping[str, object] | None,
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> dict[str, object]:  # mutable-ok: matches the guardrail hook payload
    request: Final[_ScanRequest] = {"tool_name": tool.name, "arguments": {}, "server_name": server.name}
    request_obj: Final = MCPPreCallRequestObject.model_validate(request)
    kwargs: Final[_ScanKwargs] = {
        "name": tool.name,
        "arguments": {},
        "server_name": server.name,
        "guardrail_context": guardrail_context,
        "mcp_rate_limit_server_name": server.alias or server.server_name or server.name,
        "user_api_key_auth": user_api_key_auth,
        "user_api_key_user_id": user_api_key_auth.user_id if user_api_key_auth else None,
        "user_api_key_team_id": user_api_key_auth.team_id if user_api_key_auth else None,
        "user_api_key_end_user_id": user_api_key_auth.end_user_id if user_api_key_auth else None,
        "user_api_key_hash": user_api_key_auth.api_key if user_api_key_auth else None,
        "headers": logging_safe_mcp_headers(raw_headers),
        "mcp_tool_description": tool.description or "",
        "mcp_input_schema": tool.input_schema,
    }
    return {
        **proxy_logging_obj.convert_mcp_to_llm_format(request_obj, kwargs),
        **({"litellm_logging_obj": litellm_logging_obj} if litellm_logging_obj is not None else {}),
        MCP_SERVER_GUARDRAILS_KEY: list(server.guardrails or ()),
    }


async def _guarded_catalog_entry(
    tool: MCPTool,
    server: MCPServer,
    proxy_logging_obj: ProxyLogging,
    user_api_key_auth: UserAPIKeyAuth | None,
    raw_headers: Mapping[str, str] | None,
    guardrail_context: Mapping[str, object] | None,
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> Mapping[str, object] | None:
    data: Final = _catalog_guardrail_payload(
        tool, server, proxy_logging_obj, user_api_key_auth, raw_headers, guardrail_context, litellm_logging_obj
    )
    try:
        return _OPTIONAL_GUARDED.validate_python(
            await carrying_guardrail_spend_logs_metadata(
                data,
                litellm_logging_obj,
                lambda: proxy_logging_obj.pre_call_hook(  # pyright: ignore[reportUnknownMemberType, reportCallIssue, reportUnknownArgumentType, reportUnknownLambdaType]  # untyped hook; its overloads want an auth the MCP call types tolerate missing
                    user_api_key_dict=user_api_key_auth,  # pyright: ignore[reportArgumentType]  # the tool-call path passes the same optional auth
                    data=data,
                    call_type=CallTypes.list_mcp_tools.value,
                    guardrails_only=True,
                ),
            )
        )
    finally:
        record_mcp_guardrail_evaluations(data, litellm_logging_obj)


def _block_reason(exc: Exception) -> str:
    detail: Final[object] = getattr(exc, "detail", None)
    error: Final = _ERROR_DETAIL.validate_python(detail).get("error") if isinstance(detail, Mapping) else None
    if error:
        return str(error)
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _masked_tool(tool: MCPTool, guarded: Mapping[str, object]) -> MCPTool:
    entry: Final[_ServedCatalogEntry] = {
        "description": _OPTIONAL_TEXT.validate_python(guarded.get("mcp_tool_description", tool.description)),
        "input_schema": _JSON_OBJECT.validate_python(guarded.get("mcp_input_schema", tool.input_schema)),
    }
    unchanged: Final = entry["description"] == tool.description and entry["input_schema"] == tool.input_schema
    return tool if unchanged else _with_served_entry(tool, entry)


def _with_served_entry(tool: MCPTool, update: _ServedCatalogEntry) -> MCPTool:
    return tool.model_copy(deep=True, update=update)


def record_mcp_guardrail_evaluations(
    synthetic_llm_data: dict[str, object],  # mutable-ok: `_sync_guardrail_info_to_logging_obj` takes a concrete dict
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> None:
    """Bridge guardrail decision records off an MCP synthetic request onto the request's logger.

    MCP guardrails run against a throwaway LLM-shaped dict from
    ``ProxyLogging._convert_mcp_to_llm_format``, so ``@log_guardrail_information``
    files ``standard_logging_guardrail_information`` in that dict's metadata bucket,
    which ``get_standard_logging_object_payload`` never reads. Native (non-unified)
    guardrails receive no ``logging_obj`` kwarg, so the decorator cannot bridge on
    their behalf; this calls the same helper it would have.

    Only the decision records move. The synthetic request's messages and tool
    arguments stay behind: they can carry end-user data, and the monitor needs none
    of it.
    """
    if litellm_logging_obj is None:
        return

    try:
        _sync_guardrail_info_to_logging_obj(synthetic_llm_data, litellm_logging_obj)
    except Exception as e:  # noqa: BLE001  # callers run this from a `finally` on the block path
        # The breadth is the point. Narrowing to the knowable AttributeError/TypeError
        # would let an unexpected type escape that ``finally`` and replace the guardrail's
        # block with a bookkeeping error.
        verbose_logger.warning("Failed to record MCP guardrail evaluation for logging: %s", e)


def spend_logs_metadata_of(synthetic_llm_data: Mapping[str, object]) -> Mapping[str, object]:
    """A deep copy of the ``spend_logs_metadata`` an MCP synthetic request holds now, empty when no server span key is listed."""
    if not server_span_metadata_keys_listed():
        return MappingProxyType({})
    metadata: Final = as_str_mapping(synthetic_llm_data.get("metadata")) or {}
    values: Final = dict(as_str_mapping(metadata.get("spend_logs_metadata")) or {})
    try:
        return MappingProxyType(copy.deepcopy(values))
    except Exception:  # noqa: BLE001  # a value a guardrail left there may not copy, and the snapshot must not fail the tool call
        return MappingProxyType(values)


def carry_guardrail_spend_logs_metadata(
    before: Mapping[str, object],
    synthetic_llm_data: Mapping[str, object],
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> None:
    """Put the ``spend_logs_metadata`` values a guardrail pass wrote on an MCP synthetic request on the server span.

    No log reads the synthetic request, so without this the span shows only what the request brought.
    """
    if litellm_logging_obj is None or not server_span_metadata_keys_listed():
        return
    try:
        after: Final = (
            as_str_mapping((as_str_mapping(synthetic_llm_data.get("metadata")) or {}).get("spend_logs_metadata")) or {}
        )
        written: Final = {key: value for key, value in after.items() if key not in before or before[key] != value}
        if written:
            litellm_logging_obj.overlay_server_span_spend_logs_metadata(written)
    except Exception as e:  # noqa: BLE001  # callers run this from a `finally` on the block path
        verbose_logger.warning("Failed to keep MCP guardrail spend_logs_metadata for the server span: %s", e)


_Guarded = TypeVar("_Guarded")


def carrying_guardrail_spend_logs_metadata(
    synthetic_llm_data: Mapping[str, object],
    litellm_logging_obj: LiteLLMLoggingObj | None,
    run_guardrails: Callable[[], Awaitable[_Guarded]],
) -> Awaitable[_Guarded]:
    """Run an MCP guardrail pass and keep the ``spend_logs_metadata`` values it wrote for the server span.

    Without a listed key this returns the pass itself, so the call adds no frame to an error the pass raises.
    """
    if not server_span_metadata_keys_listed():
        return run_guardrails()
    return _carried_guardrail_pass(synthetic_llm_data, litellm_logging_obj, run_guardrails)


async def _carried_guardrail_pass(
    synthetic_llm_data: Mapping[str, object],
    litellm_logging_obj: LiteLLMLoggingObj | None,
    run_guardrails: Callable[[], Awaitable[_Guarded]],
) -> _Guarded:
    """A pass that returns a request is read from that request, since a guardrail may return a new one, and a
    pass that raises is read from the synthetic request it was given."""
    before: Final = spend_logs_metadata_of(synthetic_llm_data)
    try:
        guarded: Final = await run_guardrails()
    except BaseException:
        carry_guardrail_spend_logs_metadata(before, synthetic_llm_data, litellm_logging_obj)
        raise
    carry_guardrail_spend_logs_metadata(before, as_str_mapping(guarded) or synthetic_llm_data, litellm_logging_obj)
    return guarded


def keep_request_spend_logs_metadata(
    request_data: Mapping[str, object], litellm_logging_obj: LiteLLMLoggingObj
) -> None:
    """Put a gateway-native tool call's own ``spend_logs_metadata`` on its server span, since the request data its
    logging passes on holds none."""
    if server_span_metadata_keys_listed():
        metadata: Final = as_str_mapping(request_data.get(get_metadata_variable_name_from_kwargs(request_data))) or {}
        litellm_logging_obj.overlay_server_span_spend_logs_metadata(
            as_str_mapping(metadata.get("spend_logs_metadata")) or {}
        )
