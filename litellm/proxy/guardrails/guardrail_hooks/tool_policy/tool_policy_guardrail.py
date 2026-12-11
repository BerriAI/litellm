"""
Tool Policy Guardrail

Reads input_policy / output_policy from LiteLLM_ToolTable and enforces them.

Input policy values:
  "untrusted" - allow through (default for newly discovered tools)
  "trusted"   - only allow if conversation contains no untrusted tool output
  "blocked"   - raise HTTPException, preventing the tool call

Output policy values:
  "untrusted" - output may be tainted (default)
  "trusted"   - output is verified safe

Configuration in proxy config YAML:
  guardrails:
    - guardrail_name: "tool_policy"
      litellm_params:
        guardrail: tool_policy
        mode: post_call
"""

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Optional

from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import TypedDict, Unpack

from litellm._logging import verbose_proxy_logger
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    nested_tool_member_names,
    replayed_tool_search_tool_names,
)
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.proxy.guardrails.tool_name_extraction import extract_request_tool_names
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

GUARDRAIL_NAME: Final = "tool_policy"
_REQUEST_DATA: Final = TypeAdapter(object)
_MCP_CALL_NAMES_KEY: Final = "mcp_tool_call_names"
_STAMPED_NAMES: Final = TypeAdapter(tuple[str, ...])


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    """Base-class constructor options this guardrail forwards untouched to CustomGuardrail."""


def _function_tool_name(tool: object) -> str | None:
    match tool:
        case {"function": {"name": str(name)}}:
            return name
        case _:
            return None


def _attribute(source: object, name: str) -> object:
    return getattr(source, name, None)


def _get_request_object_permission_ids(
    request_data: Mapping[str, object],
) -> tuple[str | None, str | None]:
    """Extract object_permission_id and team_object_permission_id from request_data."""
    if not request_data:
        return None, None
    for key in ("litellm_metadata", "metadata"):
        meta = request_data.get(key)
        if not isinstance(meta, dict):
            continue
        auth = meta.get("user_api_key_auth")
        if auth is not None and hasattr(auth, "object_permission_id"):
            key_op = _attribute(auth, "object_permission_id")
            team_op = _attribute(auth, "team_object_permission_id")
            if key_op is not None or team_op is not None:
                return (
                    str(key_op).strip() if key_op else None,
                    str(team_op).strip() if team_op else None,
                )
        key_op = meta.get("user_api_key_object_permission_id")
        team_op = meta.get("user_api_key_team_object_permission_id")
        if key_op is not None or team_op is not None:
            return (
                str(key_op).strip() if key_op else None,
                str(team_op).strip() if team_op else None,
            )
    return None, None


def _stamped_mcp_call_names(data: Mapping[str, object]) -> tuple[str, ...]:
    names: Final = data.get(_MCP_CALL_NAMES_KEY)
    return _STAMPED_NAMES.validate_python(names) if isinstance(names, tuple) else ()


def _get_request_route_from_data(request_data: dict) -> str | None:
    """Get request route from request_data (metadata or top-level)."""
    route: Final = request_data.get("user_api_key_request_route")
    if route:
        return route
    meta: Final = request_data.get("metadata") or request_data.get("litellm_metadata") or {}
    return meta.get("user_api_key_request_route")


def _resolve_tool_names_from_messages(messages: list[dict]) -> dict[str, str]:
    """
    Build a map of tool_call_id -> tool_name from assistant messages' tool_calls.
    Used to resolve which tool produced each tool result in the conversation.
    """
    mapping: Final[dict[str, str]] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls") or []
        for tc in tool_calls:
            if isinstance(tc, dict):
                tc_id = tc.get("id")
                fn = (tc.get("function") or {}).get("name")
            else:
                tc_id = getattr(tc, "id", None)
                fn_obj: object = getattr(tc, "function", None)
                fn = getattr(fn_obj, "name", None) if fn_obj else None
            if tc_id and fn:
                mapping[tc_id] = fn
    return mapping


class ToolPolicyGuardrail(CustomGuardrail):
    """
    Guardrail that enforces per-tool input/output policies from the in-memory
    ToolPolicyRegistry (synced from DB).
    """

    reads_request_text: ClassVar[bool] = False

    def __init__(self, *, apply_to_mcp_calls: bool = True, **kwargs: Unpack[_CustomGuardrailOptions]) -> None:
        if "supported_event_hooks" not in kwargs:
            kwargs["supported_event_hooks"] = [
                GuardrailEventHooks.pre_call,
                GuardrailEventHooks.post_call,
                GuardrailEventHooks.during_call,
                GuardrailEventHooks.pre_mcp_call,
            ]
        super().__init__(**kwargs)
        self.apply_to_mcp_calls: Final = apply_to_mcp_calls

    def should_run_guardrail(self, data: Mapping[str, object], event_type: GuardrailEventHooks) -> bool:
        if event_type is GuardrailEventHooks.pre_mcp_call and (
            not self.apply_to_mcp_calls or not _stamped_mcp_call_names(data)
        ):
            return False
        return super().should_run_guardrail(data, event_type)  # pyright: ignore[reportUnknownMemberType]  # base should_run_guardrail's data param is unannotated

    def runs_on_mcp_events(self, events: Iterable[GuardrailEventHooks]) -> bool:
        return self.apply_to_mcp_calls and super().runs_on_mcp_events(events)

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        """
        Enforce input_policy and output_policy trust chain on request tools / response tool_calls.
        """
        if input_type == "request":
            stamped_names: Final = _stamped_mcp_call_names(request_data)  # pyright: ignore[reportUnknownArgumentType]  # request_data is the hook's untyped data dict
            # An MCP call is matched on its server-qualified names only, so a bare chat-tool row
            # does not match same-named tools on every server.
            tool_names = (
                list(stamped_names)
                if stamped_names
                else list(
                    dict.fromkeys(
                        (
                            *(name for name in map(_function_tool_name, inputs.get("tools") or []) if name),
                            *(
                                extract_request_tool_names(route, request_data)
                                if (route := _get_request_route_from_data(request_data))
                                else ()
                            ),
                            *replayed_tool_search_tool_names(request := _REQUEST_DATA.validate_python(request_data)),
                            *nested_tool_member_names(request),
                        )
                    )
                )
            )
        else:
            tool_calls: Final = inputs.get("tool_calls") or []
            tool_names = []
            for tc in tool_calls:
                fn = None
                if isinstance(tc, dict):
                    fn = (tc.get("function") or {}).get("name")
                elif hasattr(tc, "function"):
                    fn = getattr(tc.function, "name", None)
                if fn:
                    tool_names.append(fn)

        if not tool_names:
            return inputs

        (
            object_permission_id,
            team_object_permission_id,
        ) = _get_request_object_permission_ids(request_data)
        from litellm.proxy.db.tool_registry_writer import get_tool_policy_registry

        registry: Final = get_tool_policy_registry()
        if not registry.is_initialized():
            return inputs

        # Stage 1: Check for blocked tools (input_policy=blocked or per-key/team override)
        policy_map: Final = registry.get_effective_policies(
            tool_names,
            object_permission_id=object_permission_id,
            team_object_permission_id=team_object_permission_id,
        )
        blocked: Final = [name for name in tool_names if policy_map.get(name) == "blocked"]
        if blocked:
            verbose_proxy_logger.warning(
                "ToolPolicyGuardrail: blocking tool(s) %s (input_policy=blocked)",
                blocked,
            )
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Violated tool policy",
                    "blocked_tools": blocked,
                    "message": f"Tool(s) {blocked} are blocked by policy.",
                },
            )

        # Stage 2: Trust chain enforcement (response path only)
        # For each tool with input_policy=trusted, check if conversation
        # contains output from tools with output_policy=untrusted
        if input_type == "response":
            trusted_input_tools: Final = [name for name in tool_names if policy_map.get(name) == "trusted"]
            if trusted_input_tools:
                messages: Final = request_data.get("messages") or []
                tc_id_to_name: Final = _resolve_tool_names_from_messages(messages)

                untrusted_sources: Final[list[str]] = []
                for msg in messages:
                    if msg.get("role") != "tool":
                        continue
                    tool_call_id = msg.get("tool_call_id")
                    source_tool = tc_id_to_name.get(tool_call_id, "") if tool_call_id else ""
                    if not source_tool:
                        continue
                    if registry.get_output_policy(source_tool) == "untrusted":
                        if source_tool not in untrusted_sources:
                            untrusted_sources.append(source_tool)

                if untrusted_sources:
                    verbose_proxy_logger.warning(
                        "ToolPolicyGuardrail: trust chain violation — %s require trusted input "
                        "but conversation has untrusted output from %s",
                        trusted_input_tools,
                        untrusted_sources,
                    )
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": "Violated tool policy",
                            "blocked_tools": trusted_input_tools,
                            "untrusted_sources": untrusted_sources,
                            "message": (
                                f"{', '.join(trusted_input_tools)} requires trusted input but "
                                f"conversation contains untrusted output from {', '.join(untrusted_sources)}."
                            ),
                        },
                    )

        return inputs
