from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from openai.types.responses import ResponseFunctionToolCall
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.exceptions import UnsupportedParamsError
from litellm.llms.openai.chat.gpt_reasoning_transformation import unsupported_reasoning_effort_message
from litellm.llms.openai.responses.transformation import drops_params
from litellm.llms.vertex_ai.responses.publisher import FIELDS, OBJECTS, VertexResponsesPublisher, tool_types
from litellm.types.router import GenericLiteLLMParams

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging

_MUSE_PREFIX: Final = "meta/muse-"
_STORED_RESPONSE_PARAMS: Final = frozenset({"background", "conversation", "previous_response_id"})
_MUSE_TOOL_TYPES: Final = frozenset({"function", "namespace"})
NO_NAMESPACES: Final[Mapping[str, frozenset[str]]] = MappingProxyType({})
MUSE_CHAT_PARAMS: Final = (
    "max_tokens",
    "max_completion_tokens",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
    "reasoning_effort",
    "user",
    "store",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "extra_headers",
)


class _SentMember(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str | None = None


class _SentTool(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: str | None = None
    name: str | None = None
    tools: tuple[_SentMember, ...] = ()


class _SentRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    tools: tuple[_SentTool, ...] = ()


class _SentArgs(BaseModel):
    model_config = ConfigDict(frozen=True)
    complete_input_dict: _SentRequest = _SentRequest()


class _LoggedCall(BaseModel):
    model_config = ConfigDict(frozen=True)
    additional_args: _SentArgs = _SentArgs()


def is_vertex_muse_model(model: str | None) -> bool:
    return (model or "").removeprefix("vertex_ai/").startswith(_MUSE_PREFIX)


def _reasoning_fields(reasoning: object) -> Mapping[str, object]:
    return FIELDS.validate_python(reasoning) if isinstance(reasoning, Mapping) else {}


def _refused_reasoning_effort(model: str, reasoning: Mapping[str, object]) -> str | None:
    from litellm.utils import is_explicitly_disabled_factory

    effort: Final = reasoning.get("effort")
    if not isinstance(effort, str):
        return None
    disabled: Final = is_explicitly_disabled_factory(
        model=f"vertex_ai/{model.removeprefix('vertex_ai/')}",
        custom_llm_provider=None,
        key=f"supports_{effort}_reasoning_effort",
    )
    return effort if disabled else None


def _refuse_reasoning_effort(model: str, refused_effort: str | None, drops_unsupported: bool) -> None:
    if refused_effort is not None and not drops_unsupported:
        raise UnsupportedParamsError(
            status_code=400,
            message=unsupported_reasoning_effort_message("reasoning.effort", refused_effort, model),
        )


def _without_effort(reasoning: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in reasoning.items() if key != "effort"}


def _namespace_members(namespace: Mapping[str, object]) -> tuple[object, ...]:
    members: Final = namespace.get("tools")
    return OBJECTS.validate_python(members) if isinstance(members, list | tuple) else ()


def _refused_member_type(member: object) -> str | None:
    if not isinstance(member, Mapping):
        return None
    member_type: Final = FIELDS.validate_python(member).get("type")
    return None if member_type == "function" else str(member_type)


def _refused_tool_types(tool: object) -> tuple[str, ...]:
    if not isinstance(tool, Mapping):
        return ()
    fields: Final = FIELDS.validate_python(tool)
    tool_type: Final = fields.get("type")
    if tool_type == "namespace":
        return tuple(filter(None, map(_refused_member_type, _namespace_members(fields))))
    return () if tool_type in _MUSE_TOOL_TYPES else (str(tool_type),)


def _muse_tool(tool: object) -> object | None:
    if not _refused_tool_types(tool):
        return tool
    fields: Final = FIELDS.validate_python(tool)
    if fields.get("type") != "namespace":
        return None
    members: Final = tuple(member for member in _namespace_members(fields) if _refused_member_type(member) is None)
    return {**fields, "tools": members} if members else None


def _muse_tools(tools: object) -> tuple[object, ...] | None:
    if not isinstance(tools, list | tuple):
        return None
    return tuple(kept for kept in map(_muse_tool, OBJECTS.validate_python(tools)) if kept is not None)


def _muse_request_params(
    model: str, params: Mapping[str, object], litellm_params: GenericLiteLLMParams
) -> Mapping[str, object]:
    drops_unsupported: Final = drops_params(litellm_params)
    if params.get("store") is True and not drops_unsupported:
        raise UnsupportedParamsError(
            status_code=400,
            message="Vertex Muse supports stateless Responses requests only. Set store=False or drop_params=True.",
        )
    if MUSE_PUBLISHER.refuses_location(litellm_params) and not drops_unsupported:
        raise UnsupportedParamsError(
            status_code=400,
            message="Vertex Muse is served from the global location only. Set vertex_location to global "
            "or drop_params=True.",
        )
    truncates: Final = params.get("truncation") not in (None, "disabled")
    if truncates and not drops_unsupported:
        raise UnsupportedParamsError(
            status_code=400,
            message="Vertex Muse supports only truncation='disabled'. Set drop_params=True to omit it.",
        )
    tool_choice: Final = params.get("tool_choice")
    if tool_choice is not None and tool_choice != "auto" and not drops_unsupported:
        raise UnsupportedParamsError(
            status_code=400,
            message=(
                "Vertex Muse supports only tool_choice='auto'. Set drop_params=True to normalize unsupported choices."
            ),
        )
    reasoning: Final = _reasoning_fields(params.get("reasoning"))
    refused_effort: Final = _refused_reasoning_effort(model, reasoning)
    _refuse_reasoning_effort(model, refused_effort, drops_unsupported)
    unsupported_tool_types: Final = tool_types(params.get("tools"), _refused_tool_types)
    if unsupported_tool_types and not drops_unsupported:
        raise UnsupportedParamsError(
            status_code=400,
            message=(
                "Vertex Muse supports only function and namespace tools, got "
                + ", ".join(unsupported_tool_types)
                + ". Set drop_params=True to omit them."
            ),
        )
    kept_reasoning: Final = _without_effort(reasoning)
    kept_tools: Final = _muse_tools(params.get("tools")) if drops_unsupported else None
    dropped_params: Final = (
        (_STORED_RESPONSE_PARAMS if drops_unsupported else frozenset[str]())
        | ({"tools"} if tool_choice == "none" or kept_tools == () else frozenset[str]())
        | ({"truncation"} if truncates else frozenset[str]())
        | ({"reasoning"} if refused_effort is not None else frozenset[str]())
    )
    tool_params: Final = {key: value for key, value in params.items() if key not in dropped_params}
    return {
        **tool_params,
        **({"tools": kept_tools} if kept_tools and "tools" in tool_params else {}),
        **({"tool_choice": "auto"} if tool_choice is not None else {}),
        **({"reasoning": kept_reasoning} if refused_effort is not None and kept_reasoning else {}),
    }


MUSE_PUBLISHER: Final = VertexResponsesPublisher(
    name="meta",
    locations=("global",),
    chat_params=MUSE_CHAT_PARAMS,
    unsupported_params=_STORED_RESPONSE_PARAMS,
    checked_params=_muse_request_params,
    fixed_fields=MappingProxyType({"store": False}),
    splits_namespaced_calls=True,
    compact_sends_bare_model=False,
)


def sent_namespaces(logging_obj: "Logging") -> Mapping[str, frozenset[str]]:
    try:
        tools: Final = _LoggedCall.model_validate(
            logging_obj.model_call_details
        ).additional_args.complete_input_dict.tools
    except ValidationError:
        return NO_NAMESPACES
    return {
        tool.name: frozenset(member.name for member in tool.tools if member.name)
        for tool in tools
        if tool.type == "namespace" and tool.name
    }


def _split_member_name(name: str, namespaces: Mapping[str, frozenset[str]]) -> tuple[str, str] | None:
    return next(
        (
            (namespace, name.removeprefix(f"{namespace}."))
            for namespace, members in namespaces.items()
            if name.startswith(f"{namespace}.") and name.removeprefix(f"{namespace}.") in members
        ),
        None,
    )


def namespaced_call(item: object, namespaces: Mapping[str, frozenset[str]]) -> object:
    if isinstance(item, ResponseFunctionToolCall):
        typed_split: Final = None if item.namespace else _split_member_name(item.name, namespaces)
        return (
            item
            if typed_split is None
            else item.model_copy(update={"namespace": typed_split[0], "name": typed_split[1]})
        )
    if not isinstance(item, Mapping):
        return item
    fields: Final = FIELDS.validate_python(item)
    name: Final = fields.get("name")
    split: Final = (
        _split_member_name(name, namespaces)
        if fields.get("type") == "function_call" and not fields.get("namespace") and isinstance(name, str)
        else None
    )
    return fields if split is None else {**fields, "namespace": split[0], "name": split[1]}


def _namespaced_output(response: object, namespaces: Mapping[str, frozenset[str]]) -> object:
    if not isinstance(response, Mapping):
        return response
    fields: Final = FIELDS.validate_python(response)
    output: Final = fields.get("output")
    if not isinstance(output, list | tuple):
        return fields
    return {**fields, "output": tuple(namespaced_call(item, namespaces) for item in OBJECTS.validate_python(output))}


def namespaced_event(chunk: Mapping[str, object], namespaces: Mapping[str, frozenset[str]]) -> Mapping[str, object]:
    return {
        **chunk,
        **({"item": namespaced_call(chunk["item"], namespaces)} if "item" in chunk else {}),
        **({"response": _namespaced_output(chunk["response"], namespaces)} if "response" in chunk else {}),
    }
