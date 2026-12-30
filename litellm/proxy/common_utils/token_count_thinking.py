from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypeAliasType, TypedDict

from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.constants import DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_values, is_nested_path
from litellm.litellm_core_utils.reasoning_effort_capability import (
    RequestedReasoningEffort,
    reasoning_effort_needs_allowing,
    resolve_chat_reasoning,
    resolve_deployment_reasoning_effort,
)
from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_effort_level, requested_thinking
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.anthropic.messages.adapters.handler import model_info_with_request_base_model
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.llms.anthropic.messages.native.handler import with_deployment_output_effort
from litellm.llms.anthropic.messages.native.utils import AnthropicMessagesRequestUtils
from litellm.llms.anthropic.messages.utils import normalize_reasoning_effort_value
from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig
from litellm.llms.fireworks_ai.chat.transformation import FireworksAIConfig
from litellm.responses.bridge_check import responses_api_bridge_check, serves_only_responses
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.anthropic import AnthropicMessagesRequest, AnthropicThinkingParam
from litellm.types.router import GenericLiteLLMParams
from litellm.types.token_count import TokenCountThinkingSwitch
from litellm.types.utils import LlmProviders
from litellm.utils import get_optional_params

THINKING_SWITCHES: Final = (
    "reasoning_effort",
    "thinking",
    "reasoning",
    "chat_template_kwargs",
    "chat_template_args",
    "extra_body",
)
_ANTHROPIC_THINKING_OPTIONS: Final = ("thinking", "output_config")
_CHAT_REASONING_PARAMS: Final = ("reasoning_effort", "thinking")
_NATIVE_MESSAGES_MAX_TOKENS: Final = DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET + 1
_OPTIONAL_PARAM_SWITCHES: Final = ("reasoning", "chat_template_kwargs", "chat_template_args", "extra_body")
_NATIVE_RESPONSES_SWITCHES: Final = ("reasoning_effort", "reasoning", "extra_body")
_FIELD_SWITCHES: Final = ("reasoning_effort", "thinking")
_OBJECT_SWITCHES: Final = (
    ("reasoning", ("effort", "enabled")),
    ("chat_template_kwargs", ("thinking", "enable_thinking")),
    ("chat_template_args", ("thinking", "enable_thinking")),
)
_HOSTS_READING_MINIMAL_EFFORT_AS_OFF: Final = frozenset({LlmProviders.SAIL.value})
_SWITCH_FIELDS: Final = (*_FIELD_SWITCHES, *(name for name, _ in _OBJECT_SWITCHES))
_ANTHROPIC_REQUEST: Final = TypeAdapter(AnthropicMessagesRequest)
_CHAT_THINKING: Final[TypeAdapter[AnthropicThinkingParam | None]] = TypeAdapter(AnthropicThinkingParam | None)
_SENT_PARAMS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


class _OptionalParamSwitches(TypedDict, total=False):
    reasoning: ReadOnly[object]
    chat_template_kwargs: ReadOnly[object]
    chat_template_args: ReadOnly[object]
    extra_body: ReadOnly[object]


_OPTIONAL_PARAM_SWITCH_VALUES: Final = TypeAdapter(_OptionalParamSwitches)


class _DiscardedLogs:
    def warning(self, msg: str, /, *args: object, extra: Mapping[str, object] | None = None) -> None:
        return None

    def info(self, msg: str, /, *args: object, extra: Mapping[str, object] | None = None) -> None:
        return None


@dataclass(frozen=True, slots=True)
class ChatCount:
    params: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class NativeMessages:
    config: BaseAnthropicMessagesConfig
    custom_llm_provider: str


@dataclass(frozen=True, slots=True)
class MessagesCount:
    options: Mapping[str, JsonValue]
    params: Mapping[str, object]
    native: NativeMessages | None


@dataclass(frozen=True, slots=True)
class ResponsesCount:
    request: Mapping[str, object]
    native: bool


CountedRequest = TypeAliasType("CountedRequest", ChatCount | MessagesCount | ResponsesCount)


@dataclass(frozen=True, slots=True)
class CountedDeployment:
    model: str
    custom_llm_provider: str | None
    params: Mapping[str, object]
    model_info: Mapping[str, object] | None
    base_model: str | None
    model_group: str | None
    drop_params: bool
    additional_drop_params: tuple[str, ...]
    allowed_openai_params: tuple[str, ...]
    thinks_by_default: bool
    host_switches: frozenset[TokenCountThinkingSwitch]
    responses_host_switches: frozenset[TokenCountThinkingSwitch]


def _well_formed(name: str, value: object) -> bool:
    match name:
        case "reasoning_effort":
            return isinstance(value, bool) or reasoning_effort_level(value) is not None
        case _:
            return as_str_mapping(value) is not None


def _last_set(layers: tuple[Mapping[str, object], ...], name: str) -> object:
    return next((layer[name] for layer in reversed(layers) if _well_formed(name, layer.get(name))), None)


def thinking_switches(*layers: Mapping[str, object]) -> Mapping[str, object]:
    return {name: value for name in THINKING_SWITCHES if (value := _last_set(layers, name)) is not None}


def _chat_thinking(value: object) -> AnthropicThinkingParam | None:
    try:
        return _CHAT_THINKING.validate_python(value)
    except ValidationError:
        return None


def _requested_effort(value: object) -> RequestedReasoningEffort:
    return value if isinstance(value, str) else as_str_mapping(value)


def _switch_fields(sent: Mapping[str, object]) -> Mapping[str, object]:
    fields: Final = {name: sent[name] for name in _SWITCH_FIELDS if name in sent}
    extra_body: Final = as_str_mapping(sent.get("extra_body"))
    if extra_body is None:
        return fields
    return {**fields, "extra_body": {name: extra_body[name] for name in _SWITCH_FIELDS if name in extra_body}}


def _sent_chat_params(
    switches: Mapping[str, object], deployment: CountedDeployment, *, may_bridge_to_responses: bool
) -> Mapping[str, object]:
    provider: Final = deployment.custom_llm_provider
    if provider is None:
        return switches
    special_params: Final = _OPTIONAL_PARAM_SWITCH_VALUES.validate_python(
        {name: switches[name] for name in _OPTIONAL_PARAM_SWITCHES if name in switches}
    )
    bridge_model_info, model = responses_api_bridge_check(
        model=deployment.model, custom_llm_provider=provider, deployment_model_info=deployment.model_info
    )
    bridges_to_responses: Final = bridge_model_info.get("mode") == "responses" and (
        may_bridge_to_responses or serves_only_responses(model, provider)
    )
    requested_effort: Final = switches.get("reasoning_effort")
    reasoning: Final = resolve_chat_reasoning(
        _requested_effort(requested_effort),
        _chat_thinking(switches.get("thinking")),
        None,
        model=model,
        custom_llm_provider=provider,
        deployment_model_info=deployment.model_info,
        model_group=deployment.model_group,
        drop_params=deployment.drop_params,
        remap_logger=_DiscardedLogs(),
    )
    allowed: Final = (
        (*deployment.allowed_openai_params, "reasoning_effort")
        if bridges_to_responses
        or reasoning_effort_needs_allowing(
            reasoning.effort, model=model, custom_llm_provider=provider, base_model=deployment.base_model
        )
        else deployment.allowed_openai_params
    )
    nested_drops: Final = tuple(path for path in deployment.additional_drop_params if is_nested_path(path))
    flat_drops: Final = [path for path in deployment.additional_drop_params if not is_nested_path(path)]
    try:
        sent: Final = get_optional_params(
            model=model,
            custom_llm_provider=provider,
            reasoning_effort=requested_effort if isinstance(requested_effort, bool) else reasoning.effort.value,
            thinking=_chat_thinking(reasoning.thinking),
            drop_params=True,
            additional_drop_params=flat_drops or None,
            allowed_openai_params=list(allowed) or None,
            base_model=deployment.base_model,
            model_info=deployment.model_info,
            _litellm_reasoning_drop_logger=_DiscardedLogs(),
            **special_params,
        )
    except (BadRequestError, TypeError):
        return MappingProxyType({})
    kept: Final = delete_nested_values(_switch_fields(sent), nested_drops) if nested_drops else sent
    return (
        FireworksAIConfig().map_extra_body_params(optional_params=kept, model=model)
        if provider == LlmProviders.FIREWORKS_AI.value
        else _SENT_PARAMS.validate_python(kept)
    )


def _object_read_by_host(
    value: object, name: str, keys: tuple[str, ...], host_switches: frozenset[TokenCountThinkingSwitch]
) -> Mapping[str, object]:
    fields: Final = as_str_mapping(value) or {}
    return {key: fields[key] for key in keys if key in fields and f"{name}.{key}" in host_switches}


def _wire_body(sent: Mapping[str, object]) -> Mapping[str, object]:
    return {**sent, **(as_str_mapping(sent.get("extra_body")) or {})}


def _read_by_host(
    sent: Mapping[str, object], host_switches: frozenset[TokenCountThinkingSwitch]
) -> Mapping[str, object]:
    body: Final = _wire_body(sent)
    fields: Final = {name: body[name] for name in _FIELD_SWITCHES if name in body and name in host_switches}
    objects: Final = {
        name: _object_read_by_host(body.get(name), name, keys, host_switches) for name, keys in _OBJECT_SWITCHES
    }
    return {**fields, **objects}


def _thinking_read_by_host(read: Mapping[str, object]) -> bool | None:
    states: Final = (
        requested_thinking(read),
        requested_thinking({"chat_template_kwargs": read.get("chat_template_args")}),
    )
    return False if False in states else (True if True in states else None)


def _anthropic_request(options: Mapping[str, JsonValue], model: str) -> AnthropicMessagesRequest | None:
    try:
        return _ANTHROPIC_REQUEST.validate_python({**options, "model": model, "messages": []})
    except ValidationError:
        return None


def _messages_request(options: Mapping[str, JsonValue], model: str) -> AnthropicMessagesRequest:
    well_formed: Final = {
        name: options[name]
        for name in _ANTHROPIC_THINKING_OPTIONS
        if name in options and _anthropic_request({name: options[name]}, model) is not None
    }
    return _ANTHROPIC_REQUEST.validate_python({**well_formed, "model": model, "messages": []})


def _messages_switches(request: MessagesCount, deployment: CountedDeployment) -> Mapping[str, object]:
    switches: Final = thinking_switches(deployment.params, request.params)
    deployment_effort: Final = switches.get("reasoning_effort")
    translated, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(
        _messages_request(request.options, deployment.model),
        custom_llm_provider=deployment.custom_llm_provider,
        deployment_model_info=deployment.model_info,
        translate_bare_output_effort=deployment_effort is None,
        default_effort=reasoning_effort_level(deployment_effort),
    )
    sent: Final = _SENT_PARAMS.validate_python(translated)
    merged: Final = {**switches, **{name: sent[name] for name in _CHAT_REASONING_PARAMS if sent.get(name) is not None}}
    effort: Final = merged.get("reasoning_effort")
    return merged if effort is None else {**merged, "reasoning_effort": _normalized_effort(effort, deployment)}


def _normalized_effort(effort: object, deployment: CountedDeployment) -> object:
    model_info: Final = model_info_with_request_base_model(
        {"model_info": deployment.model_info, "base_model": deployment.base_model}
    )

    def normalized(level: str) -> str:
        return normalize_reasoning_effort_value(level, deployment.model, deployment.custom_llm_provider, model_info)

    options: Final = as_str_mapping(effort)
    match effort, None if options is None else options.get("effort"):
        case str() as level, _:
            return normalized(level)
        case _, str() as level:
            return {**(options or {}), "effort": normalized(level)}
        case _:
            return effort


def _native_messages_sent(
    request: MessagesCount, deployment: CountedDeployment, native: NativeMessages
) -> Mapping[str, object]:
    effort: Final = _last_set((deployment.params, request.params), "reasoning_effort")
    params: Final = {
        **{name: request.options[name] for name in _ANTHROPIC_THINKING_OPTIONS if name in request.options},
        **({} if effort is None else {"reasoning_effort": effort}),
        "max_tokens": _NATIVE_MESSAGES_MAX_TOKENS,
    }
    try:
        requested: Final = AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
            params,
            model=deployment.model,
            drop_params=deployment.drop_params,
            custom_llm_provider=native.custom_llm_provider,
            additional_drop_params=deployment.additional_drop_params,
        )
        with_effort: Final = with_deployment_output_effort(
            requested,
            model=deployment.model,
            custom_llm_provider=native.custom_llm_provider,
            kwargs={"model_info": deployment.model_info, "metadata": {"model_group": deployment.model_group}},
            drop_params=deployment.drop_params,
        )
        return native.config.transform_anthropic_messages_request(
            model=deployment.model,
            messages=[],
            anthropic_messages_optional_request_params=dict(with_effort),
            litellm_params=GenericLiteLLMParams(drop_params=deployment.drop_params),
            headers={},
        )
    except (AnthropicError, BadRequestError):
        return MappingProxyType({})


def _native_messages_thinking(
    request: MessagesCount, deployment: CountedDeployment, native: NativeMessages
) -> bool | None:
    return requested_thinking({"thinking": _native_messages_sent(request, deployment, native).get("thinking")})


def _messages_thinking(request: MessagesCount, deployment: CountedDeployment) -> bool | None:
    if request.native is None:
        return _host_thinking(_messages_switches(request, deployment), deployment, may_bridge_to_responses=True)
    return _native_messages_thinking(request, deployment, request.native)


def _responses_switches(request: Mapping[str, object], deployment: CountedDeployment) -> Mapping[str, object]:
    effort: Final = reasoning_effort_level(request.get("reasoning"))
    bridged: Final = {name: value for name, value in request.items() if name != "reasoning"}
    return thinking_switches(deployment.params, bridged, {} if effort is None else {"reasoning_effort": effort})


def _native_responses_sent(request: Mapping[str, object], deployment: CountedDeployment) -> Mapping[str, object]:
    switches: Final = {
        name: value
        for name in _NATIVE_RESPONSES_SWITCHES
        if (value := _last_set((deployment.params, request), name)) is not None
    }
    effort: Final = switches.get("reasoning_effort")
    requested: Final = switches.get(
        "reasoning",
        None
        if effort is None
        else LiteLLMResponsesTransformationHandler().map_reasoning_effort(
            effort, deployment.model, deployment.custom_llm_provider
        ),
    )
    reasoning: Final = resolve_deployment_reasoning_effort(
        _requested_effort(requested),
        model=deployment.model,
        custom_llm_provider=deployment.custom_llm_provider,
        deployment_model_info=deployment.model_info,
        model_group=deployment.model_group,
        drop_params=deployment.drop_params,
        remap_logger=_DiscardedLogs(),
    ).value
    kept: Final = ResponsesAPIRequestUtils.get_requested_response_api_optional_param(
        {"reasoning": reasoning, "additional_drop_params": deployment.additional_drop_params}
    )
    sent: Final = (("reasoning", kept.get("reasoning")), ("extra_body", switches.get("extra_body")))
    return {name: value for name, value in sent if value is not None}


def _native_responses_thinking(request: Mapping[str, object], deployment: CountedDeployment) -> bool | None:
    return _thinking_read_by_host(
        _read_by_host(_native_responses_sent(request, deployment), deployment.responses_host_switches)
    )


def _host_thinking(
    switches: Mapping[str, object], deployment: CountedDeployment, *, may_bridge_to_responses: bool
) -> bool | None:
    read: Final = _read_by_host(
        _sent_chat_params(switches, deployment, may_bridge_to_responses=may_bridge_to_responses),
        deployment.host_switches,
    )
    reads_effort_as_off: Final = (
        deployment.custom_llm_provider in _HOSTS_READING_MINIMAL_EFFORT_AS_OFF
        and read.get("reasoning_effort") == "minimal"
    )
    return _thinking_read_by_host({**read, "reasoning_effort": "none"} if reads_effort_as_off else read)


def _requested_thinking(request: CountedRequest, deployment: CountedDeployment) -> bool | None:
    match request:
        case ChatCount(params=params):
            return _host_thinking(
                thinking_switches(deployment.params, params), deployment, may_bridge_to_responses=True
            )
        case MessagesCount():
            return _messages_thinking(request, deployment)
        case ResponsesCount(request=responses_request, native=True):
            return _native_responses_thinking(responses_request, deployment)
        case ResponsesCount(request=responses_request):
            return _host_thinking(
                _responses_switches(responses_request, deployment), deployment, may_bridge_to_responses=False
            )


def thinks(request: CountedRequest, deployment: CountedDeployment) -> bool:
    requested: Final = _requested_thinking(request, deployment)
    return deployment.thinks_by_default if requested is None else requested


def _sent_effort(
    switches: Mapping[str, object], deployment: CountedDeployment, *, may_bridge_to_responses: bool
) -> str | None:
    return reasoning_effort_level(
        _wire_body(_sent_chat_params(switches, deployment, may_bridge_to_responses=may_bridge_to_responses)).get(
            "reasoning_effort"
        )
    )


def host_reasoning_effort(request: CountedRequest, deployment: CountedDeployment) -> str | None:
    match request:
        case ChatCount(params=params):
            return _sent_effort(thinking_switches(deployment.params, params), deployment, may_bridge_to_responses=True)
        case MessagesCount(native=None):
            return _sent_effort(_messages_switches(request, deployment), deployment, may_bridge_to_responses=True)
        case ResponsesCount(request=responses_request, native=False):
            return _sent_effort(
                _responses_switches(responses_request, deployment), deployment, may_bridge_to_responses=False
            )
        case MessagesCount() | ResponsesCount():
            return None
