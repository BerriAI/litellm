from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypeAliasType, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.reasoning_effort_utils import reasoning_effort_level, requested_thinking
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.llms.fireworks_ai.chat.transformation import FireworksAIConfig
from litellm.llms.openai.chat.gpt_reasoning_transformation import DeferredReasoningDropWarnings
from litellm.types.llms.anthropic import AnthropicMessagesRequest, AnthropicThinkingParam
from litellm.types.utils import LlmProviders
from litellm.utils import get_optional_params

THINKING_SWITCHES: Final = ("reasoning_effort", "thinking", "reasoning", "chat_template_kwargs", "extra_body")
_ANTHROPIC_THINKING_OPTIONS: Final = ("thinking", "output_config")
_CHAT_REASONING_PARAMS: Final = ("reasoning_effort", "thinking")
_OPTIONAL_PARAM_SWITCHES: Final = ("reasoning", "chat_template_kwargs", "extra_body")
_NATIVE_RESPONSES_SWITCHES: Final = ("reasoning_effort", "reasoning")
_ANTHROPIC_REQUEST: Final = TypeAdapter(AnthropicMessagesRequest)
_CHAT_THINKING: Final[TypeAdapter[AnthropicThinkingParam | None]] = TypeAdapter(AnthropicThinkingParam | None)
_SENT_PARAMS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


class _OptionalParamSwitches(TypedDict, total=False):
    reasoning: ReadOnly[object]
    chat_template_kwargs: ReadOnly[object]
    extra_body: ReadOnly[object]


_OPTIONAL_PARAM_SWITCH_VALUES: Final = TypeAdapter(_OptionalParamSwitches)


@dataclass(frozen=True, slots=True)
class ChatCount:
    params: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class MessagesCount:
    options: Mapping[str, JsonValue]
    params: Mapping[str, object]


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
    additional_drop_params: tuple[str, ...]
    thinks_by_default: bool


def _well_formed(name: str, value: object) -> bool:
    match name:
        case "reasoning_effort":
            return reasoning_effort_level(value) is not None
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


def _sent_chat_params(switches: Mapping[str, object], deployment: CountedDeployment) -> Mapping[str, object]:
    if deployment.custom_llm_provider is None:
        return switches
    special_params: Final = _OPTIONAL_PARAM_SWITCH_VALUES.validate_python(
        {name: switches[name] for name in _OPTIONAL_PARAM_SWITCHES if name in switches}
    )
    try:
        sent: Final = get_optional_params(
            model=deployment.model,
            custom_llm_provider=deployment.custom_llm_provider,
            reasoning_effort=switches.get("reasoning_effort"),
            thinking=_chat_thinking(switches.get("thinking")),
            drop_params=True,
            additional_drop_params=list(deployment.additional_drop_params) or None,
            model_info=deployment.model_info,
            _litellm_reasoning_drop_logger=DeferredReasoningDropWarnings(logger=verbose_proxy_logger),
            **special_params,
        )
    except (BadRequestError, TypeError):
        return MappingProxyType({})
    return (
        FireworksAIConfig().map_extra_body_params(optional_params=sent, model=deployment.model)
        if deployment.custom_llm_provider == LlmProviders.FIREWORKS_AI.value
        else _SENT_PARAMS.validate_python(sent)
    )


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
    return {**switches, **{name: sent[name] for name in _CHAT_REASONING_PARAMS if sent.get(name) is not None}}


def _responses_switches(request: Mapping[str, object], deployment: CountedDeployment) -> Mapping[str, object]:
    effort: Final = reasoning_effort_level(request.get("reasoning"))
    bridged: Final = {name: value for name, value in request.items() if name != "reasoning"}
    return thinking_switches(deployment.params, bridged, {} if effort is None else {"reasoning_effort": effort})


def _native_responses_thinking(request: Mapping[str, object], deployment: CountedDeployment) -> bool | None:
    requested: Final = requested_thinking({"reasoning": request.get("reasoning")})
    return (
        requested_thinking({name: deployment.params.get(name) for name in _NATIVE_RESPONSES_SWITCHES})
        if requested is None
        else requested
    )


def _requested_thinking(request: CountedRequest, deployment: CountedDeployment) -> bool | None:
    match request:
        case ChatCount(params=params):
            return requested_thinking(_sent_chat_params(thinking_switches(deployment.params, params), deployment))
        case MessagesCount():
            return requested_thinking(_sent_chat_params(_messages_switches(request, deployment), deployment))
        case ResponsesCount(request=responses_request, native=True):
            return _native_responses_thinking(responses_request, deployment)
        case ResponsesCount(request=responses_request):
            return requested_thinking(_sent_chat_params(_responses_switches(responses_request, deployment), deployment))


def thinks(request: CountedRequest, deployment: CountedDeployment) -> bool:
    requested: Final = _requested_thinking(request, deployment)
    return deployment.thinks_by_default if requested is None else requested
