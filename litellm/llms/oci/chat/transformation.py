"""
OCI Generative AI — chat transformation orchestrator.

This module wires together the Cohere-specific and Generic-model helpers to
implement the LiteLLM BaseConfig interface.  Heavy-lifting lives in:

  - :mod:`litellm.llms.oci.chat.cohere`  — Cohere message/tool/response logic
  - :mod:`litellm.llms.oci.chat.generic` — Generic message/tool/response logic
  - :mod:`litellm.llms.oci.common_utils` — auth, signing, schema utilities
"""

import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import httpx
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.constants import DEFAULT_OCI_CHAT_MAX_TOKENS
from litellm.litellm_core_utils.allowed_tools_tool_choice import HostedMcpToolHandling
from litellm.litellm_core_utils.core_helpers import chunk_usage, decoded_json_object
from litellm.litellm_core_utils.logging_utils import track_llm_api_timing
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    merge_consecutive_system_messages,
    messages_with_file_parts_as_image_urls,
    system_messages_first,
)
from litellm.litellm_core_utils.reasoning_effort_capability import (
    configured_reasoning_effort_rounding,
    declared_reasoning_efforts_for_map_key,
)
from litellm.litellm_core_utils.reasoning_effort_strength import (
    DEFAULT_REASONING_EFFORT,
    ReasoningEffortRounding,
    nearest_declared_reasoning_effort,
)
from litellm.litellm_core_utils.reasoning_effort_utils import warn_dropped_reasoning
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.litellm_core_utils.tool_fields import tool_params_without_hosted_mcp
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseConfig, BaseLLMException
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
    version,
)
from litellm.llms.oci.chat.cohere import (
    adapt_messages_to_cohere_standard,
    adapt_tool_definitions_to_cohere_standard,
    extract_text_content,
    handle_cohere_response,
    handle_cohere_stream_chunk,
)
from litellm.llms.oci.chat.generic import (
    adapt_messages_to_generic_oci_standard,
    adapt_tool_definition_to_oci_standard,
    handle_generic_response,
    handle_generic_stream_chunk,
)
from litellm.llms.oci.common_utils import (
    OCI_API_VERSION,
    OCIError,
    OCIRequestWrapper,  # re-exported for backwards compatibility
    get_oci_base_url,
    resolve_oci_credentials,
    sign_oci_request,
    validate_oci_environment,
)
from litellm.types.llms.oci import (
    CohereChatRequest,
    OCIChatRequestPayload,
    OCICompletionPayload,
    OCIServingMode,
    OCIStreamOptions,
    OCIVendors,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import (
    LlmProviders,
    ModelResponse,
    ModelResponseStream,
    Usage,
)
from litellm.utils import supports_reasoning

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any


# Streaming timeout — generous because OCI models may need to warm up on first request
STREAMING_TIMEOUT: Final = 60 * 5


def _model_uses_max_completion_tokens(model: str) -> bool:
    """Return True for OCI-hosted models that require ``maxCompletionTokens``.

    OpenAI commercial models proxied through OCI (``openai.*``) reject
    ``maxTokens`` with HTTP 400 on the reasoning families (gpt-5.x, o-series)
    and accept ``maxCompletionTokens`` everywhere, so route the whole vendor
    prefix to it rather than chasing each new release in
    ``model_prices_and_context_window.json``. The ``openai.gpt-oss-*`` open
    weights are served by OCI's own stack and keep ``maxTokens``. Any other
    vendor falls back to the catalog's ``supports_reasoning`` flag.
    """
    if not model:
        return False
    name: Final = model[4:] if model.lower().startswith("oci/") else model
    lowered: Final = name.lower()
    if lowered.startswith("openai."):
        return not lowered.startswith("openai.gpt-oss")
    return supports_reasoning(model=name, custom_llm_provider="oci")


def _iter_sse_events(stream: Iterator[str]) -> Iterator[str]:
    """Yield one ``data:`` SSE line at a time from a sync text stream.

    The OCI streaming endpoint does not align SSE event boundaries with HTTP
    read boundaries. A single read may carry multiple events, a single event
    may straddle two reads, and some events arrive separated by only ``\\n``
    instead of ``\\n\\n``. This helper buffers across reads and yields each
    complete ``data:`` line so JSON parsing downstream never sees a partial
    payload.
    """
    buffer = ""
    for item in stream:
        buffer += item
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            stripped = line.strip()
            if stripped.startswith("data:"):
                yield stripped
    stripped = buffer.strip()
    if stripped.startswith("data:"):
        yield stripped


async def _aiter_sse_events(stream: AsyncIterator[str]) -> AsyncIterator[str]:
    """Async twin of :func:`_iter_sse_events`."""
    buffer = ""
    async for item in stream:
        buffer += item
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            stripped = line.strip()
            if stripped.startswith("data:"):
                yield stripped
    stripped = buffer.strip()
    if stripped.startswith("data:"):
        yield stripped


def _normalize_tool_choice(selected_params: dict[str, object]) -> None:
    tc: Final = selected_params.get("toolChoice")
    if tc is None:
        return
    if isinstance(tc, str):
        tc_map: Final = {
            "auto": {"type": "AUTO"},
            "none": {"type": "NONE"},
            "required": {"type": "REQUIRED"},
            "any": {"type": "REQUIRED"},
        }
        selected_params["toolChoice"] = tc_map.get(tc.lower(), {"type": "FUNCTION", "name": tc})
        return
    if isinstance(tc, dict):
        raw_type: Final = tc.get("type")
        if not isinstance(raw_type, str):
            raise OCIError(
                status_code=400,
                message=f"Invalid tool_choice for OCI: missing or non-string 'type' in {tc!r}",
            )
        upper: Final = raw_type.upper()
        if upper == "FUNCTION":
            fn: Final = tc.get("function")
            name: Final = fn.get("name") if isinstance(fn, dict) else tc.get("name")
            if not (isinstance(name, str) and name):
                raise OCIError(
                    status_code=400,
                    message="Invalid tool_choice for OCI: 'FUNCTION' type requires a non-empty function name",
                )
            selected_params["toolChoice"] = {"type": "FUNCTION", "name": name}
        elif upper in {"AUTO", "NONE", "REQUIRED"}:
            selected_params["toolChoice"] = {"type": upper}
        else:
            raise OCIError(
                status_code=400,
                message=(
                    f"Invalid tool_choice for OCI: unsupported type {raw_type!r}; "
                    "expected one of 'FUNCTION', 'AUTO', 'NONE', 'REQUIRED'"
                ),
            )
        return
    raise OCIError(
        status_code=400,
        message=(f"Invalid tool_choice for OCI: expected str or dict, got {type(tc).__name__}"),
    )


_TOOL_CHOICE_MODES: Final = frozenset({"auto", "none", "required", "any"})
_TOOLS_ADAPTER: Final = TypeAdapter(list[dict[str, object]])
_JSON_OBJECT_ADAPTER: Final = TypeAdapter(dict[str, object])
_DECODED_JSON: Final = TypeAdapter(object)


def _as_json_object(value: object) -> Mapping[str, object] | None:
    try:
        return _JSON_OBJECT_ADAPTER.validate_python(value)
    except ValidationError:
        return None


def _forced_tool_name(tool_choice: object) -> str | None:
    if isinstance(tool_choice, str):
        return None if tool_choice.lower() in _TOOL_CHOICE_MODES else tool_choice
    choice: Final = _as_json_object(tool_choice)
    if choice is None:
        return None
    name: Final = (_as_json_object(choice.get("function")) or choice).get("name")
    if isinstance(name, str):
        return name
    choice_type: Final = choice.get("type")
    if isinstance(choice_type, str) and choice_type.lower() not in _TOOL_CHOICE_MODES:
        return choice_type
    return None


def _tool_identifiers(tool: Mapping[str, object]) -> tuple[object, ...]:
    nested: Final = _as_json_object(tool.get(str(tool.get("type")))) or {}
    return (tool.get("type"), tool.get("name"), nested.get("name"))


def _sends_only_non_function_tools(params: Mapping[str, object]) -> bool:
    try:
        tools: Final = _TOOLS_ADAPTER.validate_python(params.get("tools"))
    except ValidationError:
        return False
    return bool(tools) and all(tool.get("type") != "function" for tool in tools)


def _without_non_function_tools(params: Mapping[str, object], drop_params: bool) -> Mapping[str, object]:
    if params.get("tools") is None:
        return params
    try:
        tools: Final = _TOOLS_ADAPTER.validate_python(params["tools"])
    except ValidationError:
        return params
    dropped: Final = tuple(tool for tool in tools if tool.get("type") != "function")
    if not dropped:
        return params
    dropped_types: Final = sorted(str(tool.get("type")) for tool in dropped)
    if not drop_params:
        raise OCIError(
            status_code=400,
            message=f"OCI only supports function tools, got {dropped_types}; set drop_params=True to skip them",
        )
    kept: Final = [tool for tool in tools if tool.get("type") == "function"]
    if not kept:
        raise OCIError(
            status_code=400,
            message=f"OCI only supports function tools, and every tool in this request is one of {dropped_types}",
        )
    forced: Final = _forced_tool_name(params.get("tool_choice"))
    forces_dropped_tool: Final = (
        forced is not None
        and any(forced in _tool_identifiers(tool) for tool in dropped)
        and not any(forced in _tool_identifiers(tool) for tool in kept)
    )
    if forces_dropped_tool:
        raise OCIError(
            status_code=400,
            message=f"OCI only supports function tools, and tool_choice forces `{forced}`, one of {dropped_types}",
        )
    verbose_logger.warning("OCI only supports function tools; dropping tools of type %s", dropped_types)
    return {**params, "tools": kept}


def _normalize_response_format(selected_params: dict[str, object], vendor: OCIVendors) -> None:
    rf: Final = selected_params.get("responseFormat")
    if not isinstance(rf, dict) or "type" not in rf:
        return

    rf_type: Final = str(rf["type"]).lower()
    raw_schema: Final = rf.get("json_schema")
    json_schema: Final = raw_schema if isinstance(raw_schema, dict) else None

    if rf_type == "text":
        selected_params["responseFormat"] = {"type": "TEXT"}
        return

    if vendor == OCIVendors.COHERE:
        # OCI Cohere has no JSON_SCHEMA type; a schema rides on JSON_OBJECT.
        payload: Final[dict[str, object]] = {"type": "JSON_OBJECT"}
        if json_schema is not None and json_schema.get("schema") is not None:
            payload["schema"] = json_schema["schema"]
        selected_params["responseFormat"] = payload
        return

    if rf_type == "json_schema":
        if json_schema is None:
            raise OCIError(
                status_code=400,
                message="response_format type 'json_schema' requires a 'json_schema' object",
            )
        # OCI's ResponseJsonSchema accepts only name/description/schema/isStrict.
        # OpenAI sends `strict` instead of `isStrict`; forwarding it (or any
        # other extra key) makes OCI reject the whole request with HTTP 400.
        oci_schema: Final[dict[str, object]] = {"name": json_schema.get("name") or "response"}
        if json_schema.get("description") is not None:
            oci_schema["description"] = json_schema["description"]
        if json_schema.get("schema") is not None:
            oci_schema["schema"] = json_schema["schema"]
        if json_schema.get("strict") is not None:
            oci_schema["isStrict"] = json_schema["strict"]
        selected_params["responseFormat"] = {
            "type": "JSON_SCHEMA",
            "jsonSchema": oci_schema,
        }
        return

    fmt: Final = rf_type.upper()
    selected_params["responseFormat"] = {"type": "JSON_OBJECT" if fmt == "JSON" else fmt}


def _declared_reasoning_efforts(model: str) -> tuple[str, ...] | None:
    name: Final = model[4:] if model.lower().startswith("oci/") else model
    return declared_reasoning_efforts_for_map_key(f"oci/{name}")


def _model_supports_reasoning_effort(model: str) -> bool:
    return _declared_reasoning_efforts(model) != ()


@dataclass(frozen=True, slots=True)
class _SendEffort:
    level: object


@dataclass(frozen=True, slots=True)
class _OmitEffort:
    pass


@dataclass(frozen=True, slots=True)
class _RefuseEffort:
    reason: str


def _normalized_effort(effort: str) -> str:
    return "none" if effort.lower() == "disable" else effort.lower()


def _effort_level(effort: object) -> object:
    match effort:
        case {"effort": str(level)}:
            return _normalized_effort(level)
        case Mapping():
            return None
        case str():
            return _normalized_effort(effort)
        case _:
            return effort


def _reasoning_effort_decision(
    model: str,
    effort: object,
    deployment_levels: Sequence[str] | None,
    rounding: ReasoningEffortRounding,
) -> _SendEffort | _OmitEffort | _RefuseEffort:
    declared: Final = tuple(deployment_levels) if deployment_levels is not None else _declared_reasoning_efforts(model)
    source: Final = "the deployment's model_info" if deployment_levels is not None else "the model map"
    if declared is None:
        return _SendEffort(effort)
    if declared == ():
        return _RefuseEffort(f"{source} lists no reasoning_effort levels for it, so OCI would reject reasoningEffort")
    level: Final = _effort_level(effort)
    if level == DEFAULT_REASONING_EFFORT:
        return _OmitEffort()
    accepted: Final = nearest_declared_reasoning_effort(level, declared, rounding) if isinstance(level, str) else None
    if accepted in declared:
        return _SendEffort(accepted)
    return _RefuseEffort(
        f"{source} lists only {', '.join(declared)} for it, so OCI would reject reasoningEffort {effort!r}"
    )


def get_vendor_from_model(model: str) -> OCIVendors:
    """Return the OCI vendor enum for a model name.

    OCI GenAI uses two ``apiFormat`` values:

    - ``"COHERE"`` for Cohere models (``cohere.*``)
    - ``"GENERIC"`` for all others (Meta Llama, xAI Grok, Google Gemini, …)
    """
    name: Final = model[4:] if model.lower().startswith("oci/") else model
    vendor: Final = name.split(".")[0].lower()
    if vendor == "cohere":
        return OCIVendors.COHERE
    return OCIVendors.GENERIC


class OCIChatConfig(BaseConfig):
    """LiteLLM BaseConfig implementation for OCI Generative AI chat."""

    @property
    def has_custom_stream_wrapper(self) -> bool:
        return True

    def __init__(self) -> None:
        self.openai_to_oci_generic_param_map = {
            "stream": "isStream",
            "max_tokens": "maxTokens",
            "max_completion_tokens": "maxTokens",
            "temperature": "temperature",
            "tools": "tools",
            "frequency_penalty": "frequencyPenalty",
            "logprobs": "logProbs",
            "logit_bias": "logitBias",
            "n": "numGenerations",
            "presence_penalty": "presencePenalty",
            "reasoning_effort": "reasoningEffort",
            "seed": "seed",
            "stop": "stop",
            "tool_choice": "toolChoice",
            "top_p": "topP",
            "max_retries": False,
            "top_logprobs": False,
            "modalities": False,
            "prediction": False,
            "stream_options": False,
            "function_call": False,
            "functions": False,
            "extra_headers": False,
            "parallel_tool_calls": False,
            "audio": False,
            "web_search_options": False,
            "response_format": "responseFormat",
        }

        # Cohere param map differs from GENERIC in three ways:
        # - tool_choice is unsupported
        # - stop sequences key is "stopSequences" not "stop"
        # - n (numGenerations) is GENERIC-only
        # The unsupported keys are kept in the map with value ``False`` so
        # ``map_openai_params`` either drops them (under drop_params) or raises
        # a clear error, rather than silently passing them through.
        self.openai_to_oci_cohere_param_map = {
            k: ("stopSequences" if k == "stop" else v) for k, v in self.openai_to_oci_generic_param_map.items()
        }
        self.openai_to_oci_cohere_param_map["tool_choice"] = False
        self.openai_to_oci_cohere_param_map["n"] = False
        # ``top_k`` is not a standard OpenAI param, but Cohere's chat request
        # accepts ``topK`` and LiteLLM commonly forwards ``top_k`` as a
        # passthrough param. Cohere-only — ``OCIChatRequestPayload`` (GENERIC)
        # has no ``topK`` field.
        self.openai_to_oci_cohere_param_map["top_k"] = "topK"
        # OCI Cohere models are not reasoning models; mark reasoning_effort
        # explicitly unsupported so callers either get a clear error or have
        # the param dropped under drop_params, rather than silently passing
        # through and tripping Pydantic validation on CohereChatRequest.
        self.openai_to_oci_cohere_param_map["reasoning_effort"] = False
        # CohereChatRequest has no logProbs/logitBias fields, so passing these
        # through would be silently dropped by Pydantic. Mark them unsupported
        # so get_supported_openai_params doesn't advertise them and callers
        # get a clear error (or drop_params behaviour) instead.
        self.openai_to_oci_cohere_param_map["logprobs"] = False
        self.openai_to_oci_cohere_param_map["logit_bias"] = False

    def get_supported_openai_params(self, model: str) -> list[str]:
        param_map: Final = (
            self.openai_to_oci_cohere_param_map
            if get_vendor_from_model(model) == OCIVendors.COHERE
            else self.openai_to_oci_generic_param_map
        )
        # `n` is intentionally not advertised for Cohere even though n=1 is
        # tolerated: Cohere has no numGenerations field, so n>1 cannot be
        # honoured and advertising it would be misleading. Callers that gate on
        # this list strip n=1 (a no-op, matching what map_openai_params does);
        # callers that bypass it have n=1 dropped there. Both paths converge.
        return [
            key
            for key, value in param_map.items()
            if value and (key != "reasoning_effort" or _model_supports_reasoning_effort(model))
        ]

    def hosted_mcp_tool_handling(self, model: str) -> HostedMcpToolHandling:
        return "drops"

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
        reasoning_effort_rounding: ReasoningEffortRounding | None = None,
        declared_reasoning_efforts: Sequence[str] | None = None,
    ) -> dict:
        adapted_params: Final = {}
        vendor: Final = get_vendor_from_model(model)
        rounding: Final = reasoning_effort_rounding or configured_reasoning_effort_rounding()
        param_map: Final = (
            self.openai_to_oci_cohere_param_map if vendor == OCIVendors.COHERE else self.openai_to_oci_generic_param_map
        )

        sent_params: Final = dict[str, object]({**non_default_params, **optional_params})
        request_params: Final = _without_non_function_tools(
            sent_params
            if _sends_only_non_function_tools(sent_params)
            else tool_params_without_hosted_mcp(
                sent_params,
                model=model,
                route="oci",
                drop_params=drop_params or litellm.drop_params,
                handling=self.hosted_mcp_tool_handling(model),
            ),
            drop_params or litellm.drop_params,
        )
        for key, value in request_params.items():
            alias = param_map.get(key)
            if key == "reasoning_effort" and alias:
                match _reasoning_effort_decision(model, value, declared_reasoning_efforts, rounding):
                    case _SendEffort(level=level):
                        adapted_params[alias] = level
                    case _OmitEffort():
                        pass
                    case _RefuseEffort(reason=reason) if drop_params or litellm.drop_params:
                        warn_dropped_reasoning(key, value, model, f"{reason}.", drop_params_gated=True)
                    case _RefuseEffort(reason=reason):
                        raise OCIError(
                            status_code=400,
                            message=(
                                f"param `reasoning_effort` value {value!r} is not supported on OCI model `{model}` "
                                f"({reason}); set drop_params=True to omit it"
                            ),
                        )
                continue
            if alias is False:
                # max_retries is a litellm-level control param (litellm applies
                # retries itself); it is never a generation param OCI accepts, so
                # drop it silently. The litellm proxy injects it on every request,
                # which otherwise 500s OCI calls unless drop_params is set.
                if key == "max_retries":
                    continue
                # n=1 (or None) is the OpenAI default: a single generation, which
                # every OCI model produces anyway. Drop it silently so standard
                # clients that always send n=1 (e.g. the MLflow gateway) are not
                # rejected; only n>1 is genuinely unsupported on Cohere, which
                # has no numGenerations field.
                if key == "n" and (value is None or value == 1):
                    continue
                if drop_params or litellm.drop_params:
                    if key == "reasoning_effort":
                        warn_dropped_reasoning(
                            key,
                            value,
                            model,
                            "OCI's Cohere chat API has no reasoning effort field.",
                            drop_params_gated=True,
                        )
                    continue
                raise OCIError(
                    status_code=400,
                    message=f"param `{key}` is not supported on OCI",
                )
            if alias is None:
                adapted_params[key] = value
                continue
            adapted_params[alias] = value
            # Preserve the original OpenAI ``response_format`` key alongside the
            # OCI-mapped ``responseFormat`` so downstream litellm framework code
            # (e.g. ``json_mode`` detection, logging) that inspects
            # ``optional_params["response_format"]`` continues to work.
            if alias == "responseFormat":
                adapted_params["response_format"] = value

        return adapted_params

    def sign_request(
        self,
        headers: dict,
        optional_params: dict,
        request_data: dict,
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict, bytes]:
        return sign_oci_request(
            headers=headers,
            optional_params=optional_params,
            request_data=request_data,
            api_base=api_base,
            api_key=api_key,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        if not messages:
            raise OCIError(
                status_code=400,
                message="kwarg `messages` must be an array of messages that follow the openai chat standard",
            )
        if optional_params.get("oci_signer") is None:
            creds: Final = resolve_oci_credentials(optional_params)
            missing: Final = [
                k
                for k in (
                    "oci_user",
                    "oci_fingerprint",
                    "oci_tenancy",
                    "oci_compartment_id",
                )
                if not creds.get(k)
            ]
            if missing or not (creds.get("oci_key") or creds.get("oci_key_file")):
                raise OCIError(
                    status_code=401,
                    message=(
                        "Missing required parameters: oci_user, oci_fingerprint, oci_tenancy, "
                        "oci_compartment_id and at least one of oci_key or oci_key_file. "
                        "These can be supplied via optional_params or via OCI_USER, OCI_FINGERPRINT, "
                        "OCI_TENANCY, OCI_COMPARTMENT_ID, OCI_KEY_FILE environment variables. "
                        "Alternatively, provide an oci_signer object from the OCI SDK."
                    ),
                )
        return validate_oci_environment(headers, optional_params, api_key)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,
        litellm_params: dict,
        stream: bool | None = None,
    ) -> str:
        base: Final = get_oci_base_url(optional_params, api_base or litellm.api_base)
        return join_api_base(base, f"{OCI_API_VERSION}/actions/chat")

    def _get_optional_params(self, vendor: OCIVendors, optional_params: dict, model: str = "") -> dict:
        param_map: Final = (
            self.openai_to_oci_cohere_param_map if vendor == OCIVendors.COHERE else self.openai_to_oci_generic_param_map
        )
        selected_params: Final[dict] = {}

        # OpenAI reasoning models on OCI (e.g. GPT-5 family) reject "maxTokens"
        # and require "maxCompletionTokens" per OCI's /20231130/Chat schema.
        # Driven by the supports_reasoning flag in the model catalog. Cohere's
        # endpoint uses "maxTokens" regardless, so the override is GENERIC-only.
        max_tokens_key: Final = (
            "maxCompletionTokens"
            if vendor != OCIVendors.COHERE and model and _model_uses_max_completion_tokens(model)
            else "maxTokens"
        )

        # ``map_openai_params`` runs before ``transform_request`` (and thus
        # before this helper), so by the time we see ``optional_params`` the
        # OpenAI keys have already been translated to their OCI aliases.
        # We still accept the original OpenAI key as a fallback for callers
        # that build ``optional_params`` directly, with OpenAI keys winning
        # over OCI aliases when both happen to be present. The first OpenAI
        # key reaching a given OCI target wins, so ``max_tokens`` /
        # ``max_completion_tokens`` (both → ``maxTokens``) don't double-write.
        for openai_key, oci_alias in param_map.items():
            if not oci_alias:
                continue
            target = max_tokens_key if oci_alias == "maxTokens" else oci_alias
            if target in selected_params:
                continue
            if openai_key in optional_params:
                selected_params[target] = optional_params[openai_key]
            elif oci_alias in optional_params:
                selected_params[target] = optional_params[oci_alias]

        # OCI's server-side default token cap is tiny (~20 tokens), so an
        # omitted max_tokens silently truncates the response mid-string. Most
        # callers never send a limit (MLflow judges among them), so inject a
        # sane default when one is absent, mirroring litellm's Anthropic config.
        if max_tokens_key not in selected_params:
            selected_params[max_tokens_key] = DEFAULT_OCI_CHAT_MAX_TOKENS

        # OCI expects uppercase reasoning levels (LOW/MEDIUM/HIGH/NONE); OpenAI
        # clients send lowercase. OpenAI's "disable" maps to OCI's "NONE".
        if "reasoningEffort" in selected_params:
            effort: Final = selected_params["reasoningEffort"]
            if isinstance(effort, str):
                normalized = effort.upper()
                if normalized == "DISABLE":
                    normalized = "NONE"
                selected_params["reasoningEffort"] = normalized

        if "tools" in selected_params:
            if vendor == OCIVendors.COHERE:
                selected_params["tools"] = adapt_tool_definitions_to_cohere_standard(selected_params["tools"])
            else:
                selected_params["tools"] = adapt_tool_definition_to_oci_standard(
                    selected_params["tools"],
                    vendor,
                )

        # Normalise tool_choice to OCI's flat uppercase dict form
        # ({"type": "AUTO"|"NONE"|"REQUIRED"} or {"type": "FUNCTION", "name": "<fn>"}).
        # OCI rejects both the OpenAI string and the nested OpenAI dict shape.
        _normalize_tool_choice(selected_params)

        _normalize_response_format(selected_params, vendor)

        return selected_params

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict[str, object],
    ) -> dict:
        creds: Final = resolve_oci_credentials(optional_params)
        oci_compartment_id: Final = creds["oci_compartment_id"]
        if not oci_compartment_id:
            raise OCIError(
                status_code=400,
                message=(
                    "oci_compartment_id is required for OCI chat requests. "
                    "Pass it as optional_params or set the OCI_COMPARTMENT_ID env var."
                ),
            )

        vendor: Final = get_vendor_from_model(model)

        oci_serving_mode: Final = optional_params.get("oci_serving_mode", "ON_DEMAND")
        if oci_serving_mode not in ["ON_DEMAND", "DEDICATED"]:
            raise OCIError(
                status_code=400,
                message="kwarg `oci_serving_mode` must be either 'ON_DEMAND' or 'DEDICATED'",
            )

        if oci_serving_mode == "DEDICATED":
            serving_mode = OCIServingMode(
                servingType="DEDICATED",
                endpointId=optional_params.get("oci_endpoint_id", model),
            )
        else:
            serving_mode = OCIServingMode(servingType="ON_DEMAND", modelId=model)

        if vendor == OCIVendors.COHERE:
            user_messages: Final = [m for m in messages if m.get("role") == "user"]
            if not user_messages:
                raise OCIError(
                    status_code=400,
                    message="No user message found — Cohere models require at least one user message",
                )

            system_messages: Final = [m for m in messages if m.get("role") == "system"]
            preamble_override = None
            if system_messages:
                preamble: Final = "\n".join(extract_text_content(m["content"]) for m in system_messages)
                if preamble:
                    preamble_override = preamble

            chat_request: Final = CohereChatRequest(
                apiFormat="COHERE",
                message=extract_text_content(user_messages[-1]["content"]),
                chatHistory=adapt_messages_to_cohere_standard([m for m in messages if m.get("role") != "system"]),
                preambleOverride=preamble_override,
                **self._get_optional_params(OCIVendors.COHERE, optional_params, model),
            )
            data = OCICompletionPayload(
                compartmentId=oci_compartment_id,
                servingMode=serving_mode,
                chatRequest=chat_request,
            )
        else:
            generic_messages: Final = list(messages_with_file_parts_as_image_urls(messages))
            normalized_messages: Final = (
                merge_consecutive_system_messages(system_messages_first(generic_messages))
                if model.lower().removeprefix("oci/").startswith("google.gemini")
                else generic_messages
            )
            generic_request: Final = OCIChatRequestPayload.model_validate(
                {
                    "apiFormat": vendor.value,
                    "messages": adapt_messages_to_generic_oci_standard(normalized_messages),
                    **self._get_optional_params(vendor, optional_params, model),
                }
            )
            data = OCICompletionPayload(
                compartmentId=oci_compartment_id,
                servingMode=serving_mode,
                chatRequest=(
                    generic_request.model_copy(update={"streamOptions": OCIStreamOptions(isIncludeUsage=True)})
                    if generic_request.isStream and oci_serving_mode == "ON_DEMAND"
                    else generic_request
                ),
            )

        return data.model_dump(exclude_none=True)

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: dict[str, object],
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        response_json: Final = _DECODED_JSON.validate_python(raw_response.json())

        if not isinstance(response_json, dict):
            raise OCIError(
                message="Invalid response format from OCI",
                status_code=raw_response.status_code,
            )

        if response_json.get("error") is not None:
            raise OCIError(
                message=str(response_json["error"]),
                status_code=raw_response.status_code,
            )

        vendor: Final = get_vendor_from_model(model)
        if vendor == OCIVendors.COHERE:
            model_response = handle_cohere_response(response_json, model, model_response, raw_response)
        else:
            model_response = handle_generic_response(response_json, model, model_response, raw_response)

        model_response.hidden_params["additional_headers"] = raw_response.headers
        return model_response

    @track_llm_api_timing()
    def get_sync_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: list,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> "OCIStreamWrapper":
        if client is None or isinstance(client, AsyncHTTPHandler):
            client = get_httpx_client(params={})

        try:
            response: Final = client.post(
                api_base,
                headers=headers,
                data=(signed_json_body if signed_json_body is not None else json.dumps(data)),
                stream=True,
                logging_obj=logging_obj,
                timeout=STREAMING_TIMEOUT,
            )
        except httpx.HTTPStatusError as e:
            raise OCIError(status_code=e.response.status_code, message=e.response.text)

        if response.status_code != 200:
            raise OCIError(status_code=response.status_code, message=response.text)

        return OCIStreamWrapper(
            completion_stream=_iter_sse_events(response.iter_text()),
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )

    @track_llm_api_timing()
    async def get_async_custom_stream_wrapper(
        self,
        model: str,
        custom_llm_provider: str,
        logging_obj: LiteLLMLoggingObj,
        api_base: str,
        headers: dict[str, object],
        data: dict[str, object],
        messages: list,
        client: HTTPHandler | AsyncHTTPHandler | None = None,
        json_mode: bool | None = None,
        signed_json_body: bytes | None = None,
        *,
        litellm_params: Mapping[str, object],
        timeout: float | httpx.Timeout | None = None,
    ) -> "OCIStreamWrapper":
        if client is None or isinstance(client, HTTPHandler):
            client = get_async_httpx_client(llm_provider=LlmProviders.OCI, params={})

        try:
            response: Final = await client.post(
                api_base,
                headers=headers,
                data=(signed_json_body if signed_json_body is not None else json.dumps(data)),
                stream=True,
                logging_obj=logging_obj,
                timeout=STREAMING_TIMEOUT,
            )
        except httpx.HTTPStatusError as e:
            raise OCIError(status_code=e.response.status_code, message=e.response.text)

        if response.status_code != 200:
            raise OCIError(status_code=response.status_code, message=response.text)

        return OCIStreamWrapper(
            completion_stream=_aiter_sse_events(response.aiter_text()),
            model=model,
            custom_llm_provider=custom_llm_provider,
            logging_obj=logging_obj,
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return OCIError(status_code=status_code, message=error_message)


class OCIStreamWrapper(CustomStreamWrapper):
    """Custom stream wrapper that dispatches OCI SSE chunks to the correct handler."""

    def __init__(
        self,
        completion_stream: object,
        model: str,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str | None = None,
        stream_options: object = None,
        make_call: Callable[..., object] | None = None,
        _response_headers: dict[str, object] | None = None,
    ) -> None:
        super().__init__(
            completion_stream=completion_stream,
            model=model,
            logging_obj=logging_obj,
            custom_llm_provider=custom_llm_provider,
            stream_options=stream_options,
            make_call=make_call,
            _response_headers=_response_headers,
        )
        # Tracks whether any prior Cohere chunk in this stream has emitted
        # tool calls. The Cohere handler uses this to decide whether the
        # terminal consolidation chunk's tool calls are duplicates (suppress)
        # or the only copy of the tool calls (pass through).
        self._cohere_tool_calls_emitted = False
        # Analogous flag for text content. Lets the Cohere handler distinguish
        # the common case (prior deltas already streamed the text, so the
        # terminal chunk's text is a duplicate to suppress) from the degenerate
        # single-event case (terminal chunk carries the only copy of the text).
        self._cohere_text_emitted = False

    def _emit_chunk(self, parsed: ModelResponseStream) -> ModelResponseStream:
        for choice in parsed.choices:
            if getattr(choice.delta, "tool_calls", None):
                self.tool_call = True
            if choice.finish_reason is not None:
                self.received_finish_reason = choice.finish_reason
                self.sent_last_chunk = True
        usage: Final = chunk_usage(parsed)
        return self.model_response_creator(
            chunk={"choices": parsed.choices, **({"usage": usage} if isinstance(usage, Usage) else {})}
        )

    def chunk_creator(self, chunk: object) -> ModelResponseStream | None:
        if not isinstance(chunk, str):
            raise ValueError(f"Chunk is not a string: {chunk}")
        if not chunk.startswith("data:"):
            raise ValueError(f"Chunk does not start with 'data:': {chunk}")
        payload: Final = chunk[5:].strip()
        if payload == "[DONE]":
            return None
        try:
            decoded_chunk: Final = _DECODED_JSON.validate_python(json.loads(payload))
        except json.JSONDecodeError as e:
            raise OCIError(
                status_code=500,
                message=f"Chunk cannot be parsed as JSON: {e}",
            )

        dict_chunk: Final = decoded_json_object(decoded_chunk)
        if dict_chunk.get("apiFormat") == "COHERE":
            result: Final = handle_cohere_stream_chunk(
                dict_chunk,
                prior_tool_calls_emitted=self._cohere_tool_calls_emitted,
                prior_text_emitted=self._cohere_text_emitted,
            )
            if not self._cohere_tool_calls_emitted:
                for choice in result.choices:
                    if getattr(choice.delta, "tool_calls", None) is not None:
                        self._cohere_tool_calls_emitted = True
                        break
            if not self._cohere_text_emitted:
                for choice in result.choices:
                    if getattr(choice.delta, "content", None):
                        self._cohere_text_emitted = True
                        break
            return self._emit_chunk(result)
        return self._emit_chunk(handle_generic_stream_chunk(dict_chunk))


__all__ = [
    "OCI_API_VERSION",
    "STREAMING_TIMEOUT",
    "OCIChatConfig",
    "OCIRequestWrapper",
    "OCIStreamWrapper",
    "get_vendor_from_model",
    "version",
]
