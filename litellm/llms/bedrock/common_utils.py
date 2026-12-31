from __future__ import annotations

"""
Common utilities used across bedrock chat/embedding/image generation
"""

import contextlib
import functools
import json
import operator
import re
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, repeat
from types import MappingProxyType, NoneType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from typing_extensions import (
    ReadOnly,
    TypedDict,
    TypeIs,  # noqa: TID251  # narrows the caller's tools without copying them
)

if TYPE_CHECKING:
    from botocore.eventstream import EventStreamMessage
    from botocore.model import ServiceModel, Shape
    from botocore.parsers import EventStreamJSONParser

    from litellm.types.llms.bedrock import BedrockCreateBatchRequest

    from .base_aws_llm import BaseAWSLLM

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

import litellm
from litellm import verbose_logger
from litellm._logging import redact_aws_sigv4_echoes
from litellm.constants import (
    DEFAULT_CHAT_COMPLETION_PARAM_VALUES,
    DROP_UNSUPPORTED_PARAMS_HINT,
    OPENAI_CHAT_COMPLETION_PARAMS,
)
from litellm.cost.row_configs import with_row_configs
from litellm.exceptions import without_aws_sigv4_echoes
from litellm.litellm_core_utils.aws_partition import (
    get_aws_dns_suffix,
    get_bedrock_arn_region,
    get_bedrock_host_region,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    decoded_json_object,
    int_of,
    lax_bool,
    loads_json_object,
    require_attributes,
    require_get,
)
from litellm.litellm_core_utils.dot_notation_indexing import delete_nested_values
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry, VersionCached
from litellm.litellm_core_utils.optional_imports import ensure_optional_import
from litellm.litellm_core_utils.prompt_templates.json_schema_utils import (
    schema_property_count,
)
from litellm.litellm_core_utils.reasoning_effort_strength import REASONING_EFFORT_STRENGTH_ORDER
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.anthropic.common_utils import AnthropicModelInfo
from litellm.llms.base_llm.anthropic_messages.transformation import (
    BaseAnthropicMessagesConfig,
)
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo, BaseTokenCounter
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.bedrock.request_metadata import bedrock_request_metadata_is_owned
from litellm.secret_managers.main import get_secret, get_secret_str
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES
from litellm.types.llms.bedrock import (
    AWS_AUTH_PARAM_KEYS,
    AwsAuthParams,
    BedrockConverseReasoningSigner,
    BedrockConverseReasoningTarget,
)
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams
from litellm.types.utils import is_litellm_owned_kwarg

if TYPE_CHECKING:
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.types.llms.openai import AllMessageValues

BEDROCK_INVOKE_TRACE_FIELD: Final = "amazon-bedrock-trace"
BEDROCK_SERVICE_TIER_HEADER: Final = "X-Amzn-Bedrock-Service-Tier"
BEDROCK_INVOKE_CONTEXT_MANAGEMENT_EDIT_BETAS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "compact_20260112": ANTHROPIC_BETA_HEADER_VALUES.COMPACT_2026_01_12.value,
        "clear_tool_uses_20250919": ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value,
    }
)


_ERROR_REQUEST_URL: Final = "https://docs.litellm.ai/docs"
_OPENAI_FAMILY_MODEL_RE: Final = re.compile(r"(^|[./])openai\.")
_OPENAI_GPT_VERSION_RE: Final = re.compile(r"(^|[./])openai\.gpt-(\d{1,3})(?!\d)(?:\.(\d{1,3})(?!\d))?")
_OPENAI_GPT_FAMILY_RE: Final = re.compile(r"(^|[./])openai\.gpt-")
_BEDROCK_RUNTIME_CHAT_COMPLETIONS_DEFAULT_SINCE: Final = (5, 6)
_XAI_GROK_MODEL_RE: Final = re.compile(r"(^|[./])xai\.grok-")
_BEDROCK_RUNTIME_CHAT_COMPLETIONS_ENDPOINT: Final = "/v1/chat/completions"
BEDROCK_RUNTIME_OPENAI_CHAT_ROUTE_SUFFIXES: Final = (
    "/openai/v1/chat/completions",
    "/v1/chat/completions",
    "/chat/completions",
)
BEDROCK_RUNTIME_OPENAI_RESPONSES_ROUTE_SUFFIXES: Final = ("/openai/v1/responses", "/v1/responses", "/responses")
BedrockRoute = Literal[
    "converse",
    "invoke",
    "claude_platform",
    "converse_like",
    "agent",
    "agentcore",
    "async_invoke",
    "openai",
    "mantle",
    "chat_completions",
    "responses",
]


def strip_bedrock_runtime_route_suffix(url: str, suffixes: Sequence[str]) -> str:
    trimmed: Final = url.rstrip("/")
    return next((trimmed[: -len(suffix)] for suffix in suffixes if trimmed.endswith(suffix)), trimmed)


def served_service_tier(response_headers: Mapping[str, str] | None) -> str | None:
    tier_header: Final = BEDROCK_SERVICE_TIER_HEADER.lower()
    return next(
        (value for name, value in (response_headers or {}).items() if name.lower() == tier_header and value), None
    )


def error_response_text(response: httpx.Response) -> str:
    try:
        return response.text
    except httpx.ResponseNotRead:
        return response.reason_phrase


def _synthesize_error_response(
    *, status_code: int, headers: dict[str, object] | httpx.Headers, request: httpx.Request | None
) -> tuple[httpx.Request, httpx.Response]:
    error_request: Final = request or httpx.Request(method="POST", url=_ERROR_REQUEST_URL)
    safe_headers: Final = (
        headers
        if isinstance(headers, httpx.Headers)
        else tuple((key, value) for key, value in headers.items() if isinstance(value, (str, bytes)))
    )
    return error_request, httpx.Response(status_code=status_code, headers=safe_headers, request=error_request)


class BedrockError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict[str, object] | httpx.Headers | None = None,
        request: httpx.Request | None = None,
        response: httpx.Response | None = None,
        body: dict[str, object] | None = None,
        status_code_is_synthesized: bool = False,
    ) -> None:
        error_request, error_response = (
            _synthesize_error_response(status_code=status_code, headers=headers, request=request)
            if response is None and headers
            else (request, response)
        )
        super().__init__(
            status_code=status_code,
            message=redact_aws_sigv4_echoes(message),
            headers=headers,
            request=error_request,
            response=error_response if error_response is None else without_aws_sigv4_echoes(error_response),
            body=body,
            status_code_is_synthesized=status_code_is_synthesized,
        )


class _BedrockServiceErrorOutput(BaseModel):
    model_config = ConfigDict(frozen=True)

    error_type: str = Field(alias="__type")


class _BedrockServiceErrorBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    Output: _BedrockServiceErrorOutput


_UNKNOWN_OPERATION_HINT: Final = ", which usually means the model id in the model string does not name a Bedrock model or profile this route can call"


def bedrock_service_error(error_type: str, headers: httpx.Headers) -> BedrockError:
    hint: Final = _UNKNOWN_OPERATION_HINT if error_type.endswith("#UnknownOperationException") else ""
    return BedrockError(
        status_code=502,
        message=f"Bedrock answered HTTP 200 with the error {error_type}{hint}.",
        headers=headers,
    )


def bedrock_error_in_success_body(response: httpx.Response) -> BedrockError | None:
    if b'"__type"' not in response.content:
        return None
    try:
        error_type: Final = _BedrockServiceErrorBody.model_validate_json(response.content).Output.error_type
    except ValidationError:
        return None
    return bedrock_service_error(error_type, response.headers)


def bedrock_service_error_type(body: object) -> str | None:
    if not isinstance(body, dict) or "Output" not in body:
        return None
    try:
        return _BedrockServiceErrorBody.model_validate(body).Output.error_type
    except ValidationError:
        return None


def bedrock_answered_json(response: httpx.Response) -> bool:
    return "application/json" in (response.headers.get("content-type") or "")


_BEDROCK_AWS_AUTH_PARAMETER_KEYS: Final[tuple[str, ...]] = (*AWS_AUTH_PARAM_KEYS, "aws_region_name")


def merge_bedrock_aws_request_params(
    litellm_params: Mapping[str, object],
    optional_params: Mapping[str, object],
) -> dict[str, object]:
    """Merge deployment and request parameters without allowing auth escalation.

    Deployment configuration is authoritative for AWS authentication. When a
    deployment supplies static credentials, caller-supplied profile/role/token
    selectors must not redirect signing to another identity available on the
    server. Requests may still provide AWS credentials when the deployment has
    no static credentials configured.
    """
    request_params: Final = {**optional_params, **litellm_params}
    has_static_deployment_credentials: Final = all(
        isinstance(litellm_params.get(key), str) and bool(litellm_params.get(key))
        for key in ("aws_access_key_id", "aws_secret_access_key", "aws_region_name")
    )
    if has_static_deployment_credentials:
        for key in _BEDROCK_AWS_AUTH_PARAMETER_KEYS:
            if key not in litellm_params:
                request_params.pop(key, None)
    return request_params


def configured_bedrock_control_plane_endpoint(endpoint: object) -> str | None:
    """An ``aws_bedrock_control_plane_endpoint`` value without a trailing slash, or None when unset."""
    if isinstance(endpoint, str) and endpoint.strip():
        return endpoint.strip().rstrip("/")
    return None


def bedrock_control_plane_base_url(endpoint: object, aws_region_name: str) -> str:
    """Base URL for Bedrock control-plane calls such as model invocation jobs.

    A configured ``aws_bedrock_control_plane_endpoint`` (a VPC endpoint or a compatible gateway)
    wins over the regional ``bedrock`` host. ``api_base`` is deliberately not used here, since on a
    Bedrock deployment it points at the runtime host, which does not serve these APIs.
    """
    return configured_bedrock_control_plane_endpoint(endpoint) or (
        f"https://bedrock.{aws_region_name}.{get_aws_dns_suffix(aws_region_name)}"
    )


def s3_static_key_pair(params: Mapping[str, object]) -> tuple[str, str] | None:
    """The s3_access_key_id / s3_secret_access_key pair when both are set, otherwise None."""
    s3_access_key_id: Final = params.get("s3_access_key_id")
    s3_secret_access_key: Final = params.get("s3_secret_access_key")
    if not isinstance(s3_access_key_id, str) or not s3_access_key_id:
        return None
    if not isinstance(s3_secret_access_key, str) or not s3_secret_access_key:
        return None
    return s3_access_key_id, s3_secret_access_key


# Lazy import cache to avoid circular imports and performance impact
_get_model_info = None

BedrockOutputConfigEffort = Literal["low", "medium", "high", "max", "xhigh"]
_BEDROCK_OUTPUT_CONFIG_EFFORT_ORDER: Final[dict[BedrockOutputConfigEffort, int]] = {
    "low": 0,
    "medium": 1,
    "high": 2,
    "max": 3,
    "xhigh": 4,
}


def get_cached_model_info():
    """
    Lazy import and cache get_model_info to avoid circular imports.

    This function is used by bedrock transformation classes that need get_model_info
    but cannot import it at module level due to circular import issues.
    The function is cached after first use to avoid performance impact.
    """
    global _get_model_info
    if _get_model_info is None:
        from litellm import get_model_info

        _get_model_info = get_model_info
    return _get_model_info


@functools.lru_cache(maxsize=1)
def _get_local_model_cost_map() -> dict:
    return GetModelCostMap.load_local_model_cost_map()


def pop_bedrock_invoke_output_config_format(request_body: dict[str, object]) -> dict[str, object] | None:
    """
    Remove and return Anthropic's nested ``output_config.format`` field.

    Bedrock Invoke paths convert the schema to inline message text. Any remaining
    ``output_config`` keys, such as ``effort``, are left in place.
    """
    output_config: Final = request_body.get("output_config")
    if not isinstance(output_config, dict):
        return None

    output_format: Final = output_config.pop("format", None)
    if not output_config:
        request_body.pop("output_config", None)

    if isinstance(output_format, dict):
        return output_format
    return None


def convert_bedrock_invoke_output_format_to_inline_schema(
    output_format: Mapping[str, object],
    request_body: dict[str, object],
) -> None:
    """
    Embed an Anthropic structured-output schema into the last user message.

    Bedrock Invoke does not support ``output_format`` directly, so the schema is
    appended to the final user message for prompt-engineered structured output.
    The caller's ``messages`` list, message dict, and content list are not
    mutated; a fresh ``messages`` list with a copied final user message is
    written back to ``request_body``.
    """
    schema: Final = output_format.get("schema")
    if not schema:
        return

    messages: Final = request_body.get("messages")
    if not isinstance(messages, list) or not messages:
        return

    last_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if isinstance(message, dict) and message.get("role") == "user":
            last_user_idx = i
            break

    if last_user_idx is None:
        return

    original: Final = messages[last_user_idx]
    content: Final = original.get("content", [])
    schema_block: Final = {"type": "text", "text": json.dumps(schema)}
    if isinstance(content, str):
        new_content = [{"type": "text", "text": content}, schema_block]
    elif isinstance(content, list):
        new_content = [*content, schema_block]
    else:
        return

    new_messages: Final = list(messages)
    new_messages[last_user_idx] = {**original, "content": new_content}
    request_body["messages"] = new_messages


def _bedrock_model_supports(model: str, key: str, custom_llm_provider: str = "bedrock") -> bool:
    from litellm.utils import supports_factory

    return supports_factory(model=model, custom_llm_provider=custom_llm_provider, key=key)


_DEPLOYMENT_MODEL_INFO: Final = TypeAdapter(dict[str, object])


def deployment_model_info(litellm_params: Mapping[str, object] | None) -> Mapping[str, object]:
    model_info: Final = (litellm_params or {}).get("model_info")
    return _DEPLOYMENT_MODEL_INFO.validate_python(model_info) if isinstance(model_info, Mapping) else {}


@functools.cache
def _warn_deprecated_bedrock_native_output_model_info() -> None:
    verbose_logger.warning(
        "`supports_bedrock_native_structured_output` in deployment model_info is deprecated; "
        "use `supports_native_structured_output` instead."
    )


def _is_copied_native_output_row(model_info: Mapping[str, object]) -> bool:
    """Dashboards before v1.110 saved the cost map row back into the deployment, which looks like this pair."""
    return (
        model_info.get("supports_native_structured_output") is False
        and model_info.get("supports_bedrock_native_structured_output") is True
    )


def _bedrock_native_output_flag(
    model: str, custom_llm_provider: str, model_info: Mapping[str, object] | None
) -> bool | None:
    deployment_info: Final = model_info or {}
    deployment_flag: Final = deployment_info.get("supports_native_structured_output")
    copied_row: Final = (
        _is_copied_native_output_row(deployment_info)
        and _bedrock_native_output_map_flag(model, custom_llm_provider) is True
    )
    if isinstance(deployment_flag, bool) and not copied_row:
        return deployment_flag

    deprecated_flag: Final = deployment_info.get("supports_bedrock_native_structured_output")
    if isinstance(deprecated_flag, bool):
        _warn_deprecated_bedrock_native_output_model_info()
        return deprecated_flag
    return _bedrock_native_output_map_flag(model, custom_llm_provider)


def _bedrock_native_output_map_flag(model: str, custom_llm_provider: str) -> bool | None:
    provider_model: Final = model if model.startswith(f"{custom_llm_provider}/") else f"{custom_llm_provider}/{model}"
    if custom_llm_provider == "bedrock_mantle":
        mantle_flag: Final = _map_native_output_flag((provider_model,))
        return mantle_flag if mantle_flag is not None else AnthropicModelInfo.forced_tool_use_unsupported(model)
    routed_model: Final = strip_bedrock_routing_prefix(model)
    map_flag: Final = _map_native_output_flag(
        tuple(
            dict.fromkeys(
                (
                    provider_model,
                    f"bedrock/{routed_model}",
                    routed_model,
                    split_bedrock_region_path(routed_model)[1],
                )
            )
        )
    )
    if map_flag is not None:
        return map_flag
    return True if _bedrock_model_supports(model, "supports_native_structured_output", custom_llm_provider) else None


def _map_native_output_flag(map_keys: tuple[str, ...]) -> bool | None:
    from litellm.utils import bedrock_native_output_flag

    entries: Final = (_model_cost_row_as_read(key) for key in map_keys)
    flags: Final = (bedrock_native_output_flag(entry) for entry in entries if entry is not None)
    return next((flag for flag in flags if flag is not None), None)


def _bedrock_map_flag(model: str, key: str) -> bool | None:
    routed: Final = strip_bedrock_routing_prefix(model)
    flags: Final = (
        (entry or {}).get(key)
        for entry in (
            _model_cost_row_as_read(f"bedrock/{routed}"),
            _model_cost_row_as_read(routed),
            _model_cost_row_as_read(split_bedrock_region_path(model)[1]),
        )
    )
    return next((flag for flag in flags if isinstance(flag, bool)), None)


def bedrock_takes_native_output(
    model: str, custom_llm_provider: str = "bedrock", model_info: Mapping[str, object] | None = None
) -> bool:
    return _bedrock_native_output_flag(model, custom_llm_provider, model_info) is True


def bedrock_chat_uses_native_structured_output(
    model: str,
    custom_llm_provider: str = "bedrock",
    model_info: Mapping[str, object] | None = None,
) -> bool:
    native_output_flag: Final = _bedrock_native_output_flag(model, custom_llm_provider, model_info)
    return (
        native_output_flag if native_output_flag is not None else AnthropicModelInfo.forced_tool_use_unsupported(model)
    )


def for_bedrock_json_tool_retry(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **litellm_params,
        "model_info": {
            **{
                key: value
                for key, value in deployment_model_info(litellm_params).items()
                if key != "supports_bedrock_native_structured_output"
            },
            "supports_native_structured_output": False,
        },
    }


_BEDROCK_TOP_LEVEL_OUTPUT_CONFIG_REJECTED: Final = re.compile(
    r"(?<![\w.])output_config(?:\.format)?: Extra inputs are not permitted"
)
_BEDROCK_NATIVE_OUTPUT_UNSUPPORTED: Final = (
    "doesn't support the outputConfig field",
    "does not support output format",
)
_BEDROCK_NATIVE_OUTPUT_REJECTIONS: Final = (
    *_BEDROCK_NATIVE_OUTPUT_UNSUPPORTED,
    "compilation exceeded limits: Schema is too complex",
    "The compiled grammar is too large",
    "output_config.format.schema:",
)


def _names_native_output_unsupported(error_text: str) -> bool:
    return _BEDROCK_TOP_LEVEL_OUTPUT_CONFIG_REJECTED.search(error_text) is not None or any(
        unsupported in error_text for unsupported in _BEDROCK_NATIVE_OUTPUT_UNSUPPORTED
    )


def is_bedrock_native_output_rejection(status_code: int, error_text: str) -> bool:
    return status_code == 400 and (
        _names_native_output_unsupported(error_text)
        or any(rejection in error_text for rejection in _BEDROCK_NATIVE_OUTPUT_REJECTIONS)
    )


def warn_bedrock_native_output_rejected(
    model: str,
    error_text: str,
    *,
    status_code: int = 400,
    trigger: str = "native_output_fallback",
    attempt: int = 2,
) -> None:
    opt_out_advice: Final = (
        " Set `supports_native_structured_output: false` in this deployment's model_info to skip the rejected call."
        if _names_native_output_unsupported(error_text)
        else ""
    )
    verbose_logger.warning(
        "Bedrock rejected native structured output "
        "(status=%s, trigger=%s, model=%s, attempt=%s), so litellm sent the request again without it.%s",
        status_code,
        trigger,
        model,
        attempt,
        opt_out_advice,
    )


def is_bedrock_stream_permission_denial(status_code: int, error_text: str) -> bool:
    return status_code == 403 and "bedrock:InvokeModelWithResponseStream" in error_text


def warn_bedrock_native_output_stream_denied(
    model: str,
    *,
    status_code: int = 403,
    trigger: str = "buffered_stream_fallback",
    attempt: int = 2,
) -> None:
    verbose_logger.warning(
        "Bedrock denied bedrock:InvokeModelWithResponseStream "
        "(status=%s, trigger=%s, model=%s, attempt=%s), so litellm sent the structured output "
        "request again as a buffered stream. Allow that action to stream it.",
        status_code,
        trigger,
        model,
        attempt,
    )


@dataclass(frozen=True, slots=True)
class NativeOutputFallback:
    optional_params: Mapping[str, object]
    litellm_params: Mapping[str, object]


_TOOLS_ADAPTER: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_TOOL_SPEC_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def warn_bedrock_strict_tools_dropped(
    model: str,
    *,
    status_code: int = 400,
    trigger: str = "strict_tools_drop",
    attempt: int = 2,
) -> None:
    verbose_logger.warning(
        "Bedrock rejected the strict tool schemas "
        "(status=%s, trigger=%s, model=%s, attempt=%s), so litellm sent the request again without `strict` "
        "because drop_params is set.",
        status_code,
        trigger,
        model,
        attempt,
    )


def _without_strict(tool: Mapping[str, object]) -> Mapping[str, object]:
    spec_key: Final = next((key for key in ("function", "toolSpec") if key in tool), None)
    if spec_key is None:
        return tool
    spec: Final = _TOOL_SPEC_ADAPTER.validate_python(tool[spec_key])
    return {**tool, spec_key: {key: value for key, value in spec.items() if key != "strict"}}


def _sends_strict(tool: Mapping[str, object], supports_strict_tools: bool) -> bool:
    if "toolSpec" in tool:
        return "strict" in _TOOL_SPEC_ADAPTER.validate_python(tool["toolSpec"])
    if "function" not in tool:
        return False
    return supports_strict_tools and bool(_TOOL_SPEC_ADAPTER.validate_python(tool["function"]).get("strict"))


def _without_strict_tools(params: Mapping[str, object], supports_strict_tools: bool) -> Mapping[str, object] | None:
    tools: Final = _TOOLS_ADAPTER.validate_python(params.get("tools") or ())
    if not any(_sends_strict(tool, supports_strict_tools) for tool in tools):
        return None
    return {**params, "tools": [_without_strict(tool) for tool in tools]}


def bedrock_strict_tools_fallback(
    model: str, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
) -> NativeOutputFallback | None:
    supports_strict_tools: Final = bedrock_converse_supports_strict_tools(
        bedrock_capability_model(model, litellm_params.get("base_model"))
    )
    extra_body: Final = optional_params.get("extra_body")
    extra_body_without_strict: Final = (
        _without_strict_tools(_JSON_OBJECT.validate_python(extra_body), supports_strict_tools)
        if isinstance(extra_body, Mapping)
        else None
    )
    without_strict: Final = _without_strict_tools(optional_params, supports_strict_tools)
    if without_strict is None and extra_body_without_strict is None:
        return None
    return NativeOutputFallback(
        optional_params={
            **(optional_params if without_strict is None else without_strict),
            **({} if extra_body_without_strict is None else {"extra_body": extra_body_without_strict}),
        },
        litellm_params=litellm_params,
    )


def requests_output_config_format(optional_params: Mapping[str, object]) -> bool:
    match optional_params:
        case {"output_config": {"format": object()}}:
            return True
        case _:
            return False


def requests_native_output(anthropic_optional_params: Mapping[str, object]) -> bool:
    output_config: Final = json_object_or_none(anthropic_optional_params.get("outputConfig"))
    return (
        isinstance(anthropic_optional_params.get("output_format"), Mapping)
        or requests_output_config_format(anthropic_optional_params)
        or (
            anthropic_optional_params.get("json_mode") is True
            and output_config is not None
            and isinstance(output_config.get("textFormat"), Mapping)
        )
    )


def bedrock_native_output_retry_requested(
    model: str,
    optional_params: Mapping[str, object],
    custom_llm_provider: str = "bedrock",
    model_info: Mapping[str, object] | None = None,
) -> bool:
    return requests_native_output(optional_params) and bedrock_chat_uses_native_structured_output(
        model, custom_llm_provider, model_info
    )


_JSON_OBJECT: Final = TypeAdapter(dict[str, object])


def json_object_or_none(value: object) -> Mapping[str, object] | None:
    return _JSON_OBJECT.validate_python(value) if isinstance(value, Mapping) else None


def _response_format_json_schema(response_format: object) -> Mapping[str, object] | None:
    json_schema: Final = json_object_or_none((json_object_or_none(response_format) or {}).get("json_schema"))
    return json_object_or_none((json_schema or {}).get("schema"))


BEDROCK_NATIVE_OUTPUT_MAX_PROPERTIES: Final = 64


def _bedrock_batch_native_output_enabled(model: str, model_info: Mapping[str, object] | None) -> bool:
    deployment_info: Final = model_info or {}
    deployment_flag: Final = deployment_info.get("supports_native_structured_output")
    map_flag: Final = (
        _bedrock_map_flag(model, "supports_bedrock_native_structured_output") is not False
        if _bedrock_map_flag(model, "supports_bedrock_native_structured_output_by_default") is True
        else _bedrock_map_flag(model, "supports_native_structured_output") is True
    )
    if isinstance(deployment_flag, bool) and not (map_flag and _is_copied_native_output_row(deployment_info)):
        return deployment_flag
    return deployment_info.get("supports_bedrock_native_structured_output") is not False and map_flag


def bedrock_batch_record_takes_native_output(
    model: str, response_format: object, model_info: Mapping[str, object] | None = None
) -> bool:
    schema: Final = _response_format_json_schema(response_format)
    return _bedrock_batch_native_output_enabled(model, model_info) and (
        schema is None
        or schema_property_count(schema) <= BEDROCK_NATIVE_OUTPUT_MAX_PROPERTIES
        or _bedrock_map_flag(model, "supports_bedrock_native_structured_output_by_default") is not True
    )


_SYSTEM_PROFILE_GEOS_BY_REGION_PREFIX: Final = MappingProxyType({"us": "us", "eu": "eu", "ca": "ca", "ap": "apac"})


def _region_turns_native_output_off(region: str, model: str) -> bool:
    in_region: Final = f"{region}/{model}"
    legacy: Final = _bedrock_map_flag(in_region, "supports_bedrock_native_structured_output_by_default")
    current: Final = (
        legacy
        if legacy is not None
        else _bedrock_map_flag(in_region, "bedrock_supports_native_structured_output_by_default_v2")
    )
    return current is False


def bedrock_batch_structured_output_model(profile_arn: str, model_behind_profile: str) -> str:
    arn_fields: Final = strip_bedrock_routing_prefix(profile_arn).split(":")
    region: Final = arn_fields[3] if len(arn_fields) > 3 else ""
    model: Final = strip_bedrock_routing_prefix(model_behind_profile)
    geo: Final = (
        "us-gov" if region.startswith("us-gov-") else _SYSTEM_PROFILE_GEOS_BY_REGION_PREFIX.get(region.split("-")[0])
    )
    system_profile: Final = f"{geo}.{model}" if geo is not None else None
    if system_profile is None or _region_turns_native_output_off(region, model):
        return model
    return system_profile if _model_cost_row_as_read(system_profile) is not None else model


def bedrock_cleaned_output_schema(
    model: str, schema: Mapping[str, object], custom_llm_provider: str = "bedrock"
) -> Mapping[str, object] | None:
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    return AnthropicConfig.native_output_schema(schema)


def bedrock_native_output_schema(
    model: str,
    schema: Mapping[str, object],
    custom_llm_provider: str = "bedrock",
    model_info: Mapping[str, object] | None = None,
) -> Mapping[str, object] | None:
    native_schema: Final = bedrock_cleaned_output_schema(model, schema, custom_llm_provider)
    return (
        (schema if native_schema is None else native_schema)
        if bedrock_chat_uses_native_structured_output(model, custom_llm_provider, model_info)
        else None
    )


def bedrock_native_output_format(
    model: str,
    output_format: Mapping[str, object],
    custom_llm_provider: str = "bedrock",
    model_info: Mapping[str, object] | None = None,
) -> Mapping[str, object] | None:
    schema: Final = output_format.get("schema")
    if not isinstance(schema, Mapping):
        return (
            output_format
            if bedrock_chat_uses_native_structured_output(model, custom_llm_provider, model_info)
            else None
        )
    native_schema: Final = bedrock_native_output_schema(model, schema, custom_llm_provider, model_info)
    if native_schema is None:
        return None
    return {**output_format, "schema": native_schema}


def apply_bedrock_invoke_structured_output(
    model: str,
    request_body: dict[str, object],  # mutable-ok: edited in place like siblings
    model_info: Mapping[str, object] | None = None,
    custom_llm_provider: str = "bedrock",
) -> None:
    """
    Route Anthropic structured-output params to the provider's native format.

    Consumes the legacy top-level ``output_format`` and the newer
    ``output_config.format``, keeping the pre-existing precedence of the legacy
    field when a request carries both. Native models receive
    ``output_config.format``. For every other model the schema is inlined into
    the last user message as best-effort text, with a warning because nothing
    enforces it.
    """
    legacy_output_format: Final = request_body.pop("output_format", None)
    output_config_format: Final = pop_bedrock_invoke_output_config_format(request_body)
    legacy_format: Final = json_object_or_none(legacy_output_format)
    schema_format: Final = legacy_format if legacy_format is not None else output_config_format
    if schema_format is None:
        return

    native_format: Final = bedrock_native_output_format(
        model,
        schema_format,
        custom_llm_provider=custom_llm_provider,
        model_info=model_info,
    )
    if native_format is not None:
        existing_output_config: Final = request_body.get("output_config")
        if isinstance(existing_output_config, dict):
            existing_output_config["format"] = native_format
        else:
            request_body["output_config"] = {"format": native_format}  # rebind-ok: out-param
        return

    verbose_logger.warning(
        "Bedrock Invoke: model=%s does not take native structured output for this schema "
        "per model_prices_and_context_window.json, so the JSON schema was inlined into "
        "the last user message and is NOT enforced by the model.",
        model,
    )
    convert_bedrock_invoke_output_format_to_inline_schema(
        output_format=schema_format,
        request_body=request_body,
    )


def strip_unsupported_bedrock_invoke_output_config_keys(
    model: str,
    request_body: dict[str, object],  # mutable-ok: edited in place like siblings
    accepts_effort: Callable[[], bool] | None = None,
) -> None:
    """
    Drop ``output_config`` keys the Bedrock model does not accept.

    ``format`` survives unconditionally: it is only attached for models whose map
    entry advertises ``supports_native_structured_output``. Effort-bearing keys
    survive only when the map flags ``supports_output_config`` or a
    ``supports_*_reasoning_effort`` tier; otherwise they are dropped with a
    warning so Bedrock does not reject the request.
    """
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    output_config: Final = request_body.get("output_config")
    if not isinstance(output_config, dict):
        return
    if all(key == "format" for key in output_config):
        return
    if _bedrock_model_supports(model, "supports_output_config") or AnthropicConfig.model_supports_effort_param(
        model, "bedrock"
    ):
        return
    if accepts_effort is not None and accepts_effort():
        return

    verbose_logger.warning(
        "Bedrock Invoke: stripping unsupported `output_config` keys for "
        "model=%s: neither `supports_output_config` nor any "
        "`supports_*_reasoning_effort` flag is set in "
        "model_prices_and_context_window.json. Add the capability "
        "flag to the model JSON entry if this model accepts "
        "`output_config`.",
        model,
    )
    preserved_format: Final = output_config.get("format")
    if preserved_format is None:
        request_body.pop("output_config", None)
    else:
        request_body["output_config"] = {"format": preserved_format}  # rebind-ok: out-param


_TOOL_ITEMS_ADAPTER: Final = TypeAdapter(tuple[object, ...])


def _is_str_keyed_dict(
    value: object,
) -> TypeIs[dict[str, object]]:  # guard-ok: JSON tool objects  # mutable-ok: fallbacks reuse tools edited in place
    return isinstance(value, dict)


def _normalize_custom_field_on_tool(tool: object) -> None:
    if not _is_str_keyed_dict(tool):
        return
    custom: Final = tool.pop("custom", None)
    if not _is_str_keyed_dict(custom) or "defer_loading" in tool:
        return
    deferred: Final = custom.get("defer_loading")
    if isinstance(deferred, bool):
        tool["defer_loading"] = deferred  # rebind-ok: a fallback reuses the caller's tool, as on main


def normalize_custom_field_on_tools(request_body: Mapping[str, object]) -> None:
    """
    Drop the ``custom`` field from each tool, first hoisting a boolean
    ``custom.defer_loading`` onto the top-level ``defer_loading`` flag that
    Bedrock and Anthropic actually document, unless the tool already carries one.

    Claude Code (v2.1.69+) is reported to send ``custom: {defer_loading: true}`` on
    tool definitions, which Bedrock rejects with ``"Extra inputs are not permitted"``.

    Args:
        request_body: The request dictionary to modify in-place.

    Ref: https://github.com/BerriAI/litellm/issues/22847
    """
    tools: Final = request_body.get("tools")
    if not tools or not isinstance(tools, list):
        return
    for tool in _TOOL_ITEMS_ADAPTER.validate_python(tools):
        _normalize_custom_field_on_tool(tool)


_TOOL_DICTS_ADAPTER: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def tools_without_eager_input_streaming(request_body: Mapping[str, object]) -> Sequence[object] | None:
    try:
        tools: Final = _TOOL_DICTS_ADAPTER.validate_python(request_body.get("tools"))
    except ValidationError:
        return None
    return [{key: value for key, value in tool.items() if key != "eager_input_streaming"} for tool in tools]


def _schema_node(value: object) -> dict[str, object] | None:
    return value if isinstance(value, dict) else None


def normalize_json_schema_custom_types_to_object(schema: object) -> None:
    """
    In-place: replace JSON Schema ``type: \"custom\"`` with ``\"object\"`` (iterative walk).

    Anthropic / Claude Code use ``custom`` for tool schemas; Bedrock Invoke and
    Bedrock Converse only accept standard JSON Schema type strings.

    Uses an explicit stack (not recursion) to satisfy recursive-function guards in CI.
    """
    stack: Final[list[object]] = [schema]
    seen: Final[set[int]] = set()
    while stack:
        node = _schema_node(stack.pop())
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if node.get("type") == "custom":
            node["type"] = "object"
        stack.extend((node.get("items"), node.get("additionalProperties")))
        for container in ("properties", "$defs"):
            stack.extend((_schema_node(node.get(container)) or {}).values())
        for combiner in ("allOf", "anyOf", "oneOf"):
            branches = node.get(combiner)
            if isinstance(branches, list):
                stack.extend(branches)


def normalize_tool_input_schema_types_for_bedrock_invoke(request_body: Mapping[str, object]) -> None:
    """
    Bedrock Invoke (Anthropic Messages) validates ``input_schema`` as JSON Schema.
    Anthropic's API allows ``type: \"custom\"`` for Claude Code custom tools; Bedrock
    rejects it with: ``tools.0.custom.input_schema.type: Input should be 'object'``.

    Normalizes ``type: \"custom\"`` to ``\"object\"`` throughout each tool's
    ``input_schema`` (recursive for nested properties, items, combinators).

    Args:
        request_body: Request dictionary to modify in-place.
    """
    tools: Final = request_body.get("tools")
    if not tools or not isinstance(tools, list):
        return
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        input_schema = tool.get("input_schema")
        if isinstance(input_schema, dict):
            normalize_json_schema_custom_types_to_object(input_schema)


def ensure_bedrock_anthropic_messages_tool_names(request_body: Mapping[str, object]) -> None:
    """
    Bedrock Invoke (Anthropic Messages) requires each custom tool to include ``name``.
    Some clients send only ``input_schema``; Bedrock then errors with
    ``tools.0.custom.name: Field required``.

    In-place: set ``name`` to ``litellm_unnamed_tool_{index}`` on a custom tool whose name
    is missing or blank. Typed tools pass through as sent, since a toolset entry refuses
    any name and a dated tool accepts only its fixed one.
    """
    tools: Final = request_body.get("tools")
    if not tools or not isinstance(tools, list):
        return
    for i, tool in enumerate(_TOOL_ITEMS_ADAPTER.validate_python(tools)):
        if not _is_str_keyed_dict(tool) or tool.get("type") not in (None, "custom"):
            continue
        name = tool.get("name")
        if name is None or (isinstance(name, str) and not name.strip()):
            tool["name"] = f"litellm_unnamed_tool_{i}"


class AmazonBedrockGlobalConfig:
    def __init__(self):
        pass

    def get_mapped_special_auth_params(self) -> dict[str, str]:
        """
        Mapping of common auth params across bedrock/vertex/azure/watsonx
        """
        return {"region_name": "aws_region_name"}

    def map_special_auth_params(self, non_default_params: Mapping[str, object], optional_params: dict):
        mapped_params: Final = self.get_mapped_special_auth_params()
        for param, value in non_default_params.items():
            if param in mapped_params:
                optional_params[mapped_params[param]] = value
        return optional_params

    def get_all_regions(self) -> list[str]:
        return (
            self.get_us_regions()
            + self.get_eu_regions()
            + self.get_ap_regions()
            + self.get_ca_regions()
            + self.get_sa_regions()
        )

    def get_ap_regions(self) -> list[str]:
        """
        Source: https://www.aws-services.info/bedrock.html
        """
        return [
            "ap-northeast-1",  # Asia Pacific (Tokyo)
            "ap-northeast-2",  # Asia Pacific (Seoul)
            "ap-northeast-3",  # Asia Pacific (Osaka)
            "ap-south-1",  # Asia Pacific (Mumbai)
            "ap-south-2",  # Asia Pacific (Hyderabad)
            "ap-southeast-1",  # Asia Pacific (Singapore)
            "ap-southeast-2",  # Asia Pacific (Sydney)
        ]

    def get_sa_regions(self) -> list[str]:
        return ["sa-east-1"]

    def get_eu_regions(self) -> list[str]:
        """
        Source: https://www.aws-services.info/bedrock.html
        """
        return [
            "eu-west-1",  # Europe (Ireland)
            "eu-west-2",  # Europe (London)
            "eu-west-3",  # Europe (Paris)
            "eu-central-1",  # Europe (Frankfurt)
            "eu-central-2",  # Europe (Zurich)
            "eu-south-1",  # Europe (Milan)
            "eu-south-2",  # Europe (Spain)
            "eu-north-1",  # Europe (Stockholm)
        ]

    def get_ca_regions(self) -> list[str]:
        return ["ca-central-1"]

    def get_us_regions(self) -> list[str]:
        """
        Source: https://www.aws-services.info/bedrock.html
        """
        return [
            "us-east-1",  # US East (N. Virginia)
            "us-east-2",  # US East (Ohio)
            "us-west-1",  # US West (N. California)
            "us-west-2",  # US West (Oregon)
            "us-gov-east-1",  # AWS GovCloud (US-East)
            "us-gov-west-1",  # AWS GovCloud (US-West)
        ]


class _HeaderSink(Protocol):
    def add_header(self, _name: str, _value: object, /) -> object: ...


class _RequestWithHeaders(Protocol):
    @property
    def headers(self) -> _HeaderSink: ...


def add_custom_header(headers: Mapping[str, object]):
    """Closure to capture the headers and add them."""

    def callback(request: _RequestWithHeaders, **kwargs: object):
        """Actual callback function that Boto3 will call."""
        for header_name, header_value in headers.items():
            request.headers.add_header(header_name, header_value)

    return callback


def _get_bedrock_client_ssl_verify() -> bool | str:
    """
    Get SSL verification setting for Bedrock client.

    Returns the SSL verification setting which can be:
    - True: Use default SSL verification
    - False: Disable SSL verification
    - str: Path to a custom CA bundle file
    """
    from litellm.llms.custom_httpx.http_handler import get_ssl_verify

    return get_ssl_verify()


def init_bedrock_client(
    region_name: object = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_region_name: str | None = None,
    aws_bedrock_runtime_endpoint: str | None = None,
    aws_session_name: str | None = None,
    aws_profile_name: str | None = None,
    aws_role_name: str | None = None,
    aws_web_identity_token: str | None = None,
    extra_headers: Mapping[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
):
    # check for custom AWS_REGION_NAME and use it if not passed to init_bedrock_client
    litellm_aws_region_name: Final = get_secret("AWS_REGION_NAME", None)
    standard_aws_region_name: Final = get_secret("AWS_REGION", None)
    ## CHECK IS  'os.environ/' passed in
    # Define the list of parameters to check
    params_to_check: Final = [
        aws_access_key_id,
        aws_secret_access_key,
        aws_region_name,
        aws_bedrock_runtime_endpoint,
        aws_session_name,
        aws_profile_name,
        aws_role_name,
        aws_web_identity_token,
    ]

    # Iterate over parameters and update if needed
    for i, param in enumerate(params_to_check):
        if param and param.startswith("os.environ/"):
            params_to_check[i] = get_secret(param)
    # Assign updated values back to parameters
    (
        aws_access_key_id,
        aws_secret_access_key,
        aws_region_name,
        aws_bedrock_runtime_endpoint,
        aws_session_name,
        aws_profile_name,
        aws_role_name,
        aws_web_identity_token,
    ) = params_to_check

    ssl_verify: Final = _get_bedrock_client_ssl_verify()

    ### SET REGION NAME
    resolved_region_name: Final = next(
        (
            candidate
            for candidate in (region_name, aws_region_name, litellm_aws_region_name, standard_aws_region_name)
            if isinstance(candidate, str) and candidate
        ),
        None,
    )
    if resolved_region_name is None:
        raise BedrockError(
            message="AWS region not set: set AWS_REGION_NAME or AWS_REGION env variable or in .env file",
            status_code=401,
        )

    # check for custom AWS_BEDROCK_RUNTIME_ENDPOINT and use it if not passed to init_bedrock_client
    env_aws_bedrock_runtime_endpoint: Final = get_secret("AWS_BEDROCK_RUNTIME_ENDPOINT")
    if aws_bedrock_runtime_endpoint:
        endpoint_url = aws_bedrock_runtime_endpoint
    elif env_aws_bedrock_runtime_endpoint:
        endpoint_url = env_aws_bedrock_runtime_endpoint
    else:
        endpoint_url = f"https://bedrock-runtime.{resolved_region_name}.{get_aws_dns_suffix(resolved_region_name)}"

    import boto3

    if isinstance(timeout, float):
        config = boto3.session.Config(connect_timeout=timeout, read_timeout=timeout)
    elif isinstance(timeout, httpx.Timeout):
        config = boto3.session.Config(connect_timeout=timeout.connect, read_timeout=timeout.read)
    else:
        config = boto3.session.Config()

    ### CHECK STS ###
    if aws_web_identity_token is not None and aws_role_name is not None and aws_session_name is not None:
        oidc_token: Final = get_secret(aws_web_identity_token)

        if oidc_token is None:
            raise BedrockError(
                message="OIDC token could not be retrieved from secret manager.",
                status_code=401,
            )

        sts_client = boto3.client("sts", verify=ssl_verify)

        # https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRoleWithWebIdentity.html
        # https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/sts/client/assume_role_with_web_identity.html
        sts_response = sts_client.assume_role_with_web_identity(
            RoleArn=aws_role_name,
            RoleSessionName=aws_session_name,
            WebIdentityToken=oidc_token,
            DurationSeconds=3600,
        )

        client = boto3.client(
            service_name="bedrock-runtime",
            aws_access_key_id=sts_response["Credentials"]["AccessKeyId"],
            aws_secret_access_key=sts_response["Credentials"]["SecretAccessKey"],
            aws_session_token=sts_response["Credentials"]["SessionToken"],
            region_name=resolved_region_name,
            endpoint_url=endpoint_url,
            config=config,
            verify=ssl_verify,
        )
    elif aws_role_name is not None and aws_session_name is not None:
        # use sts if role name passed in
        sts_client = boto3.client(
            "sts",
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            verify=ssl_verify,
        )

        sts_response = sts_client.assume_role(RoleArn=aws_role_name, RoleSessionName=aws_session_name)

        client = boto3.client(
            service_name="bedrock-runtime",
            aws_access_key_id=sts_response["Credentials"]["AccessKeyId"],
            aws_secret_access_key=sts_response["Credentials"]["SecretAccessKey"],
            aws_session_token=sts_response["Credentials"]["SessionToken"],
            region_name=resolved_region_name,
            endpoint_url=endpoint_url,
            config=config,
            verify=ssl_verify,
        )
    elif aws_access_key_id is not None:
        # uses auth params passed to completion
        # aws_access_key_id is not None, assume user is trying to auth using litellm.completion

        client = boto3.client(
            service_name="bedrock-runtime",
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            region_name=resolved_region_name,
            endpoint_url=endpoint_url,
            config=config,
            verify=ssl_verify,
        )
    elif aws_profile_name is not None:
        # uses auth values from AWS profile usually stored in ~/.aws/credentials

        client = boto3.Session(profile_name=aws_profile_name).client(
            service_name="bedrock-runtime",
            region_name=resolved_region_name,
            endpoint_url=endpoint_url,
            config=config,
            verify=ssl_verify,
        )
    else:
        # aws_access_key_id is None, assume user is trying to auth using env variables
        # boto3 automatically reads env variables

        client = boto3.client(
            service_name="bedrock-runtime",
            region_name=resolved_region_name,
            endpoint_url=endpoint_url,
            config=config,
            verify=ssl_verify,
        )
    if extra_headers:
        client.meta.events.register("before-sign.bedrock-runtime.*", add_custom_header(extra_headers))

    return client


class ModelResponseIterator:
    def __init__(self, model_response: object):
        self.model_response = model_response
        self.is_done = False

    # Sync iterator
    def __iter__(self):
        return self

    def __next__(self):
        if self.is_done:
            raise StopIteration
        self.is_done = True
        return self.model_response

    # Async iterator
    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.is_done:
            raise StopAsyncIteration
        self.is_done = True
        return self.model_response


def get_bedrock_tool_name(response_tool_name: str) -> str:
    """
    If litellm formatted the input tool name, we need to convert it back to the original name.

    Args:
        response_tool_name (str): The name of the tool as received from the response.

    Returns:
        str: The original name of the tool.
    """

    if response_tool_name in litellm.bedrock_tool_name_mappings.cache_dict:
        response_tool_name = litellm.bedrock_tool_name_mappings.cache_dict[response_tool_name]
    return response_tool_name


# Cache the global regions list at module level
_BEDROCK_GLOBAL_REGIONS: list[str] | None = None


def get_all_bedrock_regions() -> list[str]:
    """Get all Bedrock regions, cached at module level."""
    global _BEDROCK_GLOBAL_REGIONS
    if _BEDROCK_GLOBAL_REGIONS is None:
        _BEDROCK_GLOBAL_REGIONS = AmazonBedrockGlobalConfig().get_all_regions()
    return _BEDROCK_GLOBAL_REGIONS


_get_all_bedrock_regions = get_all_bedrock_regions


def get_bedrock_cross_region_inference_regions() -> list[str]:
    """Abbreviations of regions AWS Bedrock supports for cross region inference."""
    return ["global", "us", "eu", "apac", "jp", "au", "ca", "in", "us-gov"]


def extract_model_name_from_bedrock_arn(model: str) -> str:
    """
    Extract the model name from an AWS Bedrock ARN.
    Returns the string after the last '/' if 'arn' is in the input string.
    """
    if "arn" in model.lower():
        return model.split("/")[-1]
    return model


def is_bedrock_application_inference_profile_arn(model: str) -> bool:
    """
    An application inference profile ARN ends in an opaque id with no provider
    substring, so the invoke path cannot resolve a provider from it. Such ARNs
    must use the converse route, which needs no provider.
    """
    return ":application-inference-profile/" in model


_BEDROCK_ARN_RESOURCES_NAMING_NO_MODEL: Final = (
    ":application-inference-profile/",
    ":provisioned-model/",
    ":imported-model/",
    ":custom-model-deployment/",
)


def bedrock_arn_names_no_model(model: str) -> bool:
    return any(resource in model for resource in _BEDROCK_ARN_RESOURCES_NAMING_NO_MODEL)


def bedrock_arn_reads_base_model(model: str) -> bool:
    return is_bedrock_application_inference_profile_arn(model) or (
        bedrock_arn_names_no_model(model) and model.removeprefix("bedrock/").startswith("invoke/")
    )


def bedrock_capability_model(model: str, base_model: object) -> str:
    """The model id to look capabilities up by: the deployment's ``base_model`` for an
    application inference profile ARN on any route, or for any ARN whose resource id names
    no model under an ``invoke/`` route, else ``model``."""
    if isinstance(base_model, str) and base_model and bedrock_arn_reads_base_model(model):
        return strip_bedrock_routing_prefix(base_model)
    return model


def _provider_written_before_invoke_arn(model: str) -> str | None:
    routed: Final = model.removeprefix("bedrock/")
    if not routed.startswith("invoke/"):
        return None
    provider, _, arn = split_bedrock_region_path(routed)[1].partition("/")
    return provider if arn.startswith("arn:") else None


def invoke_body_model(model: str, base_model: object) -> str:
    """The model id an invoke call's body and response format are picked by: ``bedrock_capability_model``,
    unless a provider written before the ARN differs from the one ``base_model`` names, since the written one wins."""
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    capability_model: Final = bedrock_capability_model(model, base_model)
    written_provider: Final = _provider_written_before_invoke_arn(model)
    if written_provider is None or _same_invoke_provider(
        BaseAWSLLM.get_bedrock_invoke_provider(capability_model), written_provider
    ):
        return capability_model
    return model


_LLAMA_INVOKE_PROVIDERS: Final = frozenset({"meta", "llama"})


def _same_invoke_provider(named: str | None, written: str) -> bool:
    return named == written or {named, written} <= _LLAMA_INVOKE_PROVIDERS


def invoke_arn_runs_claude(model: str, base_model: object) -> bool:
    routed: Final = model.removeprefix("bedrock/")
    if not routed.startswith("invoke/"):
        return False
    model_id: Final = split_bedrock_region_path(routed)[1]
    provider, _, arn = model_id.partition("/")
    if arn.startswith("arn:"):
        return provider == "anthropic" and bedrock_arn_names_no_model(arn)
    return (
        model_id.startswith("arn:")
        and bedrock_arn_names_no_model(model_id)
        and isinstance(base_model, str)
        and "claude" in base_model.lower()
    )


def _invoke_arn_routed_by_base_model(model: str, model_id: str) -> bool:
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    return (
        model_id.startswith("arn:")
        and BedrockModelInfo.get_bedrock_route(model) == "invoke"
        and (bedrock_arn_names_no_model(model_id) or BaseAWSLLM.get_bedrock_invoke_provider(model) is None)
    )


def invoke_model_with_base_model_provider(model: str, base_model: object) -> str:
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    routed_id: Final = model.removeprefix("bedrock/").removeprefix("invoke/")
    model_id: Final = bedrock_model_id_without_region(routed_id)
    if not isinstance(base_model, str) or not _invoke_arn_routed_by_base_model(model, model_id):
        return model
    base_model_id: Final = strip_bedrock_routing_prefix(base_model)
    provider: Final = BaseAWSLLM.get_bedrock_invoke_provider(base_model_id) or (
        "anthropic" if "claude" in base_model_id.lower() else None
    )
    region_path: Final = routed_id.removesuffix(model_id)
    return model if provider is None else f"invoke/{region_path}{provider}/{model_id}"


def with_prompt_template_for_routed_model(
    litellm_params: dict[str, object],  # mutable-ok: the invoke handler takes litellm_params as a dict it pops from
    model: str,
    routed_model: str,
) -> dict[str, object]:  # mutable-ok: the invoke handler takes litellm_params as a dict it pops from
    templates: Final = as_str_mapping(litellm_params.get("custom_prompt_dict"))
    if routed_model == model or templates is None or model not in templates:
        return litellm_params
    return {**litellm_params, "custom_prompt_dict": {routed_model: templates[model], **templates}}


def strip_bedrock_routing_prefix(model: str) -> str:
    """Strip LiteLLM routing prefixes from model name."""
    for prefix in ["bedrock/", "chat_completions/", "converse/", "invoke/", "openai/", "mantle/", "nova-2/", "nova/"]:
        if model.startswith(prefix):
            model = model.split("/", 1)[1]
    return model


BEDROCK_CHAT_COMPLETIONS_ROUTE_PREFIX: Final = "chat_completions/"
BEDROCK_CONVERSE_ROUTE_PREFIX: Final = "converse/"


def without_bedrock_route_prefix(model: str) -> str:
    return model.replace(BEDROCK_CONVERSE_ROUTE_PREFIX, "").replace(BEDROCK_CHAT_COMPLETIONS_ROUTE_PREFIX, "")


def split_bedrock_region_path(model: str) -> tuple[str | None, str]:
    """Split a ``<region>/<model-id>`` routing path into the region and the id AWS receives.

    ``bedrock/us-gov-west-1/openai.gpt-oss-20b-1:0`` -> ``("us-gov-west-1", "openai.gpt-oss-20b-1:0")``;
    a model without a region path comes back as ``(None, <routing-prefix-stripped id>)``.
    """
    stripped: Final = strip_bedrock_routing_prefix(model)
    region, separator, model_id = stripped.partition("/")
    if separator and region in get_all_bedrock_regions():
        return region, model_id
    return None, stripped


_RUNTIME_ENDPOINT_FIRST_BEDROCK_ROUTES: Final[frozenset[BedrockRoute]] = frozenset({"converse", "chat_completions"})
_MODEL_ID_REGION_BEDROCK_ROUTES: Final[frozenset[BedrockRoute]] = frozenset({"converse", "invoke"})


def bedrock_runtime_endpoint(params: Mapping[str, object]) -> str | None:
    configured_endpoint: Final = params.get("aws_bedrock_runtime_endpoint")
    return (configured_endpoint if isinstance(configured_endpoint, str) else None) or get_secret_str(
        "AWS_BEDROCK_RUNTIME_ENDPOINT"
    )


def bedrock_served_endpoint(route: BedrockRoute, api_base: str | None, params: Mapping[str, object]) -> str | None:
    runtime_endpoint: Final = bedrock_runtime_endpoint(params)
    if route in _RUNTIME_ENDPOINT_FIRST_BEDROCK_ROUTES:
        return runtime_endpoint or api_base
    return api_base or runtime_endpoint


def _bedrock_model_id_price_region(route: BedrockRoute, model: str, params: Mapping[str, object]) -> str | None:
    model_id: Final = params.get("model_id")
    if route not in _MODEL_ID_REGION_BEDROCK_ROUTES or not isinstance(model_id, str):
        return None
    path_region, _ = split_bedrock_region_path(model)
    arn_region: Final = get_bedrock_arn_region(model_id)
    return None if path_region is None or arn_region in (None, path_region) else arn_region


def bedrock_price_region(
    route: BedrockRoute, model: str, served_endpoint: str | None, params: Mapping[str, object]
) -> str | None:
    if route == "claude_platform":
        return None
    configured_region: Final = params.get("aws_region_name")
    caller_region: Final = configured_region if isinstance(configured_region, str) else None
    if served_endpoint is not None:
        return get_bedrock_host_region(served_endpoint) or caller_region
    return caller_region or _bedrock_model_id_price_region(route, model, params)


_MODEL_COST_ENTRY_ADAPTER: Final = TypeAdapter(dict[str, object])


def _model_cost_row(key: str) -> object:
    return litellm.model_cost.get(key)


def _model_cost_entry(key: str) -> Mapping[str, object] | None:
    raw: Final = _model_cost_row(key)
    return None if raw is None else _MODEL_COST_ENTRY_ADAPTER.validate_python(raw)


def _model_cost_row_as_read(key: str) -> Mapping[str, object] | None:
    raw: Final = _model_cost_row(key)
    if raw is None:
        return None
    return with_row_configs(
        _MODEL_COST_ENTRY_ADAPTER.validate_python(raw),
        registered=raw.registered_fields if isinstance(raw, AliasedCostEntry) else frozenset(),
    )


def _cost_map_row_names_a_provider(key: str) -> bool:
    entry: Final = _model_cost_entry(key)
    return entry is not None and entry.get("litellm_provider") is not None


def _bedrock_price_map_keys(model: str) -> tuple[str, ...]:
    return (model, strip_bedrock_routing_prefix(model), split_bedrock_region_path(model)[1])


def _bedrock_price_map_entries(model: str) -> tuple[Mapping[str, object] | None, ...]:
    return tuple(_model_cost_entry(key) for key in _bedrock_price_map_keys(model))


def _bedrock_price_map_flag(model: str, flag: str) -> bool:
    return any(entry is not None and entry.get(flag) is True for entry in _bedrock_price_map_entries(model))


def _bedrock_price_map_str(model: str, field: str) -> str | None:
    values: Final = (None if entry is None else entry.get(field) for entry in _bedrock_price_map_entries(model))
    return next((value for value in values if isinstance(value, str)), None)


def _loaded_catalog_reasoning_effort_levels(model: str) -> tuple[Sequence[object], ...]:
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    keys: Final = (GetModelCostMap.loaded_model_cost_map_key(key) for key in _bedrock_price_map_keys(model))
    rows: Final = (catalog.get(key) for key in keys if key is not None)
    listed: Final = (as_object_list(row.get("reasoning_effort_levels")) for row in rows if row is not None)
    return tuple(levels for levels in listed if levels is not None)


def _catalog_leaves_out_reasoning_effort(model: str, level: str, model_info: Mapping[str, object] | None) -> bool:
    from litellm.litellm_core_utils.reasoning_effort_capability import deployment_reasoning_effort_levels

    if deployment_reasoning_effort_levels(model_info):
        return False
    catalog_levels: Final = _loaded_catalog_reasoning_effort_levels(model)
    return bool(catalog_levels) and all(level not in levels for levels in catalog_levels)


def _bedrock_inference_profile_entries(model: str) -> tuple[Mapping[str, object] | None, ...]:
    arn_profile_id: Final = extract_model_name_from_bedrock_arn(strip_bedrock_routing_prefix(model))
    return (*_bedrock_price_map_entries(model), _model_cost_entry(arn_profile_id))


def _price_map_entry_lists_endpoint(entry: Mapping[str, object] | None, endpoint: str) -> bool:
    endpoints: Final = None if entry is None else entry.get("supported_endpoints")
    return isinstance(endpoints, (list, tuple)) and endpoint in endpoints


def _openai_gpt_version(model: str) -> tuple[int, int] | None:
    match: Final = _OPENAI_GPT_VERSION_RE.search(model)
    if match is None:
        return None
    return int(match.group(2)), int(match.group(3) or 0)


def _bedrock_runtime_chat_completions_default_family(model: str) -> bool:
    if _XAI_GROK_MODEL_RE.search(model) is not None:
        return True
    gpt_version: Final = _openai_gpt_version(model)
    return gpt_version is not None and gpt_version >= _BEDROCK_RUNTIME_CHAT_COMPLETIONS_DEFAULT_SINCE


def bedrock_runtime_chat_completions_is_default(model: str) -> bool:
    """Whether a model with no route prefix goes to bedrock-runtime's native Chat Completions by default.

    Grok (``xai.grok-*``) and GPT 5.6 and newer (``openai.gpt-<major>[.<minor>]`` at or above 5.6, which
    gpt-oss never matches) whose price-map row lists ``/v1/chat/completions`` in ``supported_endpoints``.
    Older GPT rows and gpt-oss stay on Converse unless the ``chat_completions/`` prefix opts them in.
    """
    if not _bedrock_runtime_chat_completions_default_family(model):
        return False
    return any(
        _price_map_entry_lists_endpoint(entry, _BEDROCK_RUNTIME_CHAT_COMPLETIONS_ENDPOINT)
        for entry in _bedrock_price_map_entries(model)
    )


def bedrock_row_rejects_stop_sequences(model: str) -> bool:
    """Whether the model's price-map row sets ``supports_stop_sequences: false``.

    Amazon Ergo answers Converse's ``stopSequences`` with ``This model doesn't support the stopSequences field``
    (checked live on 2026-12-02), so Converse leaves ``stop`` out of its supported params and litellm refuses it,
    or drops it under ``drop_params``, like any other unsupported param. The native Chat Completions config leaves
    it out too, since AWS's native endpoint applies ``stop`` to Ergo's hidden reasoning and answers with no content
    (checked live on 2026-12-04).
    """
    return any(
        entry is not None and entry.get("supports_stop_sequences") is False
        for entry in _bedrock_inference_profile_entries(model)
    )


def bedrock_row_rejects_sampling_params(model: str) -> bool:
    """Whether the price-map row sets ``supports_sampling_params: false`` for a model AWS refuses them on outright.

    Amazon Ergo answers ``temperature`` and ``top_p`` with a 400 unless they hold its fixed values. Claude rows set the
    flag for Anthropic's own rule, which lets ``temperature: 1`` through, and GPT rows, Daybreak Blue included, for AWS
    refusing them only while the model reasons, so neither counts here.
    """
    if _is_claude_behind_any_region_prefix(model) or _OPENAI_GPT_FAMILY_RE.search(model) is not None:
        return False
    return any(
        entry is not None and entry.get("supports_sampling_params") is False
        for entry in _bedrock_inference_profile_entries(model)
    )


def bedrock_rejects_stop_sequences(model: str) -> bool:
    """Whether litellm keeps stop sequences away from AWS for this model on every Bedrock route.

    A price-map row declares it with ``supports_stop_sequences: false`` (``bedrock_row_rejects_stop_sequences``).
    Grok and GPT 5.6 and newer answer ``stopSequences`` on Converse and ``stop`` on native Chat Completions alike
    with the same error (Grok 4.6 and 4.7, GPT 5.6 and GPT 6.1 checked live on 2026-10-09) and stay a family check
    for rows that do not declare it. litellm drops ``stop`` for these models instead of forwarding it to a 400.
    """
    return bedrock_row_rejects_stop_sequences(model) or _bedrock_runtime_chat_completions_default_family(model)


def bedrock_converse_takes_reasoning_effort_block(model: str) -> bool:
    """Whether Converse takes this model's effort as ``additionalModelRequestFields.reasoning.effort``.

    Data-driven from the price-map ``supports_bedrock_converse_reasoning_effort_block`` flag. Amazon Ergo reads its
    effort only there and answers 200 to the Anthropic ``thinking`` field while ignoring it (checked live on
    2026-12-02), so without the flag every effort level was a no-op.
    """
    return any(
        entry is not None and entry.get("supports_bedrock_converse_reasoning_effort_block") is True
        for entry in _bedrock_inference_profile_entries(model)
    )


def bedrock_chat_completions_takes_reasoning_effort(model: str, effort: str) -> bool:
    """Whether AWS's native Chat Completions takes an effort level the model's Converse row turns off.

    Data-driven from the price-map ``supports_bedrock_chat_completions_<level>_reasoning_effort`` flag. GPT 5.4 and
    5.5 take ``minimal`` there while Converse answers it with a 400 (both checked live on 2026-12-05).
    """
    return any(
        entry is not None and entry.get(f"supports_bedrock_chat_completions_{effort}_reasoning_effort") is True
        for entry in _bedrock_inference_profile_entries(model)
    )


def bedrock_runtime_chat_completions_serves_tools_with_reasoning(model: str) -> bool:
    """Whether AWS's native Chat Completions serves this model's function tools with any ``reasoning_effort``.

    Data-driven from the price-map ``supports_bedrock_runtime_chat_completions_tools_with_reasoning``
    flag (gpt-oss, Grok). Without it AWS only takes tools with ``reasoning_effort="none"``
    (the GPT-5.6 family), and Converse serves tools with any effort, so those requests fall back to it.
    """
    return _bedrock_price_map_flag(model, "supports_bedrock_runtime_chat_completions_tools_with_reasoning")


def bedrock_runtime_chat_completions_enforces_response_format(model: str) -> bool:
    """Whether AWS's native Chat Completions enforces a ``response_format`` schema for this model.

    Data-driven from the price-map ``supports_bedrock_runtime_chat_completions_response_format`` flag
    (GPT-5.6, Grok). Without it AWS accepts the field and answers with unconstrained text (gpt-oss), so
    Converse, which emulates the schema through a forced ``json_tool_call`` tool, serves those requests.
    """
    return _bedrock_price_map_flag(model, "supports_bedrock_runtime_chat_completions_response_format")


def bedrock_converse_supports_tool_result_images(model: str) -> bool:
    """Whether Converse accepts an image nested in ``toolResult.content``.

    Missing means yes, which is what Claude accepts. A price-map row sets
    ``supports_bedrock_converse_tool_result_images`` to false when Bedrock
    rejects that image and it has to sit beside the tool result instead.
    """
    entries: Final = tuple(entry for entry in _bedrock_price_map_entries(model) if entry is not None)
    if not entries:
        return True
    return all(entry.get("supports_bedrock_converse_tool_result_images") is not False for entry in entries)


BEDROCK_NON_PDF_DOCUMENT_CACHE_POINT_FLAG: Final = "bedrock_supports_converse_cache_point_after_non_pdf_document"


def bedrock_converse_supports_cache_point_after_non_pdf_document(
    model: str, model_info: Mapping[str, object] | None = None
) -> bool:
    """Whether Converse takes a cachePoint right after a non-PDF document with no earlier cachePoint in its message.

    ``bedrock_supports_converse_cache_point_after_non_pdf_document`` decides, the deployment's ``model_info`` first
    and then the price map. Where neither states it, only a model whose id names Claude, which answers 400, is taken
    to refuse it, the way the tool cache point setting falls back on the Nova name, so Nova (checked live), any
    family nobody checked, and an application inference profile ARN with no base_model keep their request as sent.
    """
    deployment: Final = (
        None if model_info is None else lax_bool(model_info.get(BEDROCK_NON_PDF_DOCUMENT_CACHE_POINT_FLAG))
    )
    if deployment is not None:
        return deployment
    price_map_keys: Final = _bedrock_price_map_keys(model)
    keys: Final = (*price_map_keys, *map(get_bedrock_base_model, price_map_keys))
    rows: Final = (_model_cost_row_as_read(key) for key in keys)
    mapped: Final = next(
        (
            flag
            for row in rows
            if row is not None and (flag := lax_bool(row.get(BEDROCK_NON_PDF_DOCUMENT_CACHE_POINT_FLAG))) is not None
        ),
        None,
    )
    return mapped if mapped is not None else not _is_claude_behind_any_region_prefix(model)


_BEDROCK_INVOKE_BODY_FLAGS: Final = frozenset({"supports_bedrock_invoke_messages", "supports_bedrock_invoke_prompt"})


def _bedrock_invoke_price_map_keys(model: str) -> tuple[str, ...]:
    return (
        model,
        strip_bedrock_routing_prefix(model),
        split_bedrock_region_path(model)[1],
        get_bedrock_base_model(model),
    )


def _bedrock_invoke_body_flag_entries(model: str) -> tuple[Mapping[str, object], ...]:
    from litellm.utils import get_bundled_model_cost_map

    keys: Final = _bedrock_invoke_price_map_keys(model)
    loaded: Final = tuple(entry for entry in map(_model_cost_entry, keys) if entry is not None)
    if any(not _BEDROCK_INVOKE_BODY_FLAGS.isdisjoint(entry) for entry in loaded):
        return loaded
    bundled: Final = get_bundled_model_cost_map()
    return tuple(entry for entry in map(bundled.get, keys) if entry is not None)


def bedrock_invoke_takes_messages(model: str) -> bool:
    entries: Final = _bedrock_invoke_body_flag_entries(model)
    return not any(entry.get("supports_bedrock_invoke_messages") is False for entry in entries)


def bedrock_invoke_takes_prompt(model: str) -> bool:
    entries: Final = _bedrock_invoke_body_flag_entries(model)
    return any(entry.get("supports_bedrock_invoke_prompt") is True for entry in entries)


def bedrock_model_is_openai_gpt(model: str) -> bool:
    """A GPT-5.x or GPT-6.x id, never GPT-OSS: the families whose sampling params AWS ties to reasoning being off."""
    return _openai_gpt_version(model) is not None


def bedrock_runtime_chat_completions_serves_reasoning_inline(model: str) -> bool:
    """Whether AWS's native Chat Completions writes this model's reasoning inline in the answer text.

    Data-driven from the price-map ``supports_bedrock_runtime_chat_completions_inline_reasoning`` flag (gpt-oss).
    A flagged model opens its answer with a ``<reasoning>...</reasoning>`` block instead of a
    ``reasoning_content`` field, so litellm splits that block out for it and keeps every other model's
    text as sent.
    """
    return _bedrock_price_map_flag(model, "supports_bedrock_runtime_chat_completions_inline_reasoning")


BEDROCK_CONVERSE_ONLY_REQUEST_KEYS: Final = frozenset(
    (
        "guardrailConfig",
        "performanceConfig",
        "serviceTier",
        "requestMetadata",
        "outputConfig",
        "thinking",
        "additionalModelRequestFields",
        "top_k",
        "stop",
        "model_id",
    )
)


def _response_format_needs_converse(model: str, response_format: object) -> bool:
    if response_format is None:
        return False
    if not isinstance(response_format, Mapping):
        return not bedrock_runtime_chat_completions_enforces_response_format(model)
    response_format_type: Final = response_format.get("type")
    if response_format_type == "text":
        return False
    is_json_schema: Final = response_format_type == "json_schema" and "json_schema" in response_format
    return not (is_json_schema and bedrock_runtime_chat_completions_enforces_response_format(model))


def _bedrock_body_needs_converse(model: str, params: Mapping[str, object]) -> bool:
    converse_only_keys: Final = (
        BEDROCK_CONVERSE_ONLY_REQUEST_KEYS - {"stop"}
        if bedrock_rejects_stop_sequences(model)
        else BEDROCK_CONVERSE_ONLY_REQUEST_KEYS
    )
    return any(params.get(key) is not None for key in converse_only_keys) or _response_format_needs_converse(
        model, params.get("response_format")
    )


def _flagged_tool_call_needs_converse(
    model: str, request_params: Mapping[str, object], model_info: Mapping[str, object] | None
) -> bool:
    extra_body: Final = as_str_mapping(request_params.get("extra_body"))
    if extra_body is not None and _bedrock_body_needs_converse(model, extra_body):
        return True
    reasoning_effort: Final = request_params.get("reasoning_effort")
    if reasoning_effort is None:
        return False
    return not isinstance(reasoning_effort, str) or _catalog_leaves_out_reasoning_effort(
        model, reasoning_effort, model_info
    )


def bedrock_request_needs_converse(
    model: str, request_params: Mapping[str, object], model_info: Mapping[str, object] | None = None
) -> bool:
    """Whether a request on the native Chat Completions route must still be served by Converse.

    The route is the default for GPT 5.6 and newer (``bedrock_runtime_chat_completions_is_default``) and the
    ``chat_completions/`` prefix's opt-in for the rest; this decides the fallback for both alike.

    Converse-shaped body keys (``BEDROCK_CONVERSE_ONLY_REQUEST_KEYS``, the Anthropic-style ``thinking``
    block and the ``additionalModelRequestFields`` / ``top_k`` extension params included, which only Converse
    forwards as ``additionalModelRequestFields`` and ``inferenceConfig``) have no field on
    AWS's native OpenAI surface, a ``model_id`` override (an application inference profile or provisioned
    throughput ARN) is only encoded into Converse's request URL and so stays on Converse like the
    ``bedrock/arn:...`` model form, ``stop`` stays on Converse where it fails loudly instead of silently
    stopping hidden reasoning (except on models that reject stop sequences everywhere,
    ``bedrock_rejects_stop_sequences``, where both routes drop it), operator-owned request metadata is only
    written onto the Converse body,
    function tools (``tools`` or legacy ``functions``) on a model without
    ``supports_bedrock_runtime_chat_completions_tools_with_reasoning`` (a boolean in the deployment's
    ``model_info`` overrides the catalog's, though a deployment's ``true`` keeps an object ``reasoning_effort``,
    and one the loaded catalog's ``reasoning_effort_levels`` leave out when the deployment lists none of its own,
    off it) are
    rejected there unless ``reasoning_effort`` is exactly ``"none"`` (function-only ``tools`` on a model listing
    ``/v1/responses`` are bridged to bedrock-runtime's native Responses API instead), and a ``response_format``
    goes native only as
    ``{"type": "json_schema", "json_schema": ...}`` (a pydantic model is converted to that) on a model with
    ``supports_bedrock_runtime_chat_completions_response_format``: a schema on any other model is only
    honored by Converse, and every ``json_object`` form (``response_schema`` included) keeps Converse's
    handling everywhere, since AWS's native surface rejects that type with a 400 unless the prompt
    mentions json.
    """
    if bedrock_request_metadata_is_owned() or _bedrock_body_needs_converse(model, request_params):
        return True
    return _chat_completions_rejects_function_tools(model, request_params, model_info) and not _bridgeable_to_responses(
        model, request_params
    )


def _chat_completions_rejects_function_tools(
    model: str, request_params: Mapping[str, object], model_info: Mapping[str, object] | None
) -> bool:
    if (
        not (request_params.get("tools") or request_params.get("functions"))
        or request_params.get("reasoning_effort") == "none"
    ):
        return False
    declared: Final = lax_bool((model_info or {}).get("supports_bedrock_runtime_chat_completions_tools_with_reasoning"))
    if declared is False:
        return True
    catalog_serves: Final = bedrock_runtime_chat_completions_serves_tools_with_reasoning(model)
    if declared is True and not catalog_serves:
        return _flagged_tool_call_needs_converse(model, request_params, model_info)
    return not catalog_serves


class _NamedFunction(TypedDict):
    name: ReadOnly[str]


class _FunctionTool(TypedDict):
    type: ReadOnly[Literal["function"]]
    function: ReadOnly[_NamedFunction]


_FUNCTION_TOOLS_ADAPTER: Final = TypeAdapter(tuple[_FunctionTool, ...])
_OPENAI_FUNCTION_NAME: Final = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def _function_tools_only(tools: object) -> bool:
    if not isinstance(tools, (list, tuple)):
        return False
    try:
        validated: Final = _FUNCTION_TOOLS_ADAPTER.validate_python(tools)
    except ValidationError:
        return False
    return all(_OPENAI_FUNCTION_NAME.fullmatch(tool["function"]["name"]) for tool in validated)


_EXTRA_BODY_ADAPTER: Final = TypeAdapter(dict[str, object])
_RESPONSES_INPUTS_CHAT_HOOKS_NEVER_CHECK: Final = frozenset({"previous_response_id", "instructions", "prompt"})
_EXTRA_BODY_KEYS_THE_RESPONSES_BRIDGE_CARRIES: Final = frozenset(
    {*ResponsesAPIOptionalRequestParams.__annotations__, "reasoning_effort", "reasoningSummary", "reasoning_summary"}
    - {"tools", "max_output_tokens", *_RESPONSES_INPUTS_CHAT_HOOKS_NEVER_CHECK}
)
_CHAT_PARAMS_THE_RESPONSES_BRIDGE_DROPS: Final = MappingProxyType(
    {
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "logprobs": False,
        "top_logprobs": None,
        "logit_bias": None,
        "seed": None,
        "modalities": None,
        "audio": None,
        "prediction": None,
        "web_search_options": None,
        "function_call": None,
        "include_server_side_tool_invocations": None,
    }
)
_ENCRYPTED_REASONING: Final = "reasoning.encrypted_content"
_INCLUDE_ADAPTER: Final = TypeAdapter(tuple[object, ...])


def _names_a_comparison_response(prompt_cache_options: object) -> bool:
    options: Final = as_str_mapping(prompt_cache_options)
    return options is not None and options.get("comparison_response_id") is not None


def _extra_body_bridgeable(extra_body: object) -> bool:
    if extra_body is None:
        return True
    if not isinstance(extra_body, dict):
        return False
    validated: Final = _EXTRA_BODY_ADAPTER.validate_python(extra_body)
    return (
        validated.keys() <= _EXTRA_BODY_KEYS_THE_RESPONSES_BRIDGE_CARRIES
        and isinstance(validated.get("store", False), bool)
        and isinstance(validated.get("include"), (list, tuple, NoneType))
        and not _names_a_comparison_response(validated.get("prompt_cache_options"))
    )


def _sets_a_chat_param_the_responses_bridge_drops(request_params: Mapping[str, object]) -> bool:
    return any(
        request_params.get(param) not in (None, no_op_value)
        for param, no_op_value in _CHAT_PARAMS_THE_RESPONSES_BRIDGE_DROPS.items()
    )


_CHAT_PARAM_NAMES: Final = frozenset(
    {*DEFAULT_CHAT_COMPLETION_PARAM_VALUES, *OPENAI_CHAT_COMPLETION_PARAMS, "extra_body"}
)


def _provider_specific_param(name: str) -> bool:
    return not (
        name in _CHAT_PARAM_NAMES
        or name in _EXTRA_BODY_KEYS_THE_RESPONSES_BRIDGE_CARRIES
        or name.startswith("aws_")
        or is_litellm_owned_kwarg(name)
    )


def _passes_a_provider_specific_param(request_params: Mapping[str, object]) -> bool:
    return any(value is not None and _provider_specific_param(name) for name, value in request_params.items())


def _bridgeable_to_responses(model: str, request_params: Mapping[str, object]) -> bool:
    return (
        not request_params.get("functions")
        and request_params.get("aws_bedrock_client") is None
        and _function_tools_only(request_params.get("tools"))
        and _extra_body_bridgeable(request_params.get("extra_body"))
        and not _passes_a_provider_specific_param(request_params)
        and not _sets_a_chat_param_the_responses_bridge_drops(request_params)
        and isinstance(request_params.get("reasoning_effort"), (str, NoneType))
        and isinstance(request_params.get("store"), (bool, NoneType))
        and isinstance(request_params.get("include"), (list, tuple, NoneType))
        and not _names_a_comparison_response(request_params.get("prompt_cache_options"))
        and _bedrock_serves_responses(model)
    )


def _bedrock_serves_responses(model: str) -> bool:
    region, model_id = split_bedrock_region_path(model)
    return region is None and any(
        _price_map_entry_lists_endpoint(_model_cost_entry(key), "/v1/responses")
        for key in (model_id, f"bedrock/{model_id}")
    )


def bedrock_responses_bridge_optional_params(optional_params: Mapping[str, object]) -> Mapping[str, object]:
    extra_body: Final = optional_params.get("extra_body")
    extra_body_params: Final = _EXTRA_BODY_ADAPTER.validate_python(extra_body) if isinstance(extra_body, dict) else {}
    if extra_body_params.get("store", optional_params.get("store")) is True:
        return optional_params
    include: Final = extra_body_params.get("include", optional_params.get("include"))
    requested: Final = _INCLUDE_ADAPTER.validate_python(include or ())
    return {
        **optional_params,
        **(
            {"extra_body": {key: value for key, value in extra_body_params.items() if key != "include"}}
            if "include" in extra_body_params
            else {}
        ),
        "store": False,
        "include": [*requested, *(() if _ENCRYPTED_REASONING in requested else (_ENCRYPTED_REASONING,))],
    }


def bedrock_responses_bridge_api_base(api_base: str | None, aws_bedrock_runtime_endpoint: object) -> str | None:
    return (
        (aws_bedrock_runtime_endpoint if isinstance(aws_bedrock_runtime_endpoint, str) else None)
        or get_secret_str("AWS_BEDROCK_RUNTIME_ENDPOINT")
        or api_base
    )


def bedrock_responses_bridge_call_params(
    optional_params: Mapping[str, object], litellm_params: Mapping[str, object], api_base: str | None
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    return (
        bedrock_responses_bridge_optional_params(optional_params),
        {
            **litellm_params,
            "api_base": bedrock_responses_bridge_api_base(api_base, litellm_params.get("aws_bedrock_runtime_endpoint")),
        },
    )


def _chat_completions_unless_converse_needed(
    model: str, request_params: Mapping[str, object] | None, model_info: Mapping[str, object] | None
) -> Literal["converse", "chat_completions", "responses"]:
    if request_params is None:
        return "chat_completions"
    if bedrock_request_needs_converse(model, request_params, model_info):
        return "converse"
    if not _chat_completions_rejects_function_tools(model, request_params, model_info):
        return "chat_completions"
    return "converse" if request_params.get("_litellm_responses_api_bridge_allowed") is False else "responses"


def bedrock_route_for_request(
    model: str,
    request_params: Mapping[str, object],
    additional_drop_params: Sequence[object] | None,
    model_info: Mapping[str, object] | None = None,
) -> BedrockRoute:
    """The route for one request, decided from the caller's raw params before any provider mapping.

    Param mapping and dispatch both call this with the same inputs, so a request that falls back to
    Converse is mapped with the Converse config and sent to Converse, never one without the other.
    """
    dropped: Final = frozenset(additional_drop_params or ())
    extra_body: Final = as_str_mapping(request_params.get("extra_body")) if "extra_body" not in dropped else None
    nested_drops: Final = tuple(
        path.removeprefix("extra_body.")
        for path in (additional_drop_params or ())
        if isinstance(path, str) and path.startswith("extra_body.")
    )
    kept_extra_body: Final = (
        delete_nested_values(extra_body, nested_drops) if extra_body is not None and nested_drops else extra_body
    )
    return BedrockModelInfo.get_bedrock_route(
        model,
        MappingProxyType(
            {
                key: kept_extra_body if key == "extra_body" and kept_extra_body is not None else value
                for key, value in request_params.items()
                if key not in dropped
            }
        ),
        model_info,
    )


def bedrock_request_bridges_to_responses(
    custom_llm_provider: str | None,
    model: str,
    request_params: Mapping[str, object],
    additional_drop_params: Sequence[str] | None,
    model_info: Mapping[str, object] | None = None,
) -> bool:
    if custom_llm_provider != "bedrock":
        return False
    return bedrock_route_for_request(model, request_params, additional_drop_params, model_info) == "responses"


def is_bedrock_mantle_route(model: str) -> bool:
    return "mantle/" in model and BedrockModelInfo.named_bedrock_route(model, None) == "mantle"


def is_bedrock_mantle_model(model: str) -> bool:
    return model.startswith("bedrock_mantle/") or is_bedrock_mantle_route(model)


def strip_bedrock_throughput_suffix(model: str) -> str:
    """Strip throughput tier suffixes and context window suffixes from Bedrock model names."""
    import re

    # Pattern matches model:version:throughput where throughput is like 51k, 18k, etc.
    # Keep the model:version part, strip the :throughput suffix
    model = re.sub(r"(:\d+):\d+k$", r"\1", model)
    # Strip context window suffixes like [1m], [200k], etc.
    # e.g. "us.anthropic.claude-opus-4-6-v1[1m]" -> "us.anthropic.claude-opus-4-6-v1"
    model = re.sub(r"\[\w+\]$", "", model)
    return model


MANTLE_MESSAGES_PATH: Final = "/anthropic/v1/messages"
_MANTLE_OPENAI_BASE_SUFFIXES: Final = ("/openai/v1", "/v1")


def _mantle_api_base_from_env() -> str | None:
    env_base: Final = get_secret_str("BEDROCK_MANTLE_API_BASE")
    if env_base is None:
        return None
    base: Final = env_base.rstrip("/")
    return next((base[: -len(suffix)] for suffix in _MANTLE_OPENAI_BASE_SUFFIXES if base.endswith(suffix)), base)


BEDROCK_SERVICE_TIERS: Final = ("default", "flex", "priority", "reserved")
_BEDROCK_SERVICE_TIER_ALIASES: Final = MappingProxyType({"standard": "default", "standard_only": "default"})


def bedrock_service_tier_name(requested_tier: str) -> str:
    tier: Final = requested_tier.lower()
    return _BEDROCK_SERVICE_TIER_ALIASES.get(tier, tier)


def bedrock_runtime_chat_completions_service_tiers(model: str) -> tuple[str, ...]:
    priced_ultrafast: Final = any(
        entry is not None and entry.get("input_cost_per_token_ultrafast") is not None
        for entry in _bedrock_price_map_entries(model)
    )
    return (*BEDROCK_SERVICE_TIERS, "ultrafast") if priced_ultrafast else BEDROCK_SERVICE_TIERS


def resolve_bedrock_service_tier(
    value: object, model: str, drop_params: bool, tiers: Sequence[str] = BEDROCK_SERVICE_TIERS
) -> str | None:
    tier: Final = bedrock_service_tier_name(value) if isinstance(value, str) else None
    if value is None or tier == "auto":
        return None
    if tier is not None and tier in tiers:
        return tier
    if not (litellm.drop_params or drop_params):
        raise litellm.utils.UnsupportedParamsError(
            message=f"{model} does not support service_tier={value!r} on this Bedrock route, which takes "
            f"auto, standard, or one of {', '.join(tiers)}. {DROP_UNSUPPORTED_PARAMS_HINT}",
            status_code=400,
        )
    verbose_logger.warning("Dropping service_tier=%r for %s, since this Bedrock route does not serve it.", value, model)
    return None


def is_bedrock_service_tier_rejection(error: BedrockError, tier: str) -> bool:
    if error.status_code != 400 or error.status_code_is_synthesized:
        return False
    body: Final = loads_json_object(error.message)
    if body is None:
        return False
    if body.get("message") == "The provided service tier is not supported for this model.":
        return True
    nested: Final = as_str_mapping(body.get("error"))
    return nested is not None and nested.get("message") == f"'{tier}' is not supported for 'service_tier' on this model"


_CHAT_PART_TYPES_THE_RESPONSES_BRIDGE_CARRIES: Final = frozenset(
    {"text", "image_url", "file", "tool_reference", "thinking", "redacted_thinking", "reasoning"}
)
_CONTENT_PARTS: Final = TypeAdapter(tuple[object, ...])


def _is_a_part_the_responses_bridge_carries(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    part_type: Final = None if fields is None else fields.get("type")
    return fields is None or (isinstance(part_type, str) and part_type in _CHAT_PART_TYPES_THE_RESPONSES_BRIDGE_CARRIES)


def _holds_only_parts_the_responses_bridge_carries(message: object) -> bool:
    content: Final = (as_str_mapping(message) or {}).get("content")
    return not isinstance(content, list) or all(
        _is_a_part_the_responses_bridge_carries(part) for part in _CONTENT_PARTS.validate_python(content)
    )


def bedrock_responses_bridge_carries_every_content_part(messages: Sequence[object]) -> bool:
    """The Responses bridge turns a content part it has no shape for into text of the part's fields, which
    Converse carries, rejects or leaves out, so a request holding one stays on Converse."""
    return all(_holds_only_parts_the_responses_bridge_carries(message) for message in messages)


_RESPONSES_PROJECT_ACCESS_DENIAL: Final = re.compile(
    r"is not authorized to perform: bedrock:InvokeModel\w* on resource: arn:[\w-]+:bedrock:\S*:project/"
)


def is_bedrock_responses_project_access_denial(error: Exception) -> bool:
    """Bedrock's /openai/v1/responses also authorizes the account's project
    resource, which Converse never checks, so a principal scoped to the model
    and inference profile is denied there while Converse still serves it."""
    return (
        getattr(error, "status_code", None) in (401, 403)
        and _RESPONSES_PROJECT_ACCESS_DENIAL.search(str(error)) is not None
    )


def without_param_bedrock_responses_rejected(
    error: Exception, optional_params: Mapping[str, object], *, drop_params: bool
) -> Mapping[str, object] | None:
    """A bridged chat request without the one param bedrock-runtime's Responses API answered 400 for and Converse
    served: a ``service_tier`` the model lacks, which Converse callers drop with ``drop_params``, or the ``strict``
    flag on a tool schema OpenAI's strict mode refuses, which Converse never sent for these models."""
    if getattr(error, "status_code", None) != 400:
        return None
    message: Final = str(error)
    tier: Final = optional_params.get("service_tier")
    if (
        drop_params
        and isinstance(tier, str)
        and f"'{tier}' is not supported for 'service_tier' on this model" in message
    ):
        return {key: value for key, value in optional_params.items() if key != "service_tier"}
    if "invalid_function_parameters" in message:
        return _without_strict_tools(optional_params, supports_strict_tools=True)
    return None


DROP_DISABLED_REASONING_EFFORT_WARNING: Final = (
    "Dropping %s=%r for Bedrock model=%r (drop_params=True) because the model map marks that level unsupported. "
    "Send a level the model supports."
)


def bedrock_reasoning_effort_disabled(model: str, effort: str) -> bool:
    from litellm.utils import is_explicitly_disabled_factory

    return is_explicitly_disabled_factory(
        model=model, custom_llm_provider="bedrock_converse", key=f"supports_{effort}_reasoning_effort"
    )


BEDROCK_REASONING_EFFORT_LEVELS: Final = ("none", *REASONING_EFFORT_STRENGTH_ORDER)


def bedrock_unknown_reasoning_effort_message(model: str, effort: str) -> str | None:
    if not bedrock_converse_takes_reasoning_effort_block(model) or effort in BEDROCK_REASONING_EFFORT_LEVELS:
        return None
    levels_taken: Final = (
        level for level in BEDROCK_REASONING_EFFORT_LEVELS if not bedrock_reasoning_effort_disabled(model, level)
    )
    return f"{model} does not take reasoning_effort={effort!r}. Send one of {', '.join(levels_taken)}."


def bedrock_supports_openai_responses(model: str | None, model_cost: Mapping[str, object]) -> bool:
    """Whether a Bedrock model is served by bedrock-runtime's OpenAI Responses surface.

    Purely data-driven from the model's price-map capability signal -- ``/v1/responses``
    in ``supported_endpoints`` -- and overridable via ``register_model`` and proxy
    ``model_info``, so onboarding a model is a JSON change, never a code change.
    There is deliberately no model-name match: AWS exposes this surface per model,
    not per family, and the two Bedrock endpoints do not agree with each other
    (bedrock-runtime accepts Codex's ``additional_tools`` items where
    bedrock-mantle rejects them), so a name-shaped gate would be wrong.
    A model absent from ``model_cost`` has no signal and returns False, leaving the
    chat-completions bridge in place exactly as before.
    """
    if not model:
        return False
    candidates: Final = (model_cost.get(key) for key in (model, f"bedrock/{model}"))
    return any(
        isinstance(entry, Mapping) and "/v1/responses" in (entry.get("supported_endpoints") or ())
        for entry in candidates
    )


def build_mantle_messages_url(
    api_base: str | None,
    aws_bedrock_runtime_endpoint: str | None,
    region: str,
) -> str:
    """Build the bedrock-mantle Anthropic /messages URL.

    Honors an explicit endpoint override (``api_base``, then
    ``aws_bedrock_runtime_endpoint``, then ``BEDROCK_MANTLE_API_BASE``) so
    private VPC / VPCE / GovCloud Mantle endpoints are reachable; otherwise
    falls back to the public regional host.
    The mantle messages path is appended unless the override already carries it,
    so callers can pass either the host or the full messages URL. The env var is
    shared with the OpenAI-surface ``bedrock_mantle/*`` routes, which need it to
    carry their ``/v1`` or ``/openai/v1`` base, so that suffix is dropped first.
    """
    override: Final = api_base or aws_bedrock_runtime_endpoint or _mantle_api_base_from_env()
    if override:
        return ensure_api_route(override, MANTLE_MESSAGES_PATH)
    return f"https://bedrock-mantle.{region}.api.aws{MANTLE_MESSAGES_PATH}"


def get_bedrock_base_model(model: str) -> str:
    """
    Get the base model from the given model name.

    Handle model names like:
    - "us.meta.llama3-2-11b-instruct-v1:0" -> "meta.llama3-2-11b-instruct-v1"
    - "bedrock/converse/model" -> "model"
    - "bedrock/mantle/anthropic.claude-sonnet-5" -> "anthropic.claude-sonnet-5"
    - "anthropic.claude-3-5-sonnet-20241022-v2:0:51k" -> "anthropic.claude-3-5-sonnet-20241022-v2:0"
    - "bedrock/nova-2/arn:aws:..." -> "amazon.nova-2-custom"
    - "bedrock/nova/arn:aws:..." -> "amazon.nova-custom"
    """
    # Detect nova spec prefixes before stripping them
    stripped = model
    for rp in ["bedrock/converse/", "bedrock/", "converse/"]:
        if stripped.startswith(rp):
            stripped = stripped[len(rp) :]
            break
    if stripped.startswith("nova-2/"):
        return "amazon.nova-2-custom"
    elif stripped.startswith("nova/"):
        return "amazon.nova-custom"

    model = strip_bedrock_routing_prefix(model)
    model = extract_model_name_from_bedrock_arn(model)
    model = strip_bedrock_throughput_suffix(model)

    potential_region: Final = model.split(".", 1)[0]
    alt_potential_region: Final = model.split("/", 1)[0]

    if potential_region in get_bedrock_cross_region_inference_regions():
        return model.split(".", 1)[1]
    elif alt_potential_region in get_all_bedrock_regions() and len(model.split("/", 1)) > 1:
        return model.split("/", 1)[1]

    return model


def bedrock_model_name_without_provider(model: str) -> str:
    """The model id without Bedrock's routing and region prefixes and without its provider namespace.

    A Bedrock foundation model id is ``<provider>.<model>`` with a one-word provider (``anthropic.``,
    ``deepseek.``, ``moonshotai.``), so a base model whose first dot-separated part is one word drops it:
    ``bedrock/us.openai.gpt-6.1-sol`` and ``us-east-1/openai.gpt-6.1-sol`` are ``gpt-6.1-sol``,
    ``us.deepseek.r1-v1:0`` is ``r1-v1:0``. Any other base model, such as ``gpt-5.5`` or an imported model's
    ARN id, is returned as is."""
    base: Final = get_bedrock_base_model(model)
    provider, separator, name = base.partition(".")
    return name if separator and provider.isalnum() else base


_REASONING_SIGNERS: Final = frozenset({"oai", "amazon", "xai"})


def bedrock_converse_reasoning_target(
    model: str, base_model: str | None, model_info: Mapping[str, object] | None = None
) -> BedrockConverseReasoningTarget:
    """
    Whose rules a Converse request follows for replayed signed reasoning.

    Claude takes back base64 of its own ``data``. A model whose cost map entry sets ``bedrock_converse_reasoning_signer``
    takes back only the ``redactedContent`` and ``reasoningText.signature`` that signer signed, since GPT, Ergo, Grok and
    Claude 400 on each other's (us-east-1, 2026-12-03 to 2026-12-06). Nova, Llama, DeepSeek and gpt-oss 400 on
    ``redactedContent`` (checked live in us-west-2 on 2026-10-14), so every other target drops the block. A model id or
    an inference profile ARN that names its model decides on its own. An ARN that hides its model, like an application
    inference profile, falls back to the deployment's ``base_model`` and is ``"other"`` without one. A bare or
    region-prefixed id without a row of its own, such as ``xai.grok-4.6``, takes its cross-region profiles' signer.
    The deployment's ``model_info.bedrock_converse_reasoning_signer`` wins over the cost map when it is ``oai``,
    ``amazon`` or ``xai``.
    """
    cost_map_target: Final = _cost_map_reasoning_target(model, base_model)
    deployment_signer: Final = _deployment_reasoning_signer(model_info)
    if deployment_signer is None or cost_map_target == "claude":
        return cost_map_target
    return BedrockConverseReasoningSigner(name=deployment_signer)


@VersionCached
def _cost_map_reasoning_target(model: str, base_model: str | None) -> BedrockConverseReasoningTarget:
    target: Final = _converse_target_model(model, base_model)
    if _is_claude(target):
        return "claude"
    signer: Final = _converse_reasoning_signer(extract_model_name_from_bedrock_arn(target))
    return "other" if signer is None else BedrockConverseReasoningSigner(name=signer)


def _deployment_reasoning_signer(model_info: Mapping[str, object] | None) -> str | None:
    match (model_info or {}).get("bedrock_converse_reasoning_signer"):
        case None:
            return None
        case str() as signer if signer in _REASONING_SIGNERS:
            return signer
        case signer:
            verbose_logger.warning(
                "Ignored model_info.bedrock_converse_reasoning_signer=%r, which is none of %s",
                signer,
                ", ".join(sorted(_REASONING_SIGNERS)),
            )
            return None


def _converse_reasoning_signer(model: str) -> str | None:
    model_id: Final = get_bedrock_base_model(model)
    candidates: Final = (
        model,
        model_id,
        *(f"{region}.{model_id}" for region in get_bedrock_cross_region_inference_regions()),
    )
    signers: Final = (
        _bedrock_price_map_str(candidate, "bedrock_converse_reasoning_signer") for candidate in candidates
    )
    return next((signer for signer in signers if signer is not None), None)


def bedrock_converse_target_unidentified(model: str, base_model: str | None) -> bool:
    return base_model is None and "." not in get_bedrock_base_model(model)


def bedrock_converse_rejects_signed_thinking(model: str, base_model: str | None) -> bool:
    if bedrock_converse_target_unidentified(model, base_model):
        return False
    return not _is_claude_behind_any_region_prefix(_converse_target_model(model, base_model))


def bedrock_converse_rejects_assistant_prefill(model: str, base_model: str | None) -> bool:
    from litellm.utils import is_explicitly_disabled_factory

    return is_explicitly_disabled_factory(
        _converse_target_model(model, base_model), "bedrock", "supports_assistant_prefill"
    )


def _converse_target_model(model: str, base_model: str | None) -> str:
    if base_model is None or "." in get_bedrock_base_model(model):
        return model
    return base_model


def _is_claude(model: str) -> bool:
    return get_bedrock_base_model(model).startswith(("anthropic", "claude"))


def bedrock_converse_resolves_tool_schema_defs(model: str | None) -> bool:
    if model is None:
        return False
    listed: Final = (
        _bedrock_map_flag(model, "supports_tool_schema_defs"),
        _bedrock_map_flag(get_bedrock_base_model(model), "supports_tool_schema_defs"),
    )
    return next((flag for flag in listed if flag is not None), _is_claude_behind_any_region_prefix(model))


def _is_claude_behind_any_region_prefix(model: str) -> bool:
    return _is_claude(model) or get_bedrock_base_model(model).partition(".")[2].startswith("anthropic.")


def bedrock_converse_supports_parallel_tool_use_config(model: str) -> bool:
    return any(
        (litellm.model_cost.get(candidate) or {}).get("supports_parallel_tool_use_config") is True
        for candidate in (model, get_bedrock_base_model(model))
    )


def bedrock_model_accepts_cache_points(
    model: str | None, deployment_model: str | None = None, model_info: Mapping[str, object] | None = None
) -> bool:
    """
    Whether Converse ``cachePoint`` blocks may be sent to this model.

    OpenAI-family models only support implicit caching and never accept explicit
    ``cachePoint`` blocks. Bedrock rejects requests carrying cachePoint blocks for
    models without prompt caching support ("You invoked an unsupported model or your
    request did not allow prompt caching"), so a model whose cost-map entry does not declare
    ``supports_prompt_caching`` must not receive them. An explicit
    ``supports_bedrock_converse_cache_point`` on the entry wins over that flag: a model can price
    cached tokens through implicit caching yet reject the marker on Converse ("This model
    doesn't support the cachePoint field", Kimi K3). The router registers a deployment's
    ``model_info`` under ``bedrock/<model>`` as configured, route prefix included, while the
    Converse transformation sees the model with ``converse/`` or ``converse_like/`` already
    stripped, so every registration form is read. That flag set there covers an application
    inference profile ARN or a model newer than the map, while only the map decides whether
    a model is known: absent a map entry the model keeps emitting so existing caching setups
    never silently degrade. ``litellm.utils.supports_prompt_caching`` is not reusable here:
    it returns False for unmapped models, the opposite polarity. ``deployment_model`` is the
    model as configured when ``model`` is its ``base_model``: its own declaration wins.
    A routed call passes its deployment's ``model_info``, whose cache point flag wins outright and
    whose ``supports_prompt_caching`` wins over the catalog's for a known model. Other flags come
    from the catalog as loaded, since the registered keys are shared by every deployment of the
    same model string and carry whichever sibling registered last.
    """
    if model is None:
        return True
    deployment_declared: Final = (
        None if deployment_model is None else bedrock_declared_cache_point_support(deployment_model, model_info)
    )
    declared: Final = (
        deployment_declared
        if deployment_declared is not None
        else bedrock_declared_cache_point_support(model, model_info)
    )
    return declared is not False


def bedrock_declared_cache_point_support(model: str, model_info: Mapping[str, object] | None = None) -> bool | None:
    if _OPENAI_FAMILY_MODEL_RE.search(model):
        return False
    explicit_marker_support: Final = _explicit_cache_point_support(model, model_info)
    if explicit_marker_support is not None:
        return explicit_marker_support
    return _mapped_prompt_caching_support(model, model_info)


def bedrock_model_known_to_accept_cache_points(
    model: str, deployment_model: str | None = None, model_info: Mapping[str, object] | None = None
) -> bool:
    """Like ``bedrock_model_accepts_cache_points``, but only for the Claude and Nova families Bedrock documents
    as taking cache checkpoints, unless the entry sets ``supports_bedrock_converse_cache_point``: an OpenAI
    ``prompt_cache_breakpoint`` reaches every model of a mixed fleet, not only the ones a client marked for
    Bedrock caching, and other families price implicit cache reads yet may reject the cachePoint field."""
    deployment_declared: Final = (
        None if deployment_model is None else _declared_marker_support(deployment_model, model_info)
    )
    declared: Final = (
        deployment_declared if deployment_declared is not None else _declared_marker_support(model, model_info)
    )
    return declared is True


def _declared_marker_support(model: str, model_info: Mapping[str, object] | None) -> bool | None:
    if _OPENAI_FAMILY_MODEL_RE.search(model):
        return False
    explicit_marker_support: Final = _explicit_cache_point_support(model, model_info)
    if explicit_marker_support is not None:
        return explicit_marker_support
    mapped: Final = _mapped_prompt_caching_support(model, model_info)
    if not _documents_cache_checkpoints(model):
        return None if mapped is None else False
    return mapped is not False


def _documents_cache_checkpoints(model: str) -> bool:
    return _is_claude(model) or _is_nova(model)


def _is_nova(model: str) -> bool:
    return get_bedrock_base_model(model).startswith("amazon.nova")


def _names_nova(model: str) -> bool:
    return _is_nova(model) or "amazon.nova" in model.lower()


_TOOL_CACHE_POINT_FLAG: Final = "supports_bedrock_tool_cache_point"


def _tool_cache_point_flags(model: str, model_info: Mapping[str, object] | None) -> tuple[object, ...]:
    flags: Final = (entry.get(_TOOL_CACHE_POINT_FLAG) for entry in _cache_point_flag_entries(model, model_info))
    return tuple(flag for flag in flags if flag is not None)


def bedrock_model_accepts_tool_cache_points(
    model: str | None, deployment_model: str | None = None, model_info: Mapping[str, object] | None = None
) -> bool:
    candidates: Final = tuple(candidate for candidate in (deployment_model, model) if candidate is not None)
    declared: Final = next(
        (flag is True for flag in chain.from_iterable(map(_tool_cache_point_flags, candidates, repeat(model_info)))),
        None,
    )
    tools_cacheable: Final = declared if declared is not None else not any(map(_names_nova, candidates))
    return tools_cacheable and bedrock_model_accepts_cache_points(model, deployment_model, model_info)


_CACHE_POINT_FLAG: Final = "supports_bedrock_converse_cache_point"
_LEGACY_BREAKPOINT_FLAG: Final = "supports_prompt_cache_breakpoint"


def _explicit_cache_point_support(model: str, model_info: Mapping[str, object] | None) -> bool | None:
    entries: Final = _cache_point_flag_entries(model, model_info)
    declared: Final = next(
        (entry.get(_CACHE_POINT_FLAG) is True for entry in entries if entry.get(_CACHE_POINT_FLAG) is not None),
        None,
    )
    if any(
        entry.get(_LEGACY_BREAKPOINT_FLAG) is not None and entry.get(_CACHE_POINT_FLAG) is None for entry in entries
    ):
        _warn_legacy_cache_point_flag(model)
    return declared


def _cache_point_flag_entries(model: str, model_info: Mapping[str, object] | None) -> tuple[Mapping[str, object], ...]:
    catalog_entry: Final = _catalog_entry_reader(model_info)
    registered_keys: Final = tuple(f"bedrock/{route}{model}" for route in ("", "converse/", "converse_like/"))
    catalog_entries: Final = tuple(
        catalog_entry(key) for key in (*registered_keys, model, get_bedrock_base_model(model))
    )
    return tuple(entry for entry in (model_info, *catalog_entries) if entry is not None)


@functools.lru_cache(maxsize=256)
def _warn_legacy_cache_point_flag(model: str) -> None:
    verbose_logger.warning(
        "Bedrock model %s sets supports_prompt_cache_breakpoint, which no longer controls Converse cachePoint "
        "blocks and only selects the OpenAI prompt_cache_breakpoint format. Set "
        "supports_bedrock_converse_cache_point to true or false to choose whether cachePoint blocks are sent. "
        "Without it, a model in the cost map gets them when it supports prompt caching, and a model the cost map "
        "does not list, such as an application inference profile ARN, gets them.",
        model,
    )


def _mapped_prompt_caching_support(model: str, model_info: Mapping[str, object] | None) -> bool | None:
    catalog_entry: Final = _catalog_entry_reader(model_info)
    map_keys: Final = (model, get_bedrock_base_model(model))
    if not any(catalog_entry(key) is not None for key in map_keys):
        return None
    deployment_caching: Final = None if model_info is None else lax_bool(model_info.get("supports_prompt_caching"))
    if deployment_caching is not None:
        return deployment_caching
    return any(
        entry.get("supports_prompt_caching") is True for key in map_keys if (entry := catalog_entry(key)) is not None
    )


def _catalog_entry_reader(model_info: Mapping[str, object] | None) -> Callable[[str], Mapping[str, object] | None]:
    from litellm.utils import catalog_with_runtime_registrations

    if model_info is not None:
        return catalog_with_runtime_registrations().get
    return _model_cost_entry


def bedrock_supports_tool_search(model: str) -> bool:
    """
    Whether Bedrock InvokeModel admits the ``tool_search_tool_*`` tool types on ``model``.

    Backed by the ``supports_tool_search`` flag in ``model_prices_and_context_window.json``,
    an exact entry or the ``claude-tool-search`` fallback rule for Claude 4.5 and newer, so a
    newly released Claude carries the flag with no code change. An explicit ``false`` on the
    resolved entry wins over the rule.
    """
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    return AnthropicModelInfo.supports_model_capability(model, "supports_tool_search", "bedrock")


def _bedrock_supports_beta_capability(model: str, model_info: Mapping[str, object] | None, capability: str) -> bool:
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    deployment_flag: Final = (model_info or {}).get(capability)
    if isinstance(deployment_flag, bool):
        return deployment_flag
    return AnthropicModelInfo.supports_model_capability(model, capability, "bedrock")


TASK_BUDGET_BETAS: Final = frozenset({ANTHROPIC_BETA_HEADER_VALUES.TASK_BUDGETS_2026_03_13.value})


def task_budget_betas(output_config: object) -> frozenset[str]:
    """Bedrock takes the task budgets beta only next to a task budget and answers 400 "invalid beta flag" to it on
    a Claude without task budgets such as Opus 4.1, so the beta is forwarded per request and not by the beta table."""
    config: Final = as_str_mapping(output_config)
    if config is not None and config.get("task_budget") is not None:
        return TASK_BUDGET_BETAS
    return frozenset()


def bedrock_supports_per_turn_control(model: str, model_info: Mapping[str, object] | None) -> bool:
    return _bedrock_supports_beta_capability(model, model_info, "supports_per_turn_control")


def bedrock_supports_thinking_token_count(model: str, model_info: Mapping[str, object] | None) -> bool:
    return _bedrock_supports_beta_capability(model, model_info, "supports_thinking_token_count")


def bedrock_supports_per_turn_effort(model: str, litellm_params: object) -> bool:
    from litellm.llms.anthropic.common_utils import supports_per_turn_effort
    from litellm.utils import deployment_base_model

    return supports_per_turn_effort(
        bedrock_capability_model(model, deployment_base_model(litellm_params)), "bedrock", litellm_params
    )


def supports_bedrock_prompt_cache_ttl(model: str, model_info: Mapping[str, object] | None = None) -> bool:
    """
    Whether Bedrock accepts a ``ttl`` ("5m"/"1h") on prompt ``cache_control`` for this model.

    The deployment's ``model_info`` decides only through a ``bedrock_supports_prompt_cache_ttl`` bool. Otherwise the
    model's cost-map entry decides (as named, then without its route prefix, so ``invoke/us.<model>`` reads
    ``us.<model>``), then its base model's: an entry's ``bedrock_supports_prompt_cache_ttl`` bool, else
    yes when it prices the 1h cache write (``cache_creation_input_token_cost_above_1hr``). With no verdict anywhere the
    ttl is not supported.
    """
    return _prompt_cache_ttl_supported((model,), model_info)


def bedrock_cache_point_ttl_supported(
    model: str | None, deployment_model: str | None = None, model_info: Mapping[str, object] | None = None
) -> bool:
    return _prompt_cache_ttl_supported(
        tuple(candidate for candidate in (model, deployment_model) if candidate is not None), model_info
    )


def declared_bedrock_prompt_cache_ttl(model_info: Mapping[str, object] | None) -> bool | None:
    declared: Final = None if model_info is None else model_info.get(_PROMPT_CACHE_TTL_FLAG)
    return declared if isinstance(declared, bool) else None


def bedrock_one_hour_cache_write_priced(models: tuple[str, ...]) -> bool:
    entries: Final = _prompt_cache_ttl_map_entries(models)
    return any(entry is not None and entry.get(_ONE_HOUR_CACHE_WRITE_PRICE) is not None for entry in entries)


BEDROCK_PROMPT_CACHE_TTL_PROVIDERS: Final = frozenset({"bedrock", "bedrock_mantle"})


def bedrock_route_keeps_prompt_cache_ttl(
    custom_llm_provider: str, model: str, base_model: object, model_info: Mapping[str, object] | None
) -> bool:
    """Whether a call to ``model`` keeps a cache ``ttl``. On Bedrock Mantle the decision reads the model id the
    Mantle wire sends, whether ``model`` still carries the ``bedrock_mantle/`` and region prefixes or not."""
    sent_model: Final = _mantle_sent_model_id(model) if custom_llm_provider == "bedrock_mantle" else model
    return bedrock_cache_point_ttl_supported(bedrock_capability_model(sent_model, base_model), sent_model, model_info)


def _mantle_sent_model_id(model: str) -> str:
    from litellm.llms.bedrock_mantle.common_utils import split_mantle_region_prefix

    resolved: Final = split_mantle_region_prefix(model.removeprefix("bedrock_mantle/"))[1]
    return resolved.replace("mantle/", "", 1)


CacheControlRewrite: TypeAlias = Callable[[Mapping[str, object]], object]


def with_bedrock_cache_controls(request: Mapping[str, object], rewrite: CacheControlRewrite) -> Mapping[str, object]:
    """``request`` with ``rewrite`` applied to the ``cache_control`` of each tool, system block, message content block
    and block inside a ``tool_result``'s ``content``. ``rewrite`` returns the control it was given to leave it as it
    is. Only the lists and dicts on the way to a control it changes are copied, so the caller's own objects keep
    their controls for a retry on another deployment."""
    sections: Final = (
        ("tools", _each_rebuilt(request.get("tools"), functools.partial(_with_cache_control, rewrite=rewrite))),
        ("system", _each_rebuilt(request.get("system"), functools.partial(_with_cache_control, rewrite=rewrite))),
        (
            "messages",
            _each_rebuilt(request.get("messages"), functools.partial(_message_with_cache_controls, rewrite=rewrite)),
        ),
    )
    changed: Final = {key: value for key, value in sections if value is not request.get(key)}
    return {**request, **changed} if changed else request


def _each_rebuilt(value: object, rebuild: Callable[[object], object]) -> object:
    items: Final = as_object_list(value)
    if items is None:
        return value
    rebuilt: Final = tuple(map(rebuild, items))
    return value if all(map(operator.is_, rebuilt, items)) else list(rebuilt)


def _with_cache_control(block: object, rewrite: CacheControlRewrite) -> object:
    if not _is_str_keyed_dict(block):
        return block
    cache_control: Final = as_str_mapping(block.get("cache_control"))
    if cache_control is None:
        return block
    rewritten: Final = rewrite(cache_control)
    return block if rewritten is cache_control else {**block, "cache_control": rewritten}


def _message_with_cache_controls(message: object, rewrite: CacheControlRewrite) -> object:
    if not _is_str_keyed_dict(message):
        return message
    content: Final = message.get("content")
    rebuilt: Final = _each_rebuilt(content, functools.partial(_content_block_with_cache_controls, rewrite=rewrite))
    return message if rebuilt is content else {**message, "content": rebuilt}


def _content_block_with_cache_controls(block: object, rewrite: CacheControlRewrite) -> object:
    marked: Final = _with_cache_control(block, rewrite)
    if not _is_str_keyed_dict(marked) or marked.get("type") != "tool_result":
        return marked
    content: Final = marked.get("content")
    rebuilt: Final = _each_rebuilt(content, functools.partial(_with_cache_control, rewrite=rewrite))
    return marked if rebuilt is content else {**marked, "content": rebuilt}


_PROMPT_CACHE_TTL_FLAG: Final = "bedrock_supports_prompt_cache_ttl"
_ONE_HOUR_CACHE_WRITE_PRICE: Final = "cache_creation_input_token_cost_above_1hr"


def _prompt_cache_ttl_map_keys(model: str) -> tuple[str, ...]:
    routed: Final = strip_bedrock_routing_prefix(model)
    if routed in get_bedrock_cross_region_inference_regions():
        return (model, routed)
    return (model, routed, get_bedrock_base_model(model))


def _prompt_cache_ttl_map_entries(models: tuple[str, ...]) -> Iterator[Mapping[str, object] | None]:
    keys: Final = tuple(dict.fromkeys(chain.from_iterable(map(_prompt_cache_ttl_map_keys, models))))
    return map(_model_cost_entry, keys)


def _prompt_cache_ttl_supported(models: tuple[str, ...], model_info: Mapping[str, object] | None) -> bool:
    map_verdicts: Final = map(_prompt_cache_ttl_verdict, _prompt_cache_ttl_map_entries(models))
    verdicts: Final = chain((declared_bedrock_prompt_cache_ttl(model_info),), map_verdicts)
    return next((verdict for verdict in verdicts if verdict is not None), False)


def _prompt_cache_ttl_verdict(entry: Mapping[str, object] | None) -> bool | None:
    declared: Final = declared_bedrock_prompt_cache_ttl(entry)
    if declared is not None or entry is None:
        return declared
    return True if entry.get(_ONE_HOUR_CACHE_WRITE_PRICE) is not None else None


def is_claude_4_5_on_bedrock(model: str) -> bool:
    warnings.warn(
        "is_claude_4_5_on_bedrock is deprecated, use supports_bedrock_prompt_cache_ttl",
        UserWarning,
        stacklevel=2,
    )
    return supports_bedrock_prompt_cache_ttl(model)


_BEDROCK_MODEL_VERSION_SUFFIX_RE: Final = re.compile(r"-v\d+(?::\d+)?$")


def bedrock_converse_supports_strict_tools(model: str) -> bool:
    """
    Whether ``toolSpec.strict`` can be forwarded to Bedrock Converse for ``model``.

    Non-Anthropic Bedrock families (Nova, Llama, GPT-OSS) reject the field
    outright. Anthropic models forward it unless their entry in
    ``model_prices_and_context_window.json`` sets
    ``bedrock_converse_supports_strict_tools: false`` — Bedrock routes those
    (Opus 4.7/4.8, see #31582) through a stricter validator that rejects the
    ``strict`` key on ``toolSpec`` even though Anthropic's native API accepts
    it as a top-level tool field.
    """
    base: Final = get_bedrock_base_model(model)
    if not base.startswith("anthropic"):
        return False
    flag: Final = _bedrock_converse_model_flag(base, "bedrock_converse_supports_strict_tools")
    return flag if flag is not None else True


def bedrock_model_supports_regex_lookaround(model: str, litellm_params: Mapping[str, object] | None = None) -> bool:
    """
    Whether ``model`` accepts lookahead and lookbehind assertions in tool schema regexes.

    The deployment's ``model_info.supports_regex_lookaround`` wins, then the
    ``model_prices_and_context_window.json`` entry of its ``base_model``, then the
    entry of ``model`` itself. A model nobody flagged keeps its schema as sent, unless
    no candidate names a model LiteLLM knows, whatever route prefix it carries.
    """
    params: Final = litellm_params or {}
    deployment_flag: Final = deployment_model_info(params).get("supports_regex_lookaround")
    if isinstance(deployment_flag, bool):
        return deployment_flag
    base_model: Final = params.get("base_model")
    candidates: Final = (*((base_model,) if isinstance(base_model, str) else ()), model)
    flags: Final = (_bedrock_converse_model_flag(candidate, "supports_regex_lookaround") for candidate in candidates)
    flag: Final = next((flag for flag in flags if flag is not None), None)
    if flag is not None:
        return flag
    return not all(bedrock_model_is_unknown(split_bedrock_region_path(candidate)[1]) for candidate in candidates)


def bedrock_model_id_without_region(model: str) -> str:
    routed_id: Final = model.removeprefix("bedrock/")
    region, separator, regional_id = routed_id.partition("/")
    return regional_id if separator and region in get_all_bedrock_regions() else routed_id


_CONVERSE_MIN_MAX_TOKENS_FIELD: Final = "bedrock_converse_min_max_tokens"


def _bedrock_catalog_keys(model: str) -> tuple[str, ...]:
    aws_region, routed_id = split_bedrock_region_path(model)
    model_id: Final = strip_bedrock_routing_prefix(routed_id)
    base: Final = get_bedrock_base_model(model_id)
    aws_region_rows: Final = () if aws_region is None else (f"bedrock/{aws_region}/{model_id}",)
    regional_ids: Final = (f"{region}.{base}" for region in get_bedrock_cross_region_inference_regions())
    return tuple(dict.fromkeys((*aws_region_rows, *_bedrock_model_info_candidates(model_id), *regional_ids)))


def bedrock_model_is_in_catalog(model: str) -> bool:
    return any(_cost_map_row_names_a_provider(key) for key in _bedrock_catalog_keys(model))


def _converse_min_max_tokens_value(value: object) -> int | None:
    match value:
        case bool():
            return None
        case int() if value >= 0:
            return value
        case float() if value >= 0 and value.is_integer():
            return int(value)
        case _:
            return None


def bedrock_converse_min_max_tokens(model: str) -> int | None:
    entries: Final = (_model_cost_entry(key) for key in _bedrock_catalog_keys(model))
    values: Final = (entry.get(_CONVERSE_MIN_MAX_TOKENS_FIELD) for entry in entries if entry is not None)
    floors: Final = (_converse_min_max_tokens_value(value) for value in values)
    return next((floor for floor in floors if floor is not None), None)


def bedrock_model_is_unknown(model: str) -> bool:
    model_id: Final = bedrock_model_id_without_region(model)
    if "/" in model_id or bedrock_model_is_in_catalog(model_id):
        return False
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    return BaseAWSLLM.get_bedrock_invoke_provider(model_id) is None


_GEO_PREFIXES_ROUTED_BY_OWN_ROW: Final = ("in.",)
"""Geo profiles that reach Converse only through their own cost map row, never their base model's.

Releases before ``in`` was a known geo prefix sent these ids to InvokeModel unless the id itself was
listed as Converse, and existing deployments keep that route.
"""


def _names_no_invoke_provider(model: str) -> bool:
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    model_id: Final = bedrock_model_id_without_region(model)
    names_one_model: Final = bool(model_id) and ("/" not in model_id or model_id.startswith("arn:"))
    return names_one_model and BaseAWSLLM.get_bedrock_invoke_provider(model) is None


def bedrock_model_reaches_converse_by_default(model: str) -> bool:
    return BedrockModelInfo.named_bedrock_route(model, None) is None and _names_no_invoke_provider(model)


_BedrockConverseModelFlag: TypeAlias = Literal[
    "bedrock_converse_supports_strict_tools",
    "supports_regex_lookaround",
]


def _bedrock_model_info_candidates(model: str) -> tuple[str, ...]:
    base: Final = get_bedrock_base_model(model)
    return tuple(dict.fromkeys((model, base, _BEDROCK_MODEL_VERSION_SUFFIX_RE.sub("", base))))


def _bedrock_converse_model_flag(model: str, key: _BedrockConverseModelFlag) -> bool | None:
    for candidate in _bedrock_model_info_candidates(model):
        with contextlib.suppress(Exception):
            model_info = get_cached_model_info()(
                model=candidate,
                custom_llm_provider="bedrock",
            )

            flag = model_info.get(key)
            if isinstance(flag, bool):
                return flag

            model_cost_key = model_info.get("key")
            if isinstance(model_cost_key, str):
                local_flag = _get_local_model_cost_map().get(model_cost_key, {}).get(key)
                if isinstance(local_flag, bool):
                    return local_flag
    return None


def normalize_bedrock_opus_output_config_effort(model: str, output_config: object) -> None:
    """
    Normalize Anthropic ``output_config.effort`` values for Bedrock Opus ids.

    Bedrock's Claude Opus request validator can accept a narrower effort
    vocabulary than Anthropic's compatibility surface. The Bedrock ceiling is
    read from ``model_prices_and_context_window.json`` via
    ``bedrock_output_config_effort_ceiling``.

    Mutates ``output_config`` in place so callers can accept Claude Code's
    ``xhigh`` input without forwarding a provider-invalid value.
    """
    if not isinstance(output_config, dict):
        return

    effort: Final = output_config.get("effort")
    if not isinstance(effort, str) or effort not in _BEDROCK_OUTPUT_CONFIG_EFFORT_ORDER:
        return

    ceiling: Final = _get_bedrock_output_config_effort_ceiling(model)
    if ceiling is None:
        return

    if _BEDROCK_OUTPUT_CONFIG_EFFORT_ORDER[effort] > _BEDROCK_OUTPUT_CONFIG_EFFORT_ORDER[ceiling]:
        output_config["effort"] = ceiling


def _get_bedrock_output_config_effort_ceiling(
    model: str,
) -> BedrockOutputConfigEffort | None:
    try:
        model_info: Final = get_cached_model_info()(
            model=model,
            custom_llm_provider="bedrock",
        )
    except Exception:
        return None

    ceiling = model_info.get("bedrock_output_config_effort_ceiling")
    if isinstance(ceiling, str) and ceiling in _BEDROCK_OUTPUT_CONFIG_EFFORT_ORDER:
        return ceiling

    model_cost_key: Final = model_info.get("key")
    if not isinstance(model_cost_key, str):
        return None

    local_model_info: Final = _get_local_model_cost_map().get(model_cost_key, {})
    ceiling = local_model_info.get("bedrock_output_config_effort_ceiling")
    if isinstance(ceiling, str) and ceiling in _BEDROCK_OUTPUT_CONFIG_EFFORT_ORDER:
        return ceiling
    return None


# Import after standalone functions to avoid circular imports
from litellm.llms.bedrock.count_tokens.bedrock_token_counter import BedrockTokenCounter


class BedrockModelInfo(BaseLLMModelInfo):
    global_config = AmazonBedrockGlobalConfig()
    all_global_regions = global_config.get_all_regions()

    def __init__(self, client: HTTPHandler | None = None, endpoint_failures: InMemoryCache | None = None) -> None:
        super().__init__()
        self._client: Final = client
        self._endpoint_failures: Final = endpoint_failures

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str | None:
        """
        Get the API base for the given model.
        """
        return api_base

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        """
        Get the API key for the given model.
        """
        return api_key

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        return headers

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        return self.discover_models({"api_key": api_key})

    def discover_models(
        self, litellm_params: Mapping[str, object] | None = None
    ) -> list[str]:  # mutable-ok: matches get_models' list[str] contract shared by every provider override
        from litellm.llms.bedrock.model_listing import CONTROL_PLANE_ENDPOINT_FAILURES, BedrockModelLister

        client: Final = self._client if self._client is not None else litellm.module_level_client
        endpoint_failures: Final = (
            self._endpoint_failures if self._endpoint_failures is not None else CONTROL_PLANE_ENDPOINT_FAILURES
        )
        return sorted(
            BedrockModelLister(
                deployment=litellm_params or {}, client=client, endpoint_failures=endpoint_failures
            ).invocable_model_ids()
        )

    # def get_provider_info(self, model: str) -> Optional[ProviderSpecificModelInfo]:
    #     """
    #     Handles Bedrock throughput suffixes like ":28k", ":51k".
    #     """
    #     import re

    #     overrides: ProviderSpecificModelInfo = {}

    #     # Parse context window suffix (e.g., :28k, :51k)
    #     match = re.search(r":(\d+)k$", model)
    #     if match:
    #         throughput_value = int(match.group(1)) * 1000
    #         overrides["max_input_tokens"] = throughput_value

    #     return overrides if overrides else None

    def get_token_counter(self) -> BaseTokenCounter | None:
        """
        Factory method to create a Bedrock token counter.

        Returns:
            BedrockTokenCounter instance for this provider.
        """
        return BedrockTokenCounter()

    @staticmethod
    def get_non_litellm_routing_model_name(model: str) -> str:
        """Wrapper for standalone function. See strip_bedrock_routing_prefix()."""
        return strip_bedrock_routing_prefix(model)

    @staticmethod
    def get_base_model(model: str) -> str:
        """Wrapper for standalone function. See get_bedrock_base_model()."""
        return get_bedrock_base_model(model)

    @staticmethod
    def get_bedrock_route(
        model: str,
        request_params: Mapping[str, object] | None = None,
        model_info: Mapping[str, object] | None = None,
    ) -> BedrockRoute:
        """
        Get the bedrock route for the given model.

        Grok and GPT 5.6 and newer go to bedrock-runtime's native OpenAI Chat Completions by
        default (``bedrock_runtime_chat_completions_is_default``) and ``chat_completions/`` opts any other model in;
        ``request_params`` (the caller's chat params) sends such a request to Converse when it needs a
        feature only Converse serves, to ``responses`` (the chat-to-Responses bridge onto bedrock-runtime's
        native ``/openai/v1/responses``) when it carries function tools with reasoning on, and ``converse/``
        pins a model to Converse. Every other OpenAI-family model stays on Converse without the prefix. A model
        the cost map does not list as Converse goes to Invoke only when its id names an Invoke provider, and to
        Converse otherwise.
        """
        named_route: Final = BedrockModelInfo.named_bedrock_route(model, request_params, model_info)
        if named_route is not None:
            return named_route
        return "converse" if _names_no_invoke_provider(model) else "invoke"

    @staticmethod
    def named_bedrock_route(
        model: str,
        request_params: Mapping[str, object] | None,
        model_info: Mapping[str, object] | None = None,
    ) -> BedrockRoute | None:
        route_mappings: dict[
            str,
            Literal[
                "invoke",
                "claude_platform",
                "converse_like",
                "converse",
                "agent",
                "agentcore",
                "async_invoke",
                "openai",
                "mantle",
                "chat_completions",
            ],
        ] = {
            "invoke/": "invoke",
            "claude_platform/": "claude_platform",
            "converse_like/": "converse_like",
            "converse/": "converse",
            "agent/": "agent",
            "agentcore/": "agentcore",
            "async_invoke/": "async_invoke",
            "openai/": "openai",
            "mantle/": "mantle",
        }

        # Check explicit routes first. Match each prefix only as a leading path
        # segment so the `bedrock_mantle/` provider prefix is never mistaken for
        # the `mantle/` invoke route (which would mangle
        # `bedrock_mantle/openai.gpt-5.5` into `bedrock_openai.gpt-5.5`).
        for prefix, route_type in route_mappings.items():
            if BedrockModelInfo._model_has_route_prefix(model, prefix):
                return route_type

        if BedrockModelInfo._model_has_route_prefix(model, "chat_completions/"):
            return _chat_completions_unless_converse_needed(model, request_params, model_info)

        # Check for nova spec prefixes (nova/ and nova-2/)
        _model_after_bedrock: Final = model.replace("bedrock/", "", 1)
        if _model_after_bedrock.startswith("nova-2/") or _model_after_bedrock.startswith("nova/"):
            return "converse"

        if is_bedrock_application_inference_profile_arn(model):
            return "converse"

        if bedrock_runtime_chat_completions_is_default(model):
            return _chat_completions_unless_converse_needed(model, request_params, model_info)

        base_model: Final = BedrockModelInfo.get_base_model(model)
        alt_model: Final = BedrockModelInfo.get_non_litellm_routing_model_name(model=model)
        if alt_model in litellm.bedrock_converse_models:
            return "converse"
        profile_id: Final = strip_bedrock_throughput_suffix(
            extract_model_name_from_bedrock_arn(split_bedrock_region_path(model)[1])
        )
        if _OPENAI_FAMILY_MODEL_RE.search(base_model):
            return "converse"
        if profile_id.startswith(_GEO_PREFIXES_ROUTED_BY_OWN_ROW):
            return "converse" if profile_id in litellm.bedrock_converse_models else None
        if base_model in litellm.bedrock_converse_models:
            return "converse"
        return None

    @staticmethod
    def _explicit_converse_route(model: str) -> bool:
        """
        Check if the model is an explicit converse route.
        """
        return BedrockModelInfo._model_has_route_prefix(model, "converse/")

    @staticmethod
    def _explicit_claude_platform_route(model: str) -> bool:
        """
        Check if the model is an explicit Claude Platform on AWS route.
        """
        return BedrockModelInfo._model_has_route_prefix(model, "claude_platform/")

    @staticmethod
    def get_claude_platform_model(model: str) -> str:
        """
        Strip the Claude Platform route prefix from a Bedrock model name.
        """
        return model.replace("claude_platform/", "", 1)

    @staticmethod
    def map_claude_platform_auth_params(passed_params: Mapping[str, object], optional_params: dict) -> dict:
        """
        Map Claude Platform route auth params that are not OpenAI request params.
        """
        for key in (
            "workspace_id",
            "aws_workspace_id",
            "anthropic_workspace_id",
        ):
            if key in passed_params:
                optional_params[key] = passed_params[key]
        return optional_params

    @staticmethod
    def _model_has_route_prefix(model: str, prefix: str) -> bool:
        """Whether a route prefix (e.g. ``mantle/``) appears as a leading path segment.

        A route token is only valid at the start of the model id or immediately
        after a ``/``. A plain substring check matches the ``bedrock_mantle/``
        provider prefix against the ``mantle/`` route, so the body model gets
        mangled to ``bedrock_openai.gpt-5.5``; anchoring to a segment boundary
        keeps the bare model id intact.

        ``f"/{prefix}" in model`` matches the token as a segment at any path
        depth, not just the second segment; that is intentional and acceptable
        for these short, unambiguous route tokens.
        """
        return model.startswith(prefix) or f"/{prefix}" in model

    @staticmethod
    def _explicit_mantle_route(model: str) -> bool:
        """
        Check if the model is an explicit mantle route (bedrock-mantle endpoint).
        """
        return BedrockModelInfo._model_has_route_prefix(model, "mantle/")

    @staticmethod
    def get_bedrock_provider_config_for_messages_api(
        model: str,
        base_model: str | None = None,
    ) -> BaseAnthropicMessagesConfig | None:
        """
        Get the bedrock provider config for the given model.

        Only route to AmazonAnthropicClaude3MessagesConfig() for BaseMessagesConfig

        All other routes should return None since they will go through litellm.completion
        """

        #########################################################
        # Claude Platform route uses Anthropic Messages API via the AWS gateway.
        #########################################################
        if BedrockModelInfo._explicit_claude_platform_route(model):
            return litellm.BedrockClaudePlatformMessagesConfig()

        #########################################################
        # Converse routes should go through litellm.completion()
        if BedrockModelInfo._explicit_converse_route(model):
            return None

        #########################################################
        # Mantle route uses the bedrock-mantle endpoint (not bedrock-runtime)
        #########################################################
        if BedrockModelInfo._explicit_mantle_route(model):
            from litellm.llms.bedrock.messages.mantle_transformation import (
                AmazonMantleMessagesConfig,
            )

            return AmazonMantleMessagesConfig()

        #########################################################
        # This goes through litellm.AmazonAnthropicClaude3MessagesConfig()
        # Since bedrock Invoke supports Native Anthropic Messages API
        #########################################################
        if "claude" in model or invoke_arn_runs_claude(model, base_model):
            return litellm.AmazonAnthropicClaudeMessagesConfig()

        #########################################################
        # These routes will go through litellm.completion()
        #########################################################
        return None


_PROMPT_BODY_MISTRAL_MODELS: Final = (
    "mistral.mistral-7b-instruct",
    "mistral.mixtral-8x7b-instruct",
    "mistral.mistral-small-2402",
    "mistral.mistral-large-2402",
    "mistral.mistral-large-2407",
    "mistral.pixtral-large-2502",
)


def _bedrock_cost_map_flag(
    model: str, flag: str, model_cost_entry: Callable[[str], Mapping[str, object] | None]
) -> bool | None:
    keys: Final = (f"bedrock/{model}", *_bedrock_model_info_candidates(model))
    entries: Final = (model_cost_entry(key) for key in keys)
    values: Final = (entry.get(flag) for entry in entries if entry is not None)
    return next((value for value in values if isinstance(value, bool)), None)


def bedrock_refuses_logit_bias(
    model: str, model_cost_entry: Callable[[str], Mapping[str, object] | None] = _model_cost_entry
) -> bool:
    return _bedrock_cost_map_flag(model, "supports_logit_bias", model_cost_entry) is False


_OWN_INVOKE_BODY_PROVIDERS: Final = ("anthropic.", "amazon.", "cohere.", "ai21.", "twelvelabs.")


def invoke_takes_openai_chat_body(
    model: str, model_cost_entry: Callable[[str], Mapping[str, object] | None] = _model_cost_entry
) -> bool:
    base_model: Final = get_bedrock_base_model(model)
    if base_model.startswith(_OWN_INVOKE_BODY_PROVIDERS):
        return False
    flag: Final = _bedrock_cost_map_flag(model, "bedrock_invoke_takes_openai_chat_body", model_cost_entry)
    if flag is not None:
        return flag
    if base_model.startswith("qwen."):
        return True
    return base_model.startswith("mistral.") and not base_model.startswith(_PROMPT_BODY_MISTRAL_MODELS)


def get_bedrock_chat_config(model: str, deployment_base_model: str | None = None):
    """
    Helper function to get the appropriate Bedrock chat config based on model and route.

    Args:
        model: The model name/identifier
        deployment_base_model: The deployment's base_model, which names the invoke provider for a bare ARN

    Returns:
        The appropriate Bedrock config class instance
    """
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    routed_model: Final = invoke_model_with_base_model_provider(model, deployment_base_model)
    bedrock_route: Final = BedrockModelInfo.get_bedrock_route(routed_model)
    bedrock_invoke_provider: Final = BaseAWSLLM.get_bedrock_invoke_provider(model=routed_model)
    base_model: Final = BedrockModelInfo.get_base_model(routed_model)

    # Handle explicit routes first
    if bedrock_route == "claude_platform":
        return litellm.BedrockClaudePlatformConfig()
    elif bedrock_route == "converse" or bedrock_route == "converse_like":
        return litellm.AmazonConverseConfig()
    elif bedrock_route == "openai":
        return litellm.AmazonBedrockOpenAIConfig()
    elif bedrock_route == "chat_completions":
        return litellm.AmazonBedrockRuntimeChatCompletionsConfig()
    elif bedrock_route == "agent":
        from litellm.llms.bedrock.chat.invoke_agent.transformation import (
            AmazonInvokeAgentConfig,
        )

        return AmazonInvokeAgentConfig()
    elif bedrock_route == "agentcore":
        from litellm.llms.bedrock.chat.agentcore.transformation import (
            AmazonAgentCoreConfig,
        )

        return AmazonAgentCoreConfig()
    elif bedrock_route == "mantle":
        from litellm.llms.bedrock.chat.mantle.transformation import (
            AmazonMantleConfig,
        )

        return AmazonMantleConfig()

    if invoke_takes_openai_chat_body(invoke_body_model(routed_model, deployment_base_model)):
        from litellm.llms.bedrock.chat.invoke_transformations.amazon_invoke_openai_chat_transformation import (
            AmazonInvokeOpenAIChatConfig,
        )

        return AmazonInvokeOpenAIChatConfig()

    # Handle provider-specific configs
    if bedrock_invoke_provider == "amazon":
        return litellm.AmazonTitanConfig()
    elif bedrock_invoke_provider == "anthropic":
        if base_model in litellm.AmazonAnthropicConfig.get_legacy_anthropic_model_names():
            return litellm.AmazonAnthropicConfig()
        else:
            return litellm.AmazonAnthropicClaudeConfig()
    elif bedrock_invoke_provider == "meta" or bedrock_invoke_provider == "llama":
        return litellm.AmazonLlamaConfig()
    elif bedrock_invoke_provider == "ai21":
        return litellm.AmazonAI21Config()
    elif bedrock_invoke_provider == "cohere":
        return litellm.AmazonCohereConfig()
    elif bedrock_invoke_provider == "mistral":
        return litellm.AmazonMistralConfig()
    elif bedrock_invoke_provider == "moonshot":
        return litellm.AmazonMoonshotConfig()
    elif bedrock_invoke_provider == "deepseek_r1":
        return litellm.AmazonDeepSeekR1Config()
    elif bedrock_invoke_provider == "nova":
        return litellm.AmazonInvokeNovaConfig()
    elif bedrock_invoke_provider == "qwen3":
        return litellm.AmazonQwen3Config()
    elif bedrock_invoke_provider == "qwen2":
        return litellm.AmazonQwen2Config()
    elif bedrock_invoke_provider == "twelvelabs":
        return litellm.AmazonTwelveLabsPegasusConfig()
    else:
        return litellm.AmazonInvokeConfig()


_BOTOCORE_SERVICE_DESCRIPTION: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))


def _load_bedrock_response_stream_shape(service_name: str = "bedrock-runtime"):
    """
    Load the ResponseStream shape from botocore's bundled schema for ``service_name``.

    Returns ``None`` if botocore is unavailable or the service model cannot be
    loaded.
    """
    try:
        from botocore.loaders import Loader
        from botocore.model import ServiceModel

        loader: Final = Loader()
        service_dict: Final = _BOTOCORE_SERVICE_DESCRIPTION.validate_python(
            loader.load_service_model(service_name, "service-2")
        )
        return ServiceModel(service_dict).shape_for("ResponseStream")
    except Exception as e:
        verbose_logger.warning(
            "litellm: could not load %s response stream shape, "
            "so its event-stream decoding will be unavailable. Error: %s",
            service_name,
            e,
        )
        return None


@functools.lru_cache(maxsize=1)
def get_bedrock_response_stream_shape():
    """
    Lazily load and cache the bedrock-runtime ResponseStream shape for the process.

    Avoids importing botocore (and logging warnings) unless Bedrock event-stream
    decoding is actually needed.
    """
    return _load_bedrock_response_stream_shape()


@functools.lru_cache(maxsize=1)
def get_bedrock_agent_response_stream_shape() -> Shape | None:
    return _load_bedrock_response_stream_shape("bedrock-agent-runtime")


_BEDROCK_STREAM_OUTPUT_SHAPES: Final = ("ConverseStreamOutput", "ResponseStream")


def _modeled_error_status(member: Shape) -> int | None:
    error: Final = require_get(_JSON_VALUE.validate_python((member.metadata or {}).get("error", {})))
    status: Final = error.get("httpStatusCode")
    return None if status is None else int_of(status)


def _structure_members(shape: Shape | None) -> Mapping[str, Shape]:
    from botocore.model import StructureShape

    return shape.members if isinstance(shape, StructureShape) else {}


def _bedrock_stream_output_members(service_model: ServiceModel) -> Iterator[tuple[str, Shape]]:
    for shape_name in _BEDROCK_STREAM_OUTPUT_SHAPES:
        yield from _structure_members(service_model.shape_for(shape_name)).items()


def _load_bedrock_stream_event_statuses() -> Mapping[str, int | None] | None:
    try:
        from botocore.loaders import Loader
        from botocore.model import ServiceModel

        service_description: Final = TypeAdapter(Mapping[str, object]).validate_python(
            Loader().load_service_model("bedrock-runtime", "service-2")
        )
        service_model: Final = ServiceModel(service_description)
        return MappingProxyType(
            {name: _modeled_error_status(member) for name, member in _bedrock_stream_output_members(service_model)}
        )
    except Exception as e:
        verbose_logger.warning(
            "litellm: could not load the bedrock-runtime stream event types, "
            "so unrecognized Bedrock stream events will pass through undetected. Error: %s",
            e,
        )
        return None


@functools.lru_cache(maxsize=1)
def get_bedrock_stream_event_statuses() -> Mapping[str, int | None] | None:
    """Every modeled Bedrock stream event type mapped to its error status (None for a content event)."""
    return _load_bedrock_stream_event_statuses()


def bedrock_stream_event_error_status(event_type: str | None) -> int | None:
    statuses: Final = get_bedrock_stream_event_statuses()
    return None if event_type is None or statuses is None else statuses.get(event_type)


class BedrockEventStreamResponseDict(TypedDict):
    status_code: ReadOnly[int]
    headers: ReadOnly[Mapping[str, object]]
    body: ReadOnly[bytes]


_BEDROCK_EVENT_STREAM_RESPONSE: Final = TypeAdapter(BedrockEventStreamResponseDict)


def bedrock_event_stream_response(event: EventStreamMessage) -> BedrockEventStreamResponseDict:
    return _BEDROCK_EVENT_STREAM_RESPONSE.validate_python(event.to_response_dict())


def bedrock_event_stream_header(headers: Mapping[str, object], name: str) -> str | None:
    value: Final = headers.get(name)
    return value if isinstance(value, str) else None


def build_bedrock_stream_event_error(
    event_type: str, status_code: int, body: bytes, headers: httpx.Headers | None = None
) -> BedrockError:
    return BedrockError(
        status_code=status_code, message=f"{event_type} {body.decode(errors='replace')}", headers=headers
    )


def build_bedrock_stream_error(
    response_dict: BedrockEventStreamResponseDict,
    response_stream_shape: Shape | None,
    headers: httpx.Headers | None = None,
) -> BedrockError:
    """Build a BedrockError for a non-200 event-stream error event.

    botocore hard-codes HTTP 400 on every mid-stream error event, so the modeled
    ResponseStream member's httpStatusCode is the real status. Resolve it from the
    shape and fall back to the raw status when the type is not modeled.
    """
    exception_type: Final = bedrock_event_stream_header(response_dict["headers"], ":exception-type")
    if exception_type is None:
        return BedrockError(
            status_code=response_dict["status_code"], message=response_dict["body"].decode(), headers=headers
        )

    member: Final = _structure_members(response_stream_shape).get(exception_type)
    modeled_status: Final = None if member is None else _modeled_error_status(member)
    status_code: Final = response_dict["status_code"] if modeled_status is None else modeled_status
    return build_bedrock_stream_event_error(exception_type, status_code, response_dict["body"], headers=headers)


class BedrockEventStreamDecoderBase:
    """
    Base class for event stream decoding for Bedrock
    """

    def __init__(self):
        ensure_optional_import("botocore")
        from botocore.parsers import EventStreamJSONParser

        self.parser = EventStreamJSONParser()

    def _parse_message_from_event(self, event) -> str | None:
        response_stream_shape: Final = get_bedrock_response_stream_shape()
        if response_stream_shape is None:
            raise BedrockError(
                status_code=500,
                message=(
                    "Bedrock event-stream shape could not be loaded from botocore. "
                    "Ensure botocore is correctly installed."
                ),
            )
        response_dict: Final = event.to_response_dict()
        parsed_response: Final = parse_bedrock_event_stream(self.parser, response_dict, response_stream_shape)

        if response_dict["status_code"] != 200:
            raise build_bedrock_stream_error(response_dict, response_stream_shape)
        parsed_fields: Final = decoded_json_object(parsed_response)
        if "chunk" in parsed_fields:
            event_chunk: Final = parsed_fields.get("chunk")
            if not event_chunk:
                return None
            return bedrock_event_chunk_text(event_chunk)
        else:
            chunk = response_dict.get("body")
            if not chunk:
                return None

            return chunk.decode()


_JSON_VALUE: Final = TypeAdapter(object)


def _decoded_json_value(raw: str) -> object:
    """Decode a JSON document into an opaque value for isinstance narrowing."""
    return _JSON_VALUE.validate_python(json.loads(raw))


class _DecodablePayload(Protocol):
    def decode(self) -> str: ...


def parse_bedrock_event_stream(
    parser: EventStreamJSONParser, response_dict: Mapping[str, object], response_stream_shape: Shape
) -> object:
    return _JSON_VALUE.validate_python(parser.parse(response_dict, response_stream_shape))


def bedrock_event_chunk_text(chunk: object) -> str:
    return require_attributes(decoded_json_object(chunk).get("bytes"), _DecodablePayload, "decode").decode()


def get_anthropic_beta_from_headers(headers: Mapping[str, object]) -> list[str]:
    """
    Extract anthropic-beta header values and convert them to a list.
    Supports both JSON array format and comma-separated values from user headers.

    Used by both converse and invoke transformations for consistent handling
    of anthropic-beta headers that should be passed to AWS Bedrock.

    Args:
        headers (dict): Request headers dictionary

    Returns:
        List[str]: List of anthropic beta feature strings, empty list if no header
    """
    anthropic_beta_header = headers.get("anthropic-beta")
    if not anthropic_beta_header:
        return []

    # If it's already a list, return it
    if isinstance(anthropic_beta_header, list):
        return anthropic_beta_header

    # Try to parse as JSON array first (e.g., '["interleaved-thinking-2025-05-14", "claude-code-20250219"]')
    if isinstance(anthropic_beta_header, str):
        anthropic_beta_header = anthropic_beta_header.strip()
        if anthropic_beta_header.startswith("[") and anthropic_beta_header.endswith("]"):
            try:
                parsed: Final = _decoded_json_value(anthropic_beta_header)
                if isinstance(parsed, list):
                    return [str(beta).strip() for beta in parsed]
            except json.JSONDecodeError:
                pass  # Fall through to comma-separated parsing

        # Fall back to comma-separated values
        return [beta.strip() for beta in anthropic_beta_header.split(",")]

    return []


def resolve_s3_encryption_key_id(
    litellm_params: Mapping[str, object],
    optional_params: Mapping[str, object] | None = None,
) -> str | None:
    """
    Resolve the SSE-KMS key configured for Bedrock batch/file S3 objects.

    Precedence: `s3_encryption_key_id` in litellm_params, then optional_params
    (client-side / request params), then the AWS_S3_ENCRYPTION_KEY_ID env var.
    """
    return _resolve_s3_setting("s3_encryption_key_id", "AWS_S3_ENCRYPTION_KEY_ID", litellm_params, optional_params)


def resolve_s3_bucket_owner(
    litellm_params: Mapping[str, object],
    optional_params: Mapping[str, object] | None = None,
) -> str | None:
    """
    Resolve the AWS account id that owns the S3 buckets used by Bedrock batch jobs.

    Precedence: `s3_bucket_owner` in litellm_params, then optional_params
    (client-side / request params), then the AWS_S3_BUCKET_OWNER env var.
    """
    return _resolve_s3_setting("s3_bucket_owner", "AWS_S3_BUCKET_OWNER", litellm_params, optional_params)


def _resolve_s3_setting(
    param_name: str,
    env_var: str,
    litellm_params: Mapping[str, object],
    optional_params: Mapping[str, object] | None,
) -> str | None:
    candidates: Final = tuple(
        source.get(param_name) for source in (litellm_params, optional_params) if source is not None
    )
    explicit: Final = next((value for value in candidates if isinstance(value, str) and value), None)
    return explicit or get_secret_str(env_var) or None


class CommonBatchFilesUtils:
    """
    Common utilities for Bedrock batch and file operations.
    Provides shared functionality to reduce code duplication between batches and files.
    """

    def __init__(self, aws: BaseAWSLLM) -> None:
        self._base_aws = aws

    def parse_s3_uri(self, s3_uri: str) -> tuple[str, str]:
        """
        Parse S3 URI into bucket and key components.

        Args:
            s3_uri: S3 URI (e.g., "s3://bucket/key/path")

        Returns:
            Tuple of (bucket, key)

        Raises:
            ValueError: If URI format is invalid
        """
        if not s3_uri.startswith("s3://"):
            raise ValueError(f"Invalid S3 URI format: {s3_uri}")

        s3_parts: Final = s3_uri[5:].split("/", 1)  # Remove "s3://" and split on first "/"
        if len(s3_parts) != 2:
            raise ValueError(f"Invalid S3 URI format: {s3_uri}")

        return s3_parts[0], s3_parts[1]  # bucket, key

    def sign_aws_request(
        self,
        service_name: str,
        data: str | dict[str, object] | BedrockCreateBatchRequest,
        endpoint_url: str,
        optional_params: dict,
        method: str = "POST",
    ) -> tuple:
        """
        Sign AWS request using Signature Version 4.

        Args:
            service_name: AWS service name ("bedrock" or "s3")
            data: Request data (string or dict)
            endpoint_url: Full endpoint URL
            optional_params: Optional parameters containing AWS credentials
            method: HTTP method (default: POST)

        Returns:
            Tuple of (signed_headers, signed_data)
        """
        ensure_optional_import("botocore")
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        aws_region_name: Final = self._base_aws.get_aws_region_name(optional_params=optional_params, model="")
        credentials: Final = self._base_aws.resolve_credentials(
            AwsAuthParams.model_validate(optional_params),
            aws_region_name,
            _JSON_OBJECT.validate_python(optional_params),
        )

        # Prepare the request data
        method_upper: Final = method.upper()
        if method_upper == "GET":
            # GET requests should be signed with an empty payload
            request_data = ""
            headers = {}
        else:
            if isinstance(data, dict):
                import json

                request_data = json.dumps(data)
            else:
                request_data = data
            # Prepare headers for non-GET requests
            headers = {"Content-Type": "application/json"}

        # Create AWS request and sign it
        sigv4: Final = SigV4Auth(credentials, service_name, aws_region_name)
        request: Final = AWSRequest(method=method_upper, url=endpoint_url, data=request_data, headers=headers)
        sigv4.add_auth(request)
        prepped: Final = request.prepare()

        return (
            dict(prepped.headers),
            (request_data.encode("utf-8") if isinstance(request_data, str) else request_data),
        )

    def generate_unique_job_name(self, model: str, prefix: str = "litellm") -> str:
        """
        Generate a unique job name for AWS services.
        AWS services often have length limits, so this creates a concise name.

        Args:
            model: Model name to include in the job name
            prefix: Prefix for the job name

        Returns:
            Unique job name (≤ 63 characters for Bedrock compatibility)
        """
        from litellm._uuid import uuid

        unique_id: Final = str(uuid.uuid4())[:8]
        # Format: {prefix}-batch-{model}-{uuid}
        # Example: litellm-batch-claude-266c398e
        job_name: Final = f"{prefix}-batch-{unique_id}"

        return job_name

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        """
        Get Bedrock-specific error class.
        """
        return BedrockError(status_code=status_code, message=error_message, headers=headers)


def bedrock_model_encrypts_agent_messages(model: str) -> bool:
    """Only OpenAI's GPT models on Bedrock lock Codex worker messages.

    Open-weight models (gpt-oss, Gemma, Grok) never lock them, so Codex puts plain text in the locked
    slot, which Bedrock rejects with ``invalid_encrypted_content`` unless it is rewritten to text first.
    """
    name: Final = f".{model.rsplit('/', 1)[-1]}"
    return ".openai.gpt-" in name and ".openai.gpt-oss" not in name
