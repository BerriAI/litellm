import inspect
import json
import re
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, Protocol, cast

import httpx
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import (
    _ENABLE_SECRET_REDACTION,
    redact_aws_sigv4_echoes,
    redact_internal_details_from_client_fields,
    redact_internal_details_from_client_message,
    redact_internal_details_from_client_value,
    redact_secrets,
    redact_string,
    verbose_logger,
)
from litellm.constants import PROVIDER_ERROR_BODY_ATTRIBUTE
from litellm.litellm_core_utils.agentic_followup_failure import carry_agentic_followup_mark
from litellm.litellm_core_utils.bug_report import (
    bug_report_notice,
    build_bug_report,
    should_report_bug,
)
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    attribute_or_none,
    callable_of,
    json_contains,
    subscript,
)
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.secret_redaction import redact_string as redact_secret_string
from litellm.llms.base_llm.chat.transformation import RelayOnlyBodyLLMException
from litellm.llms.bedrock.common_utils import bedrock_model_reaches_converse_by_default
from litellm.llms.bigmodel.common_utils import raise_bigmodel_business_error
from litellm.llms.minimax.common_utils import minimax_safety_error
from litellm.llms.openai.common_utils import OpenAIRejectedResendError
from litellm.types.utils import CallTypes, LlmProviders

from ..exceptions import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadGatewayError,
    BadRequestError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    InternalServerError,
    NotFoundError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    UnprocessableEntityError,
    error_response_without_credentials,
    with_provider_reply,
)

_VALIDATION_STRUCTURED_MARKERS: Final = frozenset(
    {
        "bad_request",
        "invalid_argument",
        "invalid_request",
        "invalid_request_error",
        "validation",
        "validation_error",
        "validation_exception",
    }
)
_STRUCTURED_ERROR_SIGNAL_KEYS: Final = (
    "code",
    "error_code",
    "status",
    "status_code",
    "type",
    "error_type",
    "__type",
)
_ERROR_PAYLOAD_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def _normalise_structured_marker(value: object) -> str:
    """Normalize provider code/type values for marker comparison."""
    if not isinstance(value, (int, str)):
        return ""
    value_string: Final = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(value))
    return re.sub(r"[^a-z0-9]+", "_", value_string.lower()).strip("_")


def _parse_structured_error_payload(error_text: str) -> Mapping[str, object] | None:
    """Parse a JSON error body, including SDK prefixes around the JSON."""
    start: Final = error_text.find("{")
    end: Final = error_text.rfind("}")
    candidates: Final = (error_text.strip(),) + ((error_text[start : end + 1],) if start >= 0 and end > start else ())

    for candidate in candidates:
        try:
            return _ERROR_PAYLOAD_ADAPTER.validate_json(candidate)
        except ValidationError:
            continue
    return None


def _response_json_payload(response: httpx.Response | None) -> Mapping[str, object] | None:
    if response is None:
        return None
    try:
        return _ERROR_PAYLOAD_ADAPTER.validate_json(response.content)
    except (ValidationError, httpx.ResponseNotRead):
        return None


def _error_payload_mapping(payload: object) -> Mapping[str, object] | None:
    try:
        return _ERROR_PAYLOAD_ADAPTER.validate_python(payload)
    except ValidationError:
        return None


def _error_object_has_validation_marker(error_object: Mapping[str, object]) -> bool:
    return any(
        _normalise_structured_marker(error_object.get(key)) in _VALIDATION_STRUCTURED_MARKERS
        for key in _STRUCTURED_ERROR_SIGNAL_KEYS
    )


def _payload_has_validation_marker(payload: Mapping[str, object]) -> bool:
    nested_error: Final = _error_payload_mapping(payload.get("error"))
    return _error_object_has_validation_marker(payload) or (
        nested_error is not None and _error_object_has_validation_marker(nested_error)
    )


def _structured_validation_signal(
    *,
    error_str: str,
    response: httpx.Response | None = None,
    error_body: object | None = None,
) -> bool:
    """Return whether the provider supplies an explicit validation signal."""
    payloads: Final = tuple(
        payload
        for payload in (
            _error_payload_mapping(error_body),
            _response_json_payload(response),
            _parse_structured_error_payload(error_str),
        )
        if payload is not None
    )

    return any(_payload_has_validation_marker(payload) for payload in payloads)


class ExceptionCheckers:
    """
    Helper class for checking various error conditions in exception strings.
    """

    @staticmethod
    def is_error_str_rate_limit(
        error_str: str,
        status_code: int | None = None,
        *,
        response: httpx.Response | None = None,
        error_body: object | None = None,
    ) -> bool:
        """
        Check if an error string indicates a rate limit error.

        Args:
            error_str: The error string to check
            status_code: The HTTP status the provider returned, when known. Gates only the
                bare-number branch: providers echo the request back in validation errors and
                429 is an ordinary token id, so an echoed prompt can put a standalone 429 in
                the body of a 400. The legacy rate-limit phrase stays ungated (#11455).
                New quota phrases require no structured validation signal.
            response: The provider response, when available, for structured error fields.
            error_body: The parsed provider error body, when available.

        Returns:
            True if the error indicates a rate limit, False otherwise
        """
        if not isinstance(error_str, str):
            return False

        # A standalone 429 counts unless the provider's own status says otherwise. The
        # status is read off an arbitrary exception, so a non-integer means "unknown".
        if re.search(r"\b429\b", error_str) and (not isinstance(status_code, int) or status_code == 429):
            return True

        _error_str_lower: Final = error_str.lower()

        # Match "rate limit" (including variations like rate-limit / rate_limit)
        if re.search(r"rate[\s_\-]*limit", _error_str_lower):
            return True

        if _structured_validation_signal(
            error_str=error_str,
            response=response,
            error_body=error_body,
        ):
            return False

        # Common provider rate-limit and quota exhaustion phrases across Gemini, Bedrock, Mistral, Azure, and Anthropic
        rate_limit_patterns: Final = (
            "service tier capacity exceeded",
            "too many requests",
            "quota exceeded",
            "quota_exceeded",
            "insufficient_quota",
            "exceeded your current quota",
            "resource_exhausted",
            "resource has been exhausted",
            "request_rate_too_large",
            "provisioned throughput exceeded",
            "capacity temporarily exceeded",
            "concurrency limit reached",
            "concurrent requests limit exceeded",
            "requests per minute exceeded",
            "tokens per minute exceeded",
            "requests per day exceeded",
            "tokens per day exceeded",
        )
        return any(pattern in _error_str_lower for pattern in rate_limit_patterns)

    @staticmethod
    def is_error_str_context_window_exceeded(error_str: str) -> bool:
        """
        Check if an error string indicates a context window exceeded error.
        """
        _error_str_lowercase: Final = error_str.lower()
        # Exclude param validation errors (e.g. OpenAI "user" param max 64 chars)
        if "string_above_max_length" in _error_str_lowercase:
            return False
        if "invalid 'user'" in _error_str_lowercase and "string too long" in _error_str_lowercase:
            return False
        known_exception_substrings: Final = [
            "exceed context limit",
            "this model's maximum context length is",
            "requested token count exceeds the model's maximum context length",
            "string too long. expected a string with maximum length",
            "model's maximum context limit",
            "is longer than the model's context length",
            "input tokens exceed the configured limit",
            "`inputs` tokens + `max_new_tokens` must be",
            "exceeds the available context size",  # llama.cpp/Lemonade
            "exceeds the maximum number of tokens allowed",  # Gemini
            '"code": "context_length_exceeded"',
            "prompt is too long",
        ]
        for substring in known_exception_substrings:
            if substring in _error_str_lowercase:
                return True

        # Cerebras pattern: "Current length is X while limit is Y"
        if "current length is" in _error_str_lowercase and "while limit is" in _error_str_lowercase:
            return True

        if "maximum input length is" in _error_str_lowercase and "tokens" in _error_str_lowercase:
            return True

        if "input too long:" in _error_str_lowercase and "input tokens, limit is" in _error_str_lowercase:
            return True

        return False

    @staticmethod
    def is_azure_content_policy_violation_error(error_str: str) -> bool:
        """
        Check if an error string indicates a content policy violation error.
        """
        _lower: Final = error_str.lower().replace("\u2019", "'").replace("\\u2019", "'")
        known_exception_substrings: Final = [
            "content_policy_violation",
            "responsibleaipolicyviolation",
            "the response was filtered due to the prompt triggering azure openai's content management",
            "your task failed as a result of our safety system",
            "the model produced invalid content",
            "content_filter_policy",
            "your request was rejected as a result of our safety system",
        ]
        for substring in known_exception_substrings:
            if substring in _lower:
                return True
        return False


def get_error_message(error_obj: object) -> str | None:
    """
    OpenAI Returns Error message that is nested, this extract the message

    Example:
    {
        'request': "<Request('POST', 'https://api.openai.com/v1/chat/completions')>",
        'message': "Error code: 400 - {\'error\': {\'message\': \"Invalid 'temperature': decimal above maximum value. Expected a value <= 2, but got 200 instead.\", 'type': 'invalid_request_error', 'param': 'temperature', 'code': 'decimal_above_max_value'}}",
        'body': {
            'message': "Invalid 'temperature': decimal above maximum value. Expected a value <= 2, but got 200 instead.",
            'type': 'invalid_request_error',
            'param': 'temperature',
            'code': 'decimal_above_max_value'
        },
        'code': 'decimal_above_max_value',
        'param': 'temperature',
        'type': 'invalid_request_error',
        'response': "<Response [400 Bad Request]>",
        'status_code': 400,
        'request_id': 'req_f287898caa6364cd42bc01355f74dd2a'
    }
    """
    try:
        # First, try to access the message directly from the 'body' key
        if error_obj is None:
            return None

        if hasattr(error_obj, "body"):
            _error_obj_body: Final = as_str_mapping(attribute_or_none(error_obj, "body"))
            if _error_obj_body is not None:
                # OpenAI-style: {"message": "...", "type": "...", ...}
                top_level_message: Final = _error_obj_body.get("message")
                if isinstance(top_level_message, str) and top_level_message:
                    return top_level_message
                if top_level_message:
                    return json.dumps(redact_internal_details_from_client_fields(_error_obj_body), default=str)

                # Azure-style: {"error": {"message": "...", ...}}
                nested_error: Final = as_str_mapping(_error_obj_body.get("error"))
                if nested_error is not None:
                    nested_message: Final = nested_error.get("message")
                    return nested_message if isinstance(nested_message, str) else None

        # If all else fails, return None
        return None
    except Exception:
        return None


####### EXCEPTION MAPPING ################
_DECODED_ERROR_BODY: Final = TypeAdapter(object)


def _get_body_error_code(error_str: str) -> int | None:
    """Return error.code from a JSON error body, or None if not parseable."""
    try:
        body: Final = as_str_mapping(_DECODED_ERROR_BODY.validate_python(json.loads(error_str)))
        if body is None:
            return None
        error: Final = as_str_mapping(body.get("error", {}))
        if error is None:
            return None
        code: Final = error.get("code")
        return int(code) if isinstance(code, (str, int, float)) else None
    except Exception:
        return None


def _get_response_headers(original_exception: Exception) -> httpx.Headers | None:
    """
    Extract and return the response headers from an exception, if present.

    Used for accurate retry logic.
    """
    _response_headers: httpx.Headers | None = None
    try:
        _response_headers = getattr(original_exception, "headers", None)
        error_response: Final[object] = getattr(original_exception, "response", None)
        if not _response_headers and error_response:
            _response_headers = getattr(error_response, "headers", None)
        if not _response_headers:
            _response_headers = getattr(original_exception, "litellm_response_headers", None)
    except Exception:
        return None

    return _response_headers


def _accepted_init_kwargs(exception_class: object, candidates: Mapping[str, object]) -> Mapping[str, object]:
    accepted: Final = inspect.signature(
        exception_class  # pyright: ignore[reportArgumentType]  # signature raises its own TypeError
    ).parameters
    return MappingProxyType({name: value for name, value in candidates.items() if name in accepted})


def extract_and_raise_litellm_exception(
    response: object | None,
    error_str: str,
    model: str,
    custom_llm_provider: str,
    body: object | None = None,
):
    """
    Covers scenario where litellm sdk calling proxy.

    Enables raising the special errors raised by litellm, eg. ContextWindowExceededError.

    Relevant Issue: https://github.com/BerriAI/litellm/issues/7259
    """
    pattern: Final = r"litellm\.\w+Error"
    match: Final = re.search(pattern, error_str)
    if match is None:
        return
    exception_name: Final = match.group(0).removeprefix("litellm.")
    raised_exception_obj: Final[object] = getattr(litellm, exception_name, None)
    if not raised_exception_obj:
        return
    init_kwargs: Final = _accepted_init_kwargs(
        raised_exception_obj, MappingProxyType({"response": response, "body": body})
    )
    raised: Final = callable_of(raised_exception_obj)(
        message=error_str,
        llm_provider=custom_llm_provider,
        model=model,
        **init_kwargs,
    )
    raise raised  # pyright: ignore[reportGeneralTypeIssues]  # raise rejects a non-exception itself


class _ProviderHTTPException(Protocol):
    status_code: int
    message: str
    response: httpx.Response
    request: httpx.Request
    body: object
    code: str
    llm_provider: str


_ERROR_BODY_ADAPTER: Final = TypeAdapter(dict[str, object])


def _openai_error_object(original_exception: object) -> Mapping[str, object] | None:
    raw_body: Final[object] = getattr(original_exception, "body", None)
    try:
        body: Final = (
            _ERROR_BODY_ADAPTER.validate_python(raw_body)
            if raw_body is not None
            else _ERROR_BODY_ADAPTER.validate_json(getattr(original_exception, "message", ""))
        )
        return _ERROR_BODY_ADAPTER.validate_python(body.get("error", body))
    except ValidationError:
        return None


def _reply_error_object(response: object) -> Mapping[str, object] | None:
    if not isinstance(response, httpx.Response):
        return None
    try:
        body: Final = _ERROR_BODY_ADAPTER.validate_json(response.content)
        return _ERROR_BODY_ADAPTER.validate_python(body.get("error", body))
    except ValidationError:
        return None


def _openai_cyber_policy_body(original_exception: object) -> Mapping[str, object] | None:
    error: Final = _openai_error_object(original_exception)
    return error if error is not None and error.get("code") == "cyber_policy" else None


_IMAGE_CALL_TYPES: Final = frozenset(
    {
        CallTypes.image_generation.value,
        CallTypes.aimage_generation.value,
        CallTypes.image_edit.value,
        CallTypes.aimage_edit.value,
    }
)
_IMAGE_MODERATION_PROVIDERS: Final = frozenset({"openai", "azure"})


def _image_moderation_blocked(
    original_exception: object,
    response: httpx.Response | None,
    custom_llm_provider: str,
    request_kwargs: Mapping[str, object],
) -> bool:
    call_type: Final[object] = getattr(
        request_kwargs.get("litellm_logging_obj"), "call_type", None
    ) or request_kwargs.get("call_type")
    if custom_llm_provider not in _IMAGE_MODERATION_PROVIDERS or call_type not in _IMAGE_CALL_TYPES:
        return False
    if getattr(original_exception, "status_code", None) != 400:
        return False
    error: Final = _openai_error_object(original_exception) or _reply_error_object(response)
    return error is not None and error.get("code") == "moderation_blocked"


def _response_with_carried_headers(original_exception: _ProviderHTTPException) -> httpx.Response | None:
    response: Final = getattr(original_exception, "response", None)
    if not isinstance(response, httpx.Response) or response.headers:
        return response
    headers: Final = getattr(original_exception, "headers", None)
    if not isinstance(headers, Mapping) or not headers:
        return response
    pairs: Final = headers.multi_items() if isinstance(headers, httpx.Headers) else headers.items()
    with_body: Final = error_response_without_credentials(
        response.status_code, response, "https://docs.litellm.ai/docs"
    )
    with_body.headers = httpx.Headers([(str(k), str(v)) for k, v in pairs])
    return with_body


def _litellm_proxy_response(
    original_exception: _ProviderHTTPException, custom_llm_provider: str
) -> httpx.Response | None:
    if custom_llm_provider != "litellm_proxy":
        return getattr(original_exception, "response", None)
    return _response_with_carried_headers(original_exception)


def _without_credentials(response: httpx.Response | None) -> httpx.Response | None:
    if not isinstance(response, httpx.Response):
        return response
    return error_response_without_credentials(response.status_code, response, "https://docs.litellm.ai/docs")


def _upstream_reply(response: httpx.Response | None, status_code: int) -> httpx.Response | None:
    if response is None or not (response.headers or response.content):
        return None
    if response.status_code == status_code:
        return response
    return error_response_without_credentials(status_code, response, "https://docs.litellm.ai/docs")


def _github_copilot_custom_app_hint(custom_llm_provider: str, request_kwargs: Mapping[str, object]) -> str | None:
    if custom_llm_provider != "github_copilot":
        return None
    from litellm.llms.github_copilot.per_user_auth import github_copilot_sign_in_app_hint

    return github_copilot_sign_in_app_hint(request_kwargs).strip() or None


def _decoded_openai_error(text: str) -> Mapping[str, object] | None:
    try:
        decoded: Final = as_str_mapping(_DECODED_ERROR_BODY.validate_python(json.loads(text)))
    except (ValueError, RecursionError):
        return None
    if decoded is None or decoded.get("type") == "error":
        return None
    wrapped: Final = as_str_mapping(decoded.get("error"))
    flat: Final = decoded if decoded.get("object") == "error" else None
    relayed: Final = flat if wrapped is None else wrapped
    return relayed if relayed is not None and isinstance(relayed.get("message"), str) else None


def _relayed_openai_error(original_exception: object) -> Mapping[str, object] | None:
    message: Final = attribute_or_none(original_exception, "message")
    if isinstance(attribute_or_none(original_exception, "body"), dict) or not isinstance(message, str):
        return None
    return _decoded_openai_error(message)


_ERROR_CODE_ATTRIBUTE: Final = "code"
_ERROR_PARAM_ATTRIBUTE: Final = "param"


def _carry_provider_body(source: object, mapped: Exception) -> None:
    if attribute_or_none(mapped, "body") is not None:
        return
    carried: Final = as_str_mapping(attribute_or_none(source, "body")) or _relayed_openai_error(source)
    if carried is None:
        return
    setattr(mapped, PROVIDER_ERROR_BODY_ATTRIBUTE, dict(carried))
    if attribute_or_none(mapped, _ERROR_PARAM_ATTRIBUTE) is None:
        setattr(mapped, _ERROR_PARAM_ATTRIBUTE, carried.get(_ERROR_PARAM_ATTRIBUTE))


def _mapping_chose_the_logged_code(source: object, mapped: Exception, custom_llm_provider: str | None) -> bool:
    if custom_llm_provider == "litellm_proxy":
        return True
    if custom_llm_provider == "openrouter" or not isinstance(mapped, ContentPolicyViolationError):
        return False
    return custom_llm_provider in ("azure", "azure_text") or _openai_cyber_policy_body(source) is not None


def _keep_logged_error_code(source: object, mapped: Exception, custom_llm_provider: str | None) -> None:
    if isinstance(mapped, RateLimitError):
        return
    body_is_relay_only: Final = custom_llm_provider == "openrouter" or isinstance(source, RelayOnlyBodyLLMException)
    if body_is_relay_only and not _mapping_chose_the_logged_code(source, mapped, custom_llm_provider):
        setattr(mapped, _ERROR_CODE_ATTRIBUTE, None)


def _redact_carried_param(mapped: Exception) -> None:
    param: Final = attribute_or_none(mapped, _ERROR_PARAM_ATTRIBUTE)
    if isinstance(param, str):
        setattr(mapped, _ERROR_PARAM_ATTRIBUTE, redact_internal_details_from_client_message(param))


def _carry_provider_error(source: object, mapped: Exception, custom_llm_provider: str | None) -> None:
    if mapped is source or not isinstance(mapped, tuple(litellm.LITELLM_EXCEPTION_TYPES)):
        return
    _carry_provider_body(source=source, mapped=mapped)
    _redact_carried_param(mapped)
    _keep_logged_error_code(source=source, mapped=mapped, custom_llm_provider=custom_llm_provider)


def _map_openai_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
    request_kwargs: Mapping[str, object],
) -> None:
    response: Final = _without_credentials(_litellm_proxy_response(original_exception, custom_llm_provider))
    if (cyber_policy_body := _openai_cyber_policy_body(original_exception)) is not None:
        raise ContentPolicyViolationError(
            message=f"ContentPolicyViolationError: {exception_provider} - {original_exception}",
            llm_provider=custom_llm_provider,
            model=model,
            response=response,
            litellm_debug_info=extra_information,
            body=dict(cyber_policy_body),
        )
    # custom_llm_provider is openai, make it OpenAI
    relayed_error: Final = _relayed_openai_error(original_exception)
    body: Final[Mapping[str, object] | None] = (
        dict(relayed_error) if relayed_error is not None else getattr(original_exception, "body", None)
    )
    initial_message: Final = (
        get_error_message(error_obj=original_exception) if relayed_error is None else str(relayed_error["message"])
    )
    provider_message: Final = (
        initial_message
        if initial_message is not None
        else original_exception.message
        if hasattr(original_exception, "message")
        else str(original_exception)
    )
    normalized_message: Final = (
        provider_message.replace("OPENAI", custom_llm_provider.upper()).replace(
            "openai.OpenAIError", f"{custom_llm_provider}.{custom_llm_provider}Error"
        )
        if provider_message is not None and isinstance(provider_message, str)
        else provider_message
    )
    if custom_llm_provider == "openai":
        exception_provider = "OpenAI" + "Exception"
    else:
        exception_provider = custom_llm_provider[0].upper() + custom_llm_provider[1:] + "Exception"
    copilot_app_hint: Final = _github_copilot_custom_app_hint(custom_llm_provider, request_kwargs)
    message: Final = (
        f"{normalized_message} {copilot_app_hint}"
        if (
            copilot_app_hint is not None
            and getattr(original_exception, "status_code", None) in (400, 401, 403)
            and "model_not_supported" not in error_str
        )
        else normalized_message
    )

    # A request the provider rejected twice is the caller's to fix, and cooling down the deployment
    # over words the caller sent would fail other callers.
    if isinstance(original_exception, OpenAIRejectedResendError):
        raise BadRequestError(
            message=f"{exception_provider} - {message}",
            model=model,
            llm_provider=custom_llm_provider,
            response=response,
            litellm_debug_info=extra_information,
            body=body,
        )
    if ExceptionCheckers.is_error_str_rate_limit(
        error_str,
        status_code=getattr(original_exception, "status_code", None),
        response=getattr(original_exception, "response", None),
        error_body=getattr(original_exception, "body", None),
    ):
        raise RateLimitError(
            message=f"RateLimitError: {exception_provider} - {message}",
            model=model,
            llm_provider=custom_llm_provider,
            response=response,
            body=body,
        )
    elif ExceptionCheckers.is_error_str_context_window_exceeded(error_str):
        raise ContextWindowExceededError(
            message=f"ContextWindowExceededError: {exception_provider} - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            response=response,
            litellm_debug_info=extra_information,
        )
    elif custom_llm_provider == "github_copilot" and "model_not_supported" in error_str:
        from litellm.llms.github_copilot.per_user_auth import (
            github_copilot_account_in_use,
            github_copilot_sign_in_app_hint,
        )

        raise BadRequestError(
            message=(
                f"{exception_provider} - GitHub Copilot rejected model '{model}' because it is not available for "
                f"{github_copilot_account_in_use(request_kwargs)}. That can be a different account from the one "
                f"signed in to your editor.{github_copilot_sign_in_app_hint(request_kwargs)} "
                "Ask your GitHub admin to enable the model in that account's Copilot "
                "model policy, or use a model its Copilot plan includes. This is not a LiteLLM error. "
                f"GitHub Copilot response: {message}"
            ),
            model=model,
            llm_provider=custom_llm_provider,
            response=response,
            litellm_debug_info=extra_information,
            body=body,
        )
    elif "invalid_request_error" in error_str and "model_not_found" in error_str:
        raise NotFoundError(
            message=f"{exception_provider} - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            response=response,
            litellm_debug_info=extra_information,
        )
    elif "A timeout occurred" in error_str:
        raise Timeout(
            message=f"{exception_provider} - {message}",
            model=model,
            llm_provider=custom_llm_provider,
            litellm_debug_info=extra_information,
            response=_upstream_reply(response, 408),
        )
    elif (
        ("invalid_request_error" in error_str and "content_policy_violation" in error_str)
        or ("Invalid prompt" in error_str and "violating our usage policy" in error_str)
        or ("request was rejected as a result of the safety system" in error_str.lower())
        or _image_moderation_blocked(original_exception, response, custom_llm_provider, request_kwargs)
    ):
        raise ContentPolicyViolationError(
            message=f"ContentPolicyViolationError: {exception_provider} - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            response=response,
            litellm_debug_info=extra_information,
            body=body,
        )
    elif "invalid_encrypted_content" in error_str or "could not be verified" in error_str:
        helpful_message: Final = (
            f"{exception_provider} - {message}\n\n"
            " This error occurs when load balancing Responses API across deployments with different API keys.\n"
            "   Encrypted content is tied to the organization that created it and cannot be decrypted by other organizations.\n\n"
            "   Solution: Enable 'encrypted_content_affinity' to route follow-up requests to the correct deployment:\n\n"
            "   router_settings:\n"
            "     enable_pre_call_checks: true\n"
            "     optional_pre_call_checks:\n"
            "       - encrypted_content_affinity\n\n"
            "   Learn more: https://docs.litellm.ai/docs/response_api#encrypted-content-affinity-multi-region-load-balancing"
        )
        raise BadRequestError(
            message=helpful_message,
            llm_provider=custom_llm_provider,
            model=model,
            response=response,
            litellm_debug_info=extra_information,
            body=body,
        )
    elif "invalid_request_error" in error_str and "Incorrect API key provided" not in error_str:
        invalid_request_status: Final = getattr(original_exception, "status_code", None)
        if invalid_request_status == 401:
            raise AuthenticationError(
                message=f"{exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=response,
                litellm_debug_info=extra_information,
                body=body,
            )
        if invalid_request_status == 403:
            raise PermissionDeniedError(
                message=f"{exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=response if response is not None else _response_or_stub(original_exception, status_code=403),
                litellm_debug_info=extra_information,
                body=body,
            )
        if invalid_request_status == 404:
            raise NotFoundError(
                message=f"{exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
                body=body,
            )
        raise BadRequestError(
            message=f"{exception_provider} - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            response=response,
            litellm_debug_info=extra_information,
            body=body,
        )
    elif (
        "Web server is returning an unknown error" in error_str
        or "The server had an error processing your request." in error_str
    ):
        raise litellm.InternalServerError(
            message=f"{exception_provider} - {message}",
            model=model,
            llm_provider=custom_llm_provider,
            body=body,
            response=_upstream_reply(response, 500),
        )
    elif "Request too large" in error_str:
        raise RateLimitError(
            message=f"RateLimitError: {exception_provider} - {message}",
            model=model,
            llm_provider=custom_llm_provider,
            response=response,
            litellm_debug_info=extra_information,
            body=body,
        )
    elif (
        "The api_key client option must be set either by passing api_key to the client or by setting the OPENAI_API_KEY environment variable"
        in error_str
    ):
        raise AuthenticationError(
            message=f"AuthenticationError: {exception_provider} - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            response=response,
            litellm_debug_info=extra_information,
        )
    elif "Mistral API raised a streaming error" in error_str:
        _request: Final = httpx.Request(method="POST", url="https://api.openai.com/v1")
        raise APIError(
            status_code=500,
            message=f"{exception_provider} - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            request=_request,
            litellm_debug_info=extra_information,
            response=_upstream_reply(response, 500),
        )
    elif hasattr(original_exception, "status_code"):
        if original_exception.status_code == 400:
            raise BadRequestError(
                message=f"{exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=response,
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"AuthenticationError: {exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=response,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 403:
            raise PermissionDeniedError(
                message=f"{exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=response if response is not None else _response_or_stub(original_exception, status_code=403),
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 404:
            raise NotFoundError(
                message=f"NotFoundError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"Timeout Error: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                response=_upstream_reply(response, original_exception.status_code),
            )
        elif original_exception.status_code == 422:
            raise BadRequestError(
                message=f"{exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"RateLimitError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 500:
            raise InternalServerError(
                message=f"InternalServerError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 502:
            raise BadGatewayError(
                message=f"BadGatewayError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 503:
            raise ServiceUnavailableError(
                message=f"ServiceUnavailableError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 504:  # gateway timeout error
            raise Timeout(
                message=f"Timeout Error: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                exception_status_code=original_exception.status_code,
                response=_upstream_reply(response, original_exception.status_code),
            )
        else:
            raise APIError(
                status_code=original_exception.status_code,
                message=f"APIError: {exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                request=getattr(original_exception, "request", None),
                litellm_debug_info=extra_information,
                response=_upstream_reply(response, original_exception.status_code),
            )
    else:
        # if no status code then it is an APIConnectionError: https://github.com/openai/openai-python#handling-errors
        # exception_mapping_worked = True
        raise APIConnectionError(
            message=f"APIConnectionError: {exception_provider} - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            litellm_debug_info=extra_information,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1/"),
        )


def _anthropic_overload_status(original_exception: _ProviderHTTPException) -> int | None:
    upstream_status: Final = getattr(original_exception, "status_code", None)
    return 529 if isinstance(upstream_status, int) and upstream_status >= 500 else None


def _map_anthropic_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    error_payload: Final = _parse_structured_error_payload(error_str)
    structured_error: Final = _error_payload_mapping(error_payload.get("error")) if error_payload is not None else None
    structured_message: Final = structured_error.get("message") if structured_error is not None else None
    if (
        "prompt is too long" in error_str
        or "prompt: length" in error_str
        or ExceptionCheckers.is_error_str_context_window_exceeded(error_str)
    ):
        raise ContextWindowExceededError(
            message=f"AnthropicError - {error_str}",
            model=model,
            llm_provider="anthropic",
        )
    elif "overloaded_error" in error_str or "Overloaded" in error_str:
        raise InternalServerError(
            message=f"AnthropicError - {error_str}",
            model=model,
            llm_provider="anthropic",
            provider_status_code=_anthropic_overload_status(original_exception),
        )
    elif getattr(original_exception, "status_code", None) != 429 and (
        (
            isinstance(structured_message, str)
            and structured_message.startswith("You have reached your specified API usage limits.")
        )
        or ExceptionCheckers.is_error_str_rate_limit(
            error_str,
            status_code=getattr(original_exception, "status_code", None),
            response=getattr(original_exception, "response", None),
            error_body=getattr(original_exception, "body", None),
        )
    ):
        raise RateLimitError(
            message=f"AnthropicException - {error_str}",
            model=model,
            llm_provider="anthropic",
            response=getattr(original_exception, "response", None),
            litellm_debug_info=extra_information,
        )
    if "Invalid API Key" in error_str:
        raise AuthenticationError(
            message=f"AnthropicError - {error_str}",
            model=model,
            llm_provider="anthropic",
        )
    if "content filtering policy" in error_str:
        raise ContentPolicyViolationError(
            message=f"AnthropicError - {error_str}",
            model=model,
            llm_provider="anthropic",
        )
    if "Client error '400 Bad Request'" in error_str:
        raise BadRequestError(
            message=f"AnthropicError - {error_str}",
            model=model,
            llm_provider="anthropic",
        )
    if hasattr(original_exception, "status_code"):
        verbose_logger.debug("status_code: %s", original_exception.status_code)
        if original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"AnthropicException - {error_str}",
                llm_provider="anthropic",
                model=model,
            )
        elif original_exception.status_code == 403:
            raise PermissionDeniedError(
                message=f"AnthropicException - {error_str}",
                llm_provider="anthropic",
                model=model,
                response=original_exception.response,
            )
        elif original_exception.status_code == 400 or original_exception.status_code == 413:
            raise BadRequestError(
                message=f"AnthropicException - {error_str}",
                model=model,
                llm_provider="anthropic",
            )
        elif original_exception.status_code == 404:
            raise NotFoundError(
                message=f"AnthropicException - {error_str}",
                model=model,
                llm_provider="anthropic",
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"AnthropicException - {error_str}",
                model=model,
                llm_provider="anthropic",
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"AnthropicException - {error_str}",
                llm_provider="anthropic",
                model=model,
                response=_response_with_carried_headers(original_exception),
            )
        elif original_exception.status_code == 500 or original_exception.status_code == 529:
            raise litellm.InternalServerError(
                message=f"AnthropicException - {error_str}. Handle with `litellm.InternalServerError`.",
                llm_provider="anthropic",
                model=model,
                response=getattr(original_exception, "response", None),
                provider_status_code=original_exception.status_code,
            )
        elif original_exception.status_code == 502:
            raise BadGatewayError(
                message=f"AnthropicException BadGatewayError - {error_str}",
                llm_provider="anthropic",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 503:
            raise litellm.ServiceUnavailableError(
                message=f"AnthropicException - {error_str}. Handle with `litellm.ServiceUnavailableError`.",
                llm_provider="anthropic",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 504:  # gateway timeout error
            raise Timeout(
                message=f"AnthropicException Timeout - {error_str}",
                model=model,
                llm_provider="anthropic",
                exception_status_code=original_exception.status_code,
            )


def _map_replicate_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if "Incorrect authentication token" in error_str:
        raise AuthenticationError(
            message=f"ReplicateException - {error_str}",
            llm_provider="replicate",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "input is too long" in error_str:
        raise ContextWindowExceededError(
            message=f"ReplicateException - {error_str}",
            model=model,
            llm_provider="replicate",
            response=getattr(original_exception, "response", None),
        )
    elif exception_type == "ModelError":
        raise BadRequestError(
            message=f"ReplicateException - {error_str}",
            model=model,
            llm_provider="replicate",
            response=getattr(original_exception, "response", None),
        )
    elif "Request was throttled" in error_str:
        raise RateLimitError(
            message=f"ReplicateException - {error_str}",
            llm_provider="replicate",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif hasattr(original_exception, "status_code"):
        if original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"ReplicateException - {original_exception.message}",
                llm_provider="replicate",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 400 or original_exception.status_code == 413:
            raise BadRequestError(
                message=f"ReplicateException - {original_exception.message}",
                model=model,
                llm_provider="replicate",
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 422:
            raise UnprocessableEntityError(
                message=f"ReplicateException - {original_exception.message}",
                model=model,
                llm_provider="replicate",
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"ReplicateException - {original_exception.message}",
                model=model,
                llm_provider="replicate",
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"ReplicateException - {original_exception.message}",
                llm_provider="replicate",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 500:
            raise ServiceUnavailableError(
                message=f"ReplicateException - {original_exception.message}",
                llm_provider="replicate",
                model=model,
                response=getattr(original_exception, "response", None),
            )
    raise APIError(
        status_code=500,
        message=f"ReplicateException - {original_exception}",
        llm_provider="replicate",
        model=model,
        request=httpx.Request(
            method="POST",
            url="https://api.replicate.com/v1/deployments",
        ),
    )


def _map_openai_like_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if "authorization denied for" in error_str:
        # Predibase returns the raw API Key in the response - this block ensures it's not returned in the exception
        if error_str is not None and isinstance(error_str, str) and "bearer" in error_str.lower():
            # only keep the first 10 chars after the occurnence of "bearer"
            _bearer_token_start_index: Final = error_str.lower().find("bearer")
            error_str = error_str[: _bearer_token_start_index + 14]
            error_str += "XXXXXXX" + '"'

        raise AuthenticationError(
            message=f"{custom_llm_provider.capitalize()}Exception: Authentication Error - {error_str}",
            llm_provider=custom_llm_provider,
            model=model,
            response=getattr(original_exception, "response", None),
            litellm_debug_info=extra_information,
        )
    elif ExceptionCheckers.is_error_str_context_window_exceeded(error_str):
        raise ContextWindowExceededError(
            message=f"{custom_llm_provider.capitalize()}Exception: Context Window Error - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            response=getattr(original_exception, "response", None),
            litellm_debug_info=extra_information,
        )
    elif "token_quota_reached" in error_str:
        raise RateLimitError(
            message=f"{custom_llm_provider.capitalize()}Exception: Rate Limit Errror - {error_str}",
            llm_provider=custom_llm_provider,
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "The server received an invalid response from an upstream server." in error_str:
        raise litellm.InternalServerError(
            message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
            llm_provider=custom_llm_provider,
            model=model,
        )
    elif "model_no_support_for_function" in error_str:
        raise BadRequestError(
            message=f"{custom_llm_provider.capitalize()}Exception - Use 'watsonx_text' route instead. IBM WatsonX does not support `/text/chat` endpoint. - {error_str}",
            llm_provider=custom_llm_provider,
            model=model,
        )
    elif hasattr(original_exception, "status_code"):
        if original_exception.status_code == 500:
            raise litellm.InternalServerError(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
            )
        elif original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
            )
        elif original_exception.status_code == 403:
            raise PermissionDeniedError(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=_response_or_stub(original_exception, status_code=403),
            )
        elif original_exception.status_code == 400:
            raise BadRequestError(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
            )
        elif original_exception.status_code == 404:
            raise NotFoundError(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 422 or original_exception.status_code == 424:
            raise BadRequestError(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 503:
            raise ServiceUnavailableError(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 504:  # gateway timeout error
            raise Timeout(
                message=f"{custom_llm_provider.capitalize()}Exception - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                exception_status_code=original_exception.status_code,
            )


_BEDROCK_MANTLE_CONTEXT_WINDOW_PATTERN: Final = re.compile(r"prompt tokens \((\d+)\) exceed model maximum \((\d+)\)")
_BEDROCK_MANTLE_CONTEXT_LENGTH_EXCEEDED_CODE_PATTERN: Final = re.compile(
    r"""\\?["']code\\?["']\s*:\s*\\?["']context_length_exceeded\\?["']"""
)
_BEDROCK_MANTLE_CONTEXT_WINDOW_GENERIC_MESSAGE: Final = (
    "prompt is too long: your prompt exceeds the model's context window"
)


def _bedrock_response_with_status(original_exception: _ProviderHTTPException, status_code: int) -> httpx.Response:
    original_response: Final = getattr(original_exception, "response", None)
    if not isinstance(original_response, httpx.Response) or getattr(original_response, "_request", None) is None:
        return httpx.Response(
            status_code=status_code, request=httpx.Request(method="POST", url="https://api.openai.com/v1/")
        )
    if original_response.status_code == status_code:
        return original_response
    return error_response_without_credentials(status_code, original_response, "https://docs.litellm.ai/docs")


def _came_from_bedrock_converse(original_exception: _ProviderHTTPException) -> bool:
    original_response: Final = getattr(original_exception, "response", None)
    if not isinstance(original_response, httpx.Response) or getattr(original_response, "_request", None) is None:
        return False
    return original_response.request.url.path.endswith(("/converse", "/converse-stream"))


def _get_bedrock_mantle_context_window_message(error_str: str) -> str | None:
    """
    Mantle reports context overflow as a validation_error carrying the token counts, or as
    OpenAI's context_length_exceeded code, either in a 400 body or in a streamed error event
    with no error type. Clients such as Claude Code only treat "prompt is too long" as
    overflow (litellm/litellm#36546).
    """
    match = _BEDROCK_MANTLE_CONTEXT_WINDOW_PATTERN.search(error_str)
    if match is not None:
        prompt_tokens, max_tokens = match.groups()
        return f"prompt is too long: {prompt_tokens} tokens > {max_tokens} maximum"
    if _BEDROCK_MANTLE_CONTEXT_LENGTH_EXCEEDED_CODE_PATTERN.search(error_str) is not None:
        return _BEDROCK_MANTLE_CONTEXT_WINDOW_GENERIC_MESSAGE
    return None


def _aws_credential_error_status(error: BaseException) -> Literal[401, 403] | None:
    from litellm.llms.bedrock_mantle.common_utils import BedrockMantleAuthError

    if isinstance(error, BedrockMantleAuthError):
        return 401
    if not type(error).__module__.startswith("botocore"):
        return None
    from botocore.exceptions import (
        LoginError,
        LoginInsufficientPermissions,
        NoCredentialsError,
        PartialCredentialsError,
        ProfileNotFound,
        SSOError,
        TokenRetrievalError,
    )

    match error:
        case LoginInsufficientPermissions():
            return 403
        case (
            LoginError()
            | NoCredentialsError()
            | PartialCredentialsError()
            | ProfileNotFound()
            | SSOError()
            | TokenRetrievalError()
        ):
            return 401
        case _:
            return None


def is_aws_credential_error(error: BaseException) -> bool:
    return _aws_credential_error_status(error) is not None


def _map_aws_credential_error(*, model: str, original_exception: _ProviderHTTPException, error_str: str) -> None:
    if not isinstance(original_exception, BaseException):
        return
    match _aws_credential_error_status(original_exception):
        case 403:
            raise PermissionDeniedError(
                message=f"BedrockException PermissionDeniedError - {error_str}",
                model=model,
                llm_provider="bedrock",
                response=_bedrock_response_with_status(original_exception, 403),
            )
        case 401:
            raise AuthenticationError(
                message=f"BedrockException Invalid Authentication - {error_str}",
                model=model,
                llm_provider="bedrock",
                response=_bedrock_response_with_status(original_exception, 401),
            )
        case None:
            return


def _map_bedrock_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    _map_aws_credential_error(model=model, original_exception=original_exception, error_str=error_str)
    if custom_llm_provider == "bedrock_mantle":
        mantle_context_window_message = _get_bedrock_mantle_context_window_message(error_str)
        if mantle_context_window_message is not None:
            raise ContextWindowExceededError(
                message=mantle_context_window_message,
                model=model,
                llm_provider=custom_llm_provider,
                response=_bedrock_response_with_status(original_exception, 400),
            )
    if (
        "too many tokens" in error_str
        or "expected maxLength:" in error_str
        or "Input is too long" in error_str
        or "prompt is too long" in error_str
        or "prompt: length: 1.." in error_str
        or "Too many input tokens" in error_str
    ):
        raise ContextWindowExceededError(
            message=f"BedrockException: Context Window Error - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif getattr(original_exception, "status_code", None) != 429 and ExceptionCheckers.is_error_str_rate_limit(
        error_str,
        status_code=getattr(original_exception, "status_code", None),
        response=getattr(original_exception, "response", None),
        error_body=getattr(original_exception, "body", None),
    ):
        raise RateLimitError(
            message=f"BedrockException - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
            litellm_debug_info=extra_information,
        )
    elif "Conversation blocks and tool result blocks cannot be provided in the same turn." in error_str:
        raise BadRequestError(
            message=f"BedrockException - {error_str}\n. Enable 'litellm.modify_params=True' (for PROXY do: `litellm_settings::modify_params: True`) to insert a dummy assistant message and fix this error.",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif (
        "The provided model identifier is invalid" in error_str
        and bool(model)
        and _came_from_bedrock_converse(original_exception)
        and bedrock_model_reaches_converse_by_default(model)
    ):
        raise NotFoundError(
            message=f"BedrockException - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=_bedrock_response_with_status(original_exception, 404),
        )
    elif "Malformed input request" in error_str:
        raise BadRequestError(
            message=f"BedrockException - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif "A conversation must start with a user message." in error_str:
        raise BadRequestError(
            message=f"BedrockException - {error_str}\n. Pass in default user message via `completion(..,user_continue_message=)` or enable `litellm.modify_params=True`.\nFor Proxy: do via `litellm_settings::modify_params: True` or user_continue_message under `litellm_params`",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif (
        "Unable to locate credentials" in error_str
        or "The security token included in the request is invalid" in error_str
    ):
        raise AuthenticationError(
            message=f"BedrockException Invalid Authentication - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif "AccessDeniedException" in error_str:
        raise PermissionDeniedError(
            message=f"BedrockException PermissionDeniedError - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif "throttlingException" in error_str or "ThrottlingException" in error_str:
        raise RateLimitError(
            message=f"BedrockException: Rate Limit Error - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif "Connect timeout on endpoint URL" in error_str or "timed out" in error_str:
        raise Timeout(
            message=f"BedrockException: Timeout Error - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif "Could not process image" in error_str and getattr(original_exception, "status_code", 500) == 500:
        raise litellm.InternalServerError(
            message=f"BedrockException - {error_str}",
            model=model,
            llm_provider="bedrock",
            response=getattr(original_exception, "response", None),
        )
    elif hasattr(original_exception, "status_code"):
        if original_exception.status_code == 500:
            raise ServiceUnavailableError(
                message=f"BedrockException - {original_exception.message}",
                llm_provider="bedrock",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"BedrockException - {original_exception.message}",
                llm_provider="bedrock",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 400:
            raise BadRequestError(
                message=f"BedrockException - {original_exception.message}",
                llm_provider="bedrock",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 404:
            raise NotFoundError(
                message=f"BedrockException - {original_exception.message}",
                llm_provider="bedrock",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"BedrockException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 422:
            raise BadRequestError(
                message=f"BedrockException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"BedrockException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 503:
            raise ServiceUnavailableError(
                message=f"BedrockException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 504:  # gateway timeout error
            raise Timeout(
                message=f"BedrockException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                exception_status_code=original_exception.status_code,
                response=getattr(original_exception, "response", None),
            )


def _map_sagemaker_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if "Unable to locate credentials" in error_str:
        raise BadRequestError(
            message=f"litellm.BadRequestError: SagemakerException - {error_str}",
            model=model,
            llm_provider="sagemaker",
            response=getattr(original_exception, "response", None),
        )
    elif "Input validation error: `best_of` must be > 0 and <= 2" in error_str:
        raise BadRequestError(
            message="SagemakerException - the value of 'n' must be > 0 and <= 2 for sagemaker endpoints",
            model=model,
            llm_provider="sagemaker",
            response=getattr(original_exception, "response", None),
        )
    elif (
        "`inputs` tokens + `max_new_tokens` must be <=" in error_str
        or "instance type with more CPU capacity or memory" in error_str
    ):
        raise ContextWindowExceededError(
            message=f"SagemakerException - {error_str}",
            model=model,
            llm_provider="sagemaker",
            response=getattr(original_exception, "response", None),
        )
    elif hasattr(original_exception, "status_code"):
        if original_exception.status_code == 500:
            raise ServiceUnavailableError(
                message=f"SagemakerException - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=httpx.Response(
                    status_code=500,
                    request=httpx.Request(method="POST", url="https://api.openai.com/v1/"),
                ),
            )
        elif original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"SagemakerException - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 400:
            raise BadRequestError(
                message=f"SagemakerException - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 404:
            raise NotFoundError(
                message=f"SagemakerException - {original_exception.message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"SagemakerException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 422 or original_exception.status_code == 424:
            raise BadRequestError(
                message=f"SagemakerException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"SagemakerException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 503:
            raise ServiceUnavailableError(
                message=f"SagemakerException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 504:  # gateway timeout error
            raise Timeout(
                message=f"SagemakerException - {original_exception.message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                exception_status_code=original_exception.status_code,
            )


_VERTEX_403_STATUS_CODE_PATTERN: Final = re.compile(r"(?<![0-9A-Za-z])403(?![0-9A-Za-z])")


def _map_vertex_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    status_code: Final[object] = getattr(original_exception, "status_code", None)
    body_code: Final[int | None] = _get_body_error_code(error_str)
    if "Vertex AI API has not been used in project" in error_str or "Unable to find your project" in error_str:
        raise BadRequestError(
            message=f"litellm.BadRequestError: {custom_llm_provider}Exception - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            response=httpx.Response(
                status_code=400,
                request=httpx.Request(
                    method="POST",
                    url=" https://cloud.google.com/vertex-ai/",
                ),
            ),
            litellm_debug_info=extra_information,
        )
    if "400 Request payload size exceeds" in error_str:
        raise ContextWindowExceededError(
            message=f"{custom_llm_provider.capitalize()}Exception - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
        )
    elif ExceptionCheckers.is_error_str_context_window_exceeded(error_str):
        raise ContextWindowExceededError(
            message=f"ContextWindowExceededError: {custom_llm_provider.capitalize()}Exception - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            litellm_debug_info=extra_information,
        )
    elif "None Unknown Error." in error_str or "Content has no parts." in error_str:
        raise litellm.InternalServerError(
            message=f"litellm.InternalServerError: {custom_llm_provider}Exception - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            response=httpx.Response(
                status_code=500,
                content=str(original_exception),
                request=httpx.Request(method="completion", url="https://github.com/BerriAI/litellm"),
            ),
            litellm_debug_info=extra_information,
        )
    elif "API key not valid." in error_str:
        raise AuthenticationError(
            message=f"{custom_llm_provider.capitalize()}Exception - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            litellm_debug_info=extra_information,
        )
    elif (
        (not isinstance(status_code, int) or status_code in (403, 500))
        and body_code in (None, 403)
        and _VERTEX_403_STATUS_CODE_PATTERN.search(error_str)
    ):
        raise BadRequestError(
            message=f"{custom_llm_provider.capitalize()}Exception BadRequestError - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            response=httpx.Response(
                status_code=403,
                request=httpx.Request(
                    method="POST",
                    url=" https://cloud.google.com/vertex-ai/",
                ),
            ),
            litellm_debug_info=extra_information,
        )
    elif (
        "The response was blocked." in error_str
        or "Output blocked by content filtering policy" in error_str  # anthropic on vertex ai
    ):
        raise ContentPolicyViolationError(
            message=f"{custom_llm_provider.capitalize()}Exception ContentPolicyViolationError - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            litellm_debug_info=extra_information,
            response=httpx.Response(
                status_code=400,
                request=httpx.Request(
                    method="POST",
                    url=" https://cloud.google.com/vertex-ai/",
                ),
            ),
        )
    elif (
        getattr(original_exception, "status_code", None) != 429
        and not _structured_validation_signal(
            error_str=error_str,
            response=getattr(original_exception, "response", None),
            error_body=getattr(original_exception, "body", None),
        )
        and (
            "429 Quota exceeded" in error_str
            or "Quota exceeded for" in error_str
            or "Resource exhausted" in error_str
            or "IndexError: list index out of range" in error_str
            or "429 Unable to submit request because the service is temporarily out of capacity." in error_str
            or ExceptionCheckers.is_error_str_rate_limit(
                error_str,
                status_code=getattr(original_exception, "status_code", None),
                response=getattr(original_exception, "response", None),
                error_body=getattr(original_exception, "body", None),
            )
        )
    ):
        raise RateLimitError(
            message=f"litellm.RateLimitError: {custom_llm_provider}Exception - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            litellm_debug_info=extra_information,
            response=httpx.Response(
                status_code=429,
                request=httpx.Request(
                    method="POST",
                    url=" https://cloud.google.com/vertex-ai/",
                ),
            ),
        )
    elif (
        isinstance(getattr(original_exception, "status_code", None), int)
        and 500 <= original_exception.status_code < 600
        and body_code == 429
    ):
        # upstream gateway wraps a 429 inside a 5xx envelope
        # e.g. HTTP 500/503 with {"error":{"code":429,...}}.
        # Scoped to 5xx so HTTP 400/401 with body code:429
        # still maps to BadRequestError / AuthenticationError.
        raise RateLimitError(
            message=f"litellm.RateLimitError: {custom_llm_provider}Exception - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            litellm_debug_info=extra_information,
            response=httpx.Response(
                status_code=429,
                request=httpx.Request(
                    method="POST",
                    url=" https://cloud.google.com/vertex-ai/",
                ),
            ),
        )
    elif "500 Internal Server Error" in error_str or "The model is overloaded." in error_str:
        raise litellm.InternalServerError(
            message=f"litellm.InternalServerError: {custom_llm_provider}Exception - {error_str}",
            model=model,
            llm_provider=custom_llm_provider,
            litellm_debug_info=extra_information,
        )
    if hasattr(original_exception, "status_code"):
        if original_exception.status_code == 400:
            raise BadRequestError(
                message=f"{custom_llm_provider.capitalize()}Exception BadRequestError - {error_str}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                response=httpx.Response(
                    status_code=400,
                    request=httpx.Request(
                        method="POST",
                        url="https://cloud.google.com/vertex-ai/",
                    ),
                ),
            )
        if original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"{custom_llm_provider.capitalize()}Exception - {error_str}",
                llm_provider=custom_llm_provider,
                model=model,
            )
        if original_exception.status_code == 403:
            raise PermissionDeniedError(
                message=f"{custom_llm_provider.capitalize()}Exception - {error_str}",
                llm_provider=custom_llm_provider,
                model=model,
                response=httpx.Response(
                    status_code=403,
                    request=httpx.Request(
                        method="POST",
                        url="https://cloud.google.com/vertex-ai/",
                    ),
                ),
            )
        if original_exception.status_code == 404:
            raise NotFoundError(
                message=f"{custom_llm_provider.capitalize()}Exception - {error_str}",
                llm_provider=custom_llm_provider,
                model=model,
            )
        if original_exception.status_code == 408:
            raise Timeout(
                message=f"{custom_llm_provider.capitalize()}Exception - {error_str}",
                llm_provider=custom_llm_provider,
                model=model,
            )

        if original_exception.status_code == 429:
            raise RateLimitError(
                message=f"litellm.RateLimitError: {custom_llm_provider.capitalize()}Exception - {error_str}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                response=httpx.Response(
                    status_code=429,
                    request=httpx.Request(
                        method="POST",
                        url=" https://cloud.google.com/vertex-ai/",
                    ),
                ),
            )
        if original_exception.status_code == 500:
            raise litellm.InternalServerError(
                message=f"{custom_llm_provider.capitalize()}Exception InternalServerError - {error_str}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                response=httpx.Response(
                    status_code=500,
                    content=str(original_exception),
                    request=httpx.Request(method="completion", url="https://github.com/BerriAI/litellm"),
                ),
            )
        if original_exception.status_code == 502:
            raise APIConnectionError(
                message=f"{custom_llm_provider.capitalize()}Exception - {error_str}",
                llm_provider=custom_llm_provider,
                model=model,
            )
        if original_exception.status_code == 503:
            raise ServiceUnavailableError(
                message=f"{custom_llm_provider.capitalize()}Exception - {error_str}",
                llm_provider=custom_llm_provider,
                model=model,
            )


def _map_cloudflare_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if "Authentication error" in error_str:
        raise AuthenticationError(
            message=f"Cloudflare Exception - {original_exception.message}",
            llm_provider="cloudflare",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    if "must have required property" in error_str:
        raise BadRequestError(
            message=f"Cloudflare Exception - {original_exception.message}",
            llm_provider="cloudflare",
            model=model,
            response=getattr(original_exception, "response", None),
        )


def _map_cohere_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if "invalid api token" in error_str or "No API key provided." in error_str:
        raise AuthenticationError(
            message=f"CohereException - {original_exception.message}",
            llm_provider="cohere",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "invalid type: parameter" in error_str:
        raise BadRequestError(
            message=f"CohereException - {original_exception.message}",
            llm_provider="cohere",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "too many tokens" in error_str:
        raise ContextWindowExceededError(
            message=f"CohereException - {original_exception.message}",
            model=model,
            llm_provider="cohere",
            response=getattr(original_exception, "response", None),
        )
    elif "internal server error" in error_str.lower():
        raise InternalServerError(
            message=f"CohereException - {error_str}",
            model=model,
            llm_provider="cohere",
            response=getattr(original_exception, "response", None),
        )
    elif hasattr(original_exception, "status_code"):
        if original_exception.status_code == 400 or original_exception.status_code == 498:
            raise BadRequestError(
                message=f"CohereException - {original_exception.message}",
                llm_provider="cohere",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"CohereException - {original_exception.message}",
                llm_provider="cohere",
                model=model,
            )
        elif original_exception.status_code == 500:
            raise InternalServerError(
                message=f"CohereException - {original_exception.message}",
                llm_provider="cohere",
                model=model,
                response=getattr(original_exception, "response", None),
            )
    elif (
        "CohereConnectionError" in exception_type
    ):  # cohere seems to fire these errors when we load test it (1k+ messages / min)
        raise RateLimitError(
            message=f"CohereException - {original_exception.message}",
            llm_provider="cohere",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "invalid type:" in error_str:
        raise BadRequestError(
            message=f"CohereException - {original_exception.message}",
            llm_provider="cohere",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "Unexpected server error" in error_str:
        raise InternalServerError(
            message=f"CohereException - {original_exception.message}",
            llm_provider="cohere",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    else:
        if hasattr(original_exception, "status_code"):
            raise APIError(
                status_code=original_exception.status_code,
                message=f"CohereException - {original_exception.message}",
                llm_provider="cohere",
                model=model,
                request=getattr(original_exception, "request", None),
            )
        raise cast(Exception, original_exception)


def _map_huggingface_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if "length limit exceeded" in error_str:
        raise ContextWindowExceededError(
            message=error_str,
            model=model,
            llm_provider="huggingface",
            response=getattr(original_exception, "response", None),
        )
    elif "A valid user token is required" in error_str:
        raise BadRequestError(
            message=error_str,
            llm_provider="huggingface",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "Rate limit reached" in error_str:
        raise RateLimitError(
            message=error_str,
            llm_provider="huggingface",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    if hasattr(original_exception, "status_code"):
        if original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"HuggingfaceException - {original_exception.message}",
                llm_provider="huggingface",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 400:
            raise BadRequestError(
                message=f"HuggingfaceException - {original_exception.message}",
                model=model,
                llm_provider="huggingface",
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"HuggingfaceException - {original_exception.message}",
                model=model,
                llm_provider="huggingface",
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"HuggingfaceException - {original_exception.message}",
                llm_provider="huggingface",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 503:
            raise ServiceUnavailableError(
                message=f"HuggingfaceException - {original_exception.message}",
                llm_provider="huggingface",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        else:
            raise APIError(
                status_code=original_exception.status_code,
                message=f"HuggingfaceException - {original_exception.message}",
                llm_provider="huggingface",
                model=model,
                request=getattr(original_exception, "request", None),
            )


def _map_ai21_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if hasattr(original_exception, "message"):
        if "Prompt has too many tokens" in original_exception.message:
            raise ContextWindowExceededError(
                message=f"AI21Exception - {original_exception.message}",
                model=model,
                llm_provider="ai21",
                response=getattr(original_exception, "response", None),
            )
        if "Bad or missing API token." in original_exception.message:
            raise BadRequestError(
                message=f"AI21Exception - {original_exception.message}",
                model=model,
                llm_provider="ai21",
                response=getattr(original_exception, "response", None),
            )
    if hasattr(original_exception, "status_code"):
        if original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"AI21Exception - {original_exception.message}",
                llm_provider="ai21",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"AI21Exception - {original_exception.message}",
                model=model,
                llm_provider="ai21",
            )
        if original_exception.status_code == 422:
            raise BadRequestError(
                message=f"AI21Exception - {original_exception.message}",
                model=model,
                llm_provider="ai21",
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"AI21Exception - {original_exception.message}",
                llm_provider="ai21",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        else:
            raise APIError(
                status_code=original_exception.status_code,
                message=f"AI21Exception - {original_exception.message}",
                llm_provider="ai21",
                model=model,
                request=getattr(original_exception, "request", None),
            )


def _map_nlp_cloud_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if "detail" in error_str:
        if "Input text length should not exceed" in error_str:
            raise ContextWindowExceededError(
                message=f"NLPCloudException - {error_str}",
                model=model,
                llm_provider="nlp_cloud",
                response=getattr(original_exception, "response", None),
            )
        elif "value is not a valid" in error_str:
            raise BadRequestError(
                message=f"NLPCloudException - {error_str}",
                model=model,
                llm_provider="nlp_cloud",
                response=getattr(original_exception, "response", None),
            )
        else:
            raise APIError(
                status_code=500,
                message=f"NLPCloudException - {error_str}",
                model=model,
                llm_provider="nlp_cloud",
                request=getattr(original_exception, "request", None),
            )
    if hasattr(original_exception, "status_code"):  # https://docs.nlpcloud.com/?shell#errors
        if (
            original_exception.status_code == 400
            or original_exception.status_code == 406
            or original_exception.status_code == 413
            or original_exception.status_code == 422
        ):
            raise BadRequestError(
                message=f"NLPCloudException - {original_exception.message}",
                llm_provider="nlp_cloud",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 401 or original_exception.status_code == 403:
            raise AuthenticationError(
                message=f"NLPCloudException - {original_exception.message}",
                llm_provider="nlp_cloud",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 522 or original_exception.status_code == 524:
            raise Timeout(
                message=f"NLPCloudException - {original_exception.message}",
                model=model,
                llm_provider="nlp_cloud",
            )
        elif original_exception.status_code == 429 or original_exception.status_code == 402:
            raise RateLimitError(
                message=f"NLPCloudException - {original_exception.message}",
                llm_provider="nlp_cloud",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 500 or original_exception.status_code == 503:
            raise APIError(
                status_code=original_exception.status_code,
                message=f"NLPCloudException - {original_exception.message}",
                llm_provider="nlp_cloud",
                model=model,
                request=getattr(original_exception, "request", None),
            )
        elif original_exception.status_code == 504 or original_exception.status_code == 520:
            raise ServiceUnavailableError(
                message=f"NLPCloudException - {original_exception.message}",
                model=model,
                llm_provider="nlp_cloud",
                response=getattr(original_exception, "response", None),
            )
        else:
            raise APIError(
                status_code=original_exception.status_code,
                message=f"NLPCloudException - {original_exception.message}",
                llm_provider="nlp_cloud",
                model=model,
                request=getattr(original_exception, "request", None),
            )


def _map_together_ai_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    try:
        error_response = _DECODED_ERROR_BODY.validate_python(json.loads(error_str))
    except Exception:
        error_response = {"error": error_str}
    if json_contains(error_response, "error") and json_contains(
        subscript(error_response, "error"), "`inputs` tokens + `max_new_tokens` must be <="
    ):
        raise ContextWindowExceededError(
            message=f"TogetherAIException - {subscript(error_response, 'error')}",
            model=model,
            llm_provider="together_ai",
            response=getattr(original_exception, "response", None),
        )
    elif json_contains(error_response, "error") and json_contains(
        subscript(error_response, "error"), "invalid private key"
    ):
        raise AuthenticationError(
            message=f"TogetherAIException - {subscript(error_response, 'error')}",
            llm_provider="together_ai",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif json_contains(error_response, "error") and json_contains(
        subscript(error_response, "error"), "INVALID_ARGUMENT"
    ):
        raise BadRequestError(
            message=f"TogetherAIException - {subscript(error_response, 'error')}",
            model=model,
            llm_provider="together_ai",
            response=getattr(original_exception, "response", None),
        )
    elif "A timeout occurred" in error_str:
        raise Timeout(
            message=f"TogetherAIException - {error_str}",
            model=model,
            llm_provider="together_ai",
        )
    elif getattr(original_exception, "status_code", None) != 429 and ExceptionCheckers.is_error_str_rate_limit(
        error_str,
        status_code=getattr(original_exception, "status_code", None),
        response=getattr(original_exception, "response", None),
        error_body=getattr(original_exception, "body", None),
    ):
        raise RateLimitError(
            message=f"TogetherAIException - {error_str}",
            model=model,
            llm_provider="together_ai",
            response=getattr(original_exception, "response", None),
            litellm_debug_info=extra_information,
        )
    elif (
        json_contains(error_response, "error")
        and json_contains(subscript(error_response, "error"), "API key doesn't match expected format.")
        or json_contains(error_response, "error_type")
        and subscript(error_response, "error_type") == "validation"
    ):
        raise BadRequestError(
            message=f"TogetherAIException - {subscript(error_response, 'error')}",
            model=model,
            llm_provider="together_ai",
            response=getattr(original_exception, "response", None),
        )
    if hasattr(original_exception, "status_code"):
        if original_exception.status_code == 408:
            raise Timeout(
                message=f"TogetherAIException - {original_exception.message}",
                model=model,
                llm_provider="together_ai",
            )
        elif original_exception.status_code == 422:
            raise BadRequestError(
                message=f"TogetherAIException - {subscript(error_response, 'error')}",
                model=model,
                llm_provider="together_ai",
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"TogetherAIException - {original_exception.message}",
                llm_provider="together_ai",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 524:
            raise Timeout(
                message=f"TogetherAIException - {original_exception.message}",
                llm_provider="together_ai",
                model=model,
            )
    else:
        raise APIError(
            status_code=original_exception.status_code,
            message=f"TogetherAIException - {original_exception.message}",
            llm_provider="together_ai",
            model=model,
            request=getattr(original_exception, "request", None),
        )


def _map_aleph_alpha_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if "This is longer than the model's maximum context length" in error_str:
        raise ContextWindowExceededError(
            message=f"AlephAlphaException - {original_exception.message}",
            llm_provider="aleph_alpha",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "InvalidToken" in error_str or "No token provided" in error_str:
        raise BadRequestError(
            message=f"AlephAlphaException - {original_exception.message}",
            llm_provider="aleph_alpha",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif hasattr(original_exception, "status_code"):
        verbose_logger.debug("status code: %s", original_exception.status_code)
        if original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"AlephAlphaException - {original_exception.message}",
                llm_provider="aleph_alpha",
                model=model,
            )
        elif original_exception.status_code == 400:
            raise BadRequestError(
                message=f"AlephAlphaException - {original_exception.message}",
                llm_provider="aleph_alpha",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"AlephAlphaException - {original_exception.message}",
                llm_provider="aleph_alpha",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        elif original_exception.status_code == 500:
            raise ServiceUnavailableError(
                message=f"AlephAlphaException - {original_exception.message}",
                llm_provider="aleph_alpha",
                model=model,
                response=getattr(original_exception, "response", None),
            )
        raise cast(Exception, original_exception)
    raise cast(Exception, original_exception)


def _map_ollama_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if isinstance(original_exception, dict):
        error_str = original_exception.get("error", "")
    else:
        error_str = str(original_exception)
    if "no such file or directory" in error_str:
        raise BadRequestError(
            message=f"OllamaException: Invalid Model/Model not loaded - {original_exception}",
            model=model,
            llm_provider="ollama",
            response=getattr(original_exception, "response", None),
        )
    elif "Failed to establish a new connection" in error_str:
        raise ServiceUnavailableError(
            message=f"OllamaException: {original_exception}",
            llm_provider="ollama",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "Invalid response object from API" in error_str:
        raise BadRequestError(
            message=f"OllamaException: {original_exception}",
            llm_provider="ollama",
            model=model,
            response=getattr(original_exception, "response", None),
        )
    elif "Read timed out" in error_str:
        raise Timeout(
            message=f"OllamaException: {original_exception}",
            llm_provider="ollama",
            model=model,
        )


def _map_vllm_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    if hasattr(original_exception, "status_code"):
        if original_exception.status_code == 0:
            raise APIConnectionError(
                message=f"VLLMException - {original_exception.message}",
                llm_provider="vllm",
                model=model,
                request=getattr(original_exception, "request", None),
            )


_AZURE_CONTENT_POLICY_ERROR_CODES: Final = frozenset({"content_policy_violation", "content_filter"})
_AZURE_CONTENT_POLICY_INNER_ERROR_CODES: Final = frozenset({"ResponsibleAIPolicyViolation", "ContentFiltered"})


def _json_object(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None


def _azure_error_code(body: object) -> str | None:
    """
    Azure's error code, with every content filter code reported as "content_policy_violation".

    `body` is either the provider's whole JSON body or its "error" object, depending on the HTTP client.
    """
    fields: Final = _json_object(body)
    if fields is None:
        return None
    error: Final = _json_object(fields.get("error")) or fields
    code: Final = error.get("code")
    inner: Final = _json_object(error.get("inner_error")) or _json_object(error.get("innererror")) or {}
    inner_code: Final = inner.get("code")
    if isinstance(inner_code, str) and inner_code in _AZURE_CONTENT_POLICY_INNER_ERROR_CODES:
        return "content_policy_violation"
    if not isinstance(code, str):
        return None
    return "content_policy_violation" if code in _AZURE_CONTENT_POLICY_ERROR_CODES else code


def _map_azure_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
    request_kwargs: Mapping[str, object],
) -> None:
    response: Final = _without_credentials(getattr(original_exception, "response", None))
    message = get_error_message(error_obj=original_exception)
    if message is None:
        if hasattr(original_exception, "message"):
            message = original_exception.message
        else:
            message = str(original_exception)

    azure_error_code: Final = _azure_error_code(getattr(original_exception, "body", None))

    if "Internal server error" in error_str:
        raise litellm.InternalServerError(
            message=f"AzureException Internal server error - {message}",
            llm_provider="azure",
            model=model,
            litellm_debug_info=extra_information,
            response=response,
        )
    elif "DeploymentNotFound" in error_str:
        raise NotFoundError(
            message=f"AzureException NotFoundError - {message}",
            llm_provider="azure",
            model=model,
            litellm_debug_info=extra_information,
            response=response,
        )
    elif azure_error_code == "content_policy_violation" or ExceptionCheckers.is_azure_content_policy_violation_error(
        error_str
    ):
        from litellm.llms.azure.exception_mapping import (
            AzureOpenAIExceptionMapping,
        )

        raise AzureOpenAIExceptionMapping.create_content_policy_violation_error(
            message=message,
            model=model,
            extra_information=extra_information,
            original_exception=original_exception,
            response=response,
        )
    elif azure_error_code == "invalid_encrypted_content" or "could not be verified" in error_str:
        helpful_message: Final = (
            f"AzureException - {message}\n\n"
            "This error occurs when load balancing Responses API across deployments with different API keys.\n"
            "   Encrypted content is tied to the organization that created it and cannot be decrypted by other organizations.\n\n"
            "   Solution: Enable 'encrypted_content_affinity' to route follow-up requests to the correct deployment:\n\n"
            "   router_settings:\n"
            "     enable_pre_call_checks: true\n"
            "     optional_pre_call_checks:\n"
            "       - encrypted_content_affinity\n\n"
            "   Learn more: https://docs.litellm.ai/docs/response_api#encrypted-content-affinity-multi-region-load-balancing"
        )
        raise BadRequestError(
            message=helpful_message,
            llm_provider="azure",
            model=model,
            litellm_debug_info=extra_information,
            response=response,
            body=getattr(original_exception, "body", None),
        )
    elif getattr(original_exception, "status_code", None) in (None, 400) and (
        azure_error_code == "context_length_exceeded"
        or ExceptionCheckers.is_error_str_context_window_exceeded(error_str)
    ):
        raise ContextWindowExceededError(
            message=f"AzureException ContextWindowExceededError - {message}",
            llm_provider="azure",
            model=model,
            litellm_debug_info=extra_information,
            response=response,
            body=getattr(original_exception, "body", None),
        )
    elif getattr(original_exception, "status_code", None) != 429 and ExceptionCheckers.is_error_str_rate_limit(
        error_str,
        status_code=getattr(original_exception, "status_code", None),
        response=getattr(original_exception, "response", None),
        error_body=getattr(original_exception, "body", None),
    ):
        raise RateLimitError(
            message=f"AzureException RateLimitError - {message}",
            llm_provider="azure",
            model=model,
            litellm_debug_info=extra_information,
            response=getattr(original_exception, "response", None),
        )
    elif "invalid_request_error" in error_str and getattr(original_exception, "status_code", None) in (None, 400):
        raise BadRequestError(
            message=f"AzureException BadRequestError - {message}",
            llm_provider="azure",
            model=model,
            litellm_debug_info=extra_information,
            response=response,
            body=getattr(original_exception, "body", None),
        )
    elif "The api_key client option must be set either by passing api_key to the client or by setting" in error_str:
        raise AuthenticationError(
            message=f"{exception_provider} AuthenticationError - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            litellm_debug_info=extra_information,
            response=response,
        )
    elif "Connection error" in error_str:
        raise APIConnectionError(
            message=f"{exception_provider} APIConnectionError - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            litellm_debug_info=extra_information,
        )
    elif _image_moderation_blocked(original_exception, response, custom_llm_provider, request_kwargs):
        raise ContentPolicyViolationError(
            message=f"AzureException - {message}",
            llm_provider="azure",
            model=model,
            litellm_debug_info=extra_information,
            response=response,
            body=getattr(original_exception, "body", None),
        )
    elif hasattr(original_exception, "status_code"):
        if original_exception.status_code == 400:
            raise BadRequestError(
                message=f"AzureException - {message}",
                llm_provider="azure",
                model=model,
                litellm_debug_info=extra_information,
                response=response,
                body=getattr(original_exception, "body", None),
            )
        elif original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"AzureException AuthenticationError - {message}",
                llm_provider="azure",
                model=model,
                litellm_debug_info=extra_information,
                response=response,
            )
        elif original_exception.status_code == 404:
            raise NotFoundError(
                message=f"AzureException NotFoundError - {message}",
                llm_provider="azure",
                model=model,
                litellm_debug_info=extra_information,
                response=response,
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"AzureException Timeout - {message}",
                model=model,
                litellm_debug_info=extra_information,
                llm_provider="azure",
                response=_upstream_reply(response, original_exception.status_code),
            )
        elif original_exception.status_code == 422:
            raise BadRequestError(
                message=f"AzureException BadRequestError - {message}",
                model=model,
                llm_provider="azure",
                litellm_debug_info=extra_information,
                response=response,
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"AzureException RateLimitError - {message}",
                model=model,
                llm_provider="azure",
                litellm_debug_info=extra_information,
                response=response,
                body=getattr(original_exception, "body", None),
            )
        elif original_exception.status_code == 502:
            raise BadGatewayError(
                message=f"AzureException BadGatewayError - {message}",
                model=model,
                llm_provider="azure",
                litellm_debug_info=extra_information,
                response=response,
            )
        elif original_exception.status_code == 503:
            raise ServiceUnavailableError(
                message=f"AzureException ServiceUnavailableError - {message}",
                model=model,
                llm_provider="azure",
                litellm_debug_info=extra_information,
                response=response,
            )
        elif original_exception.status_code == 504:  # gateway timeout error
            raise Timeout(
                message=f"AzureException Timeout - {message}",
                model=model,
                litellm_debug_info=extra_information,
                llm_provider="azure",
                exception_status_code=original_exception.status_code,
                response=_upstream_reply(response, original_exception.status_code),
            )
        else:
            raise APIError(
                status_code=original_exception.status_code,
                message=f"AzureException APIError - {message}",
                llm_provider="azure",
                litellm_debug_info=extra_information,
                model=model,
                request=httpx.Request(method="POST", url="https://openai.com/"),
                response=_upstream_reply(response, original_exception.status_code),
            )
    else:
        # if no status code then it is an APIConnectionError: https://github.com/openai/openai-python#handling-errors
        raise APIConnectionError(
            message=f"{exception_provider} APIConnectionError - {message or type(original_exception).__name__}",
            llm_provider="azure",
            model=model,
            litellm_debug_info=extra_information,
            request=httpx.Request(method="POST", url="https://openai.com/"),
        )


def _openai_style_error_message_and_body(
    original_exception: _ProviderHTTPException, error_str: str
) -> tuple[str, dict[str, object] | None]:  # mutable-ok: litellm exceptions take the error body as a dict
    relayed_error: Final = _relayed_openai_error(original_exception)
    if relayed_error is not None:
        return str(relayed_error["message"]), dict(relayed_error)
    carried_body: Final = as_str_mapping(getattr(original_exception, "body", None))
    if carried_body is None:
        return error_str, None
    return get_error_message(error_obj=original_exception) or error_str, dict(carried_body)


def _openrouter_upstream_reason(raw: object) -> str | None:
    match raw:
        case None | "":
            return None
        case str():
            upstream_error: Final = _decoded_openai_error(raw)
            return raw if upstream_error is None else str(upstream_error.get("message"))
        case _:
            return safe_dumps(redact_internal_details_from_client_value(raw))


def _openrouter_error_message(provider_message: str, body: Mapping[str, object] | None) -> str:
    metadata: Final = as_str_mapping(body.get("metadata")) if body is not None else None
    upstream_reason: Final = _openrouter_upstream_reason(metadata.get("raw") if metadata is not None else None)
    if upstream_reason is None or upstream_reason == provider_message:
        return provider_message
    return f"{provider_message} - {upstream_reason}"


def _map_openrouter_exception(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_type: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    received_status: Final = hasattr(original_exception, "status_code") and not getattr(
        original_exception, "status_code_is_synthesized", False
    )
    provider_message, provider_body = _openai_style_error_message_and_body(original_exception, error_str)
    message: Final = redact_secrets(_openrouter_error_message(provider_message, provider_body))
    body: Final = None if provider_body is None else {**provider_body, "message": message}
    if received_status:
        if original_exception.status_code == 400:
            raise BadRequestError(
                message=f"{exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 401:
            raise AuthenticationError(
                message=f"AuthenticationError: {exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 404:
            raise NotFoundError(
                message=f"NotFoundError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 408:
            raise Timeout(
                message=f"Timeout Error: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 422:
            raise BadRequestError(
                message=f"BadRequestError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 429:
            raise RateLimitError(
                message=f"RateLimitError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
                body=body,
            )
        elif original_exception.status_code == 503:
            raise ServiceUnavailableError(
                message=f"ServiceUnavailableError: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
                litellm_debug_info=extra_information,
            )
        elif original_exception.status_code == 504:  # gateway timeout error
            raise Timeout(
                message=f"Timeout Error: {exception_provider} - {message}",
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                exception_status_code=original_exception.status_code,
            )
        else:
            raise APIError(
                status_code=original_exception.status_code,
                message=f"APIError: {exception_provider} - {message}",
                llm_provider=custom_llm_provider,
                model=model,
                request=getattr(original_exception, "request", None),
                litellm_debug_info=extra_information,
                body=body,
            )
    else:
        # if no status code then it is an APIConnectionError: https://github.com/openai/openai-python#handling-errors
        raise APIConnectionError(
            message=f"APIConnectionError: {exception_provider} - {message}",
            llm_provider=custom_llm_provider,
            model=model,
            litellm_debug_info=extra_information,
            request=httpx.Request(method="POST", url="https://api.openai.com/v1/"),
        )


def _response_or_stub(original_exception: _ProviderHTTPException, status_code: int) -> httpx.Response:
    response: Final = original_exception.response if hasattr(original_exception, "response") else None
    if response is not None:
        return response
    return httpx.Response(
        status_code=status_code, request=httpx.Request(method="POST", url="https://docs.litellm.ai/docs")
    )


def _map_exception_by_status(
    *,
    model: str,
    original_exception: _ProviderHTTPException,
    custom_llm_provider: str,
    error_str: str,
    exception_provider: str,
    extra_information: str,
) -> None:
    status_code: Final = original_exception.status_code if hasattr(original_exception, "status_code") else None
    if not isinstance(status_code, int) or status_code < 400:
        return
    if getattr(original_exception, "status_code_is_synthesized", False):
        return
    message: Final = f"{exception_provider} - {error_str}"
    response: Final = original_exception.response if hasattr(original_exception, "response") else None
    match status_code:
        case 401:
            raise AuthenticationError(
                message=message,
                llm_provider=custom_llm_provider,
                model=model,
                response=response,
                litellm_debug_info=extra_information,
            )
        case 403:
            raise PermissionDeniedError(
                message=message,
                llm_provider=custom_llm_provider,
                model=model,
                response=_response_or_stub(original_exception, status_code=status_code),
                litellm_debug_info=extra_information,
            )
        case 404:
            raise NotFoundError(
                message=message,
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
            )
        case 408:
            raise Timeout(
                message=message,
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
            )
        case 429:
            raise RateLimitError(
                message=message,
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
            )
        case 500:
            raise InternalServerError(
                message=message,
                llm_provider=custom_llm_provider,
                model=model,
                response=response,
                litellm_debug_info=extra_information,
            )
        case 502:
            raise BadGatewayError(
                message=message,
                llm_provider=custom_llm_provider,
                model=model,
                response=response,
                litellm_debug_info=extra_information,
            )
        case 503:
            raise ServiceUnavailableError(
                message=message,
                llm_provider=custom_llm_provider,
                model=model,
                response=response,
                litellm_debug_info=extra_information,
            )
        case 504:
            raise Timeout(
                message=message,
                model=model,
                llm_provider=custom_llm_provider,
                litellm_debug_info=extra_information,
                exception_status_code=status_code,
            )
        case 402:
            raise PaymentRequiredError(
                message=message,
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
            )
        case _ if status_code < 500:
            raise BadRequestError(
                message=message,
                model=model,
                llm_provider=custom_llm_provider,
                response=response,
                litellm_debug_info=extra_information,
            )
        case _:
            raise APIError(
                status_code=status_code,
                message=message,
                llm_provider=custom_llm_provider,
                model=model,
                request=original_exception.request if hasattr(original_exception, "request") else None,
                litellm_debug_info=extra_information,
            )


_NO_LITELLM_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})
_URL_SCHEME: Final = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_HOST_WITH_OPTIONAL_PORT: Final = re.compile(
    r"(?:(?:[A-Za-z0-9-]+\.)+[A-Za-z0-9-]+|localhost|\[[0-9A-Fa-f:.]+\])(?::\d+)?"
)


def _router_metadata(params: Mapping[str, object]) -> Mapping[str, object]:
    metadata: Final = as_str_mapping(params.get("metadata")) or _NO_LITELLM_PARAMS
    litellm_metadata: Final = as_str_mapping(params.get("litellm_metadata")) or _NO_LITELLM_PARAMS
    return MappingProxyType({**metadata, **litellm_metadata})


def _deployment_api_base(metadata: Mapping[str, object]) -> str | None:
    api_base: Final = metadata.get("api_base")
    return api_base if isinstance(api_base, str) and api_base else None


def with_deployment_api_base(litellm_params: object) -> Mapping[str, object]:
    params: Final = as_str_mapping(litellm_params) or _NO_LITELLM_PARAMS
    deployment_api_base: Final = _deployment_api_base(_router_metadata(params))
    if deployment_api_base is None:
        return params
    return MappingProxyType({**params, "api_base": deployment_api_base})


_DEBUG_INFO_ATTRIBUTE: Final = "litellm_debug_info"
_DEBUG_INFO_CALL_ID_ATTRIBUTE: Final = "_litellm_debug_info_call_id"
_RAISED_BY_SEVERAL_CALLS: Final = object()


@dataclass(frozen=True, slots=True)
class _RequestDebugInfo:
    with_prompt: str
    without_prompt: str
    call_id: str


_NO_REQUEST_DEBUG_INFO: Final = _RequestDebugInfo(with_prompt="", without_prompt="", call_id="")


def _request_debug_info(model: object, extra_kwargs: object, completion_kwargs: object) -> _RequestDebugInfo:
    params: Final = as_str_mapping(extra_kwargs) or _NO_LITELLM_PARAMS
    try:
        metadata: Final = _router_metadata(params)
        api_base: Final = litellm.get_api_base(model=model, optional_params=params) or _deployment_api_base(metadata)
        messages: Final = litellm.get_first_chars_messages(
            kwargs=as_str_mapping(completion_kwargs) or _NO_LITELLM_PARAMS
        )
        shown_api_base: Final = _api_base_without_credentials(api_base) if api_base else ""
        head: Final = f"\nModel: {model}" + (f"\nAPI Base: `{shown_api_base}`" if shown_api_base else "")
        prompt: Final = (
            f"\nMessages: `{messages}`" if messages and litellm.redact_messages_in_exceptions is False else ""
        )
        labelled_values: Final = (
            ("model_group", metadata.get("model_group")),
            ("deployment", metadata.get("deployment")),
            ("vertex_project", params.get("vertex_project")),
            ("vertex_location", params.get("vertex_location")),
        )
        tail: Final = "".join(f"\n{label}: `{value}`\n" for label, value in labelled_values if value is not None)
        call_id: Final = params.get("litellm_call_id")
        return _RequestDebugInfo(
            with_prompt=add_key_name_and_team_to_alert(request_info=head + prompt + tail, metadata=metadata),
            without_prompt=add_key_name_and_team_to_alert(request_info=head + tail, metadata=metadata),
            call_id=call_id if isinstance(call_id, str) else "",
        )
    except Exception:
        return _NO_REQUEST_DEBUG_INFO


def _attach_debug_info(exception: Exception, request_debug_info: _RequestDebugInfo) -> None:
    attached_call_id: Final = getattr(exception, _DEBUG_INFO_CALL_ID_ATTRIBUTE, None)
    if attached_call_id is _RAISED_BY_SEVERAL_CALLS:
        return
    if (
        isinstance(attached_call_id, str)
        and attached_call_id
        and request_debug_info.call_id
        and attached_call_id != request_debug_info.call_id
    ):
        setattr(exception, _DEBUG_INFO_ATTRIBUTE, None)
        setattr(exception, _DEBUG_INFO_CALL_ID_ATTRIBUTE, _RAISED_BY_SEVERAL_CALLS)
        return
    if request_debug_info.without_prompt and getattr(exception, _DEBUG_INFO_ATTRIBUTE, None) is None:
        setattr(exception, _DEBUG_INFO_ATTRIBUTE, request_debug_info.without_prompt)
        setattr(exception, _DEBUG_INFO_CALL_ID_ATTRIBUTE, request_debug_info.call_id)


def mapped_stream_exception(
    original_exception: Exception, model: str, custom_llm_provider: str, litellm_params: object
) -> Exception:
    try:
        return exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=original_exception,
            completion_kwargs={},
            extra_kwargs=with_deployment_api_base(litellm_params),
        )
    except Exception as mapped_exception:
        return mapped_exception


def with_deployment_debug_info(
    error: Exception, model: str, custom_llm_provider: str, litellm_params: object
) -> Exception:
    if not (model or custom_llm_provider):
        return error
    request_debug_info: Final = _request_debug_info(model, with_deployment_api_base(litellm_params), _NO_LITELLM_PARAMS)
    _attach_debug_info(error, request_debug_info)
    return error


def _api_base_without_credentials(api_base: str) -> str:
    scheme, separator, _ = api_base.partition("://")
    scheme_prefix: Final = scheme + separator if separator and _URL_SCHEME.fullmatch(scheme) else ""
    authority_and_rest: Final = api_base[len(scheme_prefix) :]
    authority: Final = re.split(r"[/?#]", authority_and_rest, maxsplit=1)[0]
    after_authority: Final = authority_and_rest[len(authority) :]
    host: Final = authority.rpartition("@")[2]
    if "@" in after_authority and _HOST_WITH_OPTIONAL_PORT.fullmatch(host) is None:
        return ""
    path: Final = re.split(r"[?#]", after_authority, maxsplit=1)[0]
    return f"{scheme_prefix}{host}{path}"


def _is_guardrail_block(original_exception: Exception) -> bool:
    from litellm.integrations.custom_guardrail import is_guardrail_intervention

    return is_guardrail_intervention(original_exception)


def _carry_source_details(source: BaseException, mapped: Exception, custom_llm_provider: str | None) -> None:
    carry_agentic_followup_mark(source=source, mapped=mapped)
    _ = with_provider_reply(mapped, getattr(source, "response", None))
    _carry_provider_error(source=source, mapped=mapped, custom_llm_provider=custom_llm_provider)


PROVIDER_ORIGIN_STATUS_ATTRIBUTE: Final = "litellm_provider_origin_status"


def _attach_provider_origin_status(mapped: BaseException, original_exception: object) -> None:
    """Keeps the HTTP status the provider itself answered with next to the mapped error, whose public
    ``status_code`` may differ (an Anthropic 529 maps to a 500). A status litellm made up is not kept."""
    status: Final = getattr(original_exception, "status_code", None)
    if not isinstance(status, int) or isinstance(status, bool) or not 100 <= status <= 599:
        return
    if getattr(original_exception, "status_code_is_synthesized", False):
        return
    setattr(mapped, PROVIDER_ORIGIN_STATUS_ATTRIBUTE, status)


def provider_origin_status(error: BaseException) -> int | None:
    """The provider's own HTTP status for an error mapped from its response, or None when litellm raised it."""
    status: Final = getattr(error, PROVIDER_ORIGIN_STATUS_ATTRIBUTE, None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


def exception_type(
    model,
    original_exception,
    custom_llm_provider,
    completion_kwargs: object = _NO_LITELLM_PARAMS,
    extra_kwargs: object = _NO_LITELLM_PARAMS,
):
    """Maps an LLM Provider Exception to OpenAI Exception Format"""
    request_debug_info: Final = (
        _request_debug_info(model, extra_kwargs, completion_kwargs)
        if model or custom_llm_provider
        else _NO_REQUEST_DEBUG_INFO
    )
    if isinstance(original_exception, tuple(litellm.LITELLM_EXCEPTION_TYPES)):
        _attach_debug_info(original_exception, request_debug_info)
        return original_exception
    if _is_guardrail_block(original_exception):
        return original_exception
    if isinstance(original_exception, ImportError) and (
        original_exception.name in ("boto3", "botocore") or custom_llm_provider in ("bedrock", "bedrock_mantle")
    ):
        return original_exception
    exception_mapping_worked = False
    exception_provider = custom_llm_provider
    mappable_exception: Final[_ProviderHTTPException] = cast("_ProviderHTTPException", original_exception)
    if litellm.suppress_debug_info is False:
        print()  # noqa: T201
        print(  # noqa: T201
            "\033[1;31mGive Feedback / Get Help: https://github.com/BerriAI/litellm/issues/new\033[0m"
        )
        print(  # noqa: T201
            "LiteLLM.Info: If you need to debug this error, use `litellm.turn_on_debug()'."
        )
        print()  # noqa: T201

    litellm_response_headers: Final = _get_response_headers(original_exception=original_exception)
    extra_information: Final = request_debug_info.with_prompt
    try:
        error_str = (
            redact_secret_string(str(original_exception)) if _ENABLE_SECRET_REDACTION else str(original_exception)
        )
        if model or custom_llm_provider:
            if hasattr(original_exception, "message"):
                error_str = (
                    redact_secret_string(str(mappable_exception.message))
                    if _ENABLE_SECRET_REDACTION
                    else str(mappable_exception.message)
                )
            if isinstance(original_exception, BaseException):
                exception_type = type(original_exception).__name__
            else:
                exception_type = ""

            if isinstance(custom_llm_provider, str) and len(custom_llm_provider) > 0:
                exception_provider = custom_llm_provider[0].upper() + custom_llm_provider[1:] + "Exception"

            ################################################################################
            #################### Start of Provider Exception mapping ####################
            ################################################################################

            # The text of a twice-rejected request echoes the caller, so it must not pick the error class.
            echoes_the_request: Final = isinstance(original_exception, OpenAIRejectedResendError)

            if not echoes_the_request and (
                isinstance(original_exception, httpx.TimeoutException)
                or "Request Timeout Error" in error_str
                or "Request timed out" in error_str
                or "Timed out generating response" in error_str
                or "The read operation timed out" in error_str
            ):
                exception_mapping_worked = True

                raise Timeout(
                    message=f"APITimeoutError - Request timed out. Error_str: {error_str or type(mappable_exception).__name__}",
                    model=model,
                    llm_provider=custom_llm_provider,
                    litellm_debug_info=extra_information,
                    response=_upstream_reply(
                        _without_credentials(_litellm_proxy_response(mappable_exception, custom_llm_provider)), 408
                    ),
                )

            if (
                custom_llm_provider == "litellm_proxy" and not echoes_the_request
            ):  # handle special case where calling litellm proxy + exception str contains error message
                extract_and_raise_litellm_exception(
                    response=_without_credentials(_litellm_proxy_response(mappable_exception, custom_llm_provider)),
                    error_str=error_str,
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    body=getattr(mappable_exception, "body", None),
                )
            if (
                echoes_the_request
                or custom_llm_provider == "openai"
                or custom_llm_provider == "text-completion-openai"
                or custom_llm_provider == "custom_openai"
                or custom_llm_provider in litellm.openai_compatible_providers
                or custom_llm_provider == "mistral"
                or custom_llm_provider == "runwayml"
            ):
                _map_openai_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                    request_kwargs=as_str_mapping(extra_kwargs) or _NO_LITELLM_PARAMS,
                )
            elif custom_llm_provider in ("anthropic", "anthropic_text", "anthropic_google_cloud"):
                _map_anthropic_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "replicate":
                _map_replicate_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider in litellm._openai_like_providers:
                _map_openai_like_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider in ("bedrock", "bedrock_mantle"):
                _map_bedrock_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "sagemaker" or custom_llm_provider == "sagemaker_chat":
                _map_sagemaker_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif (
                custom_llm_provider == LlmProviders.VERTEX_AI
                or custom_llm_provider == LlmProviders.VERTEX_AI_BETA
                or custom_llm_provider == LlmProviders.GEMINI
            ):
                _map_vertex_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "cloudflare":
                _map_cloudflare_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "cohere" or custom_llm_provider == "cohere_chat":  # Cohere
                _map_cohere_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "huggingface":
                _map_huggingface_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "ai21":
                _map_ai21_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "nlp_cloud":
                _map_nlp_cloud_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "together_ai":
                _map_together_ai_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "aleph_alpha":
                _map_aleph_alpha_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "ollama" or custom_llm_provider == "ollama_chat":
                _map_ollama_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "vllm":
                _map_vllm_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
            elif custom_llm_provider == "azure" or custom_llm_provider == "azure_text":
                _map_azure_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                    request_kwargs=as_str_mapping(extra_kwargs) or _NO_LITELLM_PARAMS,
                )
            if custom_llm_provider == "bigmodel":
                raise_bigmodel_business_error(model, f"{exception_provider} - {error_str}", original_exception)  # pyright: ignore[reportUnknownArgumentType]  # exception_type takes untyped parameters
            if custom_llm_provider == "minimax" and (
                safety_error := minimax_safety_error(model, f"{exception_provider} - {error_str}", original_exception)  # pyright: ignore[reportUnknownArgumentType]  # exception_type takes untyped parameters
            ):
                raise safety_error
            if custom_llm_provider == "openrouter":
                _map_openrouter_exception(
                    model=model,
                    original_exception=mappable_exception,
                    custom_llm_provider=custom_llm_provider,
                    error_str=error_str,
                    exception_type=exception_type,
                    exception_provider=exception_provider,
                    extra_information=extra_information,
                )
        if "BadRequestError.__init__() missing 1 required positional argument: 'param'" in str(
            original_exception
        ):  # deal with edge-case invalid request error bug in openai-python sdk
            exception_mapping_worked = True
            raise BadRequestError(
                message=f"{exception_provider} BadRequestError : This can happen due to missing AZURE_API_VERSION: {original_exception}",
                model=model,
                llm_provider=custom_llm_provider,
                response=getattr(original_exception, "response", None),
            )
        else:  # ensure generic errors always return APIConnectionError=
            """
            For unmapped exceptions - raise the exception with traceback - https://github.com/BerriAI/litellm/issues/4201
            """
            exception_mapping_worked = True
            _map_exception_by_status(
                model=model,
                original_exception=mappable_exception,
                custom_llm_provider=custom_llm_provider,
                error_str=error_str,
                exception_provider=exception_provider,
                extra_information=extra_information,
            )
            if hasattr(original_exception, "request"):
                raise APIConnectionError(
                    message=f"{exception_provider} - {error_str}",
                    llm_provider=custom_llm_provider,
                    model=model,
                    request=getattr(original_exception, "request", None),
                )
            else:
                raise APIConnectionError(
                    message=(
                        f"{redact_aws_sigv4_echoes(f'{original_exception}')}\n{redact_string(traceback.format_exc())}"
                        + (
                            "\n"
                            + bug_report_notice(
                                build_bug_report(
                                    original_exception,
                                    surface="sdk",
                                    custom_llm_provider=custom_llm_provider,
                                )
                            )
                            if should_report_bug(original_exception)
                            else ""
                        )
                    ),
                    llm_provider=custom_llm_provider,
                    model=model,
                    request=httpx.Request(method="POST", url="https://api.openai.com/v1/"),  # stub the request
                )
    except Exception as e:
        _carry_source_details(
            source=original_exception,
            mapped=e,
            custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
        )
        # LOGGING
        exception_logging(
            logger_fn=None,
            additional_args={
                "exception_mapping_worked": exception_mapping_worked,
                "original_exception": original_exception,
            },
            exception=e,
        )

        # don't let an error with mapping interrupt the user from receiving an error from the llm api calls
        if exception_mapping_worked:
            setattr(e, "litellm_response_headers", litellm_response_headers)
            _attach_debug_info(e, request_debug_info)
            _attach_provider_origin_status(e, mappable_exception)
            raise e
        else:
            for error_type in litellm.LITELLM_EXCEPTION_TYPES:
                if isinstance(e, error_type):
                    setattr(e, "litellm_response_headers", litellm_response_headers)
                    _attach_debug_info(e, request_debug_info)
                    _attach_provider_origin_status(e, mappable_exception)
                    raise e  # it's already mapped
            raised_exc: Final = APIConnectionError(
                message=f"{redact_aws_sigv4_echoes(f'{original_exception}')}\n{redact_string(traceback.format_exc())}",
                llm_provider="",
                model="",
            )
            _attach_debug_info(raised_exc, request_debug_info)
            setattr(raised_exc, "litellm_response_headers", litellm_response_headers)
            carry_agentic_followup_mark(source=original_exception, mapped=raised_exc)
            raise raised_exc


####### LOGGING ###################


def exception_logging(
    additional_args: Mapping[str, object] = {},
    logger_fn: Callable[[dict[str, object]], object] | None = None,
    exception: Exception | None = None,
):
    try:
        model_call_details: Final[dict[str, object]] = {}
        if exception:
            model_call_details["exception"] = exception
        model_call_details["additional_args"] = additional_args
        # User Logging -> if you pass in a custom logging function or want to use sentry breadcrumbs
        verbose_logger.debug(
            "Logging Details: logger_fn - %s | callable(logger_fn) - %s", logger_fn, callable(logger_fn)
        )
        if logger_fn and callable(logger_fn):
            try:
                logger_fn(
                    model_call_details
                )  # Expectation: any logger function passed in by the user should accept a dict object
            except Exception:
                verbose_logger.debug(
                    "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while logging %s", traceback.format_exc()
                )
    except Exception:
        verbose_logger.debug(
            "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while logging %s", traceback.format_exc()
        )


def add_key_name_and_team_to_alert(request_info: str, metadata: Mapping[str, object]) -> str:
    """
    Internal helper function for litellm proxy
    Add the Key Name + Team Name to the error
    Only gets added if the metadata contains the user_api_key_alias and user_api_key_team_alias

    [Non-Blocking helper function]
    """
    try:
        _api_key_name: Final = metadata.get("user_api_key_alias", None)
        _user_api_key_team_alias: Final = metadata.get("user_api_key_team_alias", None)
        if _api_key_name is not None:
            request_info = f"\n\nKey Name: `{_api_key_name}`\nTeam: `{_user_api_key_team_alias}`" + request_info

        return request_info
    except Exception:
        return request_info


_add_key_name_and_team_to_alert = add_key_name_and_team_to_alert
