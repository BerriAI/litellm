# +-------------------------------------------------------------+
#
#           Use Generic Guardrail API for your LLM calls
#
# +-------------------------------------------------------------+
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import asyncio
import fnmatch
import os
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal, Optional

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm._version import version as litellm_version
from litellm.exceptions import GuardrailRaisedException, Timeout
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.guardrail_token_map import (
    TokenMap,
    drop_token_maps,
    park_token_map,
    parked_token_map,
    restored_text,
    token_map_values,
)
from litellm.litellm_core_utils.url_utils import (
    BlockedAddressError,
    SSRFError,
    hop_headers_for_request,
    sni_hop_options,
    validate_url,
)
from litellm.llms.base_llm.guardrail_translation.utils import message_without_speech_metadata
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import (
    GenericGuardrailAPIMetadata,
    GenericGuardrailAPIRequest,
    GenericGuardrailAPIResponse,
    GuardrailToolParam,
    structured_messages_from_response,
    tool_calls_to_write_back,
)
from litellm.types.utils import CallTypes, GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel

GUARDRAIL_NAME: Final = "generic_guardrail_api"
_CHAT_ROW: Final[TypeAdapter[AllMessageValues]] = TypeAdapter(AllMessageValues)
_SENT_ROW: Final = TypeAdapter(Mapping[str, object])
_SENT_ROWS: Final = TypeAdapter(Sequence[Mapping[str, object]])
_SENT_TOOL_CALLS: Final[TypeAdapter[tuple[Mapping[str, object], ...] | None]] = TypeAdapter(
    tuple[Mapping[str, object], ...] | None
)
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_DECODED_JSON: Final = TypeAdapter(object)

# Headers whose values are forwarded as-is (case-insensitive). Glob patterns supported (e.g. x-stainless-*, x-litellm*).
_HEADER_VALUE_ALLOWLIST: Final = frozenset(
    {
        "host",
        "accept-encoding",
        "accept",
        "content-type",
        "user-agent",
        "x-stainless-*",
        "x-litellm-*",
        "content-length",
    }
)

_HOP_BY_HOP_HEADERS: Final = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

# Placeholder for headers that exist but are not on the allowlist (we don't expose their value).
_HEADER_PRESENT_PLACEHOLDER: Final = "[present]"

_AFTER_CONNECT_FAILURES: Final = (
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)


def _after_connect_failure(error: Timeout | httpx.TransportError) -> httpx.TransportError | None:
    """AsyncHTTPHandler re-raises connect and read timeouts as the same litellm Timeout, so the phase comes from
    the httpx error it was raised while handling."""
    origin: Final = error if isinstance(error, httpx.TransportError) else error.__cause__ or error.__context__
    return origin if isinstance(origin, _AFTER_CONNECT_FAILURES) else None


def _header_value_allowed(
    header_name: str,
    extra_allowlist: set[str] | None = None,
) -> bool:
    """Return True if this header's value may be forwarded (allowlist, including globs and extra_headers)."""
    lower: Final = header_name.lower()
    if lower in _HEADER_VALUE_ALLOWLIST:
        return True
    for pattern in _HEADER_VALUE_ALLOWLIST:
        if "*" in pattern and fnmatch.fnmatch(lower, pattern):
            return True
    if extra_allowlist and lower in extra_allowlist:
        return True
    return False


_CONNECTION_CANNOT_NAME: Final = frozenset(
    {
        "host",
        "authorization",
        "cookie",
        "set-cookie",
        "www-authenticate",
        "authentication-info",
        "api-key",
        "x-api-key",
        "litellm-api-key",
        "x-litellm-api-key",
        "forwarded",
        "x-litellm-rust-peer",
    }
)
_CONNECTION_CANNOT_NAME_PREFIXES: Final = ("content-", "x-forwarded-", "sec-websocket-")


def _connection_may_name(header_name: str) -> bool:
    """Mirrors the Rust gateway's `must_forward`, which keeps these headers even when Connection lists them."""
    return header_name not in _CONNECTION_CANNOT_NAME and not header_name.startswith(_CONNECTION_CANNOT_NAME_PREFIXES)


def _connection_header_names(headers: Mapping[object, object]) -> frozenset[str]:
    listed: Final = ",".join(str(value) for name, value in headers.items() if str(name).lower() == "connection")
    named: Final = frozenset(token.strip().lower() for token in listed.split(",")) - {""}
    return frozenset(filter(_connection_may_name, named))


def _sanitize_inbound_headers(
    headers: Mapping[object, object] | None,
    extra_allowlist: set[str] | None = None,
) -> dict[str, str] | None:
    """
    Sanitize inbound headers before passing them to a 3rd party guardrail service.

    - Allowlist: default allowlist + extra_allowlist (from litellm_params.extra_headers); only these have values forwarded.
    - All other headers are included with value "[present]" so the guardrail knows the header existed.
    - Hop-by-hop headers (RFC 9110 section 7.6.1) and the names a Connection header lists are dropped, since they
      describe the caller's connection to the first hop and a gateway in front of the proxy removes them.
    - Coerces values to str (for JSON serialization).
    """
    if not headers or not isinstance(headers, dict):
        return None

    connection_scoped: Final = _HOP_BY_HOP_HEADERS | _connection_header_names(headers)
    sanitized: Final[dict[str, str]] = {}
    for k, v in headers.items():
        if k is None:
            continue
        key = str(k)
        if key.lower() in connection_scoped:
            continue
        if _header_value_allowed(key, extra_allowlist=extra_allowlist):
            try:
                sanitized[key] = str(v)
            except Exception:
                continue
        else:
            sanitized[key] = _HEADER_PRESENT_PLACEHOLDER

    return sanitized or None


def _logged_inbound_headers(details: Mapping[str, object]) -> Mapping[object, object] | None:
    litellm_params: Final = as_str_mapping(details.get("litellm_params", {}))
    metadata: Final = as_str_mapping(litellm_params.get("metadata", {})) if litellm_params is not None else None
    headers: Final = metadata.get("headers", None) if metadata is not None else None
    return headers if isinstance(headers, dict) else None


def _extract_inbound_headers(
    request_data: dict,
    logging_obj: Optional["LiteLLMLoggingObj"],
    extra_allowlist: set[str] | None = None,
) -> dict[str, str] | None:
    """
    Extract inbound headers from available request context.

    We try multiple locations to support different call paths:
    - proxy endpoints: request_data["proxy_server_request"]["headers"]
    - if the guardrail is passed the proxy_server_request object directly
    - metadata headers captured in litellm_pre_call_utils
    - response hooks: fallback to logging_obj.model_call_details
    """
    # 1) Most common path (proxy): full request context in proxy_server_request
    headers = request_data.get("proxy_server_request", {}).get("headers")
    if headers:
        return _sanitize_inbound_headers(headers, extra_allowlist=extra_allowlist)

    # 2) Some guardrails pass proxy_server_request as request_data itself
    headers = request_data.get("headers")
    if headers:
        return _sanitize_inbound_headers(headers, extra_allowlist=extra_allowlist)

    # 3) Pre-call: headers stored in request metadata
    metadata_headers: Final = (request_data.get("metadata") or {}).get("headers")
    if metadata_headers:
        return _sanitize_inbound_headers(metadata_headers, extra_allowlist=extra_allowlist)

    litellm_metadata_headers: Final = (request_data.get("litellm_metadata") or {}).get("headers")
    if litellm_metadata_headers:
        return _sanitize_inbound_headers(litellm_metadata_headers, extra_allowlist=extra_allowlist)

    # 4) Post-call: headers not present on response; fallback to logging object
    if logging_obj and getattr(logging_obj, "model_call_details", None):
        try:
            details: Final = logging_obj.model_call_details or {}
            headers = _logged_inbound_headers(details)
            if headers:
                return _sanitize_inbound_headers(headers, extra_allowlist=extra_allowlist)
        except Exception:
            pass

    return None


def _is_contained_in(part: JsonValue, whole: JsonValue) -> bool:
    pending: Final[list[tuple[JsonValue, JsonValue]]] = [(part, whole)]  # mutable-ok: worklist, recursion is banned
    while pending:
        match pending.pop():
            case dict() as part_dict, dict() as whole_dict:
                if any(value is not None and key not in whole_dict for key, value in part_dict.items()):
                    return False
                pending.extend((value, whole_dict.get(key)) for key, value in part_dict.items())
            case list() as part_list, list() as whole_list:
                if len(part_list) != len(whole_list):
                    return False
                pending.extend(zip(part_list, whole_list, strict=True))
            case part_leaf, whole_leaf if part_leaf != whole_leaf:
                return False
            case _:
                pass
    return True


def _is_shown_row(shown: AllMessageValues, returned: AllMessageValues) -> bool:
    try:
        posted: Final[JsonValue] = _JSON.validate_python(shown)
        echoed: Final[JsonValue] = _JSON.validate_python(returned)
    except ValidationError:
        return False
    return _is_contained_in(echoed, posted) and _is_contained_in(posted, echoed)


def _is_echo(original: AllMessageValues, returned: AllMessageValues) -> bool:
    """A server that parses rows with its own message types and echoes them back drops the
    keys those types do not declare. That is still an echo as long as nothing changed and
    every key the chat completion types declare is kept, apart from LiteLLM's own
    ``speech_metadata``, which no vendor's message types know."""
    if returned == original:
        return True
    try:
        sent: Final[JsonValue] = _JSON.validate_json(_SENT_ROW.dump_json(original))
        declared: Final[JsonValue] = _JSON.validate_json(
            _CHAT_ROW.dump_json(_CHAT_ROW.validate_python(message_without_speech_metadata(original)), warnings="error")
        )
        echoed: Final[JsonValue] = _JSON.validate_python(returned)
    except (ValidationError, PydanticSerializationError):
        return False
    return _is_contained_in(echoed, sent) and _is_contained_in(declared, echoed)


def _structured_rows_to_write_back(
    original_rows: Sequence[AllMessageValues] | None,
    compared_rows: Sequence[AllMessageValues] | None,
    returned_rows: Sequence[AllMessageValues],
    is_echo: Callable[[AllMessageValues, AllMessageValues], bool],
) -> tuple[AllMessageValues, ...] | None:
    """A row the server echoes back is restored to the original row object. A server
    that echoes every row back has not rewritten anything per row, so its answer is
    read from texts, as it was before rows could be returned at all."""
    if original_rows is None or compared_rows is None or len(returned_rows) != len(original_rows):
        return tuple(returned_rows)
    echoed: Final = tuple(
        is_echo(compared, returned) for compared, returned in zip(compared_rows, returned_rows, strict=True)
    )
    if all(echoed):
        return None
    return tuple(
        original if was_echoed else returned
        for original, returned, was_echoed in zip(original_rows, returned_rows, echoed, strict=True)
    )


_JSON_REPLY_FORMATS: Final = frozenset({"json_object", "json_schema"})
UNRESTORABLE_TOKEN_MAP: Final = (
    "the guardrail returned a token_map, which is only restored on proxy /chat/completions requests that run the "
    "guardrail in pre_call and post_call mode (not in a policy pipeline, with run_in_parallel or with "
    "scan_raw_request), do not use the legacy functions parameter, and set streaming_transform_mode: "
    "incremental_diff when they stream. The request was refused so that no placeholder reaches the caller unrestored"
)


def _asks_for_a_json_reply(request_data: Mapping[str, object]) -> bool:
    response_format: Final = as_str_mapping(request_data.get("response_format"))
    return response_format is not None and response_format.get("type") in _JSON_REPLY_FORMATS


def _with_restored_arguments(tool_call: Mapping[str, object], token_map: TokenMap) -> Mapping[str, object]:
    function: Final = _SENT_ROW.validate_python(tool_call.get("function") or {})
    arguments: Final = function.get("arguments")
    if not isinstance(arguments, str):
        return tool_call
    return {**tool_call, "function": {**function, "arguments": restored_text(arguments, token_map, as_json=True).text}}


def _restored_reply(
    inputs: GenericGuardrailAPIInputs, token_map: TokenMap, *, as_json: bool
) -> GenericGuardrailAPIInputs:
    texts: Final = tuple(restored_text(text, token_map, as_json=as_json) for text in inputs.get("texts", []))
    tool_calls: Final = _SENT_TOOL_CALLS.validate_python(inputs.get("tool_calls"))
    restored: Final = GenericGuardrailAPIInputs(
        texts=[text.text for text in texts], stream_holdback_chars=[text.unsettled for text in texts]
    )
    restored_calls: Final = tool_calls_to_write_back(
        tool_calls, [_with_restored_arguments(call, token_map) for call in tool_calls or ()]
    )
    return restored if restored_calls is None else {**restored, "tool_calls": list(restored_calls)}


def _without_token_map(response_json: object) -> object:
    answer: Final = as_str_mapping(response_json)
    if answer is None or "token_map" not in answer:
        return response_json
    return {**answer, "token_map": "<not logged>"}


def _guardrail_response_from_json(response_json: object) -> GenericGuardrailAPIResponse:
    if isinstance(response_json, dict):
        return GenericGuardrailAPIResponse.from_dict(response_json)
    raise AttributeError(
        f"{type(response_json).__name__!r} object has no attribute 'get'",
        name="get",
        obj=response_json,
    )


class GenericGuardrailAPI(CustomGuardrail):
    """
    Generic Guardrail API integration for LiteLLM.

    This integration allows you to use any guardrail API that follows the
    LiteLLM Basic Guardrail API spec without needing to write custom integration code.

    The API should accept a POST request with:
    {
        "text": str,
        "request_body": dict,
        "additional_provider_specific_params": dict
    }

    And return:
    {
        "action": "BLOCKED" | "NONE" | "GUARDRAIL_INTERVENED",
        "blocked_reason": str (optional, only if action is BLOCKED),
        "text": str (optional, modified text if action is GUARDRAIL_INTERVENED)
    }
    """

    def __init__(
        self,
        headers: dict[str, str] | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        additional_provider_specific_params: Mapping[str, object] | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        fail_on_error: bool | None = True,
        forward_messages_as_sent: bool | None = False,
        extra_headers: Sequence[object] | None = None,
        streaming_end_of_stream_only: bool | None = None,
        streaming_sampling_rate: int | None = None,
        streaming_transform_mode: Literal["block_only", "incremental_diff"] | None = None,
        streaming_buffer_until_moderated: bool | None = None,
        num_retries: int | None = None,
        async_handler: AsyncHTTPHandler | None = None,
        fresh_handler_factory: Callable[[], AsyncHTTPHandler] | None = None,
        **kwargs,
    ):
        self.async_handler = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        self.fresh_handler_factory: Callable[[], AsyncHTTPHandler] = fresh_handler_factory or (
            lambda: AsyncHTTPHandler(timeout=self.async_handler.timeout)
        )
        self.num_retries: int = num_retries or 0
        self.headers = headers or {}
        self.extra_headers: Sequence[object] = extra_headers or []

        # If api_key is provided, add it as x-api-key header
        if api_key:
            self.headers["x-api-key"] = api_key

        base_url = api_base or os.environ.get("GENERIC_GUARDRAIL_API_BASE")

        if not base_url:
            raise ValueError(
                "api_base is required for Generic Guardrail API. "
                "Set GENERIC_GUARDRAIL_API_BASE environment variable or pass it in litellm_params"
            )

        # Append the endpoint path if not already present
        if not base_url.endswith("/beta/litellm_basic_guardrail_api"):
            base_url = base_url.rstrip("/")
            self.api_base = f"{base_url}/beta/litellm_basic_guardrail_api"
        else:
            self.api_base = base_url

        self.additional_provider_specific_params = additional_provider_specific_params or {}

        self.unreachable_fallback: Literal["fail_closed", "fail_open"] = unreachable_fallback

        self.fail_on_error: bool = True if fail_on_error is None else fail_on_error
        self.forward_messages_as_sent: bool = bool(forward_messages_as_sent)

        # Read by UnifiedLLMGuardrails.async_post_call_streaming_iterator_hook
        # via getattr(guardrail_to_apply, "streaming_*", default).
        self.streaming_end_of_stream_only: bool = (
            False if streaming_end_of_stream_only is None else streaming_end_of_stream_only
        )
        if streaming_sampling_rate is not None and streaming_sampling_rate < 1:
            raise ValueError(f"streaming_sampling_rate must be >= 1 (got {streaming_sampling_rate})")
        self.streaming_sampling_rate: int = 5 if streaming_sampling_rate is None else streaming_sampling_rate

        # Read by UnifiedLLMGuardrails.async_post_call_streaming_iterator_hook.
        # "block_only" (default) drops text rewrites on the streaming path;
        # "incremental_diff" emits them as synthetic deltas.
        self.streaming_transform_mode: Literal["block_only", "incremental_diff"] = (
            "block_only" if streaming_transform_mode is None else streaming_transform_mode
        )
        if streaming_buffer_until_moderated is not None:
            self.streaming_buffer_until_moderated: bool = streaming_buffer_until_moderated

        # Set supported event hooks
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))

        super().__init__(**kwargs)

        verbose_proxy_logger.debug("Generic Guardrail API initialized with api_base: %s", self.api_base)

    def _extract_user_api_key_metadata(self, request_data: dict) -> GenericGuardrailAPIMetadata:
        """
        Extract user API key metadata from request_data.

        Args:
            request_data: Request data dictionary that may contain:
                - metadata (for input requests) with user_api_key_* fields
                - litellm_metadata (for output responses) with user_api_key_* fields

        Returns:
            GenericGuardrailAPIMetadata with extracted user information
        """
        result_metadata: Final = GenericGuardrailAPIMetadata()

        # Get the source of metadata - try both locations
        # 1. For output responses: litellm_metadata (set by handlers with prefixed keys)
        # 2. For input requests: metadata (already present in request_data with prefixed keys)
        litellm_metadata: Final = request_data.get("litellm_metadata", {})
        top_level_metadata: Final = request_data.get("metadata", {})

        # Merge both sources, preferring litellm_metadata if both exist
        metadata_dict: Final = {**top_level_metadata, **litellm_metadata}

        if not metadata_dict:
            return result_metadata

        # Dynamically iterate through GenericGuardrailAPIMetadata fields
        # and extract matching fields from the source metadata
        # Fields in metadata are already prefixed with 'user_api_key_'
        for field_name in GenericGuardrailAPIMetadata.__annotations__:
            value = metadata_dict.get(field_name)
            if value is not None:
                result_metadata[field_name] = value

        # handle user_api_key_token = user_api_key_hash
        if metadata_dict.get("user_api_key_token") is not None:
            result_metadata["user_api_key_hash"] = metadata_dict.get("user_api_key_token")

        verbose_proxy_logger.debug(
            "Generic Guardrail API: Extracted user metadata: %s",
            {k: v for k, v in result_metadata.items() if v is not None},
        )

        return result_metadata

    def _fail_open_passthrough(
        self,
        *,
        inputs: GenericGuardrailAPIInputs,
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"],
        error: Exception,
        http_status_code: object = None,
    ) -> GenericGuardrailAPIInputs:
        status_suffix: Final = f" http_status_code={http_status_code}" if http_status_code else ""
        error_type: Final = "HTTPStatusError" if isinstance(error, httpx.HTTPStatusError) else type(error).__name__
        verbose_proxy_logger.critical(
            "Generic Guardrail API error (fail-open). Proceeding without guardrail.%s "
            "guardrail_name=%s api_base=%s input_type=%s litellm_call_id=%s litellm_trace_id=%s error_type=%s",
            status_suffix,
            getattr(self, "guardrail_name", None),
            getattr(self, "api_base", None),
            input_type,
            getattr(logging_obj, "litellm_call_id", None) if logging_obj else None,
            getattr(logging_obj, "litellm_trace_id", None) if logging_obj else None,
            error_type,
            exc_info=error,
        )
        # Keep flow going - treat as action=NONE (no modifications)
        return_inputs: Final[GenericGuardrailAPIInputs] = {}
        return_inputs.update(inputs)
        return return_inputs

    def _build_request_headers(self) -> Mapping[str, str]:
        """Build HTTP headers for the guardrail API request."""
        return {"Content-Type": "application/json", **self.headers}

    async def _post_to_callback(
        self, handler: AsyncHTTPHandler, *, json: Mapping[str, object], headers: Mapping[str, str]
    ) -> httpx.Response:
        body: Final = dict(json)
        if not (self.team_submitted and litellm.user_url_validation):
            return await handler.post(url=self.api_base, json=body, headers=dict(headers), timeout=self.timeout)
        configured_timeout: Final = self.timeout if self.timeout is not None else handler.timeout
        # The address check resolves the name, so it runs inside the connect timeout as the transport's own lookup did
        lookup_deadline: Final = (
            configured_timeout.connect if isinstance(configured_timeout, httpx.Timeout) else configured_timeout
        )
        try:
            url, host_header = await asyncio.wait_for(
                asyncio.to_thread(validate_url, self.api_base), timeout=lookup_deadline
            )
        except BlockedAddressError:
            raise
        except asyncio.TimeoutError as e:  # wait_for raises this, not TimeoutError, on Python 3.10
            raise httpx.ConnectTimeout(f"Callback address lookup timed out after {lookup_deadline}s") from e
        except SSRFError as e:
            # A name that does not resolve is an unreachable callback, as it was before the check
            raise httpx.ConnectError(str(e)) from e
        client: Final = handler.client
        extensions, sni_rewritten = sni_hop_options(client, self.api_base, url, None)
        pinned_headers: Final = hop_headers_for_request(headers, host_header, close_connection=sni_rewritten)
        if extensions is None:
            return await self.async_handler.post(
                url=url, json=body, headers=pinned_headers, timeout=self.timeout, follow_redirects=False
            )
        return await client.post(
            url,
            json=body,
            headers=pinned_headers,
            timeout=configured_timeout,
            follow_redirects=False,
            extensions=extensions,
        )

    def _request_body(
        self,
        guardrail_request: GenericGuardrailAPIRequest,
        structured_messages: Sequence[AllMessageValues] | None,
    ) -> Mapping[str, object]:
        body: Final[Mapping[str, object]] = guardrail_request.model_dump(mode="json")
        if not self.forward_messages_as_sent or structured_messages is None:
            return body
        return {
            **body,
            "structured_messages": _SENT_ROWS.dump_python(_SENT_ROWS.validate_python(structured_messages), mode="json"),
        }

    def _build_guardrail_return_inputs(
        self,
        *,
        texts: list[str],
        images: list[str] | None,
        tools: list[ChatCompletionToolParam] | None,
        structured_messages: Sequence[AllMessageValues] | None,
        shown_messages: Sequence[AllMessageValues] | None,
        sent_tool_calls: Sequence[Mapping[str, object]] | None,
        guardrail_response: GenericGuardrailAPIResponse,
    ) -> GenericGuardrailAPIInputs:
        # Action is NONE or no modifications needed
        return_inputs: Final = GenericGuardrailAPIInputs(texts=texts)
        if guardrail_response.texts:
            return_inputs["texts"] = guardrail_response.texts
        rewritten_tool_calls: Final = tool_calls_to_write_back(sent_tool_calls, guardrail_response.tool_calls)
        if rewritten_tool_calls is not None:
            return_inputs["tool_calls"] = list(rewritten_tool_calls)
        if guardrail_response.images:
            return_inputs["images"] = guardrail_response.images
        elif images:
            return_inputs["images"] = images
        if guardrail_response.tools:
            return_inputs["tools"] = guardrail_response.tools
        elif tools:
            return_inputs["tools"] = tools
        compared_rows, is_echo = (
            (structured_messages, _is_echo) if self.forward_messages_as_sent else (shown_messages, _is_shown_row)
        )
        rows_to_write_back: Final = (
            _structured_rows_to_write_back(
                structured_messages, compared_rows, guardrail_response.structured_messages, is_echo
            )
            if guardrail_response.structured_messages
            else None
        )
        if rows_to_write_back is not None:
            return_inputs["structured_messages"] = list(rows_to_write_back)
        if guardrail_response.stream_holdback_chars is not None:
            return_inputs["stream_holdback_chars"] = guardrail_response.stream_holdback_chars
        return return_inputs

    def _handle_guardrail_request_error(
        self,
        error: Exception,
        inputs: GenericGuardrailAPIInputs,
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"],
        is_unreachable: bool = True,
    ) -> GenericGuardrailAPIInputs:
        unreachable_fail_open: Final = is_unreachable and self.unreachable_fallback == "fail_open"
        if unreachable_fail_open or not self.fail_on_error:
            http_status_code: Final = attribute_or_none(attribute_or_none(error, "response"), "status_code")
            return self._fail_open_passthrough(
                inputs=inputs,
                input_type=input_type,
                logging_obj=logging_obj,
                error=error,
                **({"http_status_code": http_status_code} if http_status_code else {}),
            )
        verbose_proxy_logger.error("Generic Guardrail API: failed to make request: %s", str(error))
        raise Exception(f"Generic Guardrail API failed: {error}")

    async def _post_check(
        self,
        payload: Mapping[str, object],
        headers: Mapping[str, str],
        retries_left: int,
        fresh: bool = False,
    ) -> httpx.Response:
        handler: Final = self.fresh_handler_factory() if fresh else self.async_handler
        try:
            return await self._post_to_callback(handler, json=payload, headers=headers)
        except (Timeout, httpx.TransportError) as error:
            failure: Final = _after_connect_failure(error)
            if retries_left < 1 or failure is None:
                raise
            verbose_proxy_logger.warning(
                "Generic Guardrail API check timed out or lost its connection, retrying on a fresh connection. "
                "guardrail_name=%s api_base=%s error_type=%s retries_left=%d",
                getattr(self, "guardrail_name", None),
                self.api_base,
                type(failure).__name__,
                retries_left - 1,
            )
        finally:
            if fresh:
                await handler.close()
        return await self._post_check(payload, headers, retries_left - 1, fresh=True)

    @log_guardrail_information
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        """
        Apply the Generic Guardrail API to the given inputs.

        This is the main method that gets called by the framework.

        Args:
            inputs: Dictionary containing:
                - texts: List of texts to check
                - images: Optional list of images to check
                - tool_calls: Optional list of tool calls to check
            request_data: Request data dictionary containing user_api_key_dict and other metadata
            input_type: Whether this is a "request" or "response" guardrail
            logging_obj: Optional logging object for tracking the guardrail execution

        Returns:
            Tuple of (processed texts, processed images)

        Raises:
            Exception: If the guardrail blocks the request
        """
        verbose_proxy_logger.debug("Generic Guardrail API: Applying guardrail to text")

        parked: Final = parked_token_map(logging_obj, self.guardrail_name) if input_type == "response" else None
        if parked is not None:
            return _restored_reply(inputs, parked, as_json=_asks_for_a_json_reply(request_data or {}))

        # Extract texts and images from inputs
        texts: Final = inputs.get("texts", [])
        images: Final = inputs.get("images")
        tools: Final = inputs.get("tools")
        structured_messages: Final = inputs.get("structured_messages")
        tool_calls: Final = inputs.get("tool_calls")
        model: Final = inputs.get("model")

        # Use provided request_data or create an empty dict
        if request_data is None:
            request_data = {}

        # Merge additional provider specific params from config and dynamic params
        dynamic_params: Final[Mapping[str, object]] = self.get_guardrail_dynamic_request_body_params(request_data) or {}
        additional_params: Final = {**self.additional_provider_specific_params, **dynamic_params}

        # Extract user API key metadata
        user_metadata: Final = self._extract_user_api_key_metadata(request_data)
        extra_allowlist = {h.lower() for h in self.extra_headers if isinstance(h, str)} if self.extra_headers else None
        inbound_headers: Final = _extract_inbound_headers(
            request_data=request_data,
            logging_obj=logging_obj,
            extra_allowlist=extra_allowlist,
        )

        try:
            # Create request payload
            guardrail_request: Final = GenericGuardrailAPIRequest(
                litellm_call_id=logging_obj.litellm_call_id if logging_obj else None,
                litellm_trace_id=logging_obj.litellm_trace_id if logging_obj else None,
                texts=texts,
                request_data=user_metadata,
                request_headers=inbound_headers,
                litellm_version=litellm_version,
                images=images,
                tools=([GuardrailToolParam.model_validate(t) for t in tools] if tools else None),
                structured_messages=None if self.forward_messages_as_sent else structured_messages,
                tool_calls=tool_calls,
                additional_provider_specific_params=additional_params,
                input_type=input_type,
                model=model,
            )

            headers: Final = self._build_request_headers()

            # Make the API request
            # Use mode="json" to ensure all iterables are converted to lists
            guardrail_request_body: Final = self._request_body(guardrail_request, structured_messages)
            response: Final = await self._post_check(guardrail_request_body, headers, self.num_retries)

            response.raise_for_status()
            response_json: Final = _DECODED_JSON.validate_python(response.json())

            verbose_proxy_logger.debug("Generic Guardrail API response: %s", _without_token_map(response_json))

            guardrail_response: Final = _guardrail_response_from_json(response_json)

            # Handle the response
            if guardrail_response.action == "BLOCKED":
                # Block the request
                error_message: Final = guardrail_response.blocked_reason or "Content violates policy"
                verbose_proxy_logger.warning("Generic Guardrail API blocked request: %s", error_message)
                raise GuardrailRaisedException(
                    guardrail_name=GUARDRAIL_NAME,
                    message=error_message,
                    should_wrap_with_default_message=False,
                    blocked_content=True,
                )

            return_inputs: Final = self._build_guardrail_return_inputs(
                texts=texts,
                images=images,
                tools=tools,
                structured_messages=structured_messages,
                shown_messages=structured_messages_from_response(guardrail_request_body.get("structured_messages")),
                sent_tool_calls=_SENT_TOOL_CALLS.validate_python(guardrail_request_body.get("tool_calls")),
                guardrail_response=guardrail_response,
            )
            self._park_token_map(guardrail_response.token_map, input_type, logging_obj)
            return return_inputs

        except GuardrailRaisedException:
            raise
        except Timeout as e:
            return self._handle_guardrail_request_error(e, inputs, input_type, logging_obj)
        except httpx.HTTPStatusError as e:
            status_code: Final = getattr(getattr(e, "response", None), "status_code", None)
            is_unreachable: Final = status_code in (502, 503, 504)
            return self._handle_guardrail_request_error(
                e, inputs, input_type, logging_obj, is_unreachable=is_unreachable
            )
        except httpx.RequestError as e:
            return self._handle_guardrail_request_error(e, inputs, input_type, logging_obj)
        except Exception as e:
            return self._handle_guardrail_request_error(e, inputs, input_type, logging_obj, is_unreachable=False)

    def _park_token_map(
        self, returned: object, input_type: Literal["request", "response"], logging_obj: object
    ) -> None:
        values: Final = token_map_values(returned) if input_type == "request" else None
        if values is not None and not park_token_map(logging_obj, self.guardrail_name, values):
            raise self._unrestorable_token_map()

    def _unrestorable_token_map(self) -> GuardrailRaisedException:
        return GuardrailRaisedException(guardrail_name=self.guardrail_name, message=UNRESTORABLE_TOKEN_MAP)

    def runs_post_call_deployment_hook(self, request_data: Mapping[str, object]) -> bool:
        """A reply this request restores from a token_map is restored by the proxy after the response is cached
        and handed to logging, never by the deployment-level hook that runs before both."""
        if parked_token_map(request_data.get("litellm_logging_obj"), self.guardrail_name) is not None:
            return False
        return super().runs_post_call_deployment_hook(request_data)

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        logging_obj: Final = kwargs.get("litellm_logging_obj")
        parked_by_the_proxy: Final = parked_token_map(logging_obj, self.guardrail_name)
        scanned: Final = await super().async_pre_call_deployment_hook(kwargs, call_type)
        if parked_token_map(logging_obj, self.guardrail_name) is not parked_by_the_proxy:
            drop_token_maps(logging_obj, self.guardrail_name)
            raise self._unrestorable_token_map()
        return scanned

    @staticmethod
    def get_config_model() -> type["GuardrailConfigModel"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import (
            GenericGuardrailAPIConfigModel,
        )

        return GenericGuardrailAPIConfigModel

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.pre_mcp_call,
            GuardrailEventHooks.during_mcp_call,
            GuardrailEventHooks.post_mcp_call,
        ]
