#### What this does ####
#    On success, logs events to Langfuse
import json
import os
import re
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, cast, runtime_checkable

from packaging.version import Version
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.constants import MAX_LANGFUSE_INITIALIZED_CLIENTS
from litellm.integrations.langfuse.field_cap import (
    MAX_FIELD_BYTES_METADATA_KEY,
    cap_payload,
    resolve_max_field_bytes,
)
from litellm.integrations.langfuse.langfuse_mock_client import (
    create_mock_langfuse_client,
    should_use_langfuse_mock,
)
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    filter_exceptions_from_params,
    json_contains,
    reconstruct_model_name,
    require_attributes,
    safe_deep_copy,
    subscript,
    unpackable_mapping,
)
from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
    validate_langfuse_environment_value,
)
from litellm.litellm_core_utils.logging_utils import logged_request_messages
from litellm.litellm_core_utils.redact_messages import redact_user_api_key_info
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.llms.custom_httpx.http_handler import get_httpx_client
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.secret_managers.main import str_to_bool
from litellm.types.integrations.langfuse import *
from litellm.types.llms.openai import HttpxBinaryResponseContent, ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import (
    EmbeddingResponse,
    ImageResponse,
    ModelResponse,
    RerankResponse,
    StandardLoggingMetadata,
    StandardLoggingPayload,
    StandardLoggingPromptManagementMetadata,
    TextCompletionResponse,
    TranscriptionResponse,
)

if TYPE_CHECKING:
    from litellm.integrations.langfuse.langfuse_sdk import LangfuseApiClient, LangfuseObservation, LangfuseTracing
    from litellm.litellm_core_utils.litellm_logging import DynamicLoggingCache
else:
    DynamicLoggingCache = Any
    LangfuseApiClient = Any
    LangfuseObservation = Any
    LangfuseTracing = Any


_DENIED_STEERING_KEYS: Final = frozenset({"headers", "endpoint", "caching_groups", "previous_models"})
_NO_METADATA: Final[Mapping[str, object]] = MappingProxyType({})
_REDACTED_PROXY_HEADERS: Final[frozenset[str]] = frozenset({"authorization", "cookie", "referer"})
_REQUEST_MESSAGES: Final = TypeAdapter(object)


def _object_mapping(value: object) -> Mapping[str, object] | None:
    """Return ``value`` as an opaque mapping when it is a dict."""
    return value if isinstance(value, dict) else None


class _DumpsToMapping(Protocol):
    def json(self) -> Mapping[str, object]: ...


def _first_message_dump(response_obj: object) -> Mapping[str, object]:
    message: Final = subscript(subscript(subscript(response_obj, "choices"), 0), "message")
    return require_attributes(message, _DumpsToMapping, "json").json()


def _widened_items(mapping: Mapping[str, object]) -> Iterable[tuple[object, object]]:
    """Header pairs with the key type widened back to what a caller-supplied dict can actually hold."""
    return mapping.items()


def _is_session_header_trace(trace_id: object, session_id: object, proxy_server_request: object) -> bool:
    if not isinstance(trace_id, str) or not isinstance(session_id, str):
        return False
    request: Final = _object_mapping(proxy_server_request)
    raw_headers: Final = _object_mapping(request.get("headers")) if request is not None else None
    if raw_headers is None:
        return False
    headers: Final = MappingProxyType(
        {key.lower(): value for key, value in _widened_items(raw_headers) if isinstance(key, str)}
    )
    if headers.get("x-litellm-trace-id"):
        return False
    if headers.get("langfuse_trace_id") is not None:
        return False
    if trace_id != session_id and headers.get("langfuse_session_id") != session_id:
        return False
    if headers.get("x-litellm-session-id") == trace_id:
        return True
    if re.fullmatch(r"[a-zA-Z0-9_\-]{8,}", trace_id) is None:
        return False
    user_agent: Final = headers.get("user-agent")
    codex: Final = isinstance(user_agent, str) and re.match(r"^codex[-_ /]", user_agent, re.IGNORECASE) is not None
    return any(
        value == trace_id
        and (
            key == "x-session-id"
            or re.fullmatch(r"x-.+-session-id", key) is not None
            or (codex and key in ("session-id", "session_id", "thread-id", "conversation_id"))
        )
        for key, value in headers.items()
    )


def caller_tag_list(value: object) -> tuple[str, ...]:
    parsed: Final = (
        safe_json_loads(value, default=value) if isinstance(value, str) and value.strip().startswith("[") else value
    )
    if isinstance(parsed, list):
        return tuple(tag if isinstance(tag, str) else json.dumps(tag, default=str) for tag in parsed)
    if isinstance(parsed, str) and parsed:
        return tuple(tag for tag in (part.strip() for part in parsed.split(",")) if tag) if "," in parsed else (parsed,)
    return ()


def langfuse_trace_metadata(metadata: object, proxy_server_request: object) -> Mapping[str, object]:
    entries: Final = _object_mapping(metadata) or _NO_METADATA
    request: Final = _object_mapping(proxy_server_request)
    headers: Final = _object_mapping(request.get("headers")) if request is not None else None
    if headers is None:
        return entries
    header_entries: Final = {
        key.removeprefix("langfuse_"): value
        for key, value in _widened_items(headers)
        if isinstance(key, str) and key.startswith("langfuse_")
    }
    return MappingProxyType({**entries, **header_entries})


def langfuse_trace_id(
    metadata: Mapping[str, object],
    standard_trace_id: object,
    litellm_trace_id: object,
    litellm_call_id: object,
    proxy_server_request: object,
) -> object:
    existing_trace_id: Final = metadata.get("existing_trace_id")
    if existing_trace_id is not None:
        return existing_trace_id
    metadata_trace_id: Final = metadata.get("trace_id")
    trace_id: Final = (
        metadata_trace_id
        if metadata_trace_id is not None
        else standard_trace_id
        if standard_trace_id is not None
        else litellm_trace_id or litellm_call_id
    )
    if _is_session_header_trace(trace_id, metadata.get("session_id"), proxy_server_request):
        return litellm_call_id or trace_id
    return trace_id


def request_langfuse_trace_id(
    litellm_params: Mapping[str, object], standard_trace_id: object, litellm_trace_id: object, litellm_call_id: object
) -> str | None:
    proxy_server_request: Final = litellm_params.get("proxy_server_request")
    trace_id: Final = langfuse_trace_id(
        metadata=langfuse_trace_metadata(litellm_params.get("metadata"), proxy_server_request),
        standard_trace_id=standard_trace_id,
        litellm_trace_id=litellm_trace_id,
        litellm_call_id=litellm_call_id,
        proxy_server_request=proxy_server_request,
    )
    return trace_id if isinstance(trace_id, str) else None


class _UsageObject(Protocol):
    """Token-count surface the Langfuse logger reads off a response usage payload."""

    def get(self, key: Literal["cache_creation_input_tokens", "cache_read_input_tokens"], /) -> int | None: ...


def _usage_object(usage: object) -> _UsageObject:
    return require_attributes(usage, _UsageObject, "get")


def _chat_usage(raw_usage: _UsageObject | None) -> _UsageObject | None:
    """Chat-shaped view of a response's usage.

    /v1/responses carries ResponseAPIUsage (input_tokens/output_tokens), and an
    assembled /v1/responses stream carries a plain dict of chat usage fields.
    Any other usage object, or a dict whose token counts are not integers, is
    returned unchanged.
    """
    if isinstance(raw_usage, ResponseAPIUsage):
        return _usage_object(ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(raw_usage))
    usage_fields: Final = _object_mapping(raw_usage)
    if usage_fields is None or not (
        ResponseAPILoggingUtils.is_response_api_usage(usage_fields) or "prompt_tokens" in usage_fields
    ):
        return raw_usage
    try:
        return _usage_object(ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage_fields))
    except ValueError:
        return raw_usage


def _extract_cache_read_input_tokens(usage_obj: _UsageObject) -> int:
    """
    Extract cache_read_input_tokens from usage object.

    Checks both:
    1. Top-level cache_read_input_tokens (Anthropic format)
    2. prompt_tokens_details.cached_tokens (Gemini, OpenAI format)

    See: https://github.com/BerriAI/litellm/issues/18520

    Args:
        usage_obj: Usage object from LLM response

    Returns:
        int: Number of cached tokens read, defaults to 0
    """
    cache_read_input_tokens = usage_obj.get("cache_read_input_tokens") or 0

    # Check prompt_tokens_details.cached_tokens (used by Gemini and other providers)
    if hasattr(usage_obj, "prompt_tokens_details"):
        prompt_tokens_details: Final[object] = getattr(usage_obj, "prompt_tokens_details", None)
        if prompt_tokens_details is not None and hasattr(prompt_tokens_details, "cached_tokens"):
            cached_tokens: Final = getattr(prompt_tokens_details, "cached_tokens", None)
            if cached_tokens is not None and isinstance(cached_tokens, (int, float)) and cached_tokens > 0:
                cache_read_input_tokens = cached_tokens

    return cache_read_input_tokens


def _logging_id(start_time: datetime | None, response_obj: object) -> str | None:
    """Typed view of the timestamped response id Langfuse uses as the generation id."""
    return litellm.utils.get_logging_id(start_time, response_obj)


@runtime_checkable
class _ResponseWithId(Protocol):
    """Response payloads (ModelResponse and friends, or a plain dict) expose their provider id via ``get``."""

    def get(self, key: Literal["id"], default: None = None, /) -> object: ...


def _lookup_ids(litellm_call_id: str | None, response_obj: object) -> Mapping[str, str]:
    """v2 carried the response id inside the generation id; v4 hashes ids to 16 hex chars, so they ride in metadata."""
    response_id: Final[object] = response_obj.get("id") if isinstance(response_obj, _ResponseWithId) else None
    ids: Final[tuple[tuple[str, object], ...]] = (("litellm_call_id", litellm_call_id), ("response_id", response_id))
    return MappingProxyType({key: str(value) for key, value in ids if value is not None})


def _as_steering_flag(value: object) -> bool:
    """A string ``str_to_bool`` does not recognise falls back to its truthiness."""
    if isinstance(value, str):
        parsed: Final = str_to_bool(value)
        return bool(value) if parsed is None else parsed
    return bool(value)


def _as_steering_key_sequence(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(key.strip() for key in value.split(",") if key.strip())
    if isinstance(value, Iterable):
        return tuple(str(key) for key in value)
    return ()


MINIMUM_LANGFUSE_VERSION: Final = "4.7"
UNSUPPORTED_LANGFUSE_VERSION: Final = "5"
PROMPT_CACHE_TTL_ENV: Final = "LANGFUSE_PROMPT_CACHE_DEFAULT_TTL_SECONDS"


def installed_langfuse_version() -> str:
    """Only ``importlib.metadata`` reads correctly on every major.

    ``langfuse.version`` was removed in v4, ``langfuse.__version__`` does not
    exist in v3, and in v2 it reports a different value from the distribution
    that is actually installed.
    """
    return version("langfuse")


def raise_if_unsupported_langfuse_version(installed_version: str) -> None:
    """Fail at logger construction rather than dropping every event at request time.

    v4 moved the callback onto OpenTelemetry, so on an older SDK the import of
    `LangfuseOtelSpanAttributes` raises inside the per-request handler and the
    broad except there turns it into silent total data loss.
    """
    installed: Final = Version(installed_version)
    # compare majors, not versions: "5.0.0rc1" sorts below "5" but is just as unsupported
    if Version(MINIMUM_LANGFUSE_VERSION) <= installed and installed.major < Version(UNSUPPORTED_LANGFUSE_VERSION).major:
        return
    raise ImportError(
        f"\033[91mlitellm requires langfuse>={MINIMUM_LANGFUSE_VERSION},<{UNSUPPORTED_LANGFUSE_VERSION} for the "
        f"'langfuse' callback, but {installed_version} is installed. Run "
        f"'pip install \"langfuse>={MINIMUM_LANGFUSE_VERSION},<{UNSUPPORTED_LANGFUSE_VERSION}\"' to upgrade, or use "
        f"the 'langfuse_otel' callback, which does not depend on the langfuse SDK\033[0m"
    )


def whole_number(raw: str) -> int | None:
    try:
        return int(raw)
    except ValueError:
        return None


def raise_if_unusable_prompt_cache_ttl() -> None:
    """The v4 SDK runs ``int()`` on this variable while it is being imported, so a value that is not a whole
    number has to be named here, before that import fails with a bare ``ValueError`` on every request."""
    raw: Final = os.environ.get(PROMPT_CACHE_TTL_ENV)
    if raw is None or whole_number(raw) is not None:
        return
    raise ValueError(f"\033[91m{PROMPT_CACHE_TTL_ENV}={raw!r} must be a whole number of seconds\033[0m")


def _optional_str(value: object) -> str | None:
    """v4 sets attribute values raw; a non-string version would be dropped by the server."""
    return str(value) if value is not None else None


def _trace_public_flag(value: object) -> bool | None:
    """``trace_public`` reaches here as a bool from metadata or a string from a ``langfuse_*`` header."""
    if value is None:
        return None
    return _as_steering_flag(value)


def resolve_langfuse_credentials(
    langfuse_public_key: str | None = None,
    langfuse_secret: str | None = None,
    langfuse_secret_key: str | None = None,
    langfuse_host: str | None = None,
    allow_env_credentials: bool = True,
) -> tuple[str | None, str | None, str]:
    if allow_env_credentials is False and langfuse_host is not None:
        secret_key = langfuse_secret or langfuse_secret_key
        public_key = langfuse_public_key
    else:
        secret_key = langfuse_secret or langfuse_secret_key or os.getenv("LANGFUSE_SECRET_KEY")
        public_key = langfuse_public_key or os.getenv("LANGFUSE_PUBLIC_KEY")

    return public_key, secret_key, resolve_langfuse_host(langfuse_host)


def resolve_langfuse_host(langfuse_host: object = None) -> str:
    """The Langfuse base URL for ``langfuse_host`` with the env fallbacks, always carrying a scheme."""
    resolved: Final = str(
        langfuse_host or os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com"
    )
    return resolved if resolved.startswith(("http://", "https://")) else f"http://{resolved}"


def warn_if_upstream_langfuse_configured() -> None:
    if os.getenv("UPSTREAM_LANGFUSE_SECRET_KEY") is None:
        return
    verbose_logger.warning(
        "UPSTREAM_LANGFUSE_* is no longer supported: the langfuse callback moved to SDK v4, "
        "which has no second ingestion client. The values are ignored."
    )


def parse_langfuse_debug(raw_value: str | None) -> bool:
    """Parse the LANGFUSE_DEBUG value into the boolean flag the langfuse client expects."""
    return raw_value is not None and raw_value.strip().lower() in ("true", "1")


@lru_cache(maxsize=8)
def _warn_invalid_deployment_environment(raw_value: str, error: str) -> None:
    verbose_logger.warning(
        "Ignoring invalid LANGFUSE_TRACING_ENVIRONMENT=%r for the langfuse callback: %s. "
        "Traces will be sent to Langfuse's default environment.",
        raw_value,
        error,
    )


class LangFuseLogger:
    # Class variables or attributes
    def __init__(
        self,
        langfuse_public_key=None,
        langfuse_secret=None,
        langfuse_host=None,
        langfuse_environment: str | None = None,
        flush_interval: int = 1,
        allow_env_credentials: bool = True,
    ):
        try:
            self.langfuse_sdk_version: str = installed_langfuse_version()
        except PackageNotFoundError as e:
            raise Exception(
                f"\033[91mLangfuse not installed, try running 'pip install langfuse' to fix this error: {e}\033[0m"
            ) from e
        raise_if_unsupported_langfuse_version(self.langfuse_sdk_version)
        raise_if_unusable_prompt_cache_ttl()
        from litellm.integrations.langfuse.langfuse_sdk import configured_release

        self.public_key, self.secret_key, self.langfuse_host = resolve_langfuse_credentials(
            langfuse_public_key=langfuse_public_key,
            langfuse_secret=langfuse_secret,
            langfuse_host=langfuse_host,
            allow_env_credentials=allow_env_credentials,
        )
        _env_override: Final = str(langfuse_environment).strip() if langfuse_environment is not None else None
        if _env_override:
            validate_langfuse_environment_value(_env_override)
            self.langfuse_environment: str | None = _env_override
        else:
            self.langfuse_environment = self.resolve_deployment_environment()
        self.langfuse_release = configured_release()
        self.langfuse_debug = parse_langfuse_debug(os.getenv("LANGFUSE_DEBUG"))
        self.langfuse_flush_interval = LangFuseLogger._get_langfuse_flush_interval(flush_interval)

        if should_use_langfuse_mock():
            self.langfuse_client = create_mock_langfuse_client()
            self.is_mock_mode = True
        else:
            self._http_handler: Final = get_httpx_client()
            self.langfuse_client = self._http_handler.client
            self.is_mock_mode = False

        self.api_client: LangfuseApiClient
        self.tracing: LangfuseTracing
        self.api_client, self.tracing = self.safe_init_langfuse_client()

        # set the current langfuse project id in the environ
        # this is used by Alerting to link to the correct project
        if self.is_mock_mode:
            os.environ["LANGFUSE_PROJECT_ID"] = "mock-project-id"
            verbose_logger.debug("Langfuse Mock: Using mock project ID")
        else:
            try:
                project_id: Final = self.api_client.project_id()
                if project_id is not None:
                    os.environ["LANGFUSE_PROJECT_ID"] = project_id
            except Exception:
                verbose_logger.debug("Langfuse project id unavailable, alerting links will omit it")

        warn_if_upstream_langfuse_configured()

    def safe_init_langfuse_client(self) -> "tuple[LangfuseApiClient, LangfuseTracing]":
        """Build the REST client and export channel while the process is under its logger budget.

        The budget dates from the SDK client, which started a consumer thread per instance and once
        pinned a CPU at 100% when many were built; it still bounds the number of per-key loggers.
        """
        if litellm.initialized_langfuse_clients >= MAX_LANGFUSE_INITIALIZED_CLIENTS:
            raise Exception(
                f"Max langfuse clients reached: {litellm.initialized_langfuse_clients} is greater than {MAX_LANGFUSE_INITIALIZED_CLIENTS}"
            )
        from litellm.integrations.langfuse.langfuse_sdk import (
            acquire_langfuse_tracing,
            build_langfuse_client,
            release_langfuse_tracing,
        )

        tracing: Final = acquire_langfuse_tracing(
            public_key=self.public_key,
            secret_key=self.secret_key,
            base_url=self.langfuse_host,
            environment=self.langfuse_environment,
            release=self.langfuse_release,
            flush_interval=self.langfuse_flush_interval,
            mock_mode=self.is_mock_mode,
        )
        try:
            api_client: Final = build_langfuse_client(
                public_key=self.public_key,
                secret_key=self.secret_key,
                base_url=self.langfuse_host,
                httpx_client=self.langfuse_client,
            )
        except Exception:
            release_langfuse_tracing(tracing, grace_seconds=0.0)
            raise
        litellm.initialized_langfuse_clients += 1
        verbose_logger.debug("Created langfuse client number %s", litellm.initialized_langfuse_clients)
        return api_client, tracing

    def flush(self) -> None:
        """Push every queued observation to Langfuse before the process goes away."""
        self.tracing.flush()

    def stop(self) -> None:
        """Give the export channel back; ``DynamicLoggingCache`` calls this when a per-key logger expires."""
        from litellm.integrations.langfuse.langfuse_sdk import release_langfuse_tracing

        release_langfuse_tracing(self.tracing)

    @staticmethod
    def add_metadata_from_header(litellm_params: dict, metadata: dict) -> dict[str, object]:
        """
        Adds metadata from proxy request headers to Langfuse logging if keys start with "langfuse_"
        and overwrites litellm_params.metadata if already included. The header's `tags` are only returned,
        since the router appends to the request's own tag list on the next attempt.

        For example if you want to append your trace to an existing `trace_id` via header, send
        `headers: { ..., langfuse_existing_trace_id: your-existing-trace-id }` via proxy request.
        """
        if litellm_params is None:
            return metadata

        if litellm_params.get("proxy_server_request") is None:
            return metadata

        proxy_headers: Final = as_str_mapping(litellm_params.get("proxy_server_request", {}).get("headers")) or {}
        header_metadata: Final = {
            header.replace("langfuse_", "", 1): value
            for header, value in proxy_headers.items()
            if header.startswith("langfuse_")
        }
        if metadata is None:
            return header_metadata

        for trace_param_key, value in header_metadata.items():
            if trace_param_key in metadata:
                verbose_logger.warning("Overwriting Langfuse `%s` from request header", trace_param_key)
            else:
                verbose_logger.debug("Found Langfuse `%s` in request header", trace_param_key)
            if trace_param_key != "tags":
                metadata[trace_param_key] = value  # rebind-ok: other callbacks and later attempts read these keys

        return {**metadata, **header_metadata}

    def log_event_on_langfuse(
        self,
        kwargs: dict,
        response_obj: None
        | dict
        | EmbeddingResponse
        | ModelResponse
        | TextCompletionResponse
        | ImageResponse
        | TranscriptionResponse
        | RerankResponse
        | HttpxBinaryResponseContent
        | ResponsesAPIResponse,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        user_id: str | None = None,
        level: str = "DEFAULT",
        status_message: str | None = None,
    ) -> LangfuseLoggedEvent:
        """
        Logs a success or error event on Langfuse
        """
        try:
            verbose_logger.debug("Langfuse Logging - Enters logging function for model %s", kwargs)

            # set default values for input/output for langfuse logging
            input = None
            output = None

            litellm_params: Final = kwargs.get("litellm_params", {})
            litellm_call_id: Final = kwargs.get("litellm_call_id", None)
            metadata = litellm_params.get("metadata", {}) or {}  # if litellm_params['metadata'] == None
            metadata = self.add_metadata_from_header(litellm_params, metadata)
            optional_params: Final = safe_deep_copy(kwargs.get("optional_params", {}))

            prompt: Final = {
                "messages": logged_request_messages(_REQUEST_MESSAGES.validate_python(kwargs.get("messages")))
            }

            functions: Final = optional_params.pop("functions", None)
            tools: Final = optional_params.pop("tools", None)
            # Remove secret_fields to prevent leaking sensitive data (e.g., authorization headers)
            optional_params.pop("secret_fields", None)
            if functions is not None:
                prompt["functions"] = functions
            if tools is not None:
                prompt["tools"] = tools

            # langfuse only accepts str, int, bool, float for logging
            for param, value in optional_params.items():
                if not isinstance(value, (str, int, bool, float)):
                    try:
                        optional_params[param] = str(value)
                    except Exception:
                        # if casting value to str fails don't block logging
                        pass

            input, output = self._get_langfuse_input_output_content(
                kwargs=kwargs,
                response_obj=response_obj,
                prompt=prompt,
                level=level,
                status_message=status_message,
            )
            verbose_logger.debug("OUTPUT IN LANGFUSE: %s; original: %s", output, response_obj)
            trace_id, generation_id = self._log_langfuse_v2(
                user_id=user_id,
                metadata=metadata,
                litellm_params=litellm_params,
                output=output,
                start_time=start_time,
                end_time=end_time,
                kwargs=kwargs,
                optional_params=optional_params,
                input=input,
                response_obj=response_obj,
                level=level,
                litellm_call_id=litellm_call_id,
            )
            verbose_logger.debug("Langfuse Layer Logging - final response object: %s", response_obj)
            verbose_logger.info("Langfuse Layer Logging - logging success")

            return LangfuseLoggedEvent(trace_id=trace_id, generation_id=generation_id)
        except Exception as e:
            verbose_logger.exception("Langfuse Layer Error(): Exception occured - %s", e)
            return LangfuseLoggedEvent(trace_id=None, generation_id=None)

    def _get_langfuse_input_output_content(
        self,
        kwargs: dict,
        response_obj: None
        | dict
        | EmbeddingResponse
        | ModelResponse
        | TextCompletionResponse
        | ImageResponse
        | TranscriptionResponse
        | RerankResponse
        | HttpxBinaryResponseContent
        | ResponsesAPIResponse,
        prompt: Mapping[str, object],
        level: str,
        status_message: str | None,
    ) -> tuple[Mapping[str, object] | None, str | Mapping[str, object] | Sequence[object] | None]:
        """
        Get the input and output content for Langfuse logging

        Args:
            kwargs: The keyword arguments passed to the function
            response_obj: The response object returned by the function
            prompt: The prompt used to generate the response
            level: The level of the log message
            status_message: The status message of the log message

        Returns:
            input: The input content for Langfuse logging
            output: The output content for Langfuse logging
        """
        input = None
        output: str | Mapping[str, object] | Sequence[object] | None = None
        if level == "ERROR" and status_message is not None and isinstance(status_message, str):
            input = prompt
            output = status_message
        elif response_obj is not None and (
            kwargs.get("call_type", None) == "embedding" or isinstance(response_obj, litellm.EmbeddingResponse)
        ):
            input = prompt
            output = None
        elif response_obj is not None and isinstance(response_obj, litellm.ModelResponse):
            input = prompt
            output = self._get_chat_content_for_langfuse(response_obj)
        elif response_obj is not None and isinstance(response_obj, litellm.HttpxBinaryResponseContent):
            input = prompt
            output = "speech-output"
        elif response_obj is not None and isinstance(response_obj, litellm.TextCompletionResponse):
            input = prompt
            output = self._get_text_completion_content_for_langfuse(response_obj)
        elif response_obj is not None and isinstance(response_obj, litellm.ImageResponse):
            input = prompt
            output = response_obj.data
        elif response_obj is not None and isinstance(response_obj, litellm.TranscriptionResponse):
            input = prompt
            output = response_obj.text
        elif response_obj is not None and isinstance(response_obj, litellm.RerankResponse):
            input = prompt
            output = response_obj.results
        elif response_obj is not None and isinstance(response_obj, litellm.ResponsesAPIResponse):
            input = prompt
            output = self._get_responses_api_content_for_langfuse(response_obj)
        elif (
            kwargs.get("call_type") is not None
            and kwargs.get("call_type") == "_arealtime"
            and response_obj is not None
            and isinstance(response_obj, list)
        ):
            input = kwargs.get("input")
            output = response_obj
        elif (
            kwargs.get("call_type") is not None
            and kwargs.get("call_type") == "pass_through_endpoint"
            and response_obj is not None
            and isinstance(response_obj, dict)
        ):
            input = prompt
            output = response_obj.get("response", "")
        return input, output

    async def _async_log_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object, user_id: object
    ):
        """
        Langfuse SDK uses a background thread to log events

        This approach does not impact latency and runs in the background
        """

    def _log_langfuse_v2(
        self,
        user_id: str | None,
        metadata: dict[str, object],
        litellm_params: dict,
        output: str | Mapping[str, object] | Sequence[object] | None,
        start_time: datetime | None,
        end_time: datetime | None,
        kwargs: dict,
        optional_params: dict[str, object],
        input: Mapping[str, object] | None,
        response_obj,
        level: str,
        litellm_call_id: str | None,
    ) -> tuple[str | None, str | None]:
        verbose_logger.debug("Langfuse Layer Logging - logging to langfuse via sdk v%s", self.langfuse_sdk_version)

        try:
            standard_logging_object: Final[StandardLoggingPayload | None] = cast(
                StandardLoggingPayload | None,
                kwargs.get("standard_logging_object", None),
            )
            proxy_headers: Final = (
                as_str_mapping((litellm_params.get("proxy_server_request") or {}).get("headers")) or _NO_METADATA
            )
            tags = self._get_langfuse_tags(
                standard_logging_object=standard_logging_object,
                header_tags=caller_tag_list(proxy_headers.get("langfuse_tags")),
            )

            allowlisted_metadata: Final[StandardLoggingMetadata | Mapping[str, object]] = (
                standard_logging_object["metadata"] if standard_logging_object is not None else _NO_METADATA
            )
            end_user_id: Final = allowlisted_metadata.get("user_api_key_end_user_id", None)
            prompt_management_metadata: Final[StandardLoggingPromptManagementMetadata | None] = cast(
                StandardLoggingPromptManagementMetadata | None,
                allowlisted_metadata.get("prompt_management_metadata", None),
            )

            # Clean Metadata before logging - never log raw metadata
            # the raw metadata can contain circular references which leads to infinite recursion
            # we clean out all extra litellm metadata params before logging
            clean_metadata: dict[str, object] = {}
            if prompt_management_metadata is not None:
                clean_metadata["prompt_management_metadata"] = prompt_management_metadata
            metadata_entries: Final = _object_mapping(metadata)
            if metadata_entries is not None:
                for key, value in metadata_entries.items():
                    # generate langfuse tags - Default Tags sent to Langfuse from LiteLLM Proxy
                    if (
                        litellm.langfuse_default_tags is not None
                        and isinstance(litellm.langfuse_default_tags, list)
                        and key in litellm.langfuse_default_tags
                    ):
                        tags.append(f"{key}:{value}")

                    # clean litellm metadata before logging
                    if key in _DENIED_STEERING_KEYS:
                        continue
                    else:
                        clean_metadata[key] = value

            # Add default langfuse tags
            tags = self.add_default_langfuse_tags(tags=tags, kwargs=kwargs, metadata=metadata)

            call_trace_id: Final = langfuse_trace_id(
                metadata=clean_metadata,
                standard_trace_id=standard_logging_object.get("trace_id")
                if standard_logging_object is not None
                else None,
                litellm_trace_id=kwargs.get("litellm_trace_id"),
                litellm_call_id=litellm_call_id,
                proxy_server_request=litellm_params.get("proxy_server_request"),
            )

            max_field_bytes: Final = resolve_max_field_bytes(clean_metadata.pop(MAX_FIELD_BYTES_METADATA_KEY, None))

            session_id: Final = clean_metadata.pop("session_id", None)
            trace_name = cast(str | None, clean_metadata.pop("trace_name", None))
            clean_metadata.pop("trace_id", None)
            existing_trace_id: Final = clean_metadata.pop("existing_trace_id", None)
            requested_trace_keys: Final = _as_steering_key_sequence(clean_metadata.pop("update_trace_keys", ()))
            update_trace_keys: Final = (
                requested_trace_keys if _as_steering_flag(litellm.langfuse_enable_update_trace_keys) else ()
            )
            debug: Final = clean_metadata.pop("debug_langfuse", None)
            mask_input: Final = _as_steering_flag(clean_metadata.pop("mask_input", False))
            mask_output: Final = _as_steering_flag(clean_metadata.pop("mask_output", False))
            # Look for masking function in the dedicated location first (set by scrub_sensitive_keys_in_metadata)
            # Fall back to metadata for backwards compatibility
            masking_function: Final = litellm_params.get("_langfuse_masking_function") or clean_metadata.pop(
                "langfuse_masking_function", None
            )

            # Apply custom masking function if provided
            masked_input: Final[object] = cap_payload(
                cast(  # cast-ok: unknown-typed logging payload; passes through cap_payload unchanged
                    "object",
                    self._apply_masking_function(input, masking_function)
                    if masking_function is not None and callable(masking_function)
                    else input,
                ),
                max_field_bytes,
            )
            masked_output: Final[object] = cap_payload(
                cast(  # cast-ok: unknown-typed logging payload; passes through cap_payload unchanged
                    "object",
                    self._apply_masking_function(output, masking_function)
                    if masking_function is not None and callable(masking_function)
                    else output,
                ),
                max_field_bytes,
            )

            clean_metadata = redact_user_api_key_info(metadata=clean_metadata)

            if trace_name is None and existing_trace_id is None:
                # just log `litellm-{call_type}` as the trace name
                ## DO NOT SET TRACE_NAME if trace-id set. this can lead to overwriting of past traces.
                trace_name = f"litellm-{kwargs.get('call_type', 'completion')}"

            if existing_trace_id is not None:
                trace_params: dict[str, object] = {"id": existing_trace_id}

                # Update the following keys for this trace
                for metadata_param_key in update_trace_keys:
                    trace_param_key = metadata_param_key.replace("trace_", "")
                    if trace_param_key not in trace_params:
                        updated_trace_value = clean_metadata.pop(metadata_param_key, None)
                        if updated_trace_value is not None:
                            trace_params[trace_param_key] = updated_trace_value

                # Pop the trace specific keys that would have been popped if there were a new trace
                for key in list(filter(lambda key: key.startswith("trace_"), clean_metadata.keys())):
                    clean_metadata.pop(key, None)

                # Special keys that are found in the function arguments and not the metadata
                if "input" in update_trace_keys:
                    trace_params["input"] = masked_input if not mask_input else "redacted-by-litellm"
                if "output" in update_trace_keys:
                    trace_params["output"] = masked_output if not mask_output else "redacted-by-litellm"
            else:  # don't overwrite an existing trace
                trace_params = {
                    "id": call_trace_id,
                    "name": trace_name,
                    "session_id": session_id,
                    "input": masked_input if not mask_input else "redacted-by-litellm",
                    "version": clean_metadata.pop(
                        "trace_version", clean_metadata.get("version", None)
                    ),  # If provided just version, it will applied to the trace as well, if applied a trace version it will take precedence
                    "user_id": end_user_id,
                }
                for key in list(filter(lambda key: key.startswith("trace_"), clean_metadata.keys())):
                    trace_params[key.replace("trace_", "")] = clean_metadata.pop(key, None)

                trace_params["output"] = masked_output if not mask_output else "redacted-by-litellm"

            if debug is True or (isinstance(debug, str) and debug.lower() == "true"):
                debug_metadata: Final = {
                    key: value for key, value in metadata.items() if isinstance(value, (str, int, float, bool))
                }
                trace_params["metadata"] = {
                    **unpackable_mapping(trace_params.get("metadata") or _NO_METADATA),
                    "metadata_passed_to_litellm": debug_metadata,
                }

            cost: Final = kwargs.get("response_cost", None)
            verbose_logger.debug("trace: %s", cost)

            hidden_params: Final = standard_logging_object.get("hidden_params") if standard_logging_object else None

            if (
                litellm.langfuse_default_tags is not None
                and isinstance(litellm.langfuse_default_tags, list)
                and "proxy_base_url" in litellm.langfuse_default_tags
            ):
                proxy_base_url: Final = os.environ.get("PROXY_BASE_URL", None)
                if proxy_base_url is not None:
                    tags.append(f"proxy_base_url:{proxy_base_url}")

            api_base: Final = litellm_params.get("api_base", None)
            vertex_location: Final = kwargs.get("vertex_location", None)
            aws_region_name: Final = kwargs.get("aws_region_name", None)

            candidate_enrichments: Final = (
                ("litellm_response_cost", cost, True),
                ("hidden_params", filter_exceptions_from_params(hidden_params), hidden_params is not None),
                ("api_base", api_base, bool(api_base)),
                ("vertex_location", vertex_location, bool(vertex_location)),
                ("aws_region_name", aws_region_name, bool(aws_region_name)),
                ("cache_hit", kwargs.get("cache_hit") or False, "cache_hit" in kwargs),
                (
                    "is_silent_experiment",
                    "is_silent_experiment" in allowlisted_metadata
                    and allowlisted_metadata["is_silent_experiment"] is True,
                    "is_silent_experiment" in allowlisted_metadata,
                ),
            )
            enrichments: Final[Mapping[str, object]] = {
                key: value for key, value, include in candidate_enrichments if include
            }

            if "cache_hit" in kwargs and kwargs["cache_hit"] is None:
                kwargs["cache_hit"] = False  # rebind-ok: pre-existing normalization other integrations rely on
            if existing_trace_id is None:
                trace_params.update({"tags": tags})

            proxy_server_request: Final = litellm_params.get("proxy_server_request", None)
            if proxy_server_request:
                proxy_server_request.get("method", None)
                proxy_server_request.get("url", None)
                headers: Final = proxy_server_request.get("headers", None)
                clean_headers: Final = {}
                if headers:
                    for key, value in headers.items():
                        # these headers can leak our API keys and/or JWT tokens
                        if key.lower() not in _REDACTED_PROXY_HEADERS:
                            clean_headers[key] = value

            generation_id = None
            usage = None
            usage_details = None
            if response_obj is not None:
                if hasattr(response_obj, "id") and response_obj.get("id", None) is not None:
                    generation_id = _logging_id(start_time, response_obj)
                _raw_usage_obj: Final[_UsageObject | None] = getattr(response_obj, "usage", None)
                _usage_obj: Final = _chat_usage(_raw_usage_obj)

                if _usage_obj:
                    # Safely get usage values, defaulting None to 0 for Langfuse compatibility.
                    # Some providers may return null for token counts.
                    prompt_tokens: Final = getattr(_usage_obj, "prompt_tokens", None) or 0
                    completion_tokens: Final = getattr(_usage_obj, "completion_tokens", None) or 0
                    total_tokens: Final = getattr(_usage_obj, "total_tokens", None) or 0

                    cache_creation_input_tokens: Final = _usage_obj.get("cache_creation_input_tokens") or 0
                    cache_read_input_tokens: Final = _extract_cache_read_input_tokens(_usage_obj)

                    usage = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_cost": cost,
                    }
                    # According to langfuse documentation: "the input value must be reduced by the number of cache_read_input_tokens"
                    input_tokens: Final = prompt_tokens - cache_read_input_tokens
                    usage_details = LangfuseUsageDetails(
                        input=input_tokens,
                        output=completion_tokens,
                        total=total_tokens,
                        cache_creation_input_tokens=cache_creation_input_tokens,
                        cache_read_input_tokens=cache_read_input_tokens,
                    )

            requested_generation_name: Final = clean_metadata.pop("generation_name", None)
            _user_api_key_alias: Final = cast(str | None, clean_metadata.get("user_api_key_alias", None))
            generation_name: Final = (
                str(requested_generation_name)
                if requested_generation_name is not None
                else f"litellm:{_user_api_key_alias}"
                if _user_api_key_alias is not None
                else f"litellm-{cast(str, kwargs.get('call_type', 'completion'))}"
            )

            if response_obj is not None:
                system_fingerprint = getattr(response_obj, "system_fingerprint", None)
            else:
                system_fingerprint = None

            if system_fingerprint is not None:
                optional_params["system_fingerprint"] = system_fingerprint

            custom_llm_provider: Final = cast(str | None, kwargs.get("custom_llm_provider"))
            model_name: Final = reconstruct_model_name(kwargs.get("model", ""), custom_llm_provider, metadata)

            generation_params = {
                "name": generation_name,
                "id": clean_metadata.pop("generation_id", generation_id),
                "input": masked_input if not mask_input else "redacted-by-litellm",
                "output": masked_output if not mask_output else "redacted-by-litellm",
                "cost_details": {"total": cost} if usage is not None and isinstance(cost, (int, float)) else None,
                "metadata": cap_payload(
                    cast(  # cast-ok: unknown-typed logging payload; passes through cap_payload unchanged
                        "object",
                        {
                            **log_requester_metadata(redact_user_api_key_info(metadata=allowlisted_metadata)),  # pyright: ignore[reportArgumentType]  # TypedDict in, plain metadata dict out
                            **enrichments,
                            **_lookup_ids(litellm_call_id, response_obj),
                        },
                    ),
                    max_field_bytes,
                ),
                "version": _optional_str(clean_metadata.pop("version", None)),
            }

            parent_observation_id: Final = metadata.get("parent_observation_id", None)
            generation_params = _add_prompt_to_generation_params(
                generation_params=generation_params,
                clean_metadata=clean_metadata,
                prompt_management_metadata=prompt_management_metadata,
                langfuse_client=self.api_client,
            )
            if masked_output is not None and isinstance(masked_output, str) and level == "ERROR":
                generation_params["status_message"] = masked_output

            # langfuse ships in the proxy-runtime extra, so this module must import cleanly without it
            from litellm.integrations.langfuse.langfuse_sdk import (
                observation_attributes,
                resolve_observation_id,
                resolve_trace_id,
                start_generation,
                trace_attributes,
            )

            resolved_trace_id: Final = resolve_trace_id(call_trace_id)  # pyright: ignore[reportArgumentType]  # metadata value, str or None at runtime
            continued_trace: Final = existing_trace_id is not None
            generation_is_trace_root: Final = not continued_trace and parent_observation_id is None
            trace_public: Final = _trace_public_flag(trace_params.get("public"))
            trace_input: Final = trace_params.get("input")
            trace_output: Final = trace_params.get("output")
            trace_level_attributes: Final = trace_attributes(
                name=trace_params.get("name"),
                user_id=trace_params.get("user_id"),
                session_id=trace_params.get("session_id"),
                version=cap_payload(
                    cast(  # cast-ok: unknown-typed payload
                        "object",
                        trace_params.get("version"),
                    ),
                    max_field_bytes,
                ),
                release=trace_params.get("release"),
                tags=cap_payload(
                    cast(  # cast-ok: unknown-typed payload
                        "object",
                        trace_params.get("tags"),
                    ),
                    max_field_bytes,
                ),
                metadata=cap_payload(
                    cast(  # cast-ok: unknown-typed payload
                        "object",
                        trace_params.get("metadata"),
                    ),
                    max_field_bytes,
                ),
                public=trace_public,
                input=None
                if generation_is_trace_root and trace_input == generation_params["input"]
                else cap_payload(
                    cast(  # cast-ok: unknown-typed payload
                        "object",
                        trace_input,
                    ),
                    max_field_bytes,
                ),
                output=None
                if generation_is_trace_root and trace_output == generation_params["output"]
                else cap_payload(
                    cast(  # cast-ok: unknown-typed payload
                        "object",
                        trace_output,
                    ),
                    max_field_bytes,
                ),
            )
            generation_attributes: Final = observation_attributes(
                observation_type="generation",
                input=generation_params["input"],
                output=generation_params["output"],
                metadata=generation_params["metadata"],
                level=level,
                status_message=generation_params.get("status_message"),
                version=generation_params["version"],
                model=model_name,
                model_parameters=cap_payload(
                    cast(  # cast-ok: unknown-typed payload
                        "object",
                        optional_params,
                    ),
                    max_field_bytes,
                ),
                usage_details=usage_details,
                cost_details=generation_params["cost_details"],
                completion_start_time=kwargs.get("completion_start_time", None),
                prompt=generation_params.get("prompt"),
            )
            generation: Final = start_generation(
                tracing=self.tracing,
                trace_id=resolved_trace_id,
                parent_observation_id=resolve_observation_id(parent_observation_id),  # pyright: ignore[reportArgumentType]  # metadata value, str or None at runtime
                existing_trace=continued_trace,
                observation_id=resolve_observation_id(generation_params["id"]),
                name=generation_params["name"],  # pyright: ignore[reportArgumentType]  # always the str set a few lines up
                start_time=start_time,
                public=trace_public,
                attributes=MappingProxyType({**generation_attributes, **trace_level_attributes}),
            )
            try:
                log_provider_specific_information_as_span(
                    tracing=self.tracing,
                    parent=generation,
                    enrichments=cast(  # cast-ok: cap_payload returns object; parameter wants Mapping
                        "Mapping[str, Any]",
                        cap_payload(
                            cast(  # cast-ok: unknown-typed payload
                                "object",
                                enrichments,
                            ),
                            max_field_bytes,
                        ),
                    ),
                )
                self._log_guardrail_information_as_span(
                    tracing=self.tracing,
                    parent=generation,
                    standard_logging_object=standard_logging_object,
                    max_field_bytes=max_field_bytes,
                )
            finally:
                generation.end(end_time)

            # log_event_on_langfuse tuple-unpacks this and re-wraps it in the dict callers cache.
            # The observation id is the requested generation_id after resolve_observation_id.
            return resolved_trace_id, generation.id
        except Exception:
            verbose_logger.error("Langfuse Layer Error - %s", traceback.format_exc())
            return None, None

    @staticmethod
    def _get_chat_content_for_langfuse(
        response_obj: ModelResponse,
    ) -> Mapping[str, object] | None:
        """
        Get the chat content for Langfuse logging
        """
        if response_obj.choices and len(response_obj.choices) > 0:
            return _first_message_dump(response_obj)
        else:
            return None

    @staticmethod
    def _get_text_completion_content_for_langfuse(
        response_obj: TextCompletionResponse,
    ):
        """
        Get the text completion content for Langfuse logging
        """
        if response_obj.choices and len(response_obj.choices) > 0:
            return response_obj.choices[0].text
        else:
            return None

    @staticmethod
    def _get_responses_api_content_for_langfuse(
        response_obj: ResponsesAPIResponse,
    ):
        """
        Get the responses API content for Langfuse logging
        """
        if hasattr(response_obj, "output") and response_obj.output:
            # ResponsesAPIResponse.output is a list of strings
            return response_obj.output
        else:
            return None

    @staticmethod
    def _get_langfuse_tags(
        standard_logging_object: StandardLoggingPayload | None,
        header_tags: tuple[str, ...] = (),
    ) -> list[str]:
        request_tags: Final = (standard_logging_object or {}).get("request_tags") or []
        if not header_tags:
            return request_tags
        return list(dict.fromkeys(header_tags + caller_tag_list(request_tags)))

    def add_default_langfuse_tags(self, tags: list[str], kwargs: Mapping[str, object], metadata) -> list[str]:
        """
        Helper function to add litellm default langfuse tags

        - Special LiteLLM tags:
            - cache_hit
            - cache_key

        """
        if litellm.langfuse_default_tags is not None and isinstance(litellm.langfuse_default_tags, list):
            if "cache_hit" in litellm.langfuse_default_tags:
                _cache_hit_value: Final = kwargs.get("cache_hit", False)
                tags.append(f"cache_hit:{_cache_hit_value}")
            if "cache_key" in litellm.langfuse_default_tags:
                _hidden_params: Final = metadata.get("hidden_params", {}) or {}
                _cache_key = _hidden_params.get("cache_key", None)
                if _cache_key is None and litellm.cache is not None:
                    # fallback to using "preset_cache_key"
                    _preset_cache_key: Final = litellm.cache.get_preset_cache_key_from_kwargs(**kwargs)
                    _cache_key = _preset_cache_key
                tags.append(f"cache_key:{_cache_key}")
        return tags

    @staticmethod
    def _apply_masking_function(data: object, masking_function: Callable[[object], object]) -> object:
        """
        Apply a masking function to data, handling different data types.

        Args:
            data: The data to mask (can be str, dict, list, or None)
            masking_function: A callable that takes data and returns masked data

        Returns:
            The masked data
        """
        if data is None:
            return None

        try:
            if isinstance(data, str):
                return masking_function(data)
            elif isinstance(data, dict):
                masked_dict: Final = {}
                for key, value in data.items():
                    masked_dict[key] = LangFuseLogger._apply_masking_function(value, masking_function)
                return masked_dict
            elif isinstance(data, list):
                return [LangFuseLogger._apply_masking_function(item, masking_function) for item in data]
            else:
                # For other types, try to apply the function directly
                return masking_function(data)
        except Exception as e:
            verbose_logger.warning("Failed to apply masking function: %s. Returning original data.", e)
            return data

    @staticmethod
    def resolve_deployment_environment() -> str | None:
        """Resolve LANGFUSE_TRACING_ENVIRONMENT: stripped value, "default" plus a warning when invalid, None when unset."""
        raw: Final = os.getenv("LANGFUSE_TRACING_ENVIRONMENT")
        if not raw:
            return None
        value: Final = raw.strip()
        try:
            validate_langfuse_environment_value(value)
        except ValueError as e:
            _warn_invalid_deployment_environment(raw, str(e))
            return "default"
        return value

    @staticmethod
    def _get_langfuse_flush_interval(flush_interval: int) -> int:
        """``LANGFUSE_FLUSH_INTERVAL`` in whole seconds above 0 (the export scheduler's delay), else ``flush_interval``."""
        raw: Final = os.getenv("LANGFUSE_FLUSH_INTERVAL")
        if not raw:
            return flush_interval
        parsed: Final = int(raw) if raw.strip().isdigit() else None
        if parsed is None or parsed <= 0:
            verbose_logger.warning(
                "LANGFUSE_FLUSH_INTERVAL=%r is not a whole number of seconds above 0; flushing every %d s",
                raw,
                flush_interval,
            )
            return flush_interval
        return parsed

    def _log_guardrail_information_as_span(
        self,
        tracing: "LangfuseTracing",
        parent: "LangfuseObservation",
        standard_logging_object: StandardLoggingPayload | None,
        max_field_bytes: int,
    ):
        """
        Log guardrail information as a span
        """
        if standard_logging_object is None:
            verbose_logger.debug("Not logging guardrail information as span because standard_logging_object is None")
            return

        guardrail_information: Final = standard_logging_object.get("guardrail_information", None)
        if not guardrail_information:
            verbose_logger.debug("Not logging guardrail information as span because guardrail_information is empty")
            return

        if not isinstance(guardrail_information, list):
            verbose_logger.debug(
                "Not logging guardrail information as span because guardrail_information is not a list: %s",
                type(guardrail_information),
            )
            return

        from litellm.integrations.langfuse.langfuse_sdk import observation_attributes, start_child_span

        for guardrail_entry in guardrail_information:
            if not isinstance(guardrail_entry, dict):
                verbose_logger.debug(
                    "Skipping guardrail entry with unexpected type: %s",
                    type(guardrail_entry),
                )
                continue

            span = start_child_span(
                tracing=tracing,
                parent=parent,
                name="guardrail",
                start_time=guardrail_entry.get("start_time", None),
                attributes=observation_attributes(
                    observation_type="span",
                    input=cap_payload(
                        cast(  # cast-ok: unknown-typed payload
                            "object",
                            guardrail_entry.get("guardrail_request", None),
                        ),
                        max_field_bytes,
                    ),
                    output=cap_payload(
                        cast(  # cast-ok: unknown-typed payload
                            "object",
                            guardrail_entry.get("guardrail_response", None),
                        ),
                        max_field_bytes,
                    ),
                    metadata=MappingProxyType(
                        {
                            "guardrail_name": guardrail_entry.get("guardrail_name", None),
                            "guardrail_mode": guardrail_entry.get("guardrail_mode", None),
                            "guardrail_masked_entity_count": guardrail_entry.get("masked_entity_count", None),
                        }
                    ),
                ),
            )

            verbose_logger.debug("Logged guardrail information as span: %s", span)
            span.end(guardrail_entry.get("end_time", None))


def _add_prompt_to_generation_params(
    generation_params: dict[str, object],
    clean_metadata: dict[str, object],
    prompt_management_metadata: StandardLoggingPromptManagementMetadata | None,
    langfuse_client: "LangfuseApiClient",
) -> dict[str, object]:
    from langfuse.model import (
        ChatPromptClient,
        Prompt_Chat,
        Prompt_Text,
        TextPromptClient,
    )

    user_prompt: Final = clean_metadata.pop("prompt", None)
    if user_prompt is None and prompt_management_metadata is None:
        pass
    elif isinstance(user_prompt, dict):
        if user_prompt.get("type", "") == "chat":
            _prompt_chat: Final = Prompt_Chat(**user_prompt)
            generation_params["prompt"] = ChatPromptClient(prompt=_prompt_chat)
        elif user_prompt.get("type", "") == "text":
            _prompt_text: Final = Prompt_Text(**user_prompt)
            generation_params["prompt"] = TextPromptClient(prompt=_prompt_text)
        elif "version" in user_prompt and "prompt" in user_prompt:
            # prompts
            if isinstance(user_prompt["prompt"], str):
                prompt_text_params: Final = getattr(Prompt_Text, "model_fields", Prompt_Text.__fields__)
                _data = {
                    "name": user_prompt["name"],
                    "prompt": user_prompt["prompt"],
                    "version": user_prompt["version"],
                    "config": user_prompt.get("config", None),
                }
                if "labels" in prompt_text_params and "tags" in prompt_text_params:
                    _data["labels"] = user_prompt.get("labels", []) or []
                    _data["tags"] = user_prompt.get("tags", []) or []
                _prompt_obj = Prompt_Text(**_data)  # pyright: ignore[reportArgumentType]  # kwargs-ok: shape mirrors the pydantic model, values from the user's prompt dict
                generation_params["prompt"] = TextPromptClient(prompt=_prompt_obj)

            elif isinstance(user_prompt["prompt"], list):
                prompt_chat_params: Final = getattr(Prompt_Chat, "model_fields", Prompt_Chat.__fields__)
                _data = {
                    "name": user_prompt["name"],
                    "prompt": user_prompt["prompt"],
                    "version": user_prompt["version"],
                    "config": user_prompt.get("config", None),
                }
                if "labels" in prompt_chat_params and "tags" in prompt_chat_params:
                    _data["labels"] = user_prompt.get("labels", []) or []
                    _data["tags"] = user_prompt.get("tags", []) or []

                _prompt_obj = Prompt_Chat(**_data)  # pyright: ignore[reportArgumentType]  # kwargs-ok: shape mirrors the pydantic model, values from the user's prompt dict

                generation_params["prompt"] = ChatPromptClient(prompt=_prompt_obj)
            else:
                verbose_logger.error("[Non-blocking] Langfuse Logger: Invalid prompt format")
        else:
            verbose_logger.error("[Non-blocking] Langfuse Logger: Invalid prompt format. No prompt logged to Langfuse")
    elif prompt_management_metadata is not None and prompt_management_metadata["prompt_integration"] == "langfuse":
        try:
            generation_params["prompt"] = langfuse_client.get_prompt(prompt_management_metadata["prompt_id"])
        except Exception as e:
            verbose_logger.debug("[Non-blocking] Langfuse Logger: Error getting prompt client for logging: %s", e)

    else:
        generation_params["prompt"] = user_prompt

    return generation_params


def log_provider_specific_information_as_span(
    *,
    tracing: "LangfuseTracing",
    parent: "LangfuseObservation",
    enrichments: Mapping[str, object],
):
    """Logs provider-specific information as spans under the generation."""

    _hidden_params: Final = as_str_mapping(enrichments.get("hidden_params", None))
    if _hidden_params is None:
        return

    vertex_ai_grounding_metadata: Final = _hidden_params.get("vertex_ai_grounding_metadata", None)

    if vertex_ai_grounding_metadata is not None:
        if isinstance(vertex_ai_grounding_metadata, list):
            for elem in vertex_ai_grounding_metadata:
                if isinstance(elem, dict):
                    for key, value in elem.items():
                        _end_grounding_span(tracing=tracing, parent=parent, name=key, value=value)
                else:
                    _end_grounding_span(tracing=tracing, parent=parent, name="vertex_ai_grounding_metadata", value=elem)
        else:
            _end_grounding_span(
                tracing=tracing, parent=parent, name="vertex_ai_grounding_metadata", value=vertex_ai_grounding_metadata
            )


def _end_grounding_span(*, tracing: "LangfuseTracing", parent: "LangfuseObservation", name: str, value: object) -> None:
    from litellm.integrations.langfuse.langfuse_sdk import observation_attributes, start_child_span

    start_child_span(
        tracing=tracing,
        parent=parent,
        name=name,
        start_time=None,
        attributes=observation_attributes(observation_type="span", input=value),
    ).end()


def log_requester_metadata(clean_metadata: Mapping[str, object]) -> Mapping[str, object]:
    returned_metadata: Final = {}
    requester_metadata: Final[object] = clean_metadata.get("requester_metadata") or {}
    for k, v in clean_metadata.items():
        if not json_contains(requester_metadata, k):
            returned_metadata[k] = v

    returned_metadata.update({"requester_metadata": requester_metadata})

    return returned_metadata
