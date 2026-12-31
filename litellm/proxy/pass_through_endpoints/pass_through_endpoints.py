import ast
import asyncio
import copy
import json
import logging
import posixpath
import re
import sys
import traceback
from base64 import b64encode
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from collections.abc import (
    Set as AbstractSet,
)
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cache, reduce
from itertools import chain, count, groupby, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeAlias, TypedDict, TypeVar, cast
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import meteorjson
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    params,
    status,
)
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import TypeAdapter, ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.requests import HTTPConnection
from starlette.routing import BaseRoute, Match, Route
from starlette.types import Scope
from starlette.websockets import WebSocketState
from typing_extensions import NotRequired, ReadOnly, override
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import (
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidStatus,
)
from websockets.frames import Close, CloseCode

import litellm
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import (
    MAXIMUM_TRACEBACK_LINES_TO_LOG,
    PASSTHROUGH_UPSTREAM_ERROR_BODY_MAX_LOG_CHARS,
    PROXY_STAMPED_AGENT_METADATA_KEYS,
    REDACTED_BY_LITELLM,
    SESSION_ID_INHERITED_METADATA_KEY,
    SESSION_ID_OMITTED_METADATA_KEY,
    WEBSOCKET_CLOSE_REASON_MAX_BYTES,
)
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    guardrail_request_data_with_streaming,
    route_without_during_call_step,
    stamp_request_team_id,
    without_server_streaming_classification,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.policy import LENS_LOGGING_POLICY_PARAM, lens_policy_for_auth
from litellm.integrations.otel.model.semconv import PASSTHROUGH_OPERATION_KEY, GenAIOperation
from litellm.litellm_core_utils.clientside_credential_handler import is_blank_credential
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    bind_budget_reservation_to_callbacks,
    get_metadata_variable_name_from_kwargs,
    get_or_create_metadata_bucket,
    iter_items,
    require_attributes,
    set_item,
)
from litellm.litellm_core_utils.initialize_dynamic_callback_params import validate_no_callback_env_reference
from litellm.litellm_core_utils.internal_call_metadata import MODEL_ACCESS_GROUP_METADATA_KEY
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import get_masked_values
from litellm.litellm_core_utils.logging_utils import truncate_base64_in_messages_async
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.realtime_errors import realtime_error_event
from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.socket_logging import SocketLogging
from litellm.litellm_core_utils.url_utils import SSRFError, async_safe_send
from litellm.llms.anthropic.common_utils import (
    anthropic_accepts_user_id,
    anthropic_upstream_user_id_limit,
    is_anthropic_messages_url,
)
from litellm.llms.base_llm.managed_resources.utils import (
    resolve_passthrough_managed_id_provider,
)
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client, realtime_ssl_for_url
from litellm.llms.eu_jev.common_utils import eu_jev_scoped_model, eu_jev_upstream_body
from litellm.llms.mistral.common_utils import mistral_upstream_accepts_metadata
from litellm.llms.oss_decision import validate_oss_request
from litellm.llms.vertex_ai.common_utils import get_vertex_model_id_from_url
from litellm.passthrough import BasePassthroughUtils
from litellm.proxy._lazy_features import lazy_owned_routes
from litellm.proxy._types import (
    ConfigFieldInfo,
    ConfigFieldUpdate,
    LiteLLMRoutes,
    PassThroughEndpointResponse,
    PassThroughGenericEndpoint,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_utils import (
    get_model_from_request,
    get_request_route,
    pass_through_auth_enabled,
    request_dispatched_to_pass_through_endpoint,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import (
    OPENAI_LATE_SSE_FRAMING,
    LateSseFraming,
    ProxyBaseLLMRequestProcessing,
    log_llm_api_exception,
    open_sse_before_first_byte,
    refuse_s3_media_the_key_may_not_read,
    resolve_litellm_call_id,
)
from litellm.proxy.common_utils.ai_tool_identity import is_system_tag
from litellm.proxy.common_utils.callback_utils import strip_callback_config
from litellm.proxy.common_utils.customer_usage import (
    CUSTOMER_USAGE_METADATA_KEY,
    ResolvedCustomerUsage,
    customer_usage_fields,
)
from litellm.proxy.common_utils.error_body_call_id import JSON_OBJECT, error_body_call_id, with_call_id
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _safe_get_request_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    get_tags_from_request_body,
    is_opaque_pass_through_request,
    parses_request_body_like_route,
    read_request_body,
    request_sent_body,
    request_sent_json_object,
    safe_get_request_headers,
)
from litellm.proxy.common_utils.openai_error_payload import (
    LITELLM_CALL_ID_HEADER,
    error_status_code,
    litellm_call_id_headers,
    openai_error_param,
    openai_error_type,
    relayable_raised_headers,
    under_caller_headers,
)
from litellm.proxy.common_utils.sse_keepalive import (
    wrap_passthrough_sse_bytes_with_keepalive_pings,
)
from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.proxy.hooks.max_budget_per_session_limiter import PROXY_MaxBudgetPerSessionHandler
from litellm.proxy.hooks.parallel_request_limiter_v3 import ParallelRequestLimiterHook, ResponsesWebSocketClose
from litellm.proxy.litellm_pre_call_utils import (  # noqa: F401  # legacy module exports
    ROUTER_RESERVED_METADATA_FIELDS,
    GuardrailRequestContext,
    LiteLLMProxyRequestSetup,
    _get_dynamic_logging_metadata,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _key_or_team_allows_client_pricing_override,  # pyright: ignore[reportPrivateUsage]  # reuse the proxy's pricing trust policy
    _strip_client_pricing_overrides,  # pyright: ignore[reportPrivateUsage]  # sanitize before trusted hooks add guardrail costs
    check_customer_request_model_access,
    configured_proxy_key_header,
    filter_iap_provider_headers,
    filter_iap_provider_query,
    get_chain_id_from_headers,
    get_dynamic_logging_metadata,  # pyright: ignore[reportPrivateUsage]  # shared proxy helper, same import style as _read_request_body above
    guardrail_request_context,
    key_disabled_callbacks_fields,
    matches_proxy_key_header,
    passthrough_request_headers,
    prepare_custom_guardrail_billing,
    redact_credential_headers,
    resolve_customer_request_usage,
    strip_client_guardrail_information,
)
from litellm.proxy.middleware.request_size_limit_middleware import websocket_message_exceeds_limit
from litellm.proxy.pass_through_endpoints.vector_store_fallbacks import (
    PASSTHROUGH_FALLBACK_STATE,
    VectorStorePassthroughPlan,
    send_with_vector_store_fallbacks,
)
from litellm.proxy.pricing_currency import PRICING_CURRENCY_FIELD
from litellm.proxy.route_llm_request import ProxyModelNotFoundError
from litellm.proxy.route_priority import (
    builtin_pass_through_routes_first,
    configured_pass_through_routes_first,
    shadowed_by_builtin_claim,
)
from litellm.proxy.spend_tracking.budget_reservation import release_or_invalidate_budget_reservation
from litellm.proxy.utils import normalize_route_for_root_path
from litellm.repositories.team_repository import TeamRepository
from litellm.secret_managers.main import get_secret_str
from litellm.types import utils as types_utils
from litellm.types.litellm_params import ProxyRequestState, wire_names
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_NAME_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_PRICING_STATE_KEY,
    LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY,
    ConfiguredWebSocketSession,
    DeploymentPricingResolver,
    EndpointType,
    PassthroughStandardLoggingPayload,
    WebSocketSessionMeter,
    WebSocketSessionUsage,
    WebsocketUpstreamFrameKind,
)
from litellm.types.proxy.auth.user_api_key_auth import COMMITTED_BUDGET_SPEND_PARAM
from litellm.types.proxy.carried_budget_state import CommittedBudgetSpend
from litellm.types.utils import TRUSTED_CALLBACK_VARS_FIELD, CallTypes, Usage

from .llm_provider_handlers.gemini_passthrough_logging_handler import is_code_assist_generation
from .llm_provider_handlers.tinyfish_passthrough_logging_handler import (
    is_tinyfish_agent_url,
)
from .llm_provider_handlers.vertex_ai_live_passthrough_logging_handler import (
    FORWARDED_LIVE_AUDIO_KWARG,
    NO_FORWARDED_LIVE_AUDIO,
    ForwardedLiveAudio,
    combined_live_audio,
    live_audio_of_client_frame,
)
from .llm_provider_handlers.vertex_passthrough_logging_handler import VertexPassthroughLoggingHandler
from .streaming_handler import PassThroughStreamingHandler
from .success_handler import PassThroughEndpointLogging
from .upstream_usage_headers import (
    UpstreamReportedUsage,
    apply_upstream_reported_model,
    apply_upstream_reported_operation,
    apply_upstream_reported_usage,
)

if TYPE_CHECKING:
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.proxy.utils import ProxyLogging

router: Final = APIRouter()

pass_through_endpoint_logging: Final = PassThroughEndpointLogging()

_METADATA_KEYS: Final = frozenset(("litellm_metadata", "metadata"))
_DECODED_JSON: Final = TypeAdapter(object)
_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])
_RELAY_HEADERS: Final = TypeAdapter(dict[str, str])
_RELAY_METADATA: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)
_KEPT_OUT_OF_LITELLM_PARAMS: Final = _METADATA_KEYS | frozenset(wire_names(ProxyRequestState))
_PRICING_MODEL_OVERRIDE_PARAMS: Final = frozenset(("base_model",))
ANTHROPIC_CLIENT_OAUTH_STATE_KEY: Final = "litellm_anthropic_client_oauth"


def _is_mergeable_client_metadata(key: str, value: object) -> bool:
    return (
        not key.startswith("user_api_key_")
        and key not in ROUTER_RESERVED_METADATA_FIELDS
        and key not in PROXY_STAMPED_AGENT_METADATA_KEYS
        and key
        not in (
            "used_client_oauth_token",
            "claude_subscription_usage",
            "routing_decision",
            "headers",
            SESSION_ID_INHERITED_METADATA_KEY,
        )
        and (key != "model_info" or isinstance(value, Mapping))
    )


def _invalid_request_body(reason: object) -> ProxyException:
    return ProxyException(
        message=f"Invalid JSON payload: {reason}",
        type="invalid_request_error",
        param="request_body",
        code=status.HTTP_400_BAD_REQUEST,
    )


def _python_literal_or_json(body: str) -> object:
    try:
        return _DECODED_JSON.validate_python(ast.literal_eval(body))
    except Exception:
        try:
            return _DECODED_JSON.validate_python(json.loads(body))
        except json.JSONDecodeError as error:
            raise _invalid_request_body(error) from error


def _request_body_fields(parsed: object) -> Mapping[str, object]:
    fields: Final = as_str_mapping(parsed)
    if fields is None:
        raise _invalid_request_body("expected an object")
    return fields


class _RegisteredPassThroughRoute(TypedDict):
    endpoint_id: ReadOnly[str]
    path: ReadOnly[str | None]
    type: ReadOnly[str]
    methods: ReadOnly[str | bool | list[str] | tuple[str, ...] | Mapping[str, object]]
    auth: ReadOnly[bool]
    auth_opt_out: NotRequired[ReadOnly[bool]]
    passthrough_params: ReadOnly[Mapping[str, object]]
    # methods a kept last working version leaves to the routes registered by the latest sync
    replaced_methods: NotRequired[ReadOnly[tuple[str, ...]]]
    # the same for requests below the path, which only another subpath route can answer
    replaced_subpath_methods: NotRequired[ReadOnly[tuple[str, ...]]]


# Global registry to track registered pass-through routes and prevent memory leaks
_registered_pass_through_routes: Final[dict[str, _RegisteredPassThroughRoute]] = {}


def get_response_body(response: httpx.Response) -> dict | None:
    try:
        return response.json()
    except Exception:
        return None


async def set_env_variables_in_header(custom_headers: Mapping[str, object] | None) -> dict[str, object] | None:
    """
    checks if any headers on config.yaml are defined as os.environ/COHERE_API_KEY etc

    only runs for headers defined on config.yaml

    example header can be

    {"Authorization": "Bearer os.environ/COHERE_API_KEY"}
    """
    if custom_headers is None:
        return None
    headers: Final[dict[str, object]] = {}
    for key, value in custom_headers.items():
        # langfuse Api requires base64 encoded headers - it's simpleer to just ask litellm users to set their langfuse public and secret keys
        # we can then get the b64 encoded keys here
        if key == "LANGFUSE_PUBLIC_KEY" or key == "LANGFUSE_SECRET_KEY":
            # langfuse requires b64 encoded headers - we construct that here
            _langfuse_public_key = custom_headers["LANGFUSE_PUBLIC_KEY"]
            _langfuse_secret_key = custom_headers["LANGFUSE_SECRET_KEY"]
            if isinstance(_langfuse_public_key, str) and _langfuse_public_key.startswith("os.environ/"):
                _langfuse_public_key = get_secret_str(_langfuse_public_key)
            if isinstance(_langfuse_secret_key, str) and _langfuse_secret_key.startswith("os.environ/"):
                _langfuse_secret_key = get_secret_str(_langfuse_secret_key)
            headers["Authorization"] = "Basic " + b64encode(
                f"{_langfuse_public_key}:{_langfuse_secret_key}".encode()
            ).decode("ascii")
        else:
            # for all other headers
            headers[key] = value
            if isinstance(value, str) and "os.environ/" in value:
                verbose_proxy_logger.debug("pass through endpoint - looking up 'os.environ/' variable")
                # get string section that is os.environ/
                start_index = value.find("os.environ/")
                _variable_name = value[start_index:]

                verbose_proxy_logger.debug(
                    "pass through endpoint - getting secret for variable name: %s",
                    _variable_name,
                )
                _secret_value = get_secret_str(_variable_name)
                if _secret_value is not None:
                    new_value = value.replace(_variable_name, _secret_value)
                    headers[key] = new_value
    return headers


class _AdapterCompletionRouter(Protocol):
    @property
    def aadapter_completion(self) -> Callable[..., Coroutine[object, object, object]]: ...


async def _adapter_request_fields(request: Request, litellm_call_id: str) -> Mapping[str, object]:
    if parses_request_body_like_route():
        return {**JSON_OBJECT.validate_python(await _read_request_body(request)), "litellm_call_id": litellm_call_id}
    body_str: Final = (await request.body()).decode()
    return {**_request_body_fields(_python_literal_or_json(body_str)), "litellm_call_id": litellm_call_id}


async def chat_completion_pass_through_endpoint(
    fastapi_response: Response,
    request: Request,
    adapter_id: str,
    user_api_key_dict: UserAPIKeyAuth,
) -> object:
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    litellm_call_id: Final = resolve_litellm_call_id(request.headers.get("x-litellm-call-id"))
    data = {"litellm_call_id": litellm_call_id}
    try:
        data = dict(await _adapter_request_fields(request, litellm_call_id))  # rebind-ok: the one request dict

        data["adapter_id"] = adapter_id

        await refuse_s3_media_the_key_may_not_read(
            data, user_api_key_dict, general_settings, proxy_logging_obj.get_proxy_hook("managed_files")
        )

        verbose_proxy_logger.debug("Request received by LiteLLM:\n%s", data)
        data["model"] = (
            general_settings.get("completion_model", None)  # server default
            or user_model  # model name passed via cli args
            or data.get("model", None)  # default passed in http request
        )
        if user_model:
            data["model"] = user_model

        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )

        # override with user settings, these are params passed via cli
        if user_temperature:
            data["temperature"] = user_temperature
        if user_request_timeout:
            data["request_timeout"] = user_request_timeout
        if user_max_tokens:
            data["max_tokens"] = user_max_tokens
        if user_api_base:
            data["api_base"] = user_api_base

        ### MODEL ALIAS MAPPING ###
        # check if model name in model alias map
        # get the actual model name
        if data["model"] in litellm.model_alias_map:
            data["model"] = litellm.model_alias_map[data["model"]]

        # Check key-specific aliases
        if (
            isinstance(data["model"], str)
            and user_api_key_dict.aliases
            and isinstance(user_api_key_dict.aliases, dict)
            and data["model"] in user_api_key_dict.aliases
        ):
            data["model"] = user_api_key_dict.aliases[data["model"]]

        ### CALL HOOKS ### - modify incoming data before calling the model
        data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=user_api_key_dict, data=data, call_type="text_completion"
        )

        ### ROUTE THE REQUESTs ###
        router_model_names: Final = llm_router.registry().names(kind="group_set") if llm_router is not None else []
        # skip router if user passed their key
        request_fields: Final = _REQUEST_FIELDS.validate_python(data)
        if not is_blank_credential(request_fields.get("api_key")):
            llm_response = asyncio.create_task(litellm.aadapter_completion(**data))
        elif (
            llm_router is not None
            and data["model"] is not None
            and llm_router.registry().resolve(data["model"], kind="recognized")
        ):
            adapter_router = require_attributes(llm_router, _AdapterCompletionRouter, "aadapter_completion")
            llm_response = asyncio.create_task(adapter_router.aadapter_completion(**data))
        elif (
            llm_router is not None
            and data["model"] not in router_model_names
            and (
                llm_router.settings().default_deployment is not None
                or len(llm_router.registry().patterns().patterns) > 0
            )
        ):  # check for wildcard routes or default deployment before checking deployment_names
            adapter_router = require_attributes(llm_router, _AdapterCompletionRouter, "aadapter_completion")
            llm_response = asyncio.create_task(adapter_router.aadapter_completion(**data))
        elif llm_router is not None and data["model"] in llm_router.registry().names(
            kind="deployment_names"
        ):  # model in router deployments, calling a specific deployment on the router (lowest priority)
            adapter_router = require_attributes(llm_router, _AdapterCompletionRouter, "aadapter_completion")
            llm_response = asyncio.create_task(adapter_router.aadapter_completion(**data, specific_deployment=True))
        elif user_model is not None:  # `litellm --model <your-model-name>`
            llm_response = asyncio.create_task(litellm.aadapter_completion(**data))
        else:
            raise ProxyModelNotFoundError(
                route="completion", model_name=data.get("model", ""), retryable_with_model_read_through=False
            )

        # Await the llm_response task
        response: Final = await llm_response

        hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
        model_id: Final = hidden_params.get("model_id", None) or ""
        cache_key: Final = hidden_params.get("cache_key", None) or ""
        api_base: Final = hidden_params.get("api_base", None) or ""
        response_cost: Final = hidden_params.get("response_cost", None) or ""

        ### ALERTING ###
        asyncio.create_task(proxy_logging_obj.update_request_status(litellm_call_id=litellm_call_id, status="success"))

        verbose_proxy_logger.debug("final response: %s", response)

        fastapi_response.headers.update(
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                model_id=model_id,
                cache_key=cache_key,
                api_base=api_base,
                version=version,
                response_cost=response_cost,
            )
        )

        verbose_proxy_logger.debug("\nResponse from Litellm:\n%s", response)
        return response
    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict, original_exception=e, request_data=data
        )
        log_llm_api_exception(e, litellm_call_id)
        error_msg: Final = f"{e}"
        raise ProxyException(
            message=getattr(e, "message", error_msg),
            type=openai_error_type(e, error_status_code(e, 500)),
            param=openai_error_param(e),
            headers=under_caller_headers(relayable_raised_headers(e), litellm_call_id_headers(litellm_call_id) or {}),
            code=error_status_code(e, 500),
        )


async def _send_with_redirect_check(
    async_client: httpx.AsyncClient, request: httpx.Request, *, stream: bool, validate_redirects: bool
) -> httpx.Response:
    if not validate_redirects:
        return await async_client.send(request, stream=stream)
    try:
        return await async_safe_send(async_client, request, stream=stream)
    except SSRFError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid redirect target: {e}"},
        )


_PASS_THROUGH_REQUEST_STATE_KEYS: Final = (
    PASSTHROUGH_FALLBACK_STATE,
    LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY,
    LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_NAME_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_PRICING_STATE_KEY,
)


def _clear_pass_through_request_state(state: object) -> None:
    for key in _PASS_THROUGH_REQUEST_STATE_KEYS:
        if hasattr(state, key):
            delattr(state, key)


def _is_provider_payload(request: Request) -> bool:
    return is_opaque_pass_through_request(get_request_route(request), request.headers.get("content-type", ""))


class HttpPassThroughEndpointHelpers(BasePassthroughUtils):
    @staticmethod
    def get_response_headers(
        headers: httpx.Headers,
        litellm_call_id: str | None = None,
        custom_headers: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        # Exclude headers that uvicorn writes itself (server, date) and
        # encoding/length headers that don't survive re-serialization.
        # If we forward the upstream's Server header, uvicorn adds its
        # own and strict HTTP parsers (e.g. aiohttp) reject the
        # response with "Duplicate 'Server' header found".
        excluded_headers: Final = {
            "transfer-encoding",
            "content-encoding",
            "content-length",
            "server",
            "date",
            "connection",
            "keep-alive",
        }

        return_headers: Final = {key: value for key, value in headers.items() if key.lower() not in excluded_headers}
        if litellm_call_id:
            return_headers["x-litellm-call-id"] = litellm_call_id
        if custom_headers:
            # Ensure custom headers don't override actual upstream response headers or let framework defaults (like content-length: 0) interfere.
            sanitized_custom_headers: Final = {
                key: value for key, value in custom_headers.items() if key.lower() not in excluded_headers
            }
            return_headers.update(sanitized_custom_headers)

        return return_headers

    @staticmethod
    def get_endpoint_type(url: str, custom_llm_provider: str | None = None) -> EndpointType:
        parsed_url: Final = urlparse(url)
        if custom_llm_provider == "gemini" and is_code_assist_generation(url):
            return EndpointType.GEMINI
        if custom_llm_provider == "chatgpt":
            return EndpointType.OPENAI
        if custom_llm_provider in ("eu_jev", "laya", "bespoke") and parsed_url.path.removesuffix("/").endswith(
            "/v1/systemone"
        ):
            return EndpointType.DECISIONS
        if (
            ("generateContent") in url
            or ("streamGenerateContent") in url
            or ("rawPredict") in url
            or ("streamRawPredict") in url
        ):
            return EndpointType.VERTEX_AI
        elif is_anthropic_messages_url(url):
            return EndpointType.ANTHROPIC
        elif (
            parsed_url.hostname == "api.openai.com"
            or parsed_url.hostname == "openai.azure.com"
            or (parsed_url.hostname and "openai.com" in parsed_url.hostname)
        ):
            return EndpointType.OPENAI
        elif is_tinyfish_agent_url(url):
            return EndpointType.TINYFISH
        return EndpointType.GENERIC

    @staticmethod
    async def non_streaming_http_request_handler(
        request: Request,
        async_client: httpx.AsyncClient,
        url: httpx.URL,
        headers: dict,
        requested_query_params: dict | None = None,
        _parsed_body: Mapping[str, object] | None = None,
        forward_multipart: bool = False,
        validate_redirects: bool = False,
        raw_body: str | bytes | None = None,
        raw_response: bool = False,
    ) -> httpx.Response:
        """
        Handle non-SSE HTTP requests

        Handles special cases when GET requests, multipart/form-data requests, and generic httpx requests.

        GET and generic requests are sent with httpx stream semantics so the caller can
        decide from the response headers whether to buffer the body (JSON, inspected for
        logging/guardrails) or relay it to the client without materializing it in memory
        (LIT-4009: large batch results files must not be buffered in proxy RSS).
        """
        fallback_plan: Final[object] = getattr(getattr(request, "state", None), PASSTHROUGH_FALLBACK_STATE, None)
        if isinstance(fallback_plan, VectorStorePassthroughPlan):
            fallback_request: Final = async_client.build_request(
                request.method,
                url,
                headers=headers,  # pyright: ignore[reportUnknownArgumentType]  # legacy shared sender accepts untyped headers
                params=requested_query_params,  # pyright: ignore[reportUnknownArgumentType]  # legacy shared sender accepts untyped query parameters
                content=raw_body,
                json=_parsed_body if raw_body is None and request.method != "GET" else None,
            )
            return await send_with_vector_store_fallbacks(async_client, fallback_request, fallback_plan)
        if raw_body is not None:
            raw_request: Final = async_client.build_request(
                request.method,
                url,
                headers=headers,  # pyright: ignore[reportUnknownArgumentType]  # legacy shared sender accepts untyped headers
                params=requested_query_params,  # pyright: ignore[reportUnknownArgumentType]  # legacy shared sender accepts untyped query parameters
                content=raw_body,
            )
            if validate_redirects and not raw_response:
                return await _send_with_redirect_check(async_client, raw_request, stream=True, validate_redirects=True)
            return await async_client.send(
                raw_request,
                stream=True,
                follow_redirects=False if raw_response else httpx.USE_CLIENT_DEFAULT,
            )
        if request.method == "GET":
            get_request: Final = async_client.build_request(
                request.method,
                url,
                headers=headers,
                params=requested_query_params,
            )
            return await _send_with_redirect_check(
                async_client, get_request, stream=True, validate_redirects=validate_redirects
            )
        if HttpPassThroughEndpointHelpers.is_multipart(request) is True and forward_multipart:
            # Forward multipart via make_multipart_http_request even when _parsed_body is
            # non-empty (pass_through_request always injects litellm_logging_obj, etc.).
            # forward_multipart is False when custom_body was supplied (JSON body despite
            # multipart content-type) — those requests use the generic json= path.
            return await HttpPassThroughEndpointHelpers.make_multipart_http_request(
                request=request,
                async_client=async_client,
                url=url,
                headers=headers,
                requested_query_params=requested_query_params,
                validate_redirects=validate_redirects,
            )
        generic_request: Final = async_client.build_request(
            request.method,
            url,
            headers=headers,
            params=requested_query_params,
            json=_parsed_body,
        )
        return await _send_with_redirect_check(
            async_client, generic_request, stream=True, validate_redirects=validate_redirects
        )

    @staticmethod
    def is_multipart(request: Request) -> bool:
        """Check if the request is a multipart/form-data request"""
        return "multipart/form-data" in request.headers.get("content-type", "")

    @staticmethod
    async def _build_request_files_from_upload_file(
        upload_file: UploadFile | StarletteUploadFile,
    ) -> tuple[str | None, bytes, str | None]:
        """Build a request files dict from an UploadFile object"""
        file_content: Final = await upload_file.read()
        return (upload_file.filename, file_content, upload_file.content_type)

    @staticmethod
    async def make_multipart_http_request(
        request: Request,
        async_client: httpx.AsyncClient,
        url: httpx.URL,
        headers: dict,
        requested_query_params: dict | None = None,
        stream: bool = False,
        validate_redirects: bool = False,
    ) -> httpx.Response:
        """Process multipart/form-data requests, handling both files and form fields.

        Iterates ``form.multi_items()`` rather than ``form.items()`` so repeated
        field names (e.g. several ``-F file=@...`` parts) are all forwarded;
        ``items()`` collapses duplicate keys to the last value. Files go out as a
        list of ``(field_name, (filename, content, content_type))`` tuples and
        repeated non-file fields are grouped into list values, both of which httpx
        encodes as separate multipart parts. A form with no file parts is sent
        entirely through ``files`` as ``(field_name, (None, value))`` tuples,
        because httpx downgrades a file-less ``data=`` payload to
        application/x-www-form-urlencoded.
        """
        form_items: Final = (await request.form()).multi_items()

        files: Final = [
            (
                field_name,
                await HttpPassThroughEndpointHelpers._build_request_files_from_upload_file(upload_file=field_value),
            )
            for field_name, field_value in form_items
            if isinstance(field_value, (StarletteUploadFile, UploadFile))
        ]

        non_file_items: Final = tuple(
            (field_name, field_value)
            for field_name, field_value in form_items
            if not isinstance(field_value, (StarletteUploadFile, UploadFile))
        )
        field_order: Final = {
            field_name: index
            for index, field_name in enumerate(dict.fromkeys(field_name for field_name, _ in non_file_items))
        }
        form_data_dict: Final = {
            field_name: [value for _, value in group]
            for field_name, group in groupby(
                sorted(non_file_items, key=lambda item: field_order[item[0]]),
                key=lambda item: item[0],
            )
        }

        multipart_files: Final = (
            files if files else tuple((field_name, (None, field_value)) for field_name, field_value in non_file_items)
        )
        multipart_data: Final = form_data_dict if files else None

        # Remove content-type header - httpx will set it correctly with the new boundary
        # when it creates the multipart body from files/data parameters
        headers_copy: Final = headers.copy()
        headers_copy.pop("content-type", None)

        # httpx.AsyncClient.request() does not accept stream=; use send() for streaming.
        if stream or validate_redirects:
            req: Final = async_client.build_request(
                request.method,
                url,
                headers=headers_copy,
                params=requested_query_params,
                files=multipart_files,
                data=multipart_data,
            )
            return await _send_with_redirect_check(
                async_client, req, stream=stream, validate_redirects=validate_redirects
            )

        return await async_client.request(
            method=request.method,
            url=url,
            headers=headers_copy,
            params=requested_query_params,
            files=multipart_files,
            data=multipart_data,
        )

    @staticmethod
    def init_kwargs_for_pass_through_endpoint(
        request: Request,
        user_api_key_dict: UserAPIKeyAuth,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
        logging_obj: LiteLLMLoggingObj,
        _parsed_body: dict[str, object] | None = None,
        litellm_call_id: str | None = None,
        customer_usage: ResolvedCustomerUsage | None = None,
        websocket_session_id: str | None = None,
    ) -> dict:
        """
        Filter out litellm params from the request body
        """
        from litellm.proxy.proxy_server import llm_router

        _parsed_body = _parsed_body or {}
        parsed_body_typed: Final[Mapping[str, object]] = cast(Mapping[str, object], _parsed_body)  # cast-ok: json
        server_marker_free_body: Final = without_server_streaming_classification(parsed_body_typed)
        # The marker-free body must propagate through the caller's request dict, so
        # downstream guardrail scans and snapshots never observe the server streaming marker.
        _parsed_body.clear()
        _parsed_body.update(server_marker_free_body)
        managed_model: Final = get_model_from_request(
            request_data=_parsed_body,
            route=get_request_route(request),
            request_headers=request.headers,
            request_query_params=request.query_params,
            llm_router=llm_router,
            request=request,
            team_id=user_api_key_dict.team_id,
        )

        litellm_keys_in_body: Final = MappingProxyType(
            {k: _parsed_body.pop(k) for k in types_utils.all_litellm_params if k in _parsed_body}
        )
        kept_out_of_litellm_params: Final = (
            _KEPT_OUT_OF_LITELLM_PARAMS
            if _key_or_team_allows_client_pricing_override(user_api_key_dict)
            else _KEPT_OUT_OF_LITELLM_PARAMS | _PRICING_MODEL_OVERRIDE_PARAMS
        )
        litellm_params_in_body: Final = MappingProxyType(
            {k: v for k, v in litellm_keys_in_body.items() if k not in kept_out_of_litellm_params}
        )

        _metadata = dict(
            LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_dict)
        )

        litellm_metadata: Final = litellm_keys_in_body.get("litellm_metadata")
        metadata: Final = litellm_keys_in_body.get("metadata")
        for client_metadata in (litellm_metadata, metadata):
            if isinstance(client_metadata, dict):
                _metadata.update(
                    {
                        k: v
                        for k, v in cast(Mapping[str, object], client_metadata).items()  # cast-ok: json
                        if _is_mergeable_client_metadata(k, v)
                    }
                )

        spend_logs_metadata: Final = LiteLLMProxyRequestSetup.get_spend_logs_metadata_from_request_headers(
            request.headers
        )
        if spend_logs_metadata is not None:
            _metadata["spend_logs_metadata"] = spend_logs_metadata

        _metadata = _apply_key_team_project_controls(user_api_key_dict=user_api_key_dict, metadata=_metadata)
        native_soniox: Final = request.method == "WEBSOCKET" and user_api_key_dict.request_route == "/soniox"
        _metadata = _update_metadata_with_tags_in_header(
            request=request,
            metadata=_metadata,
            strip_system_tags=native_soniox,
        )

        # Set internal keys after merging client-supplied metadata so a request
        # body that mirrors them cannot clobber the authenticated key, the real
        # parent span, or the proxy's own session-id decision.
        _metadata.pop(SESSION_ID_OMITTED_METADATA_KEY, None)
        _metadata["user_api_key"] = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
        _metadata["litellm_parent_otel_span"] = user_api_key_dict.parent_otel_span
        _metadata["user_api_key_budget_reservation"] = user_api_key_dict.budget_reservation
        _metadata[MODEL_ACCESS_GROUP_METADATA_KEY] = user_api_key_dict.matched_model_access_groups
        _metadata["user_api_key_metadata"] = _metadata["user_api_key_auth_metadata"]
        _metadata["user_api_key_team_metadata"] = strip_callback_config(user_api_key_dict.team_metadata)
        if customer_usage is not None:
            _metadata[CUSTOMER_USAGE_METADATA_KEY] = customer_usage.attribution.model_dump_json()
        if websocket_session_id is not None:
            _metadata["session_id"] = websocket_session_id
        if native_soniox:
            _metadata["agent_id"] = user_api_key_dict.agent_id
        # The per-model budget counters are keyed off these. get_sanitized_user_information_from_key
        # returns StandardLoggingUserAPIKeyMetadata, which carries no budget field, so without this
        # the post-call increment finds nothing and every passthrough request goes untracked and
        # unenforced. Set after the client merge so a request body cannot supply its own budget.
        #
        # Only for the built-in provider routes. `get_model_from_request` returns
        # None for a user-defined pass-through, deliberately: the client's `model`
        # goes upstream unchanged, so it names an UPSTREAM model rather than a
        # LiteLLM-managed one. Enforcement is therefore skipped on those routes, and
        # charging a counter anyway would track spend that nothing can refuse, and
        # would attribute it to a budget the operator scoped to a LiteLLM model that
        # merely shares the name.
        if not request_dispatched_to_pass_through_endpoint(request):
            _metadata["model_group"] = managed_model if isinstance(managed_model, str) else None
            _metadata["user_api_key_model_max_budget"] = user_api_key_dict.model_max_budget
            _metadata["user_api_key_team_model_max_budget"] = user_api_key_dict.team_model_max_budget
            _metadata["user_api_key_user_model_max_budget"] = user_api_key_dict.user_model_max_budget
            _metadata["user_api_key_team_member_model_max_budget"] = user_api_key_dict.team_member_model_max_budget
            _metadata["user_api_key_end_user_model_max_budget"] = user_api_key_dict.end_user_model_max_budget
            _metadata["user_api_key_organization_model_max_budgets"] = user_api_key_dict.organization_model_max_budgets
            _metadata["user_api_key_project_model_max_budgets"] = user_api_key_dict.project_model_max_budgets
            _metadata["user_api_key_tag_model_max_budgets"] = user_api_key_dict.tag_model_max_budgets
        else:
            for field in (
                "user_api_key_model_max_budget",
                "user_api_key_team_model_max_budget",
                "user_api_key_user_model_max_budget",
                "user_api_key_end_user_model_max_budget",
                "user_api_key_organization_model_max_budgets",
                "user_api_key_project_model_max_budgets",
                "user_api_key_tag_model_max_budgets",
            ):
                _metadata.pop(field, None)
        _metadata.update(
            LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_dict)
        )
        _request_state: Final = getattr(request, "state", None)
        client_oauth: Final = getattr(_request_state, ANTHROPIC_CLIENT_OAUTH_STATE_KEY, None)
        if isinstance(client_oauth, bool):
            _metadata["used_client_oauth_token"] = client_oauth
        deployment_model_info: Final = getattr(
            _request_state, LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY, None
        )
        if isinstance(deployment_model_info, Mapping):
            _metadata["model_info"] = dict(deployment_model_info)
        deployment_model_name: Final = getattr(
            _request_state, LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_NAME_STATE_KEY, None
        )
        if isinstance(deployment_model_name, str):
            _metadata["deployment_model_name"] = deployment_model_name
        deployment_pricing: Final = getattr(_request_state, LITELLM_PASS_THROUGH_DEPLOYMENT_PRICING_STATE_KEY, None)
        priced_model_info: Final = (
            deployment_pricing.resolve(server_marker_free_body)
            if isinstance(deployment_pricing, DeploymentPricingResolver)
            else None
        )
        if priced_model_info is not None:
            _metadata["model_info"] = dict(priced_model_info)

        kwargs: Final = {
            "litellm_params": {
                **litellm_params_in_body,
                "metadata": _metadata,
                LENS_LOGGING_POLICY_PARAM: lens_policy_for_auth(user_api_key_dict),
                COMMITTED_BUDGET_SPEND_PARAM: user_api_key_dict.committed_budget_spend or CommittedBudgetSpend(),
                "proxy_server_request": {
                    "url": str(request.url),
                    "method": request.method,
                    "body": copy.copy(_parsed_body),  # use copy instead of deepcopy
                    "headers": redact_credential_headers(request.headers),
                },
            },
            "call_type": "pass_through_endpoint",
            "litellm_call_id": litellm_call_id,
            "passthrough_logging_payload": passthrough_logging_payload,
        }

        logging_obj.model_call_details["passthrough_logging_payload"] = passthrough_logging_payload

        return kwargs

    _init_kwargs_for_pass_through_endpoint = init_kwargs_for_pass_through_endpoint

    @staticmethod
    def construct_target_url_with_subpath(base_target: str, subpath: str, include_subpath: bool | None) -> str:
        """
        Helper function to construct the full target URL with subpath handling.

        Args:
            base_target: The base target URL
            subpath: The captured subpath from the request
            include_subpath: Whether to include the subpath in the target URL

        Returns:
            The constructed full target URL
        """
        if not include_subpath:
            return base_target

        if not subpath:
            return base_target

        target_root: Final = base_target if base_target.endswith("/") else base_target + "/"
        return target_root + HttpPassThroughEndpointHelpers.resolve_subpath(subpath)

    @staticmethod
    def resolve_subpath(subpath: str) -> str:
        """
        ``subpath`` with ``.``, ``..`` and empty segments resolved, so it cannot climb above the target the
        operator configured. A trailing slash is kept since some upstreams treat `/foo` and `/foo/` differently.
        """
        resolved: Final = posixpath.normpath("/" + subpath.removeprefix("/")).lstrip("/")
        return resolved + "/" if resolved and subpath.endswith("/") else resolved

    @staticmethod
    def forwarded_route(endpoint_path: str, subpath: str) -> str:
        """
        The proxy route as the upstream sees it: the subpath resolved like the forwarder resolves it, then
        parsed by ``httpx`` like the forwarded URL is, so a decoded ``?`` or ``#`` ends the path there too.
        """
        route: Final = f"{endpoint_path.rstrip('/')}/{HttpPassThroughEndpointHelpers.resolve_subpath(subpath)}"
        try:
            return httpx.URL(route).path
        except httpx.InvalidURL:
            return route

    @staticmethod
    def join_base_and_endpoint_path(base_url: httpx.URL, endpoint_path: str) -> str:
        """
        Combine the path component of ``base_url`` with ``endpoint_path``.

        Preserves any path prefix configured on the base URL and resolves
        ``..`` segments in the endpoint so the result stays within the base
        path. A trailing slash on ``endpoint_path`` is preserved.
        """
        trailing_slash: Final = endpoint_path.endswith("/")
        base_path = base_url.path or ""
        if not base_path or base_path == "/":
            normalized_endpoint = posixpath.normpath("/" + endpoint_path.lstrip("/"))
            if trailing_slash and normalized_endpoint != "/":
                normalized_endpoint += "/"
            return normalized_endpoint

        base_path = base_path.rstrip("/")
        clean_endpoint: Final = endpoint_path.lstrip("/")
        combined = posixpath.normpath(base_path + "/" + clean_endpoint)
        # If normalization climbs out of the base path, fall back to base.
        if combined != base_path and not combined.startswith(base_path + "/"):
            return base_path + "/"
        if trailing_slash and not combined.endswith("/"):
            combined += "/"
        return combined

    @staticmethod
    def update_stream_param_based_on_request_body(
        parsed_body: dict,
        stream: bool | None = None,
    ) -> bool | None:
        """
        If stream is provided in the request body, use it.
        Otherwise, use the stream parameter passed to the `pass_through_request` function
        """
        if "stream" in parsed_body:
            return parsed_body.get("stream", stream)
        return stream

    _update_stream_param_based_on_request_body = update_stream_param_based_on_request_body


def _carry_guardrail_logging_info(request_data: dict[str, object], guardrail_data: dict | None) -> None:
    """Copy guardrail logging entries from ``guardrail_data`` onto ``request_data``.

    Post-call guardrails run against a throwaway ``hook_data`` dict (its
    ``metadata`` is what ``_init_kwargs_for_pass_through_endpoint`` already
    stripped off ``_parsed_body``), so a block records the
    ``standard_logging_guardrail_information`` there and not on the dict the
    failure handler forwards to ``post_call_failure_hook``. Without this the
    otel guardrail span is emitted on allow but missing on block. Carry the
    entries over so the failure path matches the unified path.
    """
    if guardrail_data is None:
        return
    source_key: Final = get_metadata_variable_name_from_kwargs(guardrail_data)
    source_metadata: Final = guardrail_data.get(source_key) or {}
    entries: Final = source_metadata.get("standard_logging_guardrail_information")
    if not entries:
        return

    _, metadata = get_or_create_metadata_bucket(request_data)
    metadata.setdefault("standard_logging_guardrail_information", list(entries))


_GOOGLE_PASSTHROUGH_PROVIDERS: Final = frozenset(
    (litellm.LlmProviders.GEMINI.value, litellm.LlmProviders.VERTEX_AI.value)
)


def _passthrough_google_provider(url_route: str, custom_llm_provider: str | None) -> str | None:
    if custom_llm_provider is not None:
        return custom_llm_provider if custom_llm_provider in _GOOGLE_PASSTHROUGH_PROVIDERS else None
    if VertexPassthroughLoggingHandler.is_google_ai_url(url_route):
        return VertexPassthroughLoggingHandler.custom_llm_provider_from_url(url_route)
    return None


_OPERATION_POLL_SUFFIX: Final = re.compile(r"/operations/[^/]+$")


def _without_operation_poll_suffix(model: str | None) -> str | None:
    return _OPERATION_POLL_SUFFIX.sub("", model) if model else model


def _passthrough_google_model(url_route: str, google_provider: str | None) -> str | None:
    match google_provider:
        case "gemini":
            return _without_operation_poll_suffix(get_vertex_model_id_from_url(urlparse(url_route).path))
        case "vertex_ai":
            return _without_operation_poll_suffix(VertexPassthroughLoggingHandler.model_from_url_route(url_route))
        case _:
            return None


def _websocket_failure_body(
    model: str | None, kwargs: Mapping[str, object], *, has_configured_session: bool
) -> Mapping[str, object] | None:
    if not has_configured_session:
        return None if model is None else {"model": model}
    # The failure hook rebuilds litellm_params.metadata from the request metadata.
    routed: Final = _json_object(_json_object(kwargs.get("litellm_params")).get("metadata"))
    return MappingProxyType(
        {
            **({"model": model} if model is not None else {}),
            "metadata": {
                field: routed[field]
                for field in ("model_info", "model_group", MODEL_ACCESS_GROUP_METADATA_KEY)
                if field in routed
            },
        }
    )


def _build_passthrough_failure_request_payload(
    parsed_body: Mapping[str, object] | None,
    kwargs: Mapping[str, object] | None,
    logging_obj: LiteLLMLoggingObj | None,
    custom_llm_provider: str | None,
    upstream_usage: UpstreamReportedUsage | None = None,
    url: httpx.URL | None = None,
    upstream_model: str | None = None,
    builtin_provider_route: bool = False,
    websocket_session_id: str | None = None,
) -> dict[str, object]:
    """Build the ``request_data`` dict passed to ``post_call_failure_hook``.

    Shared by the outer exception handler (LiteLLM-internal failures) and
    upstream HTTP error logging, so both failure paths report the same shape
    of request data (model, custom_llm_provider, litellm_logging_obj, ...).

    ``upstream_usage`` carries the cost and tokens an upstream reported on an
    error response. Spend tracking only attributes a recovered cost when it
    comes paired with a usage object, so both keys are written together.
    ``upstream_model`` is the model name the upstream reported, which replaces
    the body's ``model`` on the failure row just as it does on a success row.
    ``builtin_provider_route`` lets a Gemini or Vertex URL name the failure's
    model and provider. A user-defined route never gets that, since its URL
    names an upstream model rather than a LiteLLM-managed one.
    """
    request_payload: Final = dict(parsed_body) if parsed_body is not None else {}
    if kwargs:
        request_payload.update(_json_object(_DECODED_JSON.validate_python(kwargs)))
    if websocket_session_id is not None:
        request_payload["metadata"] = {
            **_json_object(request_payload.get("metadata")),
            "session_id": websocket_session_id,
        }
        request_payload["litellm_trace_id"] = websocket_session_id
    if logging_obj is not None:
        request_payload["litellm_logging_obj"] = logging_obj
        logging_litellm_params: Final = _json_object(logging_obj.model_call_details.get("litellm_params"))
        existing_litellm_params: Final = _json_object(request_payload.get("litellm_params"))
        api_base: Final = logging_litellm_params.get("api_base")
        if isinstance(api_base, str) and api_base and "api_base" not in existing_litellm_params:
            request_payload["litellm_params"] = {**existing_litellm_params, "api_base": api_base}
    url_route: Final = str(url) if url is not None else ""
    google_provider: Final = (
        _passthrough_google_provider(url_route, custom_llm_provider) if builtin_provider_route else None
    )
    if "model" not in request_payload:
        request_payload["model"] = _passthrough_google_model(url_route, google_provider) or ""
    resolved_provider: Final = custom_llm_provider or google_provider
    request_payload.pop("custom_llm_provider", None)
    if resolved_provider:
        request_payload["custom_llm_provider"] = resolved_provider
    if upstream_usage is not None:
        request_payload["response_cost"] = upstream_usage.response_cost or 0.0
        request_payload["combined_usage_object"] = Usage(total_tokens=upstream_usage.total_tokens or 0)
    if upstream_model is not None:
        request_payload["model"] = upstream_model
    return request_payload


@dataclass(frozen=True, slots=True)
class TeamCallbackWiring:
    success_callbacks: "list[str | Callable[..., object] | CustomLogger] | None" = None  # mutable-ok: Logging init arg
    failure_callbacks: "list[str | Callable[..., object] | CustomLogger] | None" = None  # mutable-ok: Logging init arg
    logging_kwargs: dict[str, object] | None = None  # mutable-ok: Logging.__init__ arg


def resolve_team_callback_wiring(
    user_api_key_dict: UserAPIKeyAuth,
    proxy_config: "ProxyConfig",
    route_description: str,
) -> TeamCallbackWiring:
    """Resolve key/team dynamic logging callbacks for a passthrough request.

    Mirrors add_litellm_data_to_request: callback_vars are unpacked top-level
    (read by initialize_standard_callback_dynamic_params) and also stamped on
    the proxy-owned trusted-vars field (read by get_trusted_callback_params).

    Fails open: a callback resolution or validation error is logged at error
    level and the request proceeds without dynamic callbacks, since a broken
    logging config must not fail the customer's upstream call (and the
    websocket is already accepted by the time this runs on that path). The
    env-reference check runs here because the deprecated callback_settings
    branch skips AddTeamCallback validation, and Logging.__init__ would
    otherwise reject the vars mid-request.
    """
    try:
        callback_settings_obj: Final = get_dynamic_logging_metadata(
            user_api_key_dict=user_api_key_dict, proxy_config=proxy_config
        )
        if callback_settings_obj and callback_settings_obj.callback_vars:
            for item in callback_settings_obj.callback_vars.items():
                validate_no_callback_env_reference(item[0], item[1], source="key/team callback metadata")
    except Exception:  # noqa: BLE001 - a broken logging config must never fail the passthrough request
        verbose_proxy_logger.exception(
            "%s: failed to resolve team logging callbacks, continuing without them",
            route_description,
        )
        return TeamCallbackWiring()
    if callback_settings_obj is None:
        return TeamCallbackWiring()
    callback_vars: Final = callback_settings_obj.callback_vars
    success_callbacks: Final = callback_settings_obj.success_callback
    failure_callbacks: Final = callback_settings_obj.failure_callback
    logging_kwargs: Final[dict[str, object] | None] = (  # mutable-ok: Logging.__init__ arg
        None
        if not callback_vars
        else {
            **callback_vars,
            TRUSTED_CALLBACK_VARS_FIELD: callback_vars,
            "metadata": {},
            "model_info": {},
        }
    )
    return TeamCallbackWiring(
        success_callbacks=None if success_callbacks is None else [*success_callbacks],
        failure_callbacks=None if failure_callbacks is None else [*failure_callbacks],
        logging_kwargs=logging_kwargs,
    )


def _request_callback_wiring(
    user_api_key_dict: UserAPIKeyAuth, proxy_config: "ProxyConfig", route_description: str
) -> TeamCallbackWiring:
    wiring: Final = resolve_team_callback_wiring(user_api_key_dict, proxy_config, route_description)
    fields: Final = {**(wiring.logging_kwargs or {}), **key_disabled_callbacks_fields(user_api_key_dict)}
    return replace(wiring, logging_kwargs={"metadata": {}, "model_info": {}, **fields} if fields else None)


def _truncate_upstream_error_body(body: str) -> str:
    if len(body) <= PASSTHROUGH_UPSTREAM_ERROR_BODY_MAX_LOG_CHARS:
        return body
    return (
        f"{body[:PASSTHROUGH_UPSTREAM_ERROR_BODY_MAX_LOG_CHARS]}... "
        f"(truncated at {PASSTHROUGH_UPSTREAM_ERROR_BODY_MAX_LOG_CHARS} chars)"
    )


def _sanitize_upstream_error_body(body: str) -> str:
    return " ".join("".join(char if char.isprintable() else " " for char in body).split())


class _PrefixReplayStream(httpx.AsyncByteStream):
    def __init__(self, prefix: bytes, rest: AsyncIterator[bytes], upstream: httpx.Response) -> None:
        self._prefix: Final = prefix
        self._rest: Final = rest
        self._upstream: Final = upstream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._prefix:
            yield self._prefix
        async for chunk in self._rest:
            yield chunk

    async def aclose(self) -> None:
        await self._upstream.aclose()


async def _no_more_chunks() -> AsyncIterator[bytes]:
    return
    yield b""


async def _read_error_body_preview(
    stream: AsyncIterator[bytes],
) -> tuple[bytes, AsyncIterator[bytes]]:
    collected: Final[list[bytes]] = []  # mutable-ok: accumulated until the preview byte budget, then joined once
    total = 0  # rebind-ok: running byte count against the preview budget
    try:
        async for chunk in stream:
            collected.append(chunk)
            total += len(chunk)
            if total > PASSTHROUGH_UPSTREAM_ERROR_BODY_MAX_LOG_CHARS:
                break
    except httpx.HTTPError as err:
        partial: Final = b"".join(collected)
        verbose_proxy_logger.warning(
            "pass_through_endpoint: upstream error body read failed after %d bytes: %s",
            len(partial),
            type(err).__name__,
        )
        return partial, _no_more_chunks()
    return b"".join(collected), stream


def _headers_without_body_framing(headers: httpx.Headers) -> httpx.Headers:
    return httpx.Headers(
        [(name, value) for name, value in headers.raw if name.lower() not in (b"content-encoding", b"content-length")]
    )


async def _error_body_preview_and_relay(response: httpx.Response) -> tuple[str, httpx.Response]:
    if response.is_stream_consumed:
        return response.text, response
    body_iter: Final = response.aiter_bytes()
    prefix, rest = await _read_error_body_preview(body_iter)
    preview_text: Final = prefix.decode(response.encoding or "utf-8", errors="replace")
    return preview_text, httpx.Response(
        status_code=response.status_code,
        headers=_headers_without_body_framing(response.headers),
        stream=_PrefixReplayStream(prefix=prefix, rest=rest, upstream=response),
        request=response.request,
        extensions=response.extensions,
    )


async def _log_passthrough_upstream_failure(
    response: httpx.Response,
    user_api_key_dict: UserAPIKeyAuth,
    request_payload: dict[str, object],
    logging_obj: LiteLLMLoggingObj,
    inspect_body: bool = True,
) -> httpx.Response:
    if response.status_code < 400:
        return response
    from litellm.proxy.proxy_server import proxy_logging_obj

    preview_text, relay_response = await _error_body_preview_and_relay(response) if inspect_body else ("", response)
    upstream_error_body: Final = (
        REDACTED_BY_LITELLM
        if should_redact_message_logging(logging_obj.model_call_details)
        else _truncate_upstream_error_body(_sanitize_upstream_error_body(preview_text))
    )
    verbose_proxy_logger.warning(
        "pass_through_endpoint: upstream %s %s returned %s: %s",
        response.request.method,
        response.url.copy_with(query=None, fragment=None),
        response.status_code,
        upstream_error_body,
    )
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError:
        # Reported as an HTTPException, not the raw httpx error: ProxyLogging's
        # alerting path only excludes HTTPException/ProxyException from its
        # "High" severity llm_exceptions alert, treating everything else as an
        # operational LLM-API failure. An upstream 4xx/5xx returned unchanged
        # to the client is a user-facing error like any other, not something
        # ops needs paged for, so it must be excluded the same way auth and
        # rate-limit errors already are.
        synthetic_exception: Final = HTTPException(
            status_code=response.status_code,
            detail=f"Upstream passthrough request failed with status {response.status_code}: {upstream_error_body}",
        )
        if not inspect_body:
            await logging_obj.dispatch_failure_handlers(
                exception=synthetic_exception, traceback_exception="", prefer_async_handlers=True
            )
        try:
            await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=synthetic_exception,
                request_data=request_payload,
                traceback_str=traceback.format_exc(limit=MAXIMUM_TRACEBACK_LINES_TO_LOG),
            )
        except Exception:  # noqa: BLE001 - a failing logging callback must never break the passthrough response
            verbose_proxy_logger.warning(
                "pass_through_endpoint: post_call_failure_hook raised for upstream error",
                exc_info=True,
            )
    return relay_response


async def _relay_reporting_failures(
    stream: AsyncGenerator[bytes, None],
    upstream_status: int,
    user_api_key_dict: UserAPIKeyAuth,
    request_payload: dict[str, object],  # mutable-ok: post_call_failure_hook lifts fields onto request_data in place
    logging_obj: LiteLLMLoggingObj | None = None,
) -> AsyncGenerator[bytes, None]:
    from litellm.proxy.proxy_server import proxy_logging_obj

    try:
        async with aclosing(stream):
            async for chunk in stream:
                yield chunk
    except Exception as e:
        if upstream_status >= 400:
            raise
        try:
            if logging_obj is not None:
                await logging_obj.dispatch_failure_handlers(
                    exception=e,
                    traceback_exception=traceback.format_exc(limit=MAXIMUM_TRACEBACK_LINES_TO_LOG),
                    prefer_async_handlers=True,
                )
            await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=e,
                request_data=request_payload,
                traceback_str=traceback.format_exc(limit=MAXIMUM_TRACEBACK_LINES_TO_LOG),
            )
        except Exception:  # noqa: BLE001 - a failing logging callback must never mask the upstream error
            verbose_proxy_logger.warning(
                "pass_through_endpoint: post_call_failure_hook raised for a mid-stream upstream error",
                exc_info=True,
            )
        raise


from litellm.passthrough.timeout_utils import (
    DEFAULT_PASS_THROUGH_REQUEST_TIMEOUT_SECONDS,  # noqa: F401 - re-exported for backward compat
    resolve_llm_passthrough_timeout,  # noqa: F401 - re-exported for backward compat
    resolve_pass_through_request_timeout,
)


def _unfiltered_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    return headers


_METHODS_WITHOUT_REQUEST_BODY: Final = frozenset({"GET", "DELETE"})


def _forwarded_json_body(
    parsed_body: Mapping[str, object] | None, method: str, client_sent_body: bool
) -> Mapping[str, object] | None:
    sends_body: Final = method not in _METHODS_WITHOUT_REQUEST_BODY or bool(parsed_body) or client_sent_body
    return parsed_body if sends_body else None


UpstreamRequest: TypeAlias = tuple[Mapping[str, str], Mapping[str, object] | None]
UpstreamRequestFilter: TypeAlias = Callable[
    [Mapping[str, str], Mapping[str, object] | None, Mapping[str, object]], UpstreamRequest
]


def _unfiltered_request(
    headers: Mapping[str, str], body: Mapping[str, object] | None, litellm_params: Mapping[str, object]
) -> UpstreamRequest:
    return headers, body


def _filtered_upstream_request(
    upstream_request_filter: UpstreamRequestFilter,
    headers: Mapping[str, str],
    body: Mapping[str, object] | None,
    litellm_params: Mapping[str, object],
) -> tuple[dict[str, str], Mapping[str, object] | None]:  # mutable-ok: the relay helpers take a dict of headers
    filtered_headers, filtered_body = upstream_request_filter(headers, body, litellm_params)
    return dict(filtered_headers), filtered_body


def _raw_pass_through_body(request: Request) -> str | bytes | None:
    value: Final[object] = getattr(getattr(request, "state", None), LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, None)
    if isinstance(value, bytearray):
        return bytes(value)
    return value if isinstance(value, (str, bytes)) else None


def _v2_requires_inference_controls(callback: object) -> bool:
    from litellm.integrations.custom_logger_v2 import HOOK_SPECS, CustomLoggerV2, Hook

    if not isinstance(callback, CustomLoggerV2):
        return False
    return any(
        subscription.may_abort or bool(subscription.writes)
        for subscription in callback.subscriptions.values()
        if HOOK_SPECS[subscription.hook].request_path and subscription.hook is not Hook.response_headers
    )


def _check_opaque_content(raw_response: bool) -> None:
    if not raw_response:
        return
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.proxy.utils import ProxyLogging

    if get_policy_registry().get_all_policies():
        raise HTTPException(status_code=403, detail="Opaque passthrough cannot enforce content policies")
    capabilities: Final = ProxyLogging.callback_capabilities()
    has_content_hooks: Final = capabilities.has_content_enforcer or capabilities.has_moderation_override
    if (
        has_content_hooks
        or any(_v2_requires_inference_controls(callback) for callback in capabilities.hook_callbacks)
        or any(isinstance(callback, CustomGuardrail) for callback in capabilities.resolved_callbacks)
    ):
        raise HTTPException(status_code=403, detail="Opaque passthrough cannot inspect content for guardrails")


def _caller_query_source(
    keep_target_query: bool, query_params: Mapping[str, object] | None, request: Request
) -> Mapping[str, object]:
    if keep_target_query:
        return MappingProxyType({})
    return query_params or request.query_params


def _json_object(value: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else MappingProxyType({})  # cast-ok: json


def _check_customer_passthrough_model_access(
    request: Request, body: Mapping[str, object], auth: UserAPIKeyAuth, llm_router: litellm.Router | None
) -> None:
    if not auth.customer_model_scopes:
        return
    model: Final = get_model_from_request(
        request_data=dict(body),
        route=get_request_route(request),
        request_headers=request.headers,
        request_query_params=request.query_params,
        llm_router=llm_router,
        request=request,
        team_id=auth.team_id,
    )
    check_customer_request_model_access({**body, "model": model}, auth, llm_router)


@dataclass(frozen=True, slots=True)
class _CustomerPassthroughAuth:
    auth: UserAPIKeyAuth
    usage: ResolvedCustomerUsage | None


async def _customer_passthrough_request_auth(
    request: Request, body: Mapping[str, object], auth: UserAPIKeyAuth
) -> _CustomerPassthroughAuth:
    from litellm.proxy.proxy_server import llm_router

    if request_dispatched_to_pass_through_endpoint(request):
        return _CustomerPassthroughAuth(auth, None)
    usage: Final = await resolve_customer_request_usage(
        {
            **customer_usage_fields(body.get("litellm_metadata")),
            **customer_usage_fields(body.get("metadata")),
        },
        auth,
    )
    request_auth: Final = auth.with_customer_model_scopes(usage.model_scopes) if usage is not None else auth
    _check_customer_passthrough_model_access(request, body, request_auth, llm_router)
    return _CustomerPassthroughAuth(request_auth, usage)


def _anthropic_user_id_to_forward(
    body: Mapping[str, object],
    url: str,
    has_pre_call_guardrails: Callable[[Mapping[str, object]], bool],
) -> str | None:
    user_id: Final = _json_object(body.get("metadata")).get("user_id")
    if not isinstance(user_id, str):
        return None
    max_length: Final = anthropic_upstream_user_id_limit(url)
    if max_length is None:
        return None
    if not anthropic_accepts_user_id(user_id, max_length):
        verbose_proxy_logger.warning("Not forwarding metadata.user_id because the upstream would refuse it")
        return None
    if has_pre_call_guardrails(body):
        verbose_proxy_logger.debug("Not forwarding metadata.user_id because a pre-call guardrail cannot scan it")
        return None
    return user_id


def _mistral_metadata_to_forward(
    metadata: Mapping[str, object],
    hooked_body: Mapping[str, object],
    url: str,
    has_pre_call_guardrails: Callable[[Mapping[str, object]], bool],
) -> Mapping[str, object] | None:
    if not mistral_upstream_accepts_metadata(url):
        return None
    accepted: Final = {key: value for key, value in metadata.items() if isinstance(value, str)}
    if not accepted:
        return None
    if has_pre_call_guardrails(hooked_body):
        verbose_proxy_logger.debug("Not forwarding metadata to Mistral because a pre-call guardrail cannot scan it")
        return None
    return accepted


def _client_metadata_to_forward(
    client_metadata: Mapping[str, object],
    hooked_body: Mapping[str, object],
    url: str,
    has_pre_call_guardrails: Callable[[Mapping[str, object]], bool],
) -> Mapping[str, object] | None:
    with route_without_during_call_step():
        user_id: Final = _anthropic_user_id_to_forward(hooked_body, url, has_pre_call_guardrails)
        if user_id is not None:
            return {"user_id": user_id}
        return _mistral_metadata_to_forward(client_metadata, hooked_body, url, has_pre_call_guardrails)


def _with_client_metadata(
    body: Mapping[str, object] | None, metadata: Mapping[str, object] | None
) -> Mapping[str, object] | None:
    if body is None or metadata is None:
        return body
    return {**body, "metadata": metadata}


_LITELLM_PARAM_NAMES: Final = frozenset(types_utils.all_litellm_params) | {PRICING_CURRENCY_FIELD}
_BOOL_SETTING: Final = TypeAdapter(bool)


@cache
def _log_invalid_strip_litellm_params(path: str, value_repr: str) -> None:
    verbose_proxy_logger.error(
        "Pass-through endpoint %s has strip_litellm_params=%s, which is not true or false, so it keeps the default",
        path,
        value_repr,
    )


def _strip_litellm_params_setting(path: str, value: object) -> bool:
    if value is None:
        return True
    try:
        return _BOOL_SETTING.validate_python(value)
    except ValidationError:
        _log_invalid_strip_litellm_params(path, repr(value))
        return True


def _litellm_params_to_forward(body: Mapping[str, object], strip_litellm_params: bool) -> Mapping[str, object]:
    if strip_litellm_params:
        return {}
    return copy.deepcopy({k: v for k, v in body.items() if k in _LITELLM_PARAM_NAMES})


_LITELLM_OWNED_BODY_KEYS: Final = frozenset({"litellm_logging_obj"})
_ABSENT: Final = object()


def _client_params_before_hooks(
    body: Mapping[str, object], client_params: Mapping[str, object]
) -> Mapping[str, object]:
    return copy.deepcopy({k: body[k] for k in client_params if k in body and k not in _LITELLM_OWNED_BODY_KEYS})


def _json_object_or_none(value: object) -> Mapping[str, object] | None:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else None  # cast-ok: json


def _json_list_or_none(value: object) -> Sequence[object] | None:
    return cast("Sequence[object]", value) if isinstance(value, list) else None  # cast-ok: json


def _without_items_litellm_added(
    client: Sequence[object], before: Sequence[object], after: Sequence[object]
) -> Sequence[object]:
    added_by_litellm: Final = tuple(item for item in before if item not in client)
    return [item for item in after if item not in added_by_litellm]


def _with_hook_edit(client: object, before: object, after: object) -> object:
    if after == before:
        return client
    client_list, before_list, after_list = map(_json_list_or_none, (client, before, after))
    if client_list is not None and before_list is not None:
        return after if after_list is None else _without_items_litellm_added(client_list, before_list, after_list)
    client_object, before_object, after_object = map(_json_object_or_none, (client, before, after))
    if client_object is not None and before_object is not None:
        return after if after_object is None else _with_hook_edits(client_object, before_object, after_object)
    return after if before == client else client


def _with_hook_edits(
    client: Mapping[str, object], before: Mapping[str, object], after: Mapping[str, object]
) -> Mapping[str, object]:
    edited: Final = {k: _with_hook_edit(v, before.get(k, _ABSENT), after.get(k, _ABSENT)) for k, v in client.items()}
    return {k: v for k, v in edited.items() if v is not _ABSENT}


def client_params_with_hook_edits(
    client_params: Mapping[str, object], before_hooks: Mapping[str, object], hooked_body: Mapping[str, object]
) -> Mapping[str, object]:
    if not client_params:
        return client_params
    after_hooks: Final = {k: v for k, v in hooked_body.items() if k not in _LITELLM_OWNED_BODY_KEYS}
    return _with_hook_edits(client_params, before_hooks, after_hooks)


def _with_client_litellm_params(
    body: Mapping[str, object] | None, params: Mapping[str, object], client_key_order: tuple[str, ...]
) -> Mapping[str, object] | None:
    if body is None or not params:
        return body
    merged: Final = {**body, **params}
    return {**{k: merged[k] for k in client_key_order if k in merged}, **merged}


def _eu_jev_client_body(custom_llm_provider: str | None, body: Mapping[str, object]) -> Mapping[str, object] | None:
    return MappingProxyType(dict(body)) if custom_llm_provider == "eu_jev" else None


def _eu_jev_scoped_model_override(eu_jev_client_body: Mapping[str, object] | None) -> Mapping[str, str]:
    if eu_jev_client_body is None:
        return MappingProxyType({})
    return MappingProxyType({"model": eu_jev_scoped_model(eu_jev_client_body)})


@dataclass(frozen=True, slots=True)
class _PassthroughClientBody:
    body: Mapping[str, object]
    eu_jev_body: Mapping[str, object] | None
    metadata: Mapping[str, object]
    forwarded_litellm_params: Mapping[str, object]
    key_order: tuple[str, ...]


def _client_sent_body(
    request: Request,
    parsed_body: Mapping[str, object],
    custom_body: Mapping[str, object] | None,
    is_multipart: bool,
    strip_litellm_params: bool,
) -> Mapping[str, object]:
    if strip_litellm_params or custom_body or is_multipart:
        return parsed_body
    return request_sent_json_object(request) or parsed_body


def _prepare_passthrough_client_body(
    body: Mapping[str, object],
    sent_body: Mapping[str, object],
    auth: UserAPIKeyAuth,
    custom_llm_provider: str | None,
    strip_litellm_params: bool,
) -> _PassthroughClientBody:
    forwarded_litellm_params: Final = _litellm_params_to_forward(sent_body, strip_litellm_params)
    client_body: Final = dict(body)
    strip_client_guardrail_information(client_body)
    if not _key_or_team_allows_client_pricing_override(auth):
        _strip_client_pricing_overrides(client_body)
    if client_body.pop(PRICING_CURRENCY_FIELD, None) is not None and strip_litellm_params:
        raise ProxyException(
            message=f"{PRICING_CURRENCY_FIELD} is only supported on /v1/chat/completions",
            type=ProxyErrorTypes.bad_request_error,
            param=PRICING_CURRENCY_FIELD,
            code=400,
        )
    eu_jev_body: Final = _eu_jev_client_body(custom_llm_provider, client_body)
    scoped_body: Final = {**client_body, **_eu_jev_scoped_model_override(eu_jev_body)}
    if custom_llm_provider in ("laya", "bespoke"):
        checkpoint: Final = validate_oss_request(custom_llm_provider, scoped_body)
        scoped_body["model"] = f"{custom_llm_provider}/{checkpoint}"
    return _PassthroughClientBody(
        scoped_body,
        eu_jev_body,
        dict(_json_object(scoped_body.get("metadata"))),
        forwarded_litellm_params,
        tuple(sent_body),
    )


class _ResponseHeadersHook(Protocol):
    async def post_call_response_headers_hook(
        self,
        data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
        request_headers: Mapping[str, str] | None = None,
    ) -> Mapping[str, str]: ...


class _ResponseHeadersParser(Protocol):
    def get_response_headers(
        self,
        headers: httpx.Headers,
        litellm_call_id: str | None = None,
        custom_headers: Mapping[str, str] | None = None,
    ) -> Mapping[str, str]: ...


async def _opaque_passthrough_response(
    response: httpx.Response,
    request: Request,
    user: UserAPIKeyAuth,
    logging_obj: LiteLLMLoggingObj,
    owner: AsyncExitStack | None,
    body: Mapping[str, object] | None,
    kwargs: Mapping[str, object] | None,
    failure_payload: Mapping[str, object] | None,
    start_time: datetime,
    provider: str | None,
) -> StreamingResponse:
    from litellm.proxy.proxy_server import proxy_logging_obj

    if owner is not None:
        owner.push_async_callback(response.aclose)
    await _log_passthrough_upstream_failure(
        response, user, dict(failure_payload or {}), logging_obj, inspect_body=False
    )
    custom_headers: Final = _RELAY_HEADERS.validate_python(
        ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user,
            call_id=logging_obj.litellm_call_id,
            model_id=None,
            cache_key=None,
            api_base=str(response.url),
        )
    )
    hooks: Final = require_attributes(proxy_logging_obj, _ResponseHeadersHook, "post_call_response_headers_hook")
    callback_headers: Final = await hooks.post_call_response_headers_hook(
        data=dict(body or {}),
        user_api_key_dict=user,
        response=response,
        request_headers=dict(redact_credential_headers(request.headers)),
    )
    parser: Final = require_attributes(HttpPassThroughEndpointHelpers, _ResponseHeadersParser, "get_response_headers")
    headers: Final = _RELAY_HEADERS.validate_python(
        parser.get_response_headers(
            headers=response.headers,
            custom_headers={**custom_headers, **_RELAY_HEADERS.validate_python(callback_headers or {})},
        )
    )
    return StreamingResponse(
        _relay_reporting_failures(
            stream=_relay_passthrough_response_bytes(
                response=response,
                request_body=dict(body or {}),
                url_route=str(response.url),
                start_time=start_time,
                logging_obj=logging_obj,
                custom_llm_provider=provider,
                success_handler_kwargs=dict(kwargs or {}),
                raw_response=True,
            ),
            upstream_status=response.status_code,
            user_api_key_dict=user,
            request_payload=dict(failure_payload or {}),
            logging_obj=logging_obj,
        ),
        status_code=response.status_code,
        headers=headers,
    )


def _prepare_passthrough_billing(
    body: dict[str, object],  # mutable-ok: guardrails write charges into this request
    settings: Mapping[str, object],
) -> None:
    if settings.get("bill_all_guardrail_entries_on_failure") is True:
        prepare_custom_guardrail_billing(body)


def _guardrail_request_context(request: HTTPConnection, auth: UserAPIKeyAuth) -> GuardrailRequestContext:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import redact_caller_secrets
    from litellm.proxy.proxy_server import general_settings_view

    context: Final = guardrail_request_context(request, general_settings_view(), auth)
    return {
        "url": context["url"],
        "method": context["method"],
        "headers": redact_caller_secrets(context["headers"], auth),
    }


def _guardrail_context_fields(body: object, context: GuardrailRequestContext) -> Mapping[str, object]:
    metadata: Final = _json_object(body).get("metadata")
    client_metadata: Final = _json_object(metadata)
    with_headers: Final[Mapping[str, object]] = (
        {"metadata": {**client_metadata, "headers": context["headers"]}}
        if metadata is None or isinstance(metadata, Mapping)
        else {}
    )
    return {"proxy_server_request": context, **with_headers}


async def _run_pre_call_hook(
    proxy_logging: "ProxyLogging",
    auth: UserAPIKeyAuth,
    data: dict[str, object],  # mutable-ok: pre-call hooks rewrite the request dict in place
    endpoint_type: EndpointType,
) -> dict[str, object]:  # mutable-ok: the hooked request dict
    with route_without_during_call_step():
        return await proxy_logging.pre_call_hook(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # hook data is an untyped dict
            user_api_key_dict=auth, data=data, call_type="pass_through_endpoint", endpoint_type=endpoint_type
        )


async def pass_through_request(
    request: Request,
    target: str,
    custom_headers: dict[str, str],  # mutable-ok: forwarding adds aliases
    user_api_key_dict: UserAPIKeyAuth,
    custom_body: Mapping[str, object] | None = None,
    forward_headers: bool | None = False,
    merge_query_params: bool | None = False,
    query_params: dict[str, object] | None = None,
    default_query_params: dict | None = None,
    stream: bool | None = None,
    cost_per_request: float | None = None,
    custom_llm_provider: str | None = None,
    guardrails_config: dict | None = None,
    timeout: float | None = None,
    upstream_headers_filter: Callable[[Mapping[str, str]], Mapping[str, str]] = _unfiltered_headers,
    upstream_request_filter: UpstreamRequestFilter = _unfiltered_request,
    validate_redirects: bool = False,
    operation: GenAIOperation | None = None,
    keep_target_query: bool = False,
    raw_response: bool = False,
    response_owner: AsyncExitStack | None = None,
    *,
    preserve_trace_context: bool = False,
    follow_redirects: bool | None = None,
    strip_litellm_params: bool = True,
) -> Response:
    """
    Pass through endpoint handler, makes the httpx request for pass-through endpoints and ensures logging hooks are called

    Args:
        request: The incoming request
        target: The target URL
        custom_headers: The custom headers
        user_api_key_dict: The user API key dictionary
        custom_body: The custom body
        forward_headers: Whether to forward headers
        merge_query_params: Whether to merge query params
        query_params: The query params
        default_query_params: The default query params to be applied if not overridden by client
        stream: Whether to stream the response
        cost_per_request: Optional field - cost per request to the target endpoint
        custom_llm_provider: Optional field - custom LLM provider for the endpoint
        guardrails_config: Optional field - guardrails configuration for passthrough endpoint
        timeout: Optional per-endpoint timeout in seconds. Falls back to
            general_settings.pass_through_request_timeout, then 600s.
        upstream_headers_filter: Optional last rewrite of the headers sent upstream, after x-pass- expansion
        upstream_request_filter: Optional last rewrite of the headers and JSON body sent upstream, given the
            litellm_params the request is logged with
        operation: Optional GenAI operation the route reports, unless the upstream names its own
        keep_target_query: Send the target URL's query exactly as given, adding none of the caller's query params
        validate_redirects: Validate each redirect before sending a request to a caller-selected host
        raw_response: Relay opaque response bytes without parsing, buffering or following redirects
        response_owner: Request-scoped owner that closes the upstream even if streaming never starts
        preserve_trace_context: Relay the caller trace context without injecting the proxy span
        follow_redirects: Override the HTTP client's redirect behavior
        strip_litellm_params: Remove body keys named like LiteLLM params from the upstream request, else send
            the client's own values for them
    """
    from litellm.exceptions import ModifyResponseException
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.pass_through_endpoints.passthrough_guardrails import (
        PassthroughGuardrailHandler,
    )
    from litellm.proxy.proxy_server import general_settings_view, llm_router, proxy_config, proxy_logging_obj

    #########################################################
    # Initialize variables
    #########################################################
    litellm_call_id: Final = str(uuid.uuid4())
    builtin_provider_route: Final = not request_dispatched_to_pass_through_endpoint(request)
    url: httpx.URL | None = None

    # parsed request body
    _parsed_body: dict | None = None
    # kwargs for pass through endpoint, contains metadata, litellm_params, call_type, litellm_call_id, passthrough_logging_payload
    kwargs: dict | None = None
    logging_obj: Logging | None = None
    # the dict post-call guardrails wrote their logging info into; the failure
    # handler reuses it so a guardrail block still surfaces its span/logs
    post_call_guardrail_data: dict[str, object] | None = None

    #########################################################
    try:
        url = httpx.URL(target)
        upstream_headers: Final = await _relay_request_headers(
            request,
            custom_headers,
            forward_headers,
            preserve_trace_context,
            upstream_headers_filter,
            user_api_key_dict.parent_otel_span,
        )

        requested_query_params: dict | None = (
            dict(
                await filter_iap_provider_query(
                    request,
                    _caller_query_source(keep_target_query, query_params, request),  # pyright: ignore[reportUnknownArgumentType]  # query_params keeps its legacy untyped dict annotation
                    general_settings_view(),
                )
            )
            or None
        )

        endpoint_type: Final[EndpointType] = HttpPassThroughEndpointHelpers.get_endpoint_type(
            str(url), custom_llm_provider
        )

        state_raw_body: Final = _raw_pass_through_body(request)

        # Skip body parsing for multipart requests - make_multipart_http_request will handle it
        # But if custom_body is provided (e.g., JSON parsed despite multipart content-type), use it
        is_multipart: Final = HttpPassThroughEndpointHelpers.is_multipart(request) and not custom_body

        if custom_body:
            _parsed_body = dict(custom_body)
        elif is_multipart:
            # Don't parse multipart body here - it will be handled by make_multipart_http_request
            _parsed_body = {}
        else:
            _parsed_body = await read_request_body(request)  # rebind-ok: pre-existing rebinding on a rename-only line
        verbose_proxy_logger.debug(
            "Pass through endpoint sending request to \nURL %s\nheaders: %s\nbody: %s\n",
            url,
            get_masked_values(upstream_headers),
            _parsed_body,
        )

        parsed_client_body: Final = TypeAdapter(Mapping[str, object]).validate_python(_parsed_body)
        client_body: Final = _prepare_passthrough_client_body(
            parsed_client_body,
            _client_sent_body(request, parsed_client_body, custom_body, is_multipart, strip_litellm_params),
            user_api_key_dict,
            custom_llm_provider,
            strip_litellm_params,
        )
        _parsed_body = dict(client_body.body)

        customer_request: Final = await _customer_passthrough_request_auth(request, client_body.body, user_api_key_dict)
        user_api_key_dict = customer_request.auth  # rebind-ok: customer scopes stay request-local

        ### COLLECT GUARDRAILS FOR PASSTHROUGH ENDPOINT ###
        # Passthrough endpoints are opt-in only for guardrails
        # When enabled, collect guardrails from org/team/key levels + passthrough-specific
        guardrails_to_run: Final = PassthroughGuardrailHandler.collect_guardrails(
            user_api_key_dict=user_api_key_dict,
            passthrough_guardrails_config=guardrails_config,
        )

        # Add guardrails to metadata if any should run
        if guardrails_to_run:
            if "metadata" not in _parsed_body:
                _parsed_body["metadata"] = {}
            _parsed_body["metadata"]["guardrails"] = guardrails_to_run
            verbose_proxy_logger.debug("Added guardrails to passthrough request metadata: %s", guardrails_to_run)

        ## LOGGING OBJECT ## - initialize before pre_call_hook so guardrails can access it
        # Surface the requested model (when the body carries one) so logging/spans
        # read e.g. ``chat gpt-4o`` instead of ``chat unknown``.
        passthrough_model: Final = (_parsed_body.get("model") if isinstance(_parsed_body, dict) else None) or "unknown"
        start_time: Final = datetime.now()
        team_callbacks: Final = _request_callback_wiring(
            user_api_key_dict=user_api_key_dict,
            proxy_config=proxy_config,
            route_description="pass_through_endpoint",
        )
        litellm_trace_id: Final[str | None] = get_chain_id_from_headers(dict(request.headers))
        received_body_for_logging: Final = safe_dumps(await truncate_base64_in_messages_async(_parsed_body))
        logging_obj = Logging(
            model=passthrough_model,
            messages=[{"role": "user", "content": received_body_for_logging}],
            stream=False,
            call_type="pass_through_endpoint",
            start_time=start_time,
            litellm_call_id=litellm_call_id,
            litellm_trace_id=litellm_trace_id,
            function_id="1245",
            dynamic_success_callbacks=team_callbacks.success_callbacks,
            dynamic_failure_callbacks=team_callbacks.failure_callbacks,
            kwargs=team_callbacks.logging_kwargs,
        )

        # Store passthrough guardrails config on logging_obj for field targeting
        logging_obj.passthrough_guardrails_config = guardrails_config
        logging_obj.passthrough_forwarded_client_params = client_body.forwarded_litellm_params

        # Store logging_obj in data so guardrails can access it
        _parsed_body["litellm_logging_obj"] = logging_obj
        request_context: Final = _guardrail_request_context(request, user_api_key_dict)

        typed_body: Final = cast(dict[str, object], _parsed_body)  # cast-ok: JSON request after client field filtering
        typed_body.update(_guardrail_context_fields(typed_body, request_context))
        _prepare_passthrough_billing(typed_body, general_settings_view())
        is_streaming_pass_through: Final = bool(
            HttpPassThroughEndpointHelpers._update_stream_param_based_on_request_body(
                parsed_body=_parsed_body,
                stream=stream,
            )
        )
        guardrail_body: Final = guardrail_request_data_with_streaming(
            typed_body, is_streaming=is_streaming_pass_through
        )
        _parsed_body = guardrail_body

        _check_opaque_content(raw_response)
        client_params_before_hooks: Final = _client_params_before_hooks(
            guardrail_body, client_body.forwarded_litellm_params
        )
        logging_obj.passthrough_client_params_before_hooks = client_params_before_hooks
        stamp_request_team_id(guardrail_body, user_api_key_dict.team_id)

        ### CALL HOOKS ### - modify incoming data / reject request before calling the model
        _parsed_body = await _run_pre_call_hook(
            proxy_logging_obj,
            user_api_key_dict,
            _parsed_body,  # pyright: ignore[reportUnknownArgumentType]  # hook data is an untyped dict
            endpoint_type,
        )
        _check_customer_passthrough_model_access(
            request, TypeAdapter(Mapping[str, object]).validate_python(_parsed_body), user_api_key_dict, llm_router
        )
        if custom_llm_provider in ("laya", "bespoke"):
            hook_body: Final = TypeAdapter(dict[str, object]).validate_python(_parsed_body)
            hook_model: Final = hook_body.get("model")
            decision_body: Final = MappingProxyType(
                {
                    **hook_body,
                    "model": hook_model.removeprefix(f"{custom_llm_provider}/")
                    if isinstance(hook_model, str)
                    else hook_model,
                }
            )
            _ = validate_oss_request(custom_llm_provider, decision_body)
            _parsed_body = TypeAdapter(dict[str, object]).validate_python(decision_body)
        if client_body.eu_jev_body is not None:
            _parsed_body = TypeAdapter(dict[str, object]).validate_python(  # rebind-ok: body is rebound per stage
                eu_jev_upstream_body(
                    TypeAdapter(Mapping[str, object]).validate_python(_parsed_body), client_body.eu_jev_body
                )
            )
        resolved_timeout: Final = resolve_pass_through_request_timeout(timeout)
        async_client_obj: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.PassThroughEndpoint,
            params={
                "timeout": resolved_timeout,
                **({"follow_redirects": follow_redirects} if follow_redirects is not None else {}),
            },
        )
        async_client: Final = async_client_obj.client
        passthrough_logging_payload: Final = PassthroughStandardLoggingPayload(
            url=str(url),
            request_body=_parsed_body,
            request_method=getattr(request, "method", None),
            cost_per_request=cost_per_request,
        )
        hooked_body: Final = _json_object(_parsed_body)
        forwarded_client_metadata: Final = _client_metadata_to_forward(
            client_body.metadata, hooked_body, str(url), proxy_logging_obj.request_has_pre_call_guardrails
        )
        upstream_litellm_params: Final = client_params_with_hook_edits(
            client_body.forwarded_litellm_params, client_params_before_hooks, hooked_body
        )
        kwargs = HttpPassThroughEndpointHelpers.init_kwargs_for_pass_through_endpoint(  # rebind-ok: pre-existing rebinding on a rename-only line
            user_api_key_dict=user_api_key_dict,
            _parsed_body=_parsed_body,
            passthrough_logging_payload=passthrough_logging_payload,
            litellm_call_id=litellm_call_id,
            request=request,
            logging_obj=logging_obj,
            customer_usage=customer_request.usage,
        )

        # Store custom_llm_provider in kwargs and logging object if provided
        if custom_llm_provider:
            logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
            logging_obj.model_call_details["litellm_params"] = kwargs.get("litellm_params", {})

        # done for supporting 'parallel_request_limiter.py' with pass-through endpoints
        logging_obj.update_environment_variables(
            model=passthrough_model,
            user="unknown",
            optional_params={},
            litellm_params=kwargs["litellm_params"],
            call_type="pass_through_endpoint",
        )
        logging_obj.model_call_details["litellm_call_id"] = litellm_call_id
        if operation is not None:
            logging_obj.model_call_details[PASSTHROUGH_OPERATION_KEY] = operation

        ## PASSTHROUGH MANAGED ID RESOLUTION (INPUT) ##
        # Resolve managed IDs in path, query params, and body back to raw
        # provider IDs before forwarding upstream.  Gated by feature flag and
        # enterprise managed-files hook.  Runs after pre_call_hook so
        # guardrails have already seen the managed IDs.
        from litellm.proxy.proxy_server import (
            general_settings as proxy_general_settings,
        )

        _managed_id_provider: Final = resolve_passthrough_managed_id_provider(custom_llm_provider)

        if proxy_general_settings.get("passthrough_managed_object_ids", False) and _managed_id_provider is not None:
            verbose_proxy_logger.debug(
                "pass_through_endpoint: managed-id input rewrite enabled for route=%s method=%s",
                request.url.path,
                request.method,
            )
            _passthrough_managed_hook = proxy_logging_obj.get_proxy_hook("managed_files")
            if _passthrough_managed_hook is not None:
                from litellm.proxy.pass_through_endpoints.managed_id_rewriter import (
                    rewrite_body_ids,
                    rewrite_path_ids,
                    rewrite_query_ids,
                )
                from litellm.proxy.proxy_server import (
                    prisma_client as _passthrough_prisma,
                )

                _original_path: Final = url.path
                _original_query_params: Final = requested_query_params
                _original_body: Final = _parsed_body
                _new_path: Final = await rewrite_path_ids(
                    url.path,
                    _managed_id_provider,
                    user_api_key_dict,
                    _passthrough_prisma,
                    _passthrough_managed_hook,
                )
                if _new_path != url.path:
                    url = url.copy_with(path=_new_path)
                requested_query_params = await rewrite_query_ids(
                    requested_query_params,
                    _managed_id_provider,
                    user_api_key_dict,
                    _passthrough_prisma,
                    _passthrough_managed_hook,
                )
                _parsed_body = await rewrite_body_ids(
                    _parsed_body,
                    _managed_id_provider,
                    user_api_key_dict,
                    _passthrough_prisma,
                    _passthrough_managed_hook,
                )
                verbose_proxy_logger.debug(
                    "pass_through_endpoint: managed-id input rewrite results path_changed=%s query_changed=%s body_changed=%s route=%s method=%s",
                    _new_path != _original_path,
                    requested_query_params is not _original_query_params,
                    _parsed_body is not _original_body,
                    request.url.path,
                    request.method,
                )
            else:
                verbose_proxy_logger.debug(
                    "pass_through_endpoint: managed-id input rewrite skipped (managed_files hook not available) route=%s method=%s",
                    request.url.path,
                    request.method,
                )

        # Apply default query parameters if provided, regardless of merge_query_params setting
        if default_query_params or merge_query_params:
            # Create a new URL with the merged query params
            url = url.copy_with(
                query=urlencode(
                    HttpPassThroughEndpointHelpers.get_merged_query_parameters(
                        existing_url=url,
                        request_query_params=requested_query_params or MappingProxyType({}),
                        default_query_params=default_query_params,
                    )
                ).encode("ascii")
            )
            requested_query_params = None

        ## PASSTHROUGH MANAGED LIST (DB-only response) ##
        # For GET /v1/files and GET /v1/batches passthrough routes, serve the
        # listing entirely from our DB so each caller only sees their own IDs.
        # Admins / master-key callers see all rows.  Gated on the same
        # conditions as INPUT/OUTPUT rewrite: feature flag, provider, AND
        # the managed_files hook must be present.  Without the hook no managed
        # IDs are ever minted or stored, so the DB is empty and intercepting
        # the list would silently hide the caller's real upstream files/batches.
        if (
            proxy_general_settings.get("passthrough_managed_object_ids", False)
            and _managed_id_provider is not None
            and request.method == "GET"
            and proxy_logging_obj.get_proxy_hook("managed_files") is not None
        ):
            from litellm.proxy.auth.auth_utils import get_request_route
            from litellm.proxy.pass_through_endpoints.managed_id_rewriter import (
                is_passthrough_list_route,
                list_passthrough_ids_from_db,
            )
            from litellm.proxy.proxy_server import prisma_client as _list_prisma

            if (
                is_passthrough_list_route(_managed_id_provider, request.method, get_request_route(request))
                and _list_prisma is not None
            ):
                _list_result: Final = await list_passthrough_ids_from_db(
                    provider=_managed_id_provider,
                    route=get_request_route(request),
                    user_api_key_dict=user_api_key_dict,
                    prisma_client=_list_prisma,
                    query_params=dict(request.query_params),
                )
                if _list_result is not None:
                    verbose_proxy_logger.debug(
                        "pass_through_endpoint: list served from DB route=%s count=%d",
                        request.url.path,
                        len(_list_result.get("data", [])),
                    )
                    return Response(
                        content=json.dumps(_list_result),
                        status_code=200,
                        media_type="application/json",
                    )

        requested_query_params_str = None
        if requested_query_params:
            requested_query_params_str = "&".join(f"{k}={v}" for k, v in requested_query_params.items())

        logging_url = str(url)
        if requested_query_params_str:
            if "?" in str(url):
                logging_url = str(url) + "&" + requested_query_params_str
            else:
                logging_url = str(url) + "?" + requested_query_params_str

        outgoing_body: Final = cast("Mapping[str, object] | None", _parsed_body)  # cast-ok: json
        outbound_headers, upstream_body = _filtered_upstream_request(
            upstream_request_filter,
            upstream_headers,
            _with_client_litellm_params(
                _with_client_metadata(outgoing_body, forwarded_client_metadata),
                upstream_litellm_params,
                client_body.key_order,
            ),
            _METADATA_ADAPTER.validate_python(kwargs["litellm_params"]),
        )
        hooked_body_for_logging: Final = safe_dumps(await truncate_base64_in_messages_async(_parsed_body))
        logging_obj.pre_call(
            input=[{"role": "user", "content": hooked_body_for_logging}],
            api_key="",
            additional_args={
                "complete_input_dict": upstream_body,
                "api_base": str(logging_url),
                "headers": redact_credential_headers(outbound_headers),
            },
        )
        stream = HttpPassThroughEndpointHelpers.update_stream_param_based_on_request_body(
            parsed_body=_parsed_body or {},
            stream=stream,
        )
        forwarded_json_body: Final = _forwarded_json_body(upstream_body, request.method, request_sent_body(request))
        await pass_through_endpoint_logging.settle_background_response_before_delete(
            request.method,
            str(
                url.copy_merge_params(requested_query_params)  # pyright: ignore[reportUnknownArgumentType]  # requested_query_params keeps its legacy untyped dict annotation
                if requested_query_params
                else url
            ),
            outbound_headers,
        )

        if stream:
            logging_obj.stream = True
            logging_obj.model_call_details["stream"] = True

            if is_multipart:
                response = await HttpPassThroughEndpointHelpers.make_multipart_http_request(
                    request=request,
                    async_client=async_client,
                    url=url,
                    headers=outbound_headers,
                    requested_query_params=requested_query_params,
                    stream=True,
                    validate_redirects=validate_redirects,
                )
            else:
                # SigV4-signed callers (Bedrock) supply the exact pre-signed bytes;
                # otherwise httpx encodes the parsed JSON dict as before.
                req: Final = (
                    async_client.build_request(
                        request.method,
                        url,
                        params=requested_query_params,
                        headers=outbound_headers,
                        content=state_raw_body,
                    )
                    if state_raw_body is not None
                    else async_client.build_request(
                        request.method,
                        url,
                        params=requested_query_params,
                        headers=outbound_headers,
                        json=forwarded_json_body,
                    )
                )

                response = await _send_with_redirect_check(  # rebind-ok: pre-existing rebinding on a changed line
                    async_client, req, stream=stream, validate_redirects=validate_redirects
                )

            upstream_usage = apply_upstream_reported_usage(
                logging_obj=logging_obj,
                headers=response.headers,
            )
            upstream_model = apply_upstream_reported_model(  # rebind-ok: bound once per branch, like upstream_usage
                logging_obj=logging_obj,
                headers=response.headers,
            )
            apply_upstream_reported_operation(logging_obj, response.headers)

            relay_response: Final = await _log_passthrough_upstream_failure(
                response=response,
                user_api_key_dict=user_api_key_dict,
                request_payload=_build_passthrough_failure_request_payload(
                    parsed_body=_parsed_body,
                    kwargs=kwargs,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                    upstream_usage=upstream_usage,
                    url=url,
                    builtin_provider_route=builtin_provider_route,
                    upstream_model=upstream_model,
                ),
                logging_obj=logging_obj,
            )

            # Call response headers hook for streaming pass-through
            _response_headers = HttpPassThroughEndpointHelpers.get_response_headers(
                headers=relay_response.headers,
                litellm_call_id=litellm_call_id,
            )
            callback_headers = await proxy_logging_obj.post_call_response_headers_hook(
                data=_parsed_body or {},
                user_api_key_dict=user_api_key_dict,
                response=relay_response,
                request_headers=dict(redact_credential_headers(request.headers)),
            )
            if callback_headers:
                _response_headers.update(callback_headers)

            return StreamingResponse(
                wrap_passthrough_sse_bytes_with_keepalive_pings(
                    stream=_own_streamed_managed_ids(
                        stream=_relay_reporting_failures(
                            stream=PassThroughStreamingHandler.chunk_processor(
                                response=relay_response,
                                request_body=_parsed_body,
                                litellm_logging_obj=logging_obj,
                                endpoint_type=endpoint_type,
                                start_time=start_time,
                                passthrough_success_handler_obj=pass_through_endpoint_logging,
                                url_route=str(url),
                            ),
                            upstream_status=relay_response.status_code,
                            user_api_key_dict=user_api_key_dict,
                            request_payload=_build_passthrough_failure_request_payload(
                                parsed_body=_parsed_body,
                                kwargs=kwargs,
                                logging_obj=logging_obj,
                                custom_llm_provider=custom_llm_provider,
                                url=url,
                                builtin_provider_route=builtin_provider_route,
                            ),
                        ),
                        managed_id_provider=_managed_id_provider,
                        request=request,
                        user_api_key_dict=user_api_key_dict,
                    ),
                    ping_interval_seconds=litellm.sse_keepalive_ping_interval_seconds,
                    upstream_headers=relay_response.headers,
                ),
                headers=_response_headers,
                status_code=relay_response.status_code,
            )

        response = await HttpPassThroughEndpointHelpers.non_streaming_http_request_handler(
            request=request,
            async_client=async_client,
            url=url,
            headers=outbound_headers,
            requested_query_params=requested_query_params,
            _parsed_body=forwarded_json_body,
            forward_multipart=is_multipart,
            validate_redirects=validate_redirects,
            raw_body=state_raw_body,
            raw_response=raw_response,
        )
        fallback_plan: Final[object] = getattr(getattr(request, "state", None), PASSTHROUGH_FALLBACK_STATE, None)
        if isinstance(fallback_plan, VectorStorePassthroughPlan):
            url = response.request.url
        verbose_proxy_logger.debug("response.headers= %s", response.headers)

        upstream_usage = apply_upstream_reported_usage(
            logging_obj=logging_obj,
            headers=response.headers,
        )
        upstream_model = apply_upstream_reported_model(  # rebind-ok: bound once per branch, like upstream_usage
            logging_obj=logging_obj,
            headers=response.headers,
        )
        apply_upstream_reported_operation(logging_obj, response.headers)

        if raw_response:
            return await _opaque_passthrough_response(
                response,
                request,
                user_api_key_dict,
                logging_obj,
                response_owner,
                _RELAY_METADATA.validate_python(_parsed_body),
                _RELAY_METADATA.validate_python(kwargs),
                _RELAY_METADATA.validate_python(
                    _build_passthrough_failure_request_payload(
                        parsed_body=_parsed_body,
                        kwargs=kwargs,
                        logging_obj=logging_obj,
                        custom_llm_provider=custom_llm_provider,
                        upstream_usage=upstream_usage,
                        url=url,
                        builtin_provider_route=builtin_provider_route,
                        upstream_model=upstream_model,
                    )
                ),
                start_time,
                custom_llm_provider,
            )

        if _is_streaming_response(response) is True:
            logging_obj.stream = True
            logging_obj.model_call_details["stream"] = True

            detected_relay_response: Final = await _log_passthrough_upstream_failure(
                response=response,
                user_api_key_dict=user_api_key_dict,
                request_payload=_build_passthrough_failure_request_payload(
                    parsed_body=_parsed_body,
                    kwargs=kwargs,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                    upstream_usage=upstream_usage,
                    url=url,
                    builtin_provider_route=builtin_provider_route,
                    upstream_model=upstream_model,
                ),
                logging_obj=logging_obj,
            )

            # Call response headers hook for detected streaming pass-through
            _response_headers = HttpPassThroughEndpointHelpers.get_response_headers(
                headers=detected_relay_response.headers,
                litellm_call_id=litellm_call_id,
            )
            callback_headers = await proxy_logging_obj.post_call_response_headers_hook(
                data=_parsed_body or {},
                user_api_key_dict=user_api_key_dict,
                response=detected_relay_response,
                request_headers=dict(redact_credential_headers(request.headers)),
            )
            if callback_headers:
                _response_headers.update(callback_headers)

            return StreamingResponse(
                wrap_passthrough_sse_bytes_with_keepalive_pings(
                    stream=_own_streamed_managed_ids(
                        stream=_relay_reporting_failures(
                            stream=PassThroughStreamingHandler.chunk_processor(
                                response=detected_relay_response,
                                request_body=_parsed_body,
                                litellm_logging_obj=logging_obj,
                                endpoint_type=endpoint_type,
                                start_time=start_time,
                                passthrough_success_handler_obj=pass_through_endpoint_logging,
                                url_route=str(url),
                            ),
                            upstream_status=detected_relay_response.status_code,
                            user_api_key_dict=user_api_key_dict,
                            request_payload=_build_passthrough_failure_request_payload(
                                parsed_body=_parsed_body,
                                kwargs=kwargs,
                                logging_obj=logging_obj,
                                custom_llm_provider=custom_llm_provider,
                                url=url,
                                builtin_provider_route=builtin_provider_route,
                            ),
                        ),
                        managed_id_provider=_managed_id_provider,
                        request=request,
                        user_api_key_dict=user_api_key_dict,
                    ),
                    ping_interval_seconds=litellm.sse_keepalive_ping_interval_seconds,
                    upstream_headers=detected_relay_response.headers,
                ),
                headers=_response_headers,
                status_code=detected_relay_response.status_code,
            )

        if not _should_buffer_passthrough_response(response):
            relay_custom_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                call_id=litellm_call_id,
                model_id=None,
                cache_key=None,
                api_base=str(url._uri_reference),
            )
            relay_callback_headers: Final = await proxy_logging_obj.post_call_response_headers_hook(
                data=_parsed_body or {},
                user_api_key_dict=user_api_key_dict,
                response=response,
                request_headers=dict(redact_credential_headers(request.headers)),
            )
            if relay_callback_headers:
                relay_custom_headers.update(relay_callback_headers)

            return StreamingResponse(
                _relay_passthrough_response_bytes(
                    response=response,
                    request_body=_parsed_body or {},
                    url_route=str(url),
                    start_time=start_time,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                    success_handler_kwargs=kwargs,
                ),
                status_code=response.status_code,
                headers=HttpPassThroughEndpointHelpers.get_response_headers(
                    headers=response.headers,
                    custom_headers=relay_custom_headers,
                ),
            )

        content = await response.aread()

        ## POST-CALL GUARDRAILS ##
        # Guardrails and managed-id rewriting only apply to successful upstream
        # responses; response_body itself is parsed unconditionally so the
        # failure-hook log payload below still reflects upstream error bodies.
        _content_modified = False
        response_body: dict | None = get_response_body(response)

        failure_request_payload: Final = _build_passthrough_failure_request_payload(
            parsed_body=_parsed_body,
            kwargs=kwargs,
            logging_obj=logging_obj,
            custom_llm_provider=custom_llm_provider,
            upstream_usage=upstream_usage,
            url=url,
            builtin_provider_route=builtin_provider_route,
            upstream_model=upstream_model,
        )
        failure_request_payload["response_body"] = response_body
        await _log_passthrough_upstream_failure(
            response=response,
            user_api_key_dict=user_api_key_dict,
            request_payload=failure_request_payload,
            logging_obj=logging_obj,
        )

        if response.status_code < 400 and response_body is not None and guardrails_to_run:
            # Build an enriched data dict: _parsed_body has been stripped of
            # `metadata` by both pre_call_hook and _init_kwargs_for_pass_through_endpoint,
            # so we re-attach the configured guardrails here so should_run_guardrail
            # sees them.
            hook_data: Final = dict(_parsed_body or {})
            hook_data["proxy_server_request"] = request_context
            existing_metadata = hook_data.get("metadata")
            if not isinstance(existing_metadata, dict):
                existing_metadata = {}
            hook_data["metadata"] = {
                **existing_metadata,
                "headers": request_context["headers"],
                "guardrails": guardrails_to_run,
                "user_api_key_team_id": user_api_key_dict.team_id,
            }
            post_call_guardrail_data = hook_data
            response_body = await proxy_logging_obj.post_call_success_hook(
                data=hook_data,
                user_api_key_dict=user_api_key_dict,
                response=response_body,
            )
            if isinstance(response_body, dict):
                content = json.dumps(response_body).encode("utf-8")
                _content_modified = True
            else:
                verbose_proxy_logger.debug(
                    "pass_through_endpoint: post_call_success_hook returned %s, expected dict — using original response",
                    type(response_body).__name__,
                )
        elif response_body is None:
            verbose_proxy_logger.debug(
                "pass_through_endpoint: response body not JSON-parseable, skipping post-call guardrails"
            )

        ## PASSTHROUGH MANAGED ID MINTING (OUTPUT) ##
        # Mint managed IDs for raw provider IDs in the response body and swap
        # them before the response reaches the client.  Runs after guardrails
        # so guardrails see the raw IDs (cleaner) and the client receives the
        # managed IDs.  Gated by feature flag and enterprise managed-files hook.
        if (
            proxy_general_settings.get("passthrough_managed_object_ids", False)
            and _managed_id_provider is not None
            and isinstance(response_body, dict)
            and response.status_code < 300
        ):
            verbose_proxy_logger.debug(
                "pass_through_endpoint: managed-id output rewrite enabled for route=%s method=%s status=%s",
                request.url.path,
                request.method,
                response.status_code,
            )
            _passthrough_managed_hook = proxy_logging_obj.get_proxy_hook("managed_files")
            if _passthrough_managed_hook is not None:
                from litellm.proxy.auth.auth_utils import get_request_route
                from litellm.proxy.pass_through_endpoints.managed_id_rewriter import (
                    rewrite_response_ids,
                )
                from litellm.proxy.proxy_server import (
                    prisma_client as _passthrough_prisma,
                )

                _new_body: Final = await rewrite_response_ids(
                    provider=_managed_id_provider,
                    method=request.method,
                    route=get_request_route(request),
                    body=response_body,
                    user_api_key_dict=user_api_key_dict,
                    prisma_client=_passthrough_prisma,
                    managed_files_hook=_passthrough_managed_hook,
                )
                if _new_body is not response_body:
                    response_body = _new_body
                    content = json.dumps(response_body).encode("utf-8")
                    _content_modified = True
                    verbose_proxy_logger.debug(
                        "pass_through_endpoint: managed-id output rewrite applied route=%s method=%s",
                        request.url.path,
                        request.method,
                    )
                else:
                    verbose_proxy_logger.debug(
                        "pass_through_endpoint: managed-id output rewrite no-op route=%s method=%s",
                        request.url.path,
                        request.method,
                    )
            else:
                verbose_proxy_logger.debug(
                    "pass_through_endpoint: managed-id output rewrite skipped (managed_files hook not available) route=%s method=%s",
                    request.url.path,
                    request.method,
                )

        ## LOG SUCCESS
        # Upstream errors are already logged via _log_passthrough_upstream_failure
        # above; the success handler has no status-code awareness of its own; so
        # calling it here for a 4xx/5xx would double-log the same request as both
        # a failure and a success (corrupting spend tracking).
        passthrough_logging_payload["response_body"] = response_body
        end_time: Final = datetime.now()
        if response.status_code < 400:
            await pass_through_endpoint_logging.pass_through_async_success_handler(
                finalize_before_dispatch=True,
                httpx_response=response,
                response_body=response_body,
                url_route=str(url),
                result="",
                start_time=start_time,
                end_time=end_time,
                logging_obj=logging_obj,
                cache_hit=False,
                request_body=_parsed_body or {},
                custom_llm_provider=custom_llm_provider,
                **kwargs,
            )
            bind_budget_reservation_to_callbacks(logging_obj.litellm_params)

        ## CUSTOM HEADERS - `x-litellm-*`
        custom_headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=litellm_call_id,
            model_id=None,
            cache_key=None,
            api_base=str(url._uri_reference),
            response_cost=logging_obj.finalized_cost.amount if logging_obj.finalized_cost is not None else None,
            litellm_logging_obj=logging_obj,
        )

        # Call response headers hook
        callback_headers = await proxy_logging_obj.post_call_response_headers_hook(
            data=_parsed_body or {},
            user_api_key_dict=user_api_key_dict,
            response=response,
            request_headers=dict(redact_credential_headers(request.headers)),
        )
        if callback_headers:
            custom_headers.update(callback_headers)

        response_headers: Final = HttpPassThroughEndpointHelpers.get_response_headers(
            headers=response.headers,
            custom_headers=custom_headers,
        )
        emitted_call_id: Final = (
            JSON_OBJECT.validate_python(response_headers).get(LITELLM_CALL_ID_HEADER)
            if response.status_code >= 400
            else None
        )
        error_call_id: Final = (
            error_body_call_id(general_settings_view(), emitted_call_id) if isinstance(emitted_call_id, str) else None
        )
        relayed_content: Final = (
            json.dumps(with_call_id(JSON_OBJECT.validate_python(response_body), error_call_id)).encode("utf-8")
            if error_call_id is not None and isinstance(response_body, dict)
            else content
        )
        if _content_modified:
            response_headers.pop("content-length", None)

        return Response(
            content=relayed_content,
            status_code=response.status_code,
            headers=response_headers,
        )
    except ModifyResponseException as e:
        verbose_proxy_logger.info(
            "pass_through_endpoint: Guardrail %s modified response: %s",
            e.guardrail_name,
            str(e.message or "")[:200],
        )
        try:
            await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=e,
                request_data=_build_passthrough_failure_request_payload(
                    parsed_body=e.request_data,
                    kwargs={"call_type": CallTypes.pass_through.value, "litellm_call_id": litellm_call_id},
                    logging_obj=None,
                    custom_llm_provider=custom_llm_provider,
                    url=url,
                    builtin_provider_route=builtin_provider_route,
                ),
            )
        except Exception:
            verbose_proxy_logger.warning(
                "pass_through_endpoint: post_call_failure_hook raised during guardrail block",
                exc_info=True,
            )
        error_body: Final = {
            "error": {
                "message": e.message or "Response blocked by guardrail",
                "type": "content_filter",
                "guardrail_name": e.guardrail_name,
                "model": e.model,
            }
        }
        return Response(
            content=json.dumps(error_body),
            status_code=200,
            media_type="application/json",
            headers={"x-litellm-call-id": litellm_call_id},
        )
    except Exception as e:
        custom_headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=litellm_call_id,
            model_id=None,
            cache_key=None,
            api_base=str(url._uri_reference) if url else None,
        )
        if CustomGuardrail._is_guardrail_intervention(e):
            verbose_proxy_logger.warning(
                "pass_through_endpoint: request blocked by guardrail - %s",
                str(e),
            )
        else:
            verbose_proxy_logger.exception(
                "litellm.proxy.proxy_server.pass_through_endpoint(): Exception occured - %s", e
            )

        #########################################################
        # Monitoring: Trigger post_call_failure_hook
        # for pass through endpoint failure
        #########################################################
        request_payload: Final = _build_passthrough_failure_request_payload(
            parsed_body=_parsed_body,
            kwargs=kwargs,
            logging_obj=logging_obj,
            custom_llm_provider=custom_llm_provider,
            url=url,
            builtin_provider_route=builtin_provider_route,
        )
        _carry_guardrail_logging_info(request_payload, post_call_guardrail_data)

        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=request_payload,
            traceback_str=traceback.format_exc(
                limit=MAXIMUM_TRACEBACK_LINES_TO_LOG,
            ),
        )

        #########################################################

        if isinstance(e, ProxyException):
            raise
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(getattr(e, "detail", str(e)))),
                type=openai_error_type(e, error_status_code(e, status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                code=error_status_code(e, status.HTTP_400_BAD_REQUEST),
                headers=under_caller_headers(relayable_raised_headers(e), custom_headers),
            )
        else:
            error_msg: Final = f"{e}"
            raise ProxyException(
                message=getattr(e, "message", error_msg),
                type=openai_error_type(e, error_status_code(e, 500)),
                param=openai_error_param(e),
                code=error_status_code(e, 500),
                headers=custom_headers,
            )


def _apply_key_team_project_controls(
    user_api_key_dict: UserAPIKeyAuth, metadata: dict[str, object]
) -> dict[str, object]:
    data: Final = LiteLLMProxyRequestSetup.add_key_level_controls(
        key_metadata=user_api_key_dict.metadata,
        data={"metadata": metadata},
        _metadata_variable_name="metadata",
    )
    return LiteLLMProxyRequestSetup.add_team_and_project_level_controls(
        user_api_key_dict=user_api_key_dict,
        metadata=data["metadata"],
    )


_METADATA_ADAPTER: Final = TypeAdapter(dict[str, object])
_OBJECT_LIST: Final = TypeAdapter(list[object])


def _update_metadata_with_tags_in_header(
    request: Request, metadata: dict, *, strip_system_tags: bool = False
) -> dict[str, object]:
    """
    If tags are in the request headers, add them to the metadata

    Used for google and vertex JS SDKs, and Azure passthrough
    Checks both 'tags' and 'x-litellm-tags' headers
    """
    tags_to_add: Final[list[str]] = []

    # Check for 'tags' header first
    _tags = request.headers.get("tags")
    if _tags:
        tags_to_add.extend([tag.strip() for tag in _tags.split(",")])

    _tags = request.headers.get("x-litellm-tags")
    if _tags:
        tags_to_add.extend([tag.strip() for tag in _tags.split(",")])

    # Only add tags key if there are tags to add
    caller_tags: Final = (
        [tag for tag in tags_to_add if tag and not is_system_tag(tag)] if strip_system_tags else tags_to_add
    )
    if caller_tags:
        metadata["tags"] = LiteLLMProxyRequestSetup.merge_tags(
            request_tags=metadata.get("tags"),
            tags_to_add=caller_tags,
        )

    ai_tool_tags: Final[object] = getattr(getattr(request, "state", None), "litellm_ai_tool_budget_tags", ())
    merged_metadata: Final = _METADATA_ADAPTER.validate_python(metadata)
    merged_tags: Final = merged_metadata.get("tags")
    verified_tags: Final = _OBJECT_LIST.validate_python(ai_tool_tags if isinstance(ai_tool_tags, tuple) else [])
    restored_metadata: Final[dict[str, object]] = (  # mutable-ok: legacy enrichment writes this dict
        {
            **merged_metadata,
            "tags": [
                *(
                    tag
                    for tag in _OBJECT_LIST.validate_python(merged_tags if isinstance(merged_tags, list) else [])
                    if not is_system_tag(tag)
                ),
                *verified_tags,
            ],
        }
        if isinstance(merged_tags, list) or verified_tags
        else merged_metadata
    )
    request_data: Final[dict[str, object]] = {  # mutable-ok: legacy enrichment writes this wrapper
        "metadata": restored_metadata
    }
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, request_data)
    return restored_metadata


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


async def _parse_request_data_by_content_type(
    request: Request,
) -> tuple[object, object, None, object]:
    """
    Parse request data based on content type.

    Handles JSON, multipart/form-data, and URL-encoded form data.

    Returns:
        Tuple of (query_params_data, custom_body_data, file_data, stream)
    """
    if _is_provider_payload(request):
        return None, None, None, None
    content_type: Final = request.headers.get("content-type", "")

    query_params_data = None
    custom_body_data = None
    file_data: Final = None
    stream = None

    if "application/json" in content_type:
        # ✅ Handle JSON
        try:
            json_body: Final = require_attributes(
                _DECODED_JSON.validate_python(await request.json()), _SupportsGet, "get"
            )
            query_params_data = json_body.get("query_params")
            custom_body_data = json_body.get("custom_body")
            stream = json_body.get("stream")
        except json.JSONDecodeError:
            # Handle requests with no body (e.g., DELETE requests)
            pass
    elif "multipart/form-data" in content_type:
        # ✅ Try to parse as JSON first (handles misconfigured clients sending JSON with multipart content-type)
        # If that fails, skip parsing - pass_through_request will handle actual multipart
        try:
            multipart_json_body: Final = require_attributes(
                _DECODED_JSON.validate_python(await request.json()), _SupportsGet, "get"
            )
            # Successfully parsed as JSON - treat as JSON body
            query_params_data = multipart_json_body.get("query_params")
            custom_body_data = multipart_json_body.get("custom_body")
            stream = multipart_json_body.get("stream")
            # If custom_body is not set, use the entire body
            if custom_body_data is None and multipart_json_body:
                custom_body_data = multipart_json_body
        except (json.JSONDecodeError, Exception):
            # Not JSON - this is actual multipart data
            # Skip parsing here to avoid consuming the request body stream
            # make_multipart_http_request will handle it
            pass

    elif "application/x-www-form-urlencoded" in content_type:
        # ✅ Handle URL-encoded form data
        form: Final = await request.form()
        query_params_data = form.get("query_params")
        custom_body_data = form.get("custom_body")

    else:
        # ✅ Fallback: maybe no body, just query params
        query_params_data = dict(request.query_params) or None

    return query_params_data, custom_body_data, file_data, stream


def create_pass_through_route(
    endpoint: object,
    target: str,
    custom_headers: Mapping[str, object] | None = None,
    _forward_headers: bool | None = False,
    _merge_query_params: bool | None = False,
    dependencies: Sequence[params.Depends] | None = None,
    include_subpath: bool | None = False,
    cost_per_request: float | None = None,
    custom_llm_provider: str | None = None,
    is_streaming_request: bool | None = False,
    query_params: dict | None = None,
    default_query_params: dict[str, object] | None = None,
    guardrails: dict[str, object] | None = None,
    config_file_path: str | None = None,
    timeout: float | None = None,
    upstream_headers_filter: Callable[[Mapping[str, str]], Mapping[str, str]] = _unfiltered_headers,
    upstream_request_filter: UpstreamRequestFilter = _unfiltered_request,
    validate_redirects: bool = False,
    operation: GenAIOperation | None = None,
    keep_target_query: bool = False,
    late_sse_framing: LateSseFraming = OPENAI_LATE_SSE_FRAMING,
):
    # check if target is an adapter.py or a url
    from litellm._uuid import uuid
    from litellm.proxy.types_utils.utils import get_instance_fn

    try:
        if isinstance(target, CustomLogger):
            adapter = target
        else:
            adapter = get_instance_fn(value=target, config_file_path=config_file_path)
        adapter_id: Final = str(uuid.uuid4())
        litellm.adapters = [{"id": adapter_id, "adapter": adapter}]

        async def endpoint_func(
            request: Request,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
            subpath: str = "",  # captures sub-paths when include_subpath=True
        ):
            return await chat_completion_pass_through_endpoint(
                fastapi_response=fastapi_response,
                request=request,
                adapter_id=adapter_id,
                user_api_key_dict=user_api_key_dict,
            )

    except Exception:
        verbose_proxy_logger.debug("Defaulting to target being a url.")

        async def endpoint_func(
            request: Request,
            fastapi_response: Response,
            user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
            subpath: str = "",  # captures sub-paths when include_subpath=True
        ):
            from litellm.proxy.auth.auth_utils import (  # noqa: PLC0415
                get_request_route,
            )
            from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
                InitPassThroughEndpointHelpers,
            )

            path: Final = get_request_route(request)

            # Parse request data based on content type
            (
                query_params_data,
                custom_body_data,
                file_data,
                stream,
            ) = await _parse_request_data_by_content_type(request)

            if not InitPassThroughEndpointHelpers.is_registered_pass_through_route(route=path) or (
                custom_llm_provider is None and RouteChecks.is_builtin_eu_jev_decision_route(route=path)
            ):
                raise HTTPException(
                    status_code=404,
                    detail=f"Pass-through endpoint {endpoint} not found. This could have been deleted or not yet added to the proxy.",
                )

            serves_configured_route: Final = custom_llm_provider != "eu_jev"
            passthrough_params: Final = (
                InitPassThroughEndpointHelpers.get_registered_pass_through_route(route=path, method=request.method)
                if serves_configured_route
                else None
            )
            if (
                serves_configured_route
                and passthrough_params is None
                and InitPassThroughEndpointHelpers.get_registered_pass_through_route(route=path) is not None
            ):
                raise HTTPException(
                    status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
                    detail=f"Method {request.method} is not allowed for pass-through endpoint {path}.",
                )
            target_params: Final[dict[str, object]] = {
                "target": target,
                "custom_headers": custom_headers,
                "forward_headers": _forward_headers,
                "merge_query_params": _merge_query_params,
                "cost_per_request": cost_per_request,
                "guardrails": None,
                "timeout": timeout,
            }

            if passthrough_params is not None:
                target_params.update(passthrough_params.get("passthrough_params", {}))

            # Extract and cast parameters with proper types
            param_target: Final = target_params.get("target") or target
            param_custom_headers: Final = target_params.get("custom_headers", custom_headers)
            param_forward_headers: Final = target_params.get("forward_headers", _forward_headers)
            param_merge_query_params: Final = target_params.get("merge_query_params", _merge_query_params)
            param_cost_per_request: Final = target_params.get("cost_per_request", cost_per_request)
            param_guardrails: Final = target_params.get("guardrails", None)
            param_default_query_params: Final = target_params.get("default_query_params", None)
            param_timeout: Final = target_params.get("timeout", timeout)

            # Construct the full target URL with subpath if needed
            full_target: Final = HttpPassThroughEndpointHelpers.construct_target_url_with_subpath(
                base_target=cast(str, param_target),
                subpath=subpath,
                include_subpath=include_subpath,
            )

            # Ensure custom_headers is a dict. Botocore returns a HeadersDict
            # for SigV4-prepared requests, which is a Mapping but not a dict.
            headers_dict: Final[dict[str, object]] = (
                {**param_custom_headers} if isinstance(param_custom_headers, Mapping) else {}
            )

            # Ensure query_params and custom_body are dicts or None
            final_query_params: Final = query_params_data if isinstance(query_params_data, dict) else {}
            if query_params:
                final_query_params.update(query_params)
            # Programmatic callers set LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY on
            # request.state (see Bedrock proxy). Parsed JSON envelope otherwise.
            state_custom_body: Final[dict | None] = getattr(
                request.state,
                LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY,
                None,
            )
            final_custom_body: dict | None = None
            if isinstance(state_custom_body, dict):
                final_custom_body = state_custom_body
            elif isinstance(custom_body_data, dict):
                final_custom_body = custom_body_data

            native_plan: Final[object] = getattr(getattr(request, "state", None), PASSTHROUGH_FALLBACK_STATE, None)
            is_stream: Final = bool(is_streaming_request or stream) and not isinstance(
                native_plan, VectorStorePassthroughPlan
            )

            async def _relay() -> Response:
                try:
                    return await pass_through_request(
                        request=request,
                        target=full_target,
                        custom_headers=cast(dict[str, str], headers_dict),  # cast-ok: registry erases header types
                        user_api_key_dict=user_api_key_dict,
                        forward_headers=cast(bool | None, param_forward_headers),
                        merge_query_params=cast(bool | None, param_merge_query_params),
                        query_params=final_query_params,
                        default_query_params=cast(dict | None, param_default_query_params),
                        stream=is_stream,
                        custom_body=final_custom_body,
                        cost_per_request=cast(float | None, param_cost_per_request),
                        custom_llm_provider=custom_llm_provider,
                        guardrails_config=cast(dict | None, param_guardrails),
                        timeout=cast(float | None, param_timeout),
                        upstream_headers_filter=upstream_headers_filter,
                        upstream_request_filter=upstream_request_filter,
                        validate_redirects=validate_redirects,
                        operation=operation,
                        keep_target_query=keep_target_query,
                        preserve_trace_context=target_params.get("preserve_trace_context") is True,
                        strip_litellm_params=target_params.get("strip_litellm_params") is not False,
                    )
                finally:
                    _clear_pass_through_request_state(request.state)

            # The upstream withholds its response headers until its first token, so
            # the whole time-to-first-token is spent inside _relay with nothing on
            # the wire. Off unless an operator sets an interval.
            return await open_sse_before_first_byte(
                _relay(),
                ping_interval_seconds=(litellm.sse_keepalive_ping_interval_seconds if is_stream else None),
                late_framing=late_sse_framing,
            )

    setattr(endpoint_func, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
    return endpoint_func


def create_websocket_passthrough_route(
    endpoint: str,
    target: str,
    custom_headers: dict[str, object] | None = None,
    _forward_headers: bool | None = False,
    dependencies: Sequence[params.Depends] | None = None,
    cost_per_request: float | None = None,
):
    """
    Create a WebSocket passthrough route function.

    Args:
        endpoint: The endpoint path (for logging purposes)
        target: The target WebSocket URL (e.g., "wss://api.example.com/ws")
        custom_headers: Custom headers to include in the WebSocket connection
        _forward_headers: Whether to forward incoming headers
        dependencies: FastAPI dependencies to inject

    Returns:
        A WebSocket passthrough function that can be registered with app.websocket()
    """
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket

    async def websocket_endpoint_func(
        websocket: WebSocket,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth_websocket),
        **kwargs: object,  # For additional query parameters
    ):
        """
        WebSocket passthrough endpoint function.

        This function handles the WebSocket connection by:
        1. Accepting the incoming WebSocket connection
        2. Establishing a connection to the target WebSocket
        3. Forwarding messages bidirectionally
        4. Handling connection cleanup
        """
        return await websocket_passthrough_request(
            websocket=websocket,
            target=target,
            custom_headers=custom_headers or {},
            user_api_key_dict=user_api_key_dict,
            forward_headers=_forward_headers,
            endpoint=endpoint,
            cost_per_request=cost_per_request,
            accept_websocket=True,  # Generic usage should accept the WebSocket
        )

    return websocket_endpoint_func


def _rewrite_vertex_live_setup_model(text_data: str, setup_model_rewriter: Callable[[str], str] | None) -> str:
    """
    Rewrite the model of a Vertex AI Live ``setup`` frame, leaving every other frame byte-identical
    """
    if setup_model_rewriter is None:
        return text_data
    try:
        message: Final[object] = _DECODED_JSON.validate_python(json.loads(text_data))
    except json.JSONDecodeError:
        return text_data
    if not isinstance(message, dict):
        return text_data
    setup: Final = message.get("setup")
    if not isinstance(setup, dict):
        return text_data
    setup_model: Final = setup.get("model")
    if not isinstance(setup_model, str):
        return text_data
    rewritten_model: Final = setup_model_rewriter(setup_model)
    if rewritten_model == setup_model:
        return text_data
    return json.dumps({**message, "setup": {**setup, "model": rewritten_model}})


VERTEX_LIVE_UNDECODABLE_BINARY_CLOSE_REASON: Final = "Rejected Request: binary messages must be UTF-8 encoded JSON"


def _rewrite_vertex_live_binary_setup_model(
    bytes_data: bytes, setup_model_rewriter: Callable[[str], str] | None
) -> bytes | None:
    if setup_model_rewriter is None:
        return bytes_data
    try:
        text_data: Final = bytes_data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return _rewrite_vertex_live_setup_model(text_data, setup_model_rewriter).encode("utf-8")


def _resolved_vertex_live_setup(
    setup_data: Mapping[str, object], setup_model_rewriter: Callable[[str], str] | None
) -> Mapping[str, object]:
    """
    Give the model extractor the same fully qualified path the upstream will receive.

    Clients may name a bare gateway alias, which the rewriter turns into a ``projects/...`` path before
    it reaches Vertex. The extractor only reads a path containing ``/models/``, so running it on the raw
    frame logs the session as ``unknown`` at no cost, which is precisely the supported client form
    """
    setup_model: Final = setup_data.get("model")
    if setup_model_rewriter is None or not isinstance(setup_model, str):
        return setup_data
    return {**setup_data, "model": setup_model_rewriter(setup_model)}


def _decoded_frame(frame: str | bytes) -> object:
    try:
        return _DECODED_JSON.validate_python(meteorjson.loads(frame))
    except meteorjson.JSONDecodeError:
        return _DECODED_JSON.validate_python(json.loads(frame if isinstance(frame, str) else frame.decode("utf-8")))


def _json_object_frame(frame: str | bytes) -> dict[str, object] | None:
    try:
        decoded: Final = _decoded_frame(frame)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return decoded if isinstance(decoded, dict) else None


def truncated_close_reason(reason: str) -> str:
    """
    Fit a close reason inside the byte budget a WebSocket close frame allows, without splitting a character
    """
    encoded: Final = reason.encode("utf-8")
    if len(encoded) <= WEBSOCKET_CLOSE_REASON_MAX_BYTES:
        return reason
    return encoded[:WEBSOCKET_CLOSE_REASON_MAX_BYTES].decode("utf-8", errors="ignore")


SENDABLE_CLOSE_CODES: Final = frozenset(CloseCode) - frozenset(
    {CloseCode.NO_STATUS_RCVD, CloseCode.ABNORMAL_CLOSURE, CloseCode.TLS_HANDSHAKE}
)


def _client_socket_is_open(websocket: WebSocket) -> bool:
    """
    Starlette tracks the two halves separately and raises on a second close, so both have to still be live
    """
    return (
        websocket.client_state != WebSocketState.DISCONNECTED
        and websocket.application_state != WebSocketState.DISCONNECTED
    )


def _upstream_close_to_relay(task_results: Iterable[object], *, relay_normal_close: bool = False) -> Close | None:
    """
    Skip a reasonless normal close unless the protocol needs to preserve it even on a provider error.

    Codes outside ``SENDABLE_CLOSE_CODES`` and the private range never travel on the wire (1006 for a socket that
    died without a close frame, 1005 for one that sent no code), so relaying them would build an invalid frame
    """
    upstream_close: Final = next((result for result in task_results if isinstance(result, Close)), None)
    if upstream_close is None:
        return None
    if not relay_normal_close and upstream_close.code == 1000 and upstream_close.reason == "":
        return None
    if upstream_close.code not in SENDABLE_CLOSE_CODES and not 3000 <= upstream_close.code < 5000:
        return None
    return upstream_close


_WEBSOCKET_FORWARDED_HEADERS: Final = frozenset(("x-goog-user-project",))
# Leave headroom for the PostgreSQL index on spend log session IDs.
_WEBSOCKET_SESSION_ID_MAX_BYTES: Final = 1024


async def _relay_request_headers(
    request: Request,
    custom_headers: dict[str, str],  # mutable-ok: the forwarding helper adds x-pass aliases in place
    forward_headers: bool | None,
    preserve_trace_context: bool,
    upstream_headers_filter: Callable[[Mapping[str, str]], Mapping[str, str]],
    parent_span: object,
) -> Mapping[str, str]:
    tracestate: Final = request.headers.getlist("tracestate") if preserve_trace_context else ()
    cached: Final = safe_get_request_headers(request)
    incoming: Final = await passthrough_request_headers(request, cached)
    request_headers: Final = {**incoming, "tracestate": ",".join(tracestate)} if len(tracestate) > 1 else incoming
    relay_headers: Final = (
        _with_caller_trace_headers(custom_headers, request_headers)
        if preserve_trace_context and forward_headers is not True
        else custom_headers
    )
    forwarded_headers: Final = HttpPassThroughEndpointHelpers.forward_headers_from_request(
        request_headers=request_headers,
        headers=relay_headers,
        forward_headers=forward_headers,
    )
    filtered_headers: Final = upstream_headers_filter(forwarded_headers)
    return (
        filtered_headers if preserve_trace_context else _with_trace_context(filtered_headers, parent_span=parent_span)
    )


def _with_caller_trace_headers(
    configured: Mapping[str, str], incoming: Mapping[str, str]
) -> dict[str, str]:  # mutable-ok: the header forwarding helper adds x-pass aliases in place
    configured_names: Final = frozenset(name.lower() for name in configured)
    return {
        **{
            name: incoming[name]
            for name in ("traceparent", "tracestate")
            if name in incoming and name not in configured_names
        },
        **configured,
    }


def _with_trace_context(headers: Mapping[str, str], parent_span: object) -> dict[str, str]:
    try:
        from litellm.integrations.otel.plumbing.context import inject_trace_context
    except ImportError:
        return dict(headers)
    return inject_trace_context(headers, parent_span=parent_span)


@dataclass(frozen=True, slots=True)
class WebsocketFrameModelAllowed:
    access_groups: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WebsocketFrameModelRefused:
    message: str
    error_type: str


WebsocketFrameModelVerdict: TypeAlias = WebsocketFrameModelAllowed | WebsocketFrameModelRefused


class WebsocketFrameModelGate(Protocol):
    async def __call__(self, websocket: WebSocket, model: str, /) -> WebsocketFrameModelVerdict: ...


WebsocketUpstreamFrameClassifier: TypeAlias = Callable[[Mapping[str, object]], WebsocketUpstreamFrameKind]
_SESSION_FRAMES_EVERY_ROW_CARRIES: Final[frozenset[WebsocketUpstreamFrameKind]] = frozenset(
    {"opens_session", "updates_session"}
)
_FrameT = TypeVar("_FrameT", bound=Mapping[str, object])


@dataclass(frozen=True, slots=True)
class _TurnAuthorization:
    requested_model: str | None
    access_groups: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ForwardClientFrame:
    starts_turn: bool
    turn: _TurnAuthorization | None
    lane: str | None


@dataclass(frozen=True, slots=True)
class _RefuseClientFrame:
    refusal: WebsocketFrameModelRefused


@dataclass(frozen=True, slots=True)
class _ClientFrameRequests:
    starts_turn: bool
    lane: str | None
    turn_model: str | None
    models: tuple[str, ...]
    unverifiable_model_refusal: str | None


_NO_CLIENT_FRAME_REQUESTS: Final = _ClientFrameRequests(
    starts_turn=False, lane=None, turn_model=None, models=(), unverifiable_model_refusal=None
)
_FORWARD_WITHOUT_TURN: Final = _ForwardClientFrame(starts_turn=False, turn=None, lane=None)
_UNREADABLE_CLIENT_FRAME: Final = _RefuseClientFrame(
    refusal=WebsocketFrameModelRefused(
        message="The gateway cannot parse this frame, so it cannot check which model it asks for.",
        error_type="invalid_request_error",
    )
)
_TURN_STARTING_FRAME: Final = "response.create"
_FRAME_TEXT_WORTH_PARSING: Final = (f'"{_TURN_STARTING_FRAME}"', '"model"', '"prompt"', '"tools"', "\\")
_TURN_MODEL_PLACEMENTS: Final = (("model",), ("response", "model"), ("session", "model"))
_TRANSCRIPTION_MODEL_PLACEMENTS: Final = (
    ("session", "input_audio_transcription", "model"),
    ("session", "audio", "input", "transcription", "model"),
)
_STORED_PROMPT_PLACEMENTS: Final = (("prompt",), ("response", "prompt"), ("session", "prompt"))
_TOOL_LIST_PLACEMENTS: Final = (("tools",), ("response", "tools"), ("session", "tools"))
_TOOL_THAT_RUNS_A_MODEL: Final = "image_generation"
STORED_PROMPT_PROBE_MODEL: Final = "litellm-unverifiable-stored-prompt-model"
_STORED_PROMPT_REFUSAL: Final = (
    "This key is limited to specific models, so it cannot run a stored prompt. "
    "The gateway cannot check which model a stored prompt runs."
)
_UNNAMED_TOOL_MODEL_REFUSAL: Final = (
    "This key is limited to specific models, so an image_generation tool has to name its model. "
    "The gateway cannot check which model an unnamed one runs."
)
_FIRST_SENTENCE: Final = re.compile(r".*?[.!?](?=\s|$)")
_LANE_NAME: Final = re.compile(r"[A-Za-z0-9_.-]{1,256}")
_UNROUTABLE_LANE_REFUSAL: Final = _RefuseClientFrame(
    refusal=WebsocketFrameModelRefused(
        message=(
            "This stream_id is not a lane name the provider accepts. "
            "The provider's error for it names no lane, so the gateway cannot tell which turn it refuses."
        ),
        error_type="invalid_request_error",
    )
)


def _may_name_a_model(text_data: str) -> bool:
    return any(marker in text_data for marker in _FRAME_TEXT_WORTH_PARSING)


def _frame_lane(frame: Mapping[str, object]) -> str | None:
    stream_id: Final = frame.get("stream_id")
    return stream_id if isinstance(stream_id, str) else None


def _names_an_unroutable_lane(frame: Mapping[str, object]) -> bool:
    stream_id: Final = frame.get("stream_id")
    return stream_id is not None and not (isinstance(stream_id, str) and _LANE_NAME.fullmatch(stream_id) is not None)


def _frames_of_lane(lane: str | None) -> Callable[[Mapping[str, object]], bool]:
    def in_lane(frame: Mapping[str, object]) -> bool:
        return _frame_lane(frame) == lane

    return in_lane


def _every_frame(_frame: Mapping[str, object]) -> bool:
    return True


def _without_earlier_session_updates(
    upstream_frame_kind: WebsocketUpstreamFrameClassifier,
    frames: Sequence[_FrameT],
    latest_update: _FrameT,
) -> tuple[_FrameT, ...]:
    return tuple(
        frame
        for index, frame in enumerate(frames)
        if frame is latest_update
        or upstream_frame_kind(frame) != "updates_session"
        or _unbilled_usage_ran_under(map(upstream_frame_kind, frames[index + 1 :]))
    )


def _unbilled_usage_ran_under(later_kinds: Iterable[WebsocketUpstreamFrameKind]) -> bool:
    return "bills_usage" in takewhile(lambda kind: kind != "updates_session", later_kinds)


def _nested_frame(frame: Mapping[str, object] | None, key: str) -> Mapping[str, object] | None:
    return None if frame is None else as_str_mapping(frame.get(key))


def _placed_value(frame: Mapping[str, object], placement: Sequence[str]) -> object:
    *parents, leaf = placement
    container: Final = reduce(_nested_frame, parents, frame)
    return None if container is None else container.get(leaf)


def _placed_models(frame: Mapping[str, object], placements: Iterable[Sequence[str]]) -> tuple[str, ...]:
    placed: Final = (_placed_value(frame, placement) for placement in placements)
    return tuple(value for value in placed if isinstance(value, str))


def _placed_tools(frame: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    tool_lists: Final = (_placed_value(frame, placement) for placement in _TOOL_LIST_PLACEMENTS)
    tools: Final = chain.from_iterable(as_object_list(tool_list) or () for tool_list in tool_lists)
    return tuple(tool for tool in map(as_str_mapping, tools) if tool is not None)


def _unverifiable_model_refusal(frame: Mapping[str, object], tools: Sequence[Mapping[str, object]]) -> str | None:
    prompts: Final = (_placed_value(frame, placement) for placement in _STORED_PROMPT_PLACEMENTS)
    if any(isinstance(prompt, Mapping) for prompt in prompts):
        return _STORED_PROMPT_REFUSAL
    if any(tool.get("type") == _TOOL_THAT_RUNS_A_MODEL and not isinstance(tool.get("model"), str) for tool in tools):
        return _UNNAMED_TOOL_MODEL_REFUSAL
    return None


def _client_frame_requests(frame_data: str | bytes) -> _ClientFrameRequests | _RefuseClientFrame:
    if isinstance(frame_data, str) and not _may_name_a_model(frame_data):
        return _NO_CLIENT_FRAME_REQUESTS
    try:
        frame: Final = _json_object_frame(frame_data)
    except (RecursionError, ValueError):
        return _UNREADABLE_CLIENT_FRAME
    if frame is None:
        return _NO_CLIENT_FRAME_REQUESTS
    if _names_an_unroutable_lane(frame):
        return _UNROUTABLE_LANE_REFUSAL
    turn_models: Final = _placed_models(frame, _TURN_MODEL_PLACEMENTS)
    tools: Final = _placed_tools(frame)
    tool_models: Final = (model for model in (tool.get("model") for tool in tools) if isinstance(model, str))
    return _ClientFrameRequests(
        starts_turn=frame.get("type") == _TURN_STARTING_FRAME,
        lane=_frame_lane(frame),
        turn_model=next(iter(turn_models), None),
        models=tuple(
            dict.fromkeys((*turn_models, *_placed_models(frame, _TRANSCRIPTION_MODEL_PLACEMENTS), *tool_models))
        ),
        unverifiable_model_refusal=_unverifiable_model_refusal(frame, tools),
    )


def _unverifiable_model_probe_refusal(probe: WebsocketFrameModelRefused, message: str) -> WebsocketFrameModelRefused:
    if probe.error_type.endswith("_model_access_denied"):
        return WebsocketFrameModelRefused(message=message, error_type=probe.error_type)
    return probe


async def _client_frame_verdict(
    websocket: WebSocket, frame_data: str | bytes, gate: WebsocketFrameModelGate | None
) -> _ForwardClientFrame | _RefuseClientFrame:
    if gate is None:
        return _FORWARD_WITHOUT_TURN
    requests: Final = _client_frame_requests(frame_data)
    if isinstance(requests, _RefuseClientFrame):
        return requests
    verdicts: Final = tuple([await gate(websocket, model) for model in requests.models])
    refusal: Final = next((verdict for verdict in verdicts if isinstance(verdict, WebsocketFrameModelRefused)), None)
    if refusal is not None:
        return _RefuseClientFrame(refusal=refusal)
    if requests.unverifiable_model_refusal is not None and isinstance(
        probe := await gate(websocket, STORED_PROMPT_PROBE_MODEL), WebsocketFrameModelRefused
    ):
        return _RefuseClientFrame(refusal=_unverifiable_model_probe_refusal(probe, requests.unverifiable_model_refusal))
    allowed: Final = tuple(verdict for verdict in verdicts if isinstance(verdict, WebsocketFrameModelAllowed))
    return _ForwardClientFrame(
        starts_turn=requests.starts_turn,
        lane=requests.lane,
        turn=(
            _TurnAuthorization(requested_model=requests.turn_model, access_groups=allowed[0].access_groups)
            if requests.turn_model is not None and allowed
            else None
        ),
    )


def _refusal_close_reason(message: str) -> str:
    first_sentence: Final = _FIRST_SENTENCE.match(message)
    return truncated_close_reason(message if first_sentence is None else first_sentence.group(0))


async def refuse_websocket(websocket: WebSocket, refusal: WebsocketFrameModelRefused) -> None:
    await websocket.send_text(realtime_error_event(refusal.message, error_type=refusal.error_type))
    await websocket.close(code=CloseCode.POLICY_VIOLATION, reason=_refusal_close_reason(refusal.message))


def _stamp_billed_turn(kwargs: Mapping[str, object], turn: _TurnAuthorization) -> None:
    litellm_params: Final = as_str_mapping(kwargs.get("litellm_params"))
    metadata: Final = None if litellm_params is None else litellm_params.get("metadata")
    if not isinstance(metadata, MutableMapping):
        return
    metadata[MODEL_ACCESS_GROUP_METADATA_KEY] = list(turn.access_groups)
    if turn.requested_model is not None:
        metadata["model_group"] = turn.requested_model


def _opening_model(target: str) -> str | None:
    return next(iter(parse_qs(urlparse(target).query).get("model", ())), None)


class _WebsocketTurnLedger:
    def __init__(self, opening: _TurnAuthorization, started: datetime) -> None:
        self.opening = opening
        self.queued_turns: Mapping[str | None, tuple[_TurnAuthorization | None, ...]] = MappingProxyType({})
        self.session_opened = False
        self.started = started
        self.logged_turns = 0
        self.unstarted_turns = 0

    def current(self, lane: str | None) -> _TurnAuthorization:
        oldest: Final = next(iter(self.queued_turns.get(lane, ())), None)
        return self.opening if oldest is None else oldest

    def queue_turn(self, lane: str | None, turn: _TurnAuthorization | None) -> None:
        self.unstarted_turns += 1
        if not self.session_opened:
            self.queued_turns = MappingProxyType({**self.queued_turns, lane: (*self.queued_turns.get(lane, ()), turn)})

    def open_session(self) -> None:
        self.session_opened = True
        self.queued_turns = MappingProxyType({})

    def close_turn(self, lane: str | None, end_time: datetime) -> None:
        self.logged_turns += 1
        self.started = end_time
        self._forget_turn(lane, 0)

    def start_turn(self) -> None:
        self.unstarted_turns = max(0, self.unstarted_turns - 1)

    def drop_refused_turn(self, lane: str | None, lane_is_running_a_turn: bool) -> None:
        self.start_turn()
        self._forget_turn(lane, 1 if lane_is_running_a_turn else 0)

    def _forget_turn(self, lane: str | None, position: int) -> None:
        turns: Final = self.queued_turns.get(lane, ())
        self.queued_turns = MappingProxyType({**self.queued_turns, lane: (*turns[:position], *turns[position + 1 :])})


def _session_end_needs_a_row(
    upstream_frame_kind: WebsocketUpstreamFrameClassifier | None,
    unlogged_frames: Sequence[Mapping[str, object]],
    ledger: _WebsocketTurnLedger,
) -> bool:
    if upstream_frame_kind is None:
        return True
    kinds: Final = frozenset(map(upstream_frame_kind, unlogged_frames))
    return "starts_turn" in kinds or (ledger.logged_turns == 0 and bool(kinds - {"opens_session"}))


def _turn_in_flight(
    upstream_frame_kind: WebsocketUpstreamFrameClassifier | None, unlogged_frames: Sequence[Mapping[str, object]]
) -> bool:
    return upstream_frame_kind is not None and any(
        upstream_frame_kind(frame) == "starts_turn" for frame in unlogged_frames
    )


def _passthrough_close(
    upstream_frame_kind: WebsocketUpstreamFrameClassifier | None, turn_cut: bool
) -> ResponsesWebSocketClose:
    if upstream_frame_kind is None:
        return "settled_by_its_log"
    return "turn_unfinished" if turn_cut else "turns_finished"


def _turn_owed(
    upstream_frame_kind: WebsocketUpstreamFrameClassifier | None,
    unlogged_frames: Sequence[Mapping[str, object]],
    ledger: _WebsocketTurnLedger,
) -> bool:
    return _turn_in_flight(upstream_frame_kind, unlogged_frames) or (
        upstream_frame_kind is not None and ledger.unstarted_turns > 0
    )


def _lanes_in_flight(
    upstream_frame_kind: WebsocketUpstreamFrameClassifier, unlogged_frames: Sequence[Mapping[str, object]]
) -> tuple[str | None, ...]:
    started: Final = (frame for frame in unlogged_frames if upstream_frame_kind(frame) == "starts_turn")
    return tuple(dict.fromkeys(map(_frame_lane, started)))


async def _reject_oversized_client_frame(
    websocket: WebSocket, session: ConfiguredWebSocketSession | None, frame: str | bytes | None
) -> bool:
    if session is None or frame is None or not websocket_message_exceeds_limit(frame, session.max_client_message_bytes):
        return False
    await websocket.close(code=1009, reason="Message exceeds the configured request size limit")
    return True


class _HandshakeDenialResponse(JSONResponse):
    # The WebSocket handshake server supplies its own Content-Length for denials.
    @override
    def init_headers(self, headers: Mapping[str, str] | None = None) -> None:
        super().init_headers(headers)
        self.raw_headers = [header for header in self.raw_headers if header[0] != b"content-length"]


async def _deny_websocket_upgrade(websocket: WebSocket, detail: str, *, status_code: int) -> None:
    await websocket.send_denial_response(_HandshakeDenialResponse({"detail": detail}, status_code=status_code))


async def _relay_client_frame(
    websocket: WebSocket,
    upstream_ws: ClientConnection,
    checked_frame: str | bytes,
    forwarded_frame: str | bytes,
    gate: WebsocketFrameModelGate | None,
    ledger: _WebsocketTurnLedger,
) -> _ForwardClientFrame | _RefuseClientFrame:
    verdict: Final = await _client_frame_verdict(websocket, checked_frame, gate)
    match verdict:
        case _RefuseClientFrame(refusal=refusal):
            await refuse_websocket(websocket, refusal)
        case _ForwardClientFrame(starts_turn=True, turn=turn, lane=lane):
            ledger.queue_turn(lane, turn)
            await upstream_ws.send(forwarded_frame)
        case _ForwardClientFrame():
            await upstream_ws.send(forwarded_frame)
    return verdict


_UNDECODABLE_BINARY_CLIENT_FRAME: Final = _RefuseClientFrame(
    refusal=WebsocketFrameModelRefused(
        message=VERTEX_LIVE_UNDECODABLE_BINARY_CLOSE_REASON, error_type="invalid_request_error"
    )
)


async def _relay_client_binary_frame(
    websocket: WebSocket,
    upstream_ws: ClientConnection,
    bytes_data: bytes,
    setup_model_rewriter: Callable[[str], str] | None,
    gate: WebsocketFrameModelGate | None,
    ledger: _WebsocketTurnLedger,
) -> _ForwardClientFrame | _RefuseClientFrame:
    rewritten_bytes: Final = _rewrite_vertex_live_binary_setup_model(bytes_data, setup_model_rewriter)
    if rewritten_bytes is None:
        await websocket.close(code=CloseCode.POLICY_VIOLATION, reason=VERTEX_LIVE_UNDECODABLE_BINARY_CLOSE_REASON)
        return _UNDECODABLE_BINARY_CLIENT_FRAME
    return await _relay_client_frame(websocket, upstream_ws, bytes_data, rewritten_bytes, gate, ledger)


_EXPLICIT_SUCCESS_KWARGS: Final = frozenset({"logging_obj", "passthrough_logging_payload", "custom_llm_provider"})
WALKOUT_TURN_DRAIN_SECONDS: Final = 600.0


def _metered_client_text(meter: WebSocketSessionMeter | None, client_text: str) -> int:
    return 0 if meter is None else meter.measure(client_text)


def _log_session_usage(logging_obj: LiteLLMLoggingObj, usage: WebSocketSessionUsage) -> None:
    logging_obj.model = usage.model  # rebind-ok: the spend logger reads model and cost off the shared logging object
    logging_obj.model_call_details["model"] = usage.model  # rebind-ok: same shared logging object
    logging_obj.model_call_details["custom_llm_provider"] = usage.custom_llm_provider  # rebind-ok: same
    logging_obj.model_call_details["response_cost"] = usage.response_cost  # rebind-ok: same


async def _record_websocket_failure_usage(
    logging_obj: LiteLLMLoggingObj, kwargs: Mapping[str, object], usage: WebSocketSessionUsage, model_group: str | None
) -> None:
    from litellm.proxy.proxy_server import model_max_budget_limiter, proxy_logging_obj

    _log_session_usage(logging_obj, usage)
    combined: Final = Usage(total_tokens=0)
    logging_obj.model_call_details["combined_usage_object"] = combined  # rebind-ok: for failure spend logging
    try:
        await model_max_budget_limiter.record_passthrough_failure_spend(
            kwargs, model=model_group or usage.model, response_cost=usage.response_cost or 0.0
        )
    except Exception:  # noqa: BLE001 - spend logging and socket cleanup must run if the model counter write fails
        verbose_proxy_logger.exception("Failed to debit WebSocket model budgets")
    # Passthrough failures use the proxy failure hook rather than the LLM failure callbacks.
    session_budget: Final = proxy_logging_obj.get_proxy_hook("max_budget_per_session_limiter")
    if isinstance(session_budget, PROXY_MaxBudgetPerSessionHandler):
        await session_budget.async_log_failure_event({**kwargs, "response_cost": usage.response_cost}, None, None, None)


class _DirectWebSocketConnect(connect):
    """Open a credential-bearing upstream session only at its configured URL."""

    def process_redirect(self, exc: Exception) -> Exception:
        return exc


async def websocket_passthrough_request(
    websocket: WebSocket,
    target: str,
    custom_headers: dict,
    user_api_key_dict: UserAPIKeyAuth,
    forward_headers: bool | None = False,
    endpoint: str | None = None,
    cost_per_request: float | None = None,
    accept_websocket: bool = True,
    setup_model_rewriter: Callable[[str], str] | None = None,
    client_frame_model_gate: WebsocketFrameModelGate | None = None,
    upstream_frame_kind: WebsocketUpstreamFrameClassifier | None = None,
    walkout_turn_drain_seconds: float = WALKOUT_TURN_DRAIN_SECONDS,
    builtin_provider_route: bool = False,
    model: str | None = None,
    meter: WebSocketSessionMeter | None = None,
    prepare_session: Callable[[], Awaitable[ConfiguredWebSocketSession | None]] | None = None,
):
    """
    WebSocket passthrough request handler.

    Args:
        websocket: The incoming WebSocket connection
        target: The target WebSocket URL
        custom_headers: Custom headers to include in the connection
        user_api_key_dict: The user API key dictionary
        forward_headers: Whether to forward incoming headers
        endpoint: The endpoint path (for logging purposes)
        cost_per_request: Optional field - cost per request to the target endpoint
        setup_model_rewriter: Optional rewrite of the setup frame's model before it reaches the upstream
        client_frame_model_gate: Optional per-frame check of every model a client frame names
        upstream_frame_kind: Optional sort of upstream frames into the one that ends a billable turn and the ones
            that open the session, so each turn logs its own spend and keeps the session's provider-named model
        walkout_turn_drain_seconds: How long to keep reading a turn the provider is still running after the client
            left or was refused, so the provider's usage for it still reaches spend
        builtin_provider_route: Whether a built-in provider route serves the connection, so its URL names the provider
        model: The model the caller named before connecting, logged on a failure before the setup frame arrives
        meter: Prices the session from the client text frames delivered upstream, for an upstream that reports no usage
        prepare_session: Accepts and configures a native provider session after admission
    """
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.proxy_server import general_settings_view, proxy_config, proxy_logging_obj
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    # Initialize tracking variables
    start_time: Final = datetime.now()
    websocket_messages: Final[list[dict[str, object]]] = []
    metered_total = 0  # rebind-ok: forward_client_to_upstream adds the measure of each client text frame it delivers
    is_vertex_live: Final = bool(endpoint and "/vertex_ai/live" in endpoint)
    forwarded_live_audio: ForwardedLiveAudio = NO_FORWARDED_LIVE_AUDIO  # rebind-ok: grows per delivered frame

    def observe_delivered_frame(frame: str | bytes) -> None:
        nonlocal forwarded_live_audio
        if is_vertex_live:
            forwarded_live_audio = combined_live_audio(  # rebind-ok: accumulate each delivered frame once
                forwarded_live_audio, live_audio_of_client_frame(frame)
            )

    litellm_call_id: Final = str(uuid.uuid4())
    logged_target: Final = (
        target
        if prepare_session is None
        else str(httpx.URL(target).copy_with(userinfo=None, path="/", query=None, fragment=None))
    )
    verbose_proxy_logger.info(
        "WebSocket passthrough (%s): Starting WebSocket connection to %s", endpoint, logged_target
    )

    # Only accept the WebSocket if requested (for generic usage)
    if accept_websocket:
        await websocket.accept()
        verbose_proxy_logger.debug("WebSocket passthrough (%s): WebSocket connection accepted", endpoint)

    configured_header: Final = configured_proxy_key_header()
    forwarded_headers: Final = {
        **custom_headers,
        **await filter_iap_provider_headers(
            websocket,
            {
                header_name: header_value
                for header_name, header_value in websocket.headers.items()
                if forward_headers
                and header_name.lower() in _WEBSOCKET_FORWARDED_HEADERS
                and not matches_proxy_key_header(header_name, configured_header)
            },
            general_settings_view(),
        ),
    }
    upstream_headers: Final = _with_trace_context(forwarded_headers, parent_span=user_api_key_dict.parent_otel_span)

    # Initialize logging object similar to HTTP passthrough
    team_callbacks: Final = _request_callback_wiring(
        user_api_key_dict=user_api_key_dict,
        proxy_config=proxy_config,
        route_description="websocket_passthrough",
    )

    def new_call_payload() -> PassthroughStandardLoggingPayload:
        return PassthroughStandardLoggingPayload(
            url=logged_target,
            request_body={},
            request_method="WEBSOCKET",
            cost_per_request=cost_per_request,
        )

    passthrough_logging_payload: Final = new_call_payload()

    # Create a dummy request object for WebSocket connections to maintain compatibility
    # with the existing _init_kwargs_for_pass_through_endpoint function
    class DummyRequest:
        def __init__(self, url: str, method: str = "WEBSOCKET", headers: dict[str, str] | None = None):
            self.url = httpx.URL(url)
            self.scope = websocket.scope
            self.state = websocket.state if prepare_session is not None else None
            self.query_params = websocket.query_params
            self.method = method
            self.headers = headers or {}

        def __str__(self):
            return f"DummyRequest(url={self.url}, method={self.method})"

    general_settings: Final = general_settings_view()
    configured_key_header: Final = general_settings.get("litellm_key_header_name")
    configured_key_header_names: Final[tuple[str, ...]] = (
        (configured_key_header.lower(),) if isinstance(configured_key_header, str) else ()
    )
    credential_header_names: Final[frozenset[str]] = (
        frozenset(("sec-websocket-protocol", *configured_key_header_names))
        if prepare_session is not None
        else frozenset()
    )
    header_pairs: Final = dict(websocket.headers).items() if prepare_session is not None else websocket.headers.items()
    request_headers: Final = dict(
        redact_credential_headers({name: value for name, value in header_pairs if name not in credential_header_names})
    )
    dummy_request: Final = DummyRequest(
        url=logged_target,
        method="WEBSOCKET",
        headers=request_headers,
    )
    supplied_session_id: Final = (
        get_chain_id_from_headers(dummy_request.headers) if prepare_session is not None else None
    )
    missing_session_policy: Final = general_settings.get("missing_session_id")
    if prepare_session is not None and supplied_session_id is None and missing_session_policy == "reject":
        await _deny_websocket_upgrade(websocket, "Send an x-litellm-session-id header", status_code=400)
        return
    if supplied_session_id is not None and websocket_message_exceeds_limit(
        supplied_session_id, _WEBSOCKET_SESSION_ID_MAX_BYTES
    ):
        await websocket.close(code=1008, reason="Session ID exceeds the 1024-byte limit")
        return
    session_id: Final = supplied_session_id or (
        str(uuid.uuid4()) if prepare_session is not None and missing_session_policy == "generate" else None
    )

    def new_call_logging(call_start: datetime, call_id: str) -> LiteLLMLoggingObj:
        return Logging(
            model="unknown",
            messages=[{"role": "user", "content": "WebSocket connection"}],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=call_start,
            litellm_call_id=call_id,
            litellm_trace_id=session_id,
            function_id="websocket_passthrough",
            dynamic_success_callbacks=team_callbacks.success_callbacks,
            dynamic_failure_callbacks=team_callbacks.failure_callbacks,
            kwargs=team_callbacks.logging_kwargs,
        )

    logging_obj: Final = new_call_logging(start_time, litellm_call_id)

    # Initialize kwargs for logging using the same pattern as HTTP passthrough
    def init_call_kwargs(
        token: UserAPIKeyAuth,
        call_payload: PassthroughStandardLoggingPayload,
        call_id: str,
        call_logging: LiteLLMLoggingObj,
    ) -> dict[str, object]:  # mutable-ok: the Vertex relay stamps the model from setup frames into these kwargs
        return HttpPassThroughEndpointHelpers.init_kwargs_for_pass_through_endpoint(
            user_api_key_dict=token,
            _parsed_body={"model": model} if prepare_session is not None and model is not None else {},
            passthrough_logging_payload=call_payload,
            litellm_call_id=call_id,
            request=dummy_request,
            logging_obj=call_logging,
            websocket_session_id=session_id,
        )

    kwargs: Final = init_call_kwargs(user_api_key_dict, passthrough_logging_payload, litellm_call_id, logging_obj)

    def start_call_logging(call_logging: LiteLLMLoggingObj, call_kwargs: Mapping[str, object]) -> None:
        call_logging.update_environment_variables(
            model="unknown",
            user="unknown",
            optional_params={},
            litellm_params=dict(as_str_mapping(call_kwargs.get("litellm_params")) or {}),
            call_type="pass_through_endpoint",
        )
        call_logging.pre_call(
            input=[{"role": "user", "content": "WebSocket connection"}],
            api_key="",
            additional_args={
                "complete_input_dict": {},
                "api_base": logged_target,
                "headers": upstream_headers,
            },
        )

    start_call_logging(logging_obj, kwargs)

    class MockWebSocketRequest:
        def __init__(self, target_url: str):
            self.method = "WEBSOCKET"
            self.url = target_url

    class MockWebSocketResponse:
        def __init__(self, target_url: str):
            self.status_code = 200
            self.text = "WebSocket connection successful"
            self.headers: dict[str, str] = {}
            self.request = MockWebSocketRequest(target_url)

    ledger: Final = _WebsocketTurnLedger(
        opening=_TurnAuthorization(
            requested_model=_opening_model(logged_target),
            access_groups=tuple(user_api_key_dict.matched_model_access_groups or ()),
        ),
        started=start_time,
    )
    socket_logging: Final = SocketLogging()

    def log_frames(
        call_logging: LiteLLMLoggingObj,
        call_payload: PassthroughStandardLoggingPayload,
        call_kwargs: Mapping[str, object],
        end_time: datetime,
        lane: str | None,
        in_row: Callable[[Mapping[str, object]], bool],
    ) -> None:
        all_frames: Final = list(websocket_messages)
        frames: Final = [frame for frame in all_frames if in_row(frame)]
        websocket_messages[:] = (
            ()
            if upstream_frame_kind is None
            else (
                frame
                for frame in all_frames
                if not in_row(frame) or upstream_frame_kind(frame) in _SESSION_FRAMES_EVERY_ROW_CARRIES
            )
        )
        logged_payload: Final[PassthroughStandardLoggingPayload] = {
            **call_payload,
            "response_body": frames,
            "end_time": end_time,
        }
        if client_frame_model_gate is not None:
            _stamp_billed_turn(call_kwargs, ledger.current(lane))
        success_kwargs: Final = {
            key: value for key, value in call_kwargs.items() if key not in _EXPLICIT_SUCCESS_KWARGS
        }
        custom_llm_provider: Final = call_kwargs.get("custom_llm_provider")

        def success_event() -> Coroutine[object, object, None]:
            return pass_through_endpoint_logging.pass_through_async_success_handler(
                httpx_response=MockWebSocketResponse(logged_target),
                response_body=frames,
                url_route=endpoint or "",
                result="websocket_connection_successful",
                start_time=ledger.started,
                end_time=end_time,
                logging_obj=call_logging,
                cache_hit=False,
                request_body={},
                passthrough_logging_payload=logged_payload,
                custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
                finalize_before_dispatch=False,
                **success_kwargs,
            )

        GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(async_coroutine=socket_logging.tracked(success_event()))
        bind_budget_reservation_to_callbacks(call_logging.litellm_params)

    def log_turn(lane: str | None, in_row: Callable[[Mapping[str, object]], bool]) -> None:
        end_time: Final = datetime.now()
        if upstream_frame_kind is None:
            log_frames(logging_obj, passthrough_logging_payload, kwargs, end_time, lane, in_row)
        else:
            turn_call_id: Final = str(uuid.uuid4())
            turn_logging: Final = new_call_logging(ledger.started, turn_call_id)
            turn_payload: Final = new_call_payload()
            turn_kwargs: Final = init_call_kwargs(
                user_api_key_dict
                if ledger.logged_turns == 0
                else user_api_key_dict.model_copy(update={"budget_reservation": None}),
                turn_payload,
                turn_call_id,
                turn_logging,
            )
            start_call_logging(turn_logging, turn_kwargs)
            log_frames(turn_logging, turn_payload, turn_kwargs, end_time, lane, in_row)
        ledger.close_turn(lane, end_time)

    ### CALL HOOKS ### - modify incoming data / reject request before calling the model
    websocket_request_context: Final = _guardrail_request_context(websocket, user_api_key_dict)
    hook_data: Final = (
        {
            "litellm_call_id": litellm_call_id,
            "proxy_server_request": websocket_request_context,
            "model": model,
            "tags": get_tags_from_request_body(_json_object(kwargs.get("litellm_params"))),
            "metadata": {"session_id": session_id},
        }
        if prepare_session is not None and model is not None
        else {"litellm_call_id": litellm_call_id, "proxy_server_request": websocket_request_context}
    )
    websocket_hook_data: Final = guardrail_request_data_with_streaming(MappingProxyType(hook_data), is_streaming=True)
    stamp_request_team_id(websocket_hook_data, user_api_key_dict.team_id)
    try:
        with route_without_during_call_step():
            updated_hook_data: Final = await proxy_logging_obj.pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                data=websocket_hook_data,
                call_type="pass_through_endpoint",
            )
    except Exception as exc:
        if prepare_session is None:
            await proxy_logging_obj.arelease_refused_responses_websocket_slot(user_api_key_dict)
        elif error_status_code(exc, 500) == 429:
            await _deny_websocket_upgrade(websocket, "WebSocket rate limit exceeded", status_code=429)
            return
        raise
    if (
        prepare_session is not None
        and model is not None
        and (as_str_mapping(updated_hook_data) or {}).get("model") != model
    ):
        verbose_proxy_logger.warning("Native WebSocket admission refused: pre-call hook changed the authorized model")
        await websocket.close(code=1008, reason="Soniox realtime cannot change the authorized model")
        return
    configured_session: Final = None if prepare_session is None else await prepare_session()
    if prepare_session is not None and configured_session is None:
        return
    if upstream_frame_kind is not None:
        proxy_logging_obj.leave_responses_websocket_reservation_to_close()

    unfinished_turn: Final = asyncio.Event()
    failed_session_usage: WebSocketSessionUsage | None = None  # rebind-ok: usage recovered from an upstream failure
    try:
        verbose_proxy_logger.debug(
            "WebSocket passthrough (%s): Establishing upstream connection to %s", endpoint, logged_target
        )
        upstream_connection: Final = (
            connect(target, additional_headers=upstream_headers)
            if configured_session is None
            else _DirectWebSocketConnect(
                target,
                additional_headers={
                    **upstream_headers,
                    "Authorization": configured_session.upstream_authorization.get_secret_value(),
                },
                proxy=None if urlparse(target).scheme == "ws" else True,
                ssl=realtime_ssl_for_url(target),
                logger=logging.Logger("litellm.passthrough.websocket", logging.WARNING),
            )
        )
        async with upstream_connection as upstream_ws:
            deadline: Final = None if configured_session is None else configured_session.deadline
            if configured_session is not None:
                if deadline is not None and deadline <= asyncio.get_running_loop().time():
                    await release_or_invalidate_budget_reservation(user_api_key_dict.budget_reservation)
                    await upstream_ws.close()
                    await websocket.close(code=4001, reason="Maximum session duration reached")
                    return
                await upstream_ws.send(configured_session.initial_message.get_secret_value())
                configured_session.started()

            async def close_upstream() -> None:
                if configured_session is not None:
                    configured_session.stopped()
                await upstream_ws.close()

            verbose_proxy_logger.info(
                "WebSocket passthrough (%s): Upstream connection established successfully", endpoint
            )

            async def forward_client_to_upstream() -> None:
                """Forward messages from client to upstream WebSocket"""
                nonlocal metered_total
                try:
                    while True:
                        message = await websocket.receive()
                        text_data: str | None = message.get("text")
                        bytes_data: bytes | None = message.get("bytes")
                        if message.get("type") == "websocket.disconnect" or await _reject_oversized_client_frame(
                            websocket, configured_session, text_data if text_data is not None else bytes_data
                        ):
                            break

                        if text_data is not None:
                            # Try to extract model from client setup message for Vertex AI Live
                            if endpoint and "/vertex_ai/live" in endpoint:
                                verbose_proxy_logger.debug(
                                    "WebSocket passthrough (%s): Processing client message for model extraction",
                                    endpoint,
                                )
                                try:
                                    client_message = _DECODED_JSON.validate_python(json.loads(text_data))
                                    if isinstance(client_message, dict) and "setup" in client_message:
                                        setup_data = client_message["setup"]
                                        verbose_proxy_logger.debug(
                                            "WebSocket passthrough (%s): Found setup data in client message: %s",
                                            endpoint,
                                            setup_data,
                                        )
                                        if isinstance(setup_data, dict) and "model" in setup_data:
                                            extracted_model = _extract_model_from_vertex_ai_setup(
                                                _resolved_vertex_live_setup(setup_data, setup_model_rewriter)
                                            )
                                            if extracted_model:
                                                kwargs["model"] = extracted_model
                                                kwargs["custom_llm_provider"] = "vertex_ai-language-models"
                                                # Update logging object with correct model
                                                logging_obj.model = extracted_model
                                                logging_obj.model_call_details["model"] = extracted_model
                                                logging_obj.model_call_details["custom_llm_provider"] = "vertex_ai"
                                                verbose_proxy_logger.info(
                                                    "WebSocket passthrough (%s): Successfully extracted model '%s' and set provider to 'vertex_ai' from client setup message",
                                                    endpoint,
                                                    extracted_model,
                                                )
                                            else:
                                                verbose_proxy_logger.warning(
                                                    "WebSocket passthrough (%s): Failed to extract model from client setup data: %s",
                                                    endpoint,
                                                    setup_data,
                                                )
                                        else:
                                            verbose_proxy_logger.debug(
                                                "WebSocket passthrough (%s): Setup data does not contain model field: %s",
                                                endpoint,
                                                setup_data,
                                            )
                                    else:
                                        verbose_proxy_logger.debug(
                                            "WebSocket passthrough (%s): Client message does not contain setup data",
                                            endpoint,
                                        )
                                except (json.JSONDecodeError, KeyError, TypeError) as e:
                                    verbose_proxy_logger.debug(
                                        "WebSocket passthrough (%s): Client message is not a valid setup message: %s",
                                        endpoint,
                                        e,
                                    )
                                    # Not a JSON message or doesn't contain setup data

                            if isinstance(
                                await _relay_client_frame(
                                    websocket,
                                    upstream_ws,
                                    text_data,
                                    _rewrite_vertex_live_setup_model(text_data, setup_model_rewriter),
                                    client_frame_model_gate,
                                    ledger,
                                ),
                                _RefuseClientFrame,
                            ):
                                break
                            observe_delivered_frame(text_data)
                            metered_total += _metered_client_text(meter, text_data)
                        elif bytes_data is not None:
                            if isinstance(
                                await _relay_client_binary_frame(
                                    websocket,
                                    upstream_ws,
                                    bytes_data,
                                    setup_model_rewriter,
                                    client_frame_model_gate,
                                    ledger,
                                ),
                                _RefuseClientFrame,
                            ):
                                break
                            observe_delivered_frame(bytes_data)
                    if not _turn_owed(upstream_frame_kind, websocket_messages, ledger):
                        await close_upstream()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    verbose_proxy_logger.exception(
                        "WebSocket passthrough (%s): error forwarding client message", endpoint
                    )
                    await close_upstream()

            def _extract_vertex_live_model_from_setup_response(setup_response: Mapping[str, object]) -> None:
                extracted_model: Final = _extract_model_from_vertex_ai_setup(setup_response)
                if not extracted_model:
                    verbose_proxy_logger.warning(
                        "WebSocket passthrough (%s): Failed to extract model from server setup response: %s",
                        endpoint,
                        setup_response,
                    )
                    return
                kwargs["model"] = extracted_model
                kwargs["custom_llm_provider"] = "vertex_ai_language_models"
                logging_obj.model = extracted_model
                logging_obj.model_call_details["model"] = extracted_model
                logging_obj.model_call_details["custom_llm_provider"] = "vertex_ai_language_models"

            json_frame_ordinal: Final = count()

            def record_upstream_frame(upstream_message: str | bytes) -> None:
                message_data: Final = _json_object_frame(upstream_message)
                if message_data is None:
                    return
                if is_vertex_live and next(json_frame_ordinal) == 0:
                    _extract_vertex_live_model_from_setup_response(message_data)
                    return
                websocket_messages.append(message_data)
                match None if upstream_frame_kind is None else upstream_frame_kind(message_data):
                    case "opens_session":
                        ledger.open_session()
                    case "starts_turn":
                        ledger.start_turn()
                    case "updates_session" if upstream_frame_kind is not None:
                        websocket_messages[:] = _without_earlier_session_updates(
                            upstream_frame_kind, websocket_messages, message_data
                        )
                    case "ends_turn" if upstream_frame_kind is not None:
                        if _frame_lane(message_data) not in _lanes_in_flight(upstream_frame_kind, websocket_messages):
                            ledger.start_turn()
                        log_turn(_frame_lane(message_data), _frames_of_lane(_frame_lane(message_data)))
                    case "bills_usage" if not _turn_in_flight(upstream_frame_kind, websocket_messages):
                        log_turn(_frame_lane(message_data), _frames_of_lane(_frame_lane(message_data)))
                    case "refuses_turn" if upstream_frame_kind is not None:
                        lane: Final = _frame_lane(message_data)
                        ledger.drop_refused_turn(
                            lane, lane in _lanes_in_flight(upstream_frame_kind, websocket_messages)
                        )
                    case _:
                        pass

            async def relay_upstream_frame(upstream_message: str | bytes) -> None:
                if configured_session is None:
                    record_upstream_frame(upstream_message)
                else:
                    configured_session.received(upstream_message)
                if not _client_socket_is_open(websocket):
                    if not _turn_owed(upstream_frame_kind, websocket_messages, ledger):
                        await close_upstream()
                    return
                try:
                    if isinstance(upstream_message, bytes):
                        await websocket.send_bytes(upstream_message)
                    else:
                        await websocket.send_text(upstream_message)
                except WebSocketDisconnect:
                    if not _turn_owed(upstream_frame_kind, websocket_messages, ledger):
                        raise

            upstream_connection_failed: Final = asyncio.Event()

            async def forward_upstream_to_client() -> Close | None:
                try:
                    while True:
                        await relay_upstream_frame(await upstream_ws.recv())
                except (ConnectionClosedOK, ConnectionClosedError) as e:
                    verbose_proxy_logger.debug("Upstream WebSocket connection closed: %s", e)
                    if isinstance(e, ConnectionClosedError):
                        upstream_connection_failed.set()
                    return e.rcvd
                except WebSocketDisconnect:
                    verbose_proxy_logger.debug(
                        "WebSocket passthrough (%s): client left while upstream was still sending", endpoint
                    )
                    return None
                except asyncio.CancelledError:
                    verbose_proxy_logger.debug("asyncio.CancelledError in forward_upstream_to_client")
                    raise
                except Exception as e:
                    verbose_proxy_logger.debug("Exception in forward_upstream_to_client: %s", e)
                    verbose_proxy_logger.exception(
                        "WebSocket passthrough (%s): error forwarding upstream message", endpoint
                    )
                    raise

            # Create tasks for bidirectional message forwarding
            client_task: Final = asyncio.create_task(forward_client_to_upstream())
            upstream_task: Final = asyncio.create_task(forward_upstream_to_client())
            tasks: Final = (client_task, upstream_task)

            remaining: Final = None if deadline is None else max(0.0, deadline - asyncio.get_running_loop().time())
            completed, _ = await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            if configured_session is not None:
                configured_session.stopped()
            session_expired: Final = not completed
            if client_task.done() and _turn_owed(upstream_frame_kind, websocket_messages, ledger):
                await asyncio.wait((upstream_task,), timeout=walkout_turn_drain_seconds)
            if _turn_owed(upstream_frame_kind, websocket_messages, ledger):
                unfinished_turn.set()
            done: Final = tuple(task for task in tasks if task.done())
            pending: Final = tuple(task for task in tasks if not task.done())

            # Cancel remaining tasks
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            # Check for exceptions in completed tasks
            for task in done:
                exception = task.exception()
                if exception is not None:
                    raise exception

            upstream_close: Final = _upstream_close_to_relay(
                (task.result() for task in done), relay_normal_close=configured_session is not None
            )
            if configured_session is not None:
                await upstream_ws.close()
            session_usage: Final = configured_session.usage() if configured_session is not None else None
            if session_expired and _client_socket_is_open(websocket):
                await websocket.close(code=4001, reason="Maximum session duration reached")
            elif upstream_close is not None and _client_socket_is_open(websocket):
                await websocket.close(
                    code=upstream_close.code,
                    reason=truncated_close_reason(upstream_close.reason),
                )

            if configured_session is not None and session_usage is not None:
                provider_error: Final = configured_session.provider_error or (
                    502 if upstream_connection_failed.is_set() and not configured_session.finished else None
                )
                if provider_error is not None:
                    failed_session_usage = session_usage  # rebind-ok: pass the charge to the failure hook
                    raise HTTPException(status_code=provider_error, detail="Upstream WebSocket error")
                _log_session_usage(logging_obj, session_usage)
                log_turn(None, _every_frame)

            if meter is not None:
                _log_session_usage(logging_obj, meter.price(metered_total))
            if is_vertex_live:
                kwargs[FORWARDED_LIVE_AUDIO_KWARG] = forwarded_live_audio

            if configured_session is None and _session_end_needs_a_row(upstream_frame_kind, websocket_messages, ledger):
                lanes_in_flight: Final = (
                    () if upstream_frame_kind is None else _lanes_in_flight(upstream_frame_kind, websocket_messages)
                )
                *earlier_lanes, last_lane = lanes_in_flight or (None,)
                for lane in earlier_lanes:
                    log_turn(lane, _frames_of_lane(lane))
                log_turn(last_lane, _every_frame)

            # Call the proxy logging success hook
            if proxy_logging_obj:
                success_hook_data: Final = {
                    "metadata": {"user_api_key_team_id": user_api_key_dict.team_id},
                    "proxy_server_request": websocket_request_context,
                }
                await proxy_logging_obj.post_call_success_hook(
                    data=success_hook_data,
                    user_api_key_dict=user_api_key_dict,
                    response={"status": "websocket_connection_successful"},
                )

    except InvalidStatus as exc:
        verbose_proxy_logger.exception("WebSocket passthrough (%s): upstream rejected WebSocket connection", endpoint)

        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=exc,
            request_data=_build_passthrough_failure_request_payload(
                parsed_body=_websocket_failure_body(
                    model, kwargs, has_configured_session=configured_session is not None
                ),
                kwargs=kwargs,
                logging_obj=logging_obj,
                custom_llm_provider=None,
                url=httpx.URL(logged_target),
                builtin_provider_route=builtin_provider_route,
                websocket_session_id=session_id,
            ),
            traceback_str=traceback.format_exc(
                limit=MAXIMUM_TRACEBACK_LINES_TO_LOG,
            ),
        )

        if _client_socket_is_open(websocket):
            await websocket.close(
                code=getattr(exc, "status_code", 1011),
                reason="Upstream connection rejected",
            )
    except Exception as e:
        if failed_session_usage is None:
            verbose_proxy_logger.exception(
                "WebSocket passthrough (%s): unexpected error while proxying WebSocket", endpoint
            )
        if configured_session is not None and ledger.logged_turns:
            # The queued success callback already owns this session's charge.
            return
        recovered_usage: Final = (
            failed_session_usage
            if failed_session_usage is not None
            else configured_session.usage()
            if configured_session is not None
            else None
        )
        if recovered_usage is not None:
            await _record_websocket_failure_usage(logging_obj, kwargs, recovered_usage, model)

        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=_build_passthrough_failure_request_payload(
                parsed_body=_websocket_failure_body(
                    model, kwargs, has_configured_session=configured_session is not None
                ),
                kwargs=kwargs,
                logging_obj=logging_obj,
                custom_llm_provider=None if recovered_usage is None else recovered_usage.custom_llm_provider,
                upstream_usage=(
                    None
                    if recovered_usage is None
                    else UpstreamReportedUsage(response_cost=recovered_usage.response_cost, total_tokens=None)
                ),
                url=httpx.URL(logged_target),
                upstream_model=None if recovered_usage is None else recovered_usage.model,
                builtin_provider_route=builtin_provider_route,
                websocket_session_id=session_id,
            ),
            traceback_str=traceback.format_exc(
                limit=MAXIMUM_TRACEBACK_LINES_TO_LOG,
            ),
        )

        if _client_socket_is_open(websocket):
            await websocket.close(code=1011, reason="WebSocket passthrough error")
    finally:
        try:
            if _client_socket_is_open(websocket):
                await websocket.close()
        finally:
            limiter: Final = (
                proxy_logging_obj.get_proxy_hook("parallel_request_limiter") if configured_session is not None else None
            )
            if limiter is not None and not isinstance(limiter, ParallelRequestLimiterHook):
                await proxy_logging_obj.arelease_refused_responses_websocket_slot(user_api_key_dict)
            else:
                await proxy_logging_obj.arelease_responses_websocket_slot(
                    user_api_key_dict,
                    _passthrough_close(
                        upstream_frame_kind,
                        unfinished_turn.is_set() or _turn_owed(upstream_frame_kind, websocket_messages, ledger),
                    ),
                    socket_logging.finished,
                )


def _content_type_header(response: httpx.Response) -> str:
    try:
        return response.headers["content-type"]
    except KeyError:
        return ""


def _is_streaming_response(response: httpx.Response) -> bool:
    _content_type: Final[str] = _content_type_header(response)
    if "text/event-stream" in _content_type:
        return True
    return False


def _own_streamed_managed_ids(
    stream: AsyncGenerator[bytes, None],
    managed_id_provider: str | None,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth,
) -> AsyncGenerator[bytes, None]:
    from litellm.proxy.proxy_server import general_settings, prisma_client, proxy_logging_obj

    if (
        managed_id_provider is None
        or not general_settings.get("passthrough_managed_object_ids", False)
        or prisma_client is None
        or proxy_logging_obj.get_proxy_hook("managed_files") is None
    ):
        return stream
    from litellm.proxy.auth.auth_utils import get_request_route
    from litellm.proxy.pass_through_endpoints.managed_id_rewriter import (
        rewrite_streamed_response_ids,
    )

    return rewrite_streamed_response_ids(
        stream=stream,
        provider=managed_id_provider,
        method=request.method,
        route=get_request_route(request),
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
    )


def _should_buffer_passthrough_response(response: httpx.Response) -> bool:
    """
    Decide from the response headers whether the body must be read into memory.

    JSON bodies (including the AWS JSON protocol media types) and upstream errors
    stay buffered: spend logging, guardrails and managed-id rewriting inspect them,
    and they are small in practice. Everything else (jsonl batch results,
    octet-stream files, ...) is relayed to the client chunk by chunk so a large
    body is never resident in full (LIT-4009). A missing content-type is buffered
    because the body cannot be classified.
    """
    if response.status_code >= 400:
        return True
    content_type_header: Final[str] = _content_type_header(response)
    media_type: Final = content_type_header.split(";")[0].strip().lower()
    return (
        media_type in ("", "application/json")
        or media_type.endswith("+json")
        or media_type.startswith("application/x-amz-json")
    )


async def _relay_passthrough_response_bytes(
    response: httpx.Response,
    request_body: dict[str, object],
    url_route: str,
    start_time: datetime,
    logging_obj: LiteLLMLoggingObj,
    custom_llm_provider: str | None,
    success_handler_kwargs: dict,
    raw_response: bool = False,
) -> AsyncGenerator[bytes, None]:
    """
    Yield upstream bytes to the client without accumulating them, then fire the
    passthrough success handler with response_body=None (uninspected body). The
    finally block also runs on client disconnect (GeneratorExit) so partial
    downloads still produce a spend-log row, mirroring chunk_processor; a
    disconnect additionally logs a warning with the number of bytes relayed so
    partial deliveries are distinguishable from complete ones in proxy logs.
    """
    bytes_relayed = 0
    upstream_fully_relayed = False
    try:
        async for chunk in response.aiter_bytes():
            bytes_relayed += len(chunk)
            yield chunk
        upstream_fully_relayed = True
    finally:
        if not upstream_fully_relayed:
            verbose_proxy_logger.warning(
                "Passthrough stream for %s ended before upstream body was fully relayed; %s bytes were sent to the client",
                url_route,
                bytes_relayed,
            )
        stream_exception: Final = sys.exc_info()[1]
        await response.aclose()
        stream_finished: Final = upstream_fully_relayed or isinstance(
            stream_exception, (GeneratorExit, asyncio.CancelledError)
        )
        if response.status_code < 400 and (not raw_response or stream_finished):
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                async_coroutine=pass_through_endpoint_logging.pass_through_async_success_handler(
                    httpx_response=response,
                    response_body=None,
                    url_route=url_route,
                    result="",
                    start_time=start_time,
                    end_time=datetime.now(),
                    logging_obj=logging_obj,
                    cache_hit=False,
                    request_body=request_body,
                    custom_llm_provider=custom_llm_provider,
                    **success_handler_kwargs,
                )
            )
            bind_budget_reservation_to_callbacks(logging_obj.litellm_params)


def _extract_model_from_vertex_ai_setup(setup_response: Mapping[str, object]) -> str | None:
    """
    Extract the model name from Vertex AI Live setup response.

    The setup response can contain a model field in two formats:
    1. Direct: {"model": "projects/.../models/gemini-2.0-flash-live-preview-04-09"}
    2. Nested: {"setup": {"model": "projects/.../models/gemini-2.0-flash-live-preview-04-09"}}

    We extract just the model name: "gemini-2.0-flash-live-preview-04-09"
    """
    try:
        # Handle both direct model field and nested setup.model field
        model_path = None
        if isinstance(setup_response, dict):
            if "model" in setup_response:
                model_path = setup_response["model"]
            elif (
                "setup" in setup_response
                and isinstance(setup_response["setup"], dict)
                and "model" in setup_response["setup"]
            ):
                model_path = setup_response["setup"]["model"]

        if isinstance(model_path, str) and "/models/" in model_path:
            # Extract the model name after the last "/models/"
            model_name: Final = model_path.split("/models/")[-1]
            return model_name
    except Exception as e:
        verbose_proxy_logger.debug("Error extracting model from setup response: %s", e)
    return None


def _placed_ahead(routes: Sequence[BaseRoute], moving: BaseRoute, before: BaseRoute) -> tuple[BaseRoute, ...]:
    kept: Final = tuple(route for route in routes if route is not moving)
    at: Final = next(index for index, route in enumerate(kept) if route is before)
    return (*kept[:at], moving, *kept[at:])


class SafeRouteAdder:
    """
    Wrapper class for adding routes to FastAPI app.
    Only adds routes if they don't already exist on the app. A route a lazy feature registered
    does not count: a route added at its path goes ahead of it, the precedence a config
    pass-through at /v1/decisions gets in lazy mode, where the feature has not loaded yet.
    """

    @staticmethod
    def _colliding_routes(app: FastAPI, path: str, methods: Sequence[str]) -> tuple[Route, ...]:
        wanted: Final = frozenset(methods)
        return tuple(
            route
            for route in app.routes
            if isinstance(route, Route)
            and route.path == path
            and not wanted.isdisjoint(route.methods or ())
            and not (isinstance(route, SwitchedRoute) and route.switched_off)
        )

    @staticmethod
    def _is_path_registered(app: FastAPI, path: str, methods: list[str]) -> bool:
        """True when a route the app itself defines already serves the path with one of the methods."""
        lazy_owned: Final = lazy_owned_routes(app)
        return any(id(route) not in lazy_owned for route in SafeRouteAdder._colliding_routes(app, path, methods))

    @staticmethod
    def remove_unregistered_routes(app: FastAPI) -> None:
        def registered_route_path(route_info: Mapping[str, object]) -> str | None:
            path: Final = route_info.get("path")
            if not isinstance(path, str):
                return None
            route_type: Final = route_info.get("type")
            if route_type == "exact":
                return path
            if route_type == "subpath":
                return f"{path}/{{subpath:path}}"
            return None

        def registered_route_methods(route_info: _RegisteredPassThroughRoute) -> tuple[tuple[str, str], ...]:
            starlette_path: Final = registered_route_path(route_info)
            methods: Final = route_info.get("methods")
            if starlette_path is None or not isinstance(methods, (list, tuple)):
                return ()
            return tuple((starlette_path, method.upper()) for method in methods)

        registered: Final = frozenset(
            chain.from_iterable(map(registered_route_methods, _registered_pass_through_routes.values()))
        )
        app.router.routes[:] = [  # rebind-ok: the app owns its route table
            route
            for route in app.router.routes
            if not (
                isinstance(route, Route)
                and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True
                and not any((route.path, method) in registered for method in (route.methods or ()))
            )
        ]

    @staticmethod
    def add_api_route_if_not_exists(
        app: FastAPI,
        path: str,
        endpoint: Callable[..., object],
        methods: list[str],
        dependencies: Sequence[params.Depends] | None = None,
    ) -> bool:
        """
        Add an API route to the app only if it doesn't already exist.

        Args:
            app: The FastAPI application instance
            path: The path for the route
            endpoint: The endpoint function/callable
            methods: List of HTTP methods
            dependencies: Optional list of dependencies

        Returns:
            True if route was added, False if it already existed
        """
        if SafeRouteAdder._is_path_registered(app=app, path=path, methods=methods):
            verbose_proxy_logger.debug(
                "Skipping route registration - path %s with methods %s already registered on app",
                path,
                methods,
            )
            return False

        shadowed: Final = SafeRouteAdder._colliding_routes(app, path, methods)
        app.add_api_route(
            path=path,
            endpoint=endpoint,
            methods=methods,
            dependencies=dependencies,
        )
        if shadowed:
            app.router.routes[:] = _placed_ahead(  # rebind-ok: the app owns its route table
                app.router.routes, app.router.routes[-1], shadowed[0]
            )
        lazy_routes: Final[Mapping[str, tuple[BaseRoute, ...]] | None] = getattr(
            getattr(app, "state", None), "lazy_routes", None
        )
        if lazy_routes is not None and not builtin_pass_through_routes_first():
            builtin: Final = tuple(chain.from_iterable(lazy_routes.values()))
            if shadowed_by_builtin_claim(path, builtin):
                app.router.routes[:] = configured_pass_through_routes_first(  # rebind-ok: the app owns its route table
                    app.router.routes, builtin
                )
        verbose_proxy_logger.debug(
            "Successfully added route: %s with methods %s",
            path,
            methods,
        )
        return True


class InitPassThroughEndpointHelpers:
    @staticmethod
    def add_exact_path_route(
        app: FastAPI,
        path: str,
        target: str,
        custom_headers: Mapping[str, object] | None,
        forward_headers: bool | None,
        merge_query_params: bool | None,
        dependencies: Sequence[params.Depends] | None,
        cost_per_request: float | None,
        endpoint_id: str,
        guardrails: dict[str, object] | None = None,
        methods: list[str] | None = None,
        default_query_params: dict[str, object] | None = None,
        config_file_path: str | None = None,
        auth: bool = False,
        timeout: float | None = None,
        *,
        preserve_trace_context: bool = False,
        strip_litellm_params: bool = True,
        auth_opt_out: bool = False,
    ):
        """Add exact path route for pass-through endpoint"""
        # Default to all methods if none specified (backward compatibility)
        if methods is None or len(methods) == 0:
            methods = ["GET", "POST", "PUT", "DELETE", "PATCH"]

        # Create route key that includes methods for uniqueness
        methods_str: Final = ",".join(sorted(methods))
        route_key: Final = f"{endpoint_id}:exact:{path}:{methods_str}"

        # Check if this exact route is already registered
        if route_key in _registered_pass_through_routes:
            verbose_proxy_logger.debug(
                "Updating duplicate exact pass through endpoint: %s with methods %s (already registered)",
                path,
                methods,
            )

        verbose_proxy_logger.debug(
            "adding exact pass through endpoint: %s, methods: %s, dependencies: %s",
            path,
            methods,
            dependencies,
        )

        # Use SafeRouteAdder to only add route if it doesn't exist on the app
        SafeRouteAdder.add_api_route_if_not_exists(
            app=app,
            path=path,
            endpoint=create_pass_through_route(
                path,
                target,
                custom_headers,
                forward_headers,
                merge_query_params,
                dependencies,
                cost_per_request=cost_per_request,
                default_query_params=default_query_params,
                guardrails=guardrails,
                config_file_path=config_file_path,
                timeout=timeout,
                operation=GenAIOperation.LITELLM_PASSTHROUGH,
            ),
            methods=methods,
            dependencies=dependencies,
        )

        # Always register/update the route metadata (headers, target) even if FastAPI route exists
        _registered_pass_through_routes[route_key] = {
            "endpoint_id": endpoint_id,
            "path": path,
            "type": "exact",
            "methods": methods,
            "auth": auth,
            "auth_opt_out": auth_opt_out,
            "passthrough_params": {
                "target": target,
                "custom_headers": custom_headers,
                "forward_headers": forward_headers,
                "preserve_trace_context": preserve_trace_context,
                "strip_litellm_params": strip_litellm_params,
                "merge_query_params": merge_query_params,
                "default_query_params": default_query_params,
                "dependencies": dependencies,
                "cost_per_request": cost_per_request,
                "guardrails": guardrails,
                "timeout": timeout,
            },
        }

    @staticmethod
    def add_subpath_route(
        app: FastAPI,
        path: str,
        target: str,
        custom_headers: Mapping[str, object] | None,
        forward_headers: bool | None,
        merge_query_params: bool | None,
        dependencies: Sequence[params.Depends] | None,
        cost_per_request: float | None,
        endpoint_id: str,
        guardrails: dict[str, object] | None = None,
        methods: list[str] | None = None,
        default_query_params: dict[str, object] | None = None,
        config_file_path: str | None = None,
        auth: bool = False,
        timeout: float | None = None,
        *,
        preserve_trace_context: bool = False,
        strip_litellm_params: bool = True,
        auth_opt_out: bool = False,
    ):
        """Add wildcard route for sub-paths"""
        # Default to all methods if none specified (backward compatibility)
        if methods is None or len(methods) == 0:
            methods = ["GET", "POST", "PUT", "DELETE", "PATCH"]

        wildcard_path: Final = f"{path}/{{subpath:path}}"
        methods_str: Final = ",".join(sorted(methods))
        route_key: Final = f"{endpoint_id}:subpath:{path}:{methods_str}"

        # Check if this subpath route is already registered
        if route_key in _registered_pass_through_routes:
            verbose_proxy_logger.debug(
                "Updating duplicate wildcard pass through endpoint: %s with methods %s (already registered)",
                wildcard_path,
                methods,
            )

        verbose_proxy_logger.debug(
            "adding wildcard pass through endpoint: %s, methods: %s, dependencies: %s",
            wildcard_path,
            methods,
            dependencies,
        )

        # Use SafeRouteAdder to only add route if it doesn't exist on the app
        SafeRouteAdder.add_api_route_if_not_exists(
            app=app,
            path=wildcard_path,
            endpoint=create_pass_through_route(
                path,
                target,
                custom_headers,
                forward_headers,
                merge_query_params,
                dependencies,
                include_subpath=True,
                cost_per_request=cost_per_request,
                default_query_params=default_query_params,
                guardrails=guardrails,
                config_file_path=config_file_path,
                timeout=timeout,
                operation=GenAIOperation.LITELLM_PASSTHROUGH,
            ),
            methods=methods,
            dependencies=dependencies,
        )

        # Register the route to prevent duplicates only if it was added
        _registered_pass_through_routes[route_key] = {
            "endpoint_id": endpoint_id,
            "path": path,
            "type": "subpath",
            "methods": methods,
            "auth": auth,
            "auth_opt_out": auth_opt_out,
            "passthrough_params": {
                "target": target,
                "custom_headers": custom_headers,
                "forward_headers": forward_headers,
                "preserve_trace_context": preserve_trace_context,
                "strip_litellm_params": strip_litellm_params,
                "merge_query_params": merge_query_params,
                "default_query_params": default_query_params,
                "dependencies": dependencies,
                "cost_per_request": cost_per_request,
                "guardrails": guardrails,
                "timeout": timeout,
            },
        }

    @staticmethod
    def remove_endpoint_routes(endpoint_id: str):
        """Remove all routes for a specific endpoint ID from the registry
        and clean up corresponding entries from LiteLLMRoutes.openai_routes."""
        keys_to_remove: Final = [
            key for key, value in _registered_pass_through_routes.items() if value["endpoint_id"] == endpoint_id
        ]
        for key in keys_to_remove:
            route_info = _registered_pass_through_routes[key]
            path = route_info.get("path")
            if isinstance(path, str):
                openai_routes = LiteLLMRoutes.openai_routes.value
                if path in openai_routes:
                    openai_routes.remove(path)
                if route_info.get("type") == "subpath":
                    wildcard_path = path.rstrip("/") + "/*"
                    if wildcard_path in openai_routes:
                        openai_routes.remove(wildcard_path)
            del _registered_pass_through_routes[key]
            verbose_proxy_logger.debug("Removed pass-through route from registry: %s", key)

    @staticmethod
    def _llm_api_routes_of_route(route_info: Mapping[str, object]) -> tuple[str, ...]:
        path: Final = route_info.get("path")
        if not isinstance(path, str):
            return ()
        if route_info.get("type") == "subpath":
            return (path, path.rstrip("/") + "/*")
        return (path,)

    @staticmethod
    def llm_api_routes_of_endpoint(endpoint_id: str) -> frozenset[str]:
        route_infos: Final = (
            route_info
            for route_info in _registered_pass_through_routes.values()
            if route_info["endpoint_id"] == endpoint_id
        )
        return frozenset(chain.from_iterable(map(InitPassThroughEndpointHelpers._llm_api_routes_of_route, route_infos)))

    @staticmethod
    def auth_enforced_llm_api_routes() -> frozenset[str]:
        route_infos: Final = (
            route_info for route_info in _registered_pass_through_routes.values() if route_info.get("auth") is True
        )
        return frozenset(chain.from_iterable(map(InitPassThroughEndpointHelpers._llm_api_routes_of_route, route_infos)))

    @staticmethod
    def methods_served_with_auth(paths: Iterable[str]) -> Mapping[str, tuple[str, ...]]:
        """
        For each path, the methods whose serving route was registered requiring auth.
        The registry is read once for all paths, since a per-path scan of it blocks the event loop on every reload.
        """
        registered: Final = tuple(_registered_pass_through_routes.items())
        # registry positions, so candidates for a path are checked in registration order
        below: Final = tuple(
            position for position, (key, _) in enumerate(registered) if key.split(":", 2)[1:2] == ["subpath"]
        )

        def on_exact_path(position: int) -> str:
            return registered[position][0].split(":", 3)[2]

        exact: Final[Mapping[str, tuple[int, ...]]] = MappingProxyType(
            {
                path: tuple(positions)
                for path, positions in groupby(
                    sorted(
                        (
                            position
                            for position, (key, _) in enumerate(registered)
                            if key.count(":") >= 2 and key.split(":", 2)[1] != "subpath"
                        ),
                        key=on_exact_path,
                    ),
                    key=on_exact_path,
                )
            }
        )

        def guarded(path: str) -> tuple[str, ...]:
            comparison_route: Final = InitPassThroughEndpointHelpers._route_for_registry_lookup(path)
            candidates: Final = tuple(
                registered[position]
                for position in sorted(
                    (
                        *exact.get(comparison_route, ()),
                        *(
                            position
                            for position in below
                            if comparison_route == registered[position][1]["path"]
                            or comparison_route.startswith(f"{registered[position][1]['path']}/")
                        ),
                    )
                )
            )

            def serving(method: str) -> _RegisteredPassThroughRoute | None:
                return next(InitPassThroughEndpointHelpers._matching_routes(candidates, comparison_route, method), None)

            def requires_auth(method: str) -> bool:
                direct: Final = serving(method)
                # HEAD falls back to the GET route when no route handles it directly
                route: Final = serving("GET") if direct is None and method == "HEAD" else direct
                return route is not None and route["auth"] is True

            # an entry can answer methods it does not list, so check every method a route answers on its path
            answered: Final = frozenset[str]().union(*(_route_methods(route) for _, route in candidates))
            return tuple(
                method
                for method in sorted(answered | {"HEAD"} if "GET" in answered else answered)
                if requires_auth(method)
            )

        return MappingProxyType({path: guarded(path) for path in frozenset(paths)})

    @staticmethod
    def drop_llm_api_routes(routes: frozenset[str]) -> None:
        openai_routes: Final = LiteLLMRoutes.openai_routes.value
        for route in routes.intersection(openai_routes):
            openai_routes.remove(route)

    @staticmethod
    def clear_all_pass_through_routes():
        """Clear all pass-through routes from the registry"""
        _registered_pass_through_routes.clear()

    @staticmethod
    def get_all_registered_pass_through_routes() -> list[str]:
        """Get all registered pass-through endpoints from the registry"""
        return list(_registered_pass_through_routes.keys())

    @staticmethod
    def _route_for_registry_lookup(route: str) -> str:
        """
        Normalize an incoming route to the bare path stored in the registry.

        Registry keys store root-stripped paths. Callers should pass routes from
        ``get_request_route()`` (already stripped); prefixed ``request.url.path``
        values are stripped via ``normalize_route_for_root_path``.
        """
        normalized_route: Final = normalize_route_for_root_path(route)
        return normalized_route if normalized_route is not None else route

    @staticmethod
    def is_registered_pass_through_route(route: str) -> bool:
        """
        Check if route is a registered pass-through endpoint from DB

        Uses the in-memory registry to avoid additional DB queries
        Optimized for minimal latency

        Args:
            route: The route to check

        Returns:
            bool: True if route is a registered pass-through endpoint, False otherwise
        """
        ## CHECK IF MAPPED PASS THROUGH ENDPOINT
        normalized_route: Final = normalize_route_for_root_path(route)
        if normalized_route is not None:
            for mapped_route in LiteLLMRoutes.mapped_pass_through_routes.value:
                if normalized_route.startswith(mapped_route):
                    return True

        comparison_route: Final = InitPassThroughEndpointHelpers._route_for_registry_lookup(route)
        if RouteChecks.is_builtin_eu_jev_decision_route(route=comparison_route):
            return True

        # Fast path: check if any registered route key contains this path
        # Keys are in format: "{endpoint_id}:exact:{path}:{methods}" or "{endpoint_id}:subpath:{path}:{methods}"
        # For backward compatibility, also support old format: "{endpoint_id}:exact:{path}" or "{endpoint_id}:subpath:{path}"
        # Extract unique paths from keys for quick checking
        for key in _registered_pass_through_routes:
            parts = key.split(":", 3)  # Split into [endpoint_id, type, path, methods?]
            if len(parts) >= 3:
                route_type = parts[1]
                registered_path = parts[2]
                if route_type == "exact" and comparison_route == registered_path:
                    return True
                elif route_type == "subpath":
                    if comparison_route == registered_path or comparison_route.startswith(registered_path + "/"):
                        return True

        return False

    @staticmethod
    def forwarded_routes(route: str) -> tuple[str, ...]:
        """
        ``route`` as each registered endpoint it falls under would forward it. An exact endpoint, or no
        endpoint at all, sees ``route`` itself.
        """
        comparison_route: Final = InitPassThroughEndpointHelpers._route_for_registry_lookup(route)
        registered: Final = tuple(
            (parts[1], parts[2])
            for parts in (key.split(":", 3) for key in _registered_pass_through_routes)
            if len(parts) >= 3
        )
        subpath_endpoint_paths: Final = tuple(
            path
            for route_type, path in registered
            if route_type == "subpath" and (comparison_route == path or comparison_route.startswith(path + "/"))
        )
        forwarded: Final = tuple(
            HttpPassThroughEndpointHelpers.forwarded_route(endpoint_path=path, subpath=comparison_route[len(path) :])
            for path in subpath_endpoint_paths
        )
        if subpath_endpoint_paths and ("exact", comparison_route) not in registered:
            return forwarded
        return (comparison_route, *forwarded)

    @staticmethod
    def get_registered_pass_through_route(route: str, method: str | None = None) -> _RegisteredPassThroughRoute | None:
        """Get passthrough params for a given route and optionally filter by HTTP method"""
        return next(InitPassThroughEndpointHelpers.registered_pass_through_routes(route=route, method=method), None)

    @staticmethod
    def registered_pass_through_routes(route: str, method: str | None = None) -> Iterator[_RegisteredPassThroughRoute]:
        """Preserve registration order for callers that take the first match."""
        return InitPassThroughEndpointHelpers._matching_routes(
            _registered_pass_through_routes.items(),
            InitPassThroughEndpointHelpers._route_for_registry_lookup(route),
            method,
        )

    @staticmethod
    def _matching_routes(
        routes: Iterable[tuple[str, _RegisteredPassThroughRoute]], comparison_route: str, method: str | None
    ) -> Iterator[_RegisteredPassThroughRoute]:
        for key, entry in routes:
            parts = key.split(":", 3)  # Split into [endpoint_id, type, path, methods?]
            if len(parts) >= 3:
                route_type = parts[1]
                registered_path = parts[2]

                # Get the methods for this route. Prefer the registered metadata,
                # but keep supporting test fixtures / older registry entries that
                # only encoded methods in the route key.
                methods_entry = entry.get("methods", [])
                route_methods: list[str] = methods_entry if isinstance(methods_entry, list) else []
                if not route_methods and len(parts) == 4:
                    route_methods = parts[3].split(",")

                # Check if path matches
                path_matches = False
                if route_type == "exact" and comparison_route == registered_path:
                    path_matches = True
                elif route_type == "subpath":
                    if comparison_route == registered_path or comparison_route.startswith(registered_path + "/"):
                        path_matches = True

                # If path matches and method filter is provided, check if method is allowed
                replaced = method is not None and method.upper() in (
                    entry.get("replaced_methods", ())
                    if comparison_route == registered_path
                    else entry.get("replaced_subpath_methods", ())
                )
                if path_matches and not replaced:
                    if method is None or not route_methods or method.upper() in (str(m).upper() for m in route_methods):
                        yield entry

    @staticmethod
    def has_configured_route_ignoring_trailing_slash(route: str) -> bool:
        bare_route: Final = route.rstrip("/")
        return any(
            InitPassThroughEndpointHelpers.get_registered_pass_through_route(route=form) is not None
            for form in (bare_route, f"{bare_route}/")
        )


class YieldsToConfiguredPassThroughRoute(APIRoute):
    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child_scope = super().matches(scope)
        if match is Match.NONE:
            return match, child_scope
        configured: Final = InitPassThroughEndpointHelpers.has_configured_route_ignoring_trailing_slash(
            route=get_request_route(Request(scope))
        )
        return (Match.NONE, {}) if configured else (match, child_scope)


def _get_combined_pass_through_endpoints(
    pass_through_endpoints: list[dict[str, object]] | list[PassThroughGenericEndpoint],
    config_pass_through_endpoints: list[dict[str, object]],
):
    """Get combined pass-through endpoints from db + config"""
    return pass_through_endpoints + config_pass_through_endpoints


async def _register_pass_through_endpoint(
    endpoint: dict[str, object] | PassThroughGenericEndpoint,
    app: FastAPI,
    premium_user: bool,
    visited_endpoints: set[str],
    config_file_path: str | None = None,
) -> None:
    endpoint_data: dict[str, Any]
    if isinstance(endpoint, PassThroughGenericEndpoint):
        endpoint_data = endpoint.model_dump()
    else:
        endpoint_data = endpoint

    if endpoint_data.get("id") is None:
        endpoint_data["id"] = str(uuid.uuid4())
    endpoint_id: Final = cast(str, endpoint_data["id"])

    target: Final[str | None] = endpoint_data.get("target")
    path: Final[str | None] = endpoint_data.get("path")
    if path is None:
        raise ValueError("Path is required for pass-through endpoint")

    custom_headers: Final = await set_env_variables_in_header(custom_headers=endpoint_data.get("headers"))
    forward_headers: Final = endpoint_data.get("forward_headers")
    preserve_trace_context: Final = endpoint_data.get("preserve_trace_context") is True
    strip_litellm_params: Final = _strip_litellm_params_setting(path, endpoint_data.get("strip_litellm_params"))
    merge_query_params: Final = endpoint_data.get("merge_query_params")
    default_query_params: Final = endpoint_data.get("default_query_params")
    dependencies = None
    raw_endpoint: Final = cast(dict[str, object], endpoint_data)  # cast-ok: raw config dict
    auth_enforced: Final = pass_through_auth_enabled(raw_endpoint, default=False)
    auth_opt_out: Final = not pass_through_auth_enabled(raw_endpoint, default=True)

    if auth_enforced:
        # Authentication on a pass-through endpoint used to be enterprise-only.
        # That left OSS with no safe configuration: auth=True raised at startup
        # unless the operator had a license. The safe option must always be free,
        # and unauthenticated forwarding should require explicit opt-in.
        dependencies = [Depends(user_api_key_auth)]
        if path not in LiteLLMRoutes.openai_routes.value:
            LiteLLMRoutes.openai_routes.value.append(path)

    if target is None:
        return

    guardrails: Final = endpoint_data.get("guardrails")
    methods: Final = endpoint_data.get("methods")
    cost_per_request: Final = endpoint_data.get("cost_per_request")
    timeout: Final = endpoint_data.get("timeout")

    verbose_proxy_logger.debug("Initializing pass through endpoint: %s (ID: %s)", path, endpoint_id)
    InitPassThroughEndpointHelpers.add_exact_path_route(
        app=app,
        path=path,
        target=target,
        custom_headers=custom_headers,
        forward_headers=forward_headers,
        preserve_trace_context=preserve_trace_context,
        strip_litellm_params=strip_litellm_params,
        merge_query_params=merge_query_params,
        dependencies=dependencies,
        cost_per_request=cost_per_request,
        endpoint_id=endpoint_id,
        guardrails=guardrails,
        methods=methods,
        default_query_params=default_query_params,
        config_file_path=config_file_path,
        auth=auth_enforced,
        auth_opt_out=auth_opt_out,
        timeout=timeout,
    )

    methods_for_key: Final = methods if methods else ["GET", "POST", "PUT", "DELETE", "PATCH"]
    methods_str: Final = ",".join(sorted(methods_for_key))
    visited_endpoints.add(f"{endpoint_id}:exact:{path}:{methods_str}")

    if endpoint_data.get("include_subpath", False) is True:
        if auth_enforced:
            wildcard_path: Final = path.rstrip("/") + "/*"
            if wildcard_path not in LiteLLMRoutes.openai_routes.value:
                LiteLLMRoutes.openai_routes.value.append(wildcard_path)
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=app,
            path=path,
            target=target,
            custom_headers=custom_headers,
            forward_headers=forward_headers,
            preserve_trace_context=preserve_trace_context,
            strip_litellm_params=strip_litellm_params,
            merge_query_params=merge_query_params,
            dependencies=dependencies,
            cost_per_request=cost_per_request,
            endpoint_id=endpoint_id,
            guardrails=guardrails,
            methods=methods,
            default_query_params=default_query_params,
            config_file_path=config_file_path,
            auth=auth_enforced,
            auth_opt_out=auth_opt_out,
            timeout=timeout,
        )
        visited_endpoints.add(f"{endpoint_id}:subpath:{path}:{methods_str}")

    verbose_proxy_logger.debug("Added new pass through endpoint: %s (ID: %s)", path, endpoint_id)


@dataclass(frozen=True, slots=True)
class PassThroughRouteFailure:
    path: object
    error: Exception


def _route_methods(route: _RegisteredPassThroughRoute) -> frozenset[str]:
    methods: Final = route["methods"]
    return frozenset(method.upper() for method in methods) if isinstance(methods, (list, tuple)) else frozenset()


def _served_methods(
    routes: Mapping[str, _RegisteredPassThroughRoute], visited: AbstractSet[str]
) -> Mapping[tuple[str | None, str], frozenset[str]]:
    slots: Final = frozenset((route["path"], route["type"]) for key, route in routes.items() if key in visited)
    return MappingProxyType(
        {
            slot: frozenset[str]().union(
                *(
                    _route_methods(route)
                    for key, route in routes.items()
                    if key in visited and (route["path"], route["type"]) == slot
                )
            )
            for slot in slots
        }
    )


def _is_served(
    route: _RegisteredPassThroughRoute, served_methods: Mapping[tuple[str | None, str], frozenset[str]]
) -> bool:
    served: Final = served_methods.get((route["path"], route["type"]))
    return served is not None and _route_methods(route) <= served


def _leaving_served_methods(
    route: _RegisteredPassThroughRoute, served_methods: Mapping[tuple[str | None, str], frozenset[str]]
) -> _RegisteredPassThroughRoute:
    """
    A kept last working version, leaving the methods a route registered this sync covers on its path to
    that route. Lookups take the first match, so without this it would answer ahead of a working
    replacement. Its own methods stay as registered, so it answers them again once nothing else does.
    """
    methods: Final = _route_methods(route)
    below_path: Final = served_methods.get((route["path"], "subpath"), frozenset[str]())
    # an exact route and a subpath route both answer the path itself
    on_path: Final = below_path | served_methods.get((route["path"], "exact"), frozenset[str]())
    return {
        **route,
        "replaced_methods": tuple(sorted(methods & on_path)),
        "replaced_subpath_methods": tuple(sorted(methods & below_path)),
    }


def _owned_route_keys(
    endpoint: Mapping[str, object] | PassThroughGenericEndpoint,
    registered_routes: Mapping[str, _RegisteredPassThroughRoute],
    served_methods: Mapping[tuple[str | None, str], frozenset[str]],
) -> frozenset[str]:
    """
    The registry keys a route that failed to register keeps: those under its id, or when it has none there, those
    on its path with a method nothing registered there this sync (it may have been saved under another id, or none).
    """
    endpoint_id, path = (
        (endpoint.id, endpoint.path)
        if isinstance(endpoint, PassThroughGenericEndpoint)
        else (endpoint.get("id"), endpoint.get("path"))
    )
    under_its_id: Final = frozenset(
        key
        for key, route in registered_routes.items()
        if endpoint_id is not None and route["endpoint_id"] == endpoint_id
    )
    # a route still registered under its id was not renamed, so the others on its path are not its own
    return under_its_id or frozenset(
        key
        for key, route in registered_routes.items()
        if route["path"] == path and not _is_served(route, served_methods)
    )


async def _registration_failure(
    endpoint: Mapping[str, object] | PassThroughGenericEndpoint, registration: Awaitable[None]
) -> PassThroughRouteFailure | None:
    try:
        await registration
    except Exception as error:  # noqa: BLE001  # returned so every other route still registers
        return PassThroughRouteFailure(
            path=endpoint.path if isinstance(endpoint, PassThroughGenericEndpoint) else endpoint.get("path"),
            error=error,
        )
    return None


async def initialize_pass_through_endpoints(
    pass_through_endpoints: list[dict] | list[PassThroughGenericEndpoint],
    config_file_path: str | None = None,
) -> tuple[PassThroughRouteFailure, ...]:
    """
    1. Create a global list of pass-through endpoints (db + config)
    2. Clear all existing pass-through endpoints from the FastAPI app routes
    3. Add new endpoints to the in-memory registry

    Initialize a list of pass-through endpoints by adding them to the FastAPI app routes

    Args:
        pass_through_endpoints: List of pass-through endpoints to initialize
        config_file_path: Path to the operator's config.yaml when this call
            originates from a YAML-load. Threaded through to
            ``create_pass_through_route`` so an operator using
            ``s3://``/``gcs://`` ``custom_handler`` in their config still
            loads. Callers from the DB-overlay / runtime API path must leave
            this ``None`` so the runtime gate in ``get_instance_fn`` fires.

    Returns:
        The routes that failed to register, which keep their last registered version
    """
    verbose_proxy_logger.debug("initializing pass through endpoints")
    from litellm.proxy.proxy_server import (
        app,
        config_passthrough_endpoints,
        premium_user,
    )

    ## get combined pass-through endpoints from db + config
    combined_pass_through_endpoints: list[dict[str, object] | PassThroughGenericEndpoint]

    if config_passthrough_endpoints is not None:
        combined_pass_through_endpoints = _get_combined_pass_through_endpoints(
            pass_through_endpoints, config_passthrough_endpoints
        )
    else:
        combined_pass_through_endpoints = pass_through_endpoints

    ## clear all existing pass-through endpoints from the FastAPI app routes
    # InitPassThroughEndpointHelpers.clear_all_pass_through_routes()

    # get a list of all registered pass-through endpoints
    # mark the ones that are visited in the list
    # remove the ones that are not visited from the list
    registered_routes: Final = MappingProxyType(dict(_registered_pass_through_routes))
    visited_endpoints: Final[set[str]] = set()

    failures: Final = [
        (
            endpoint,
            await _registration_failure(
                endpoint,
                _register_pass_through_endpoint(
                    endpoint=endpoint,
                    app=app,
                    premium_user=premium_user,
                    visited_endpoints=visited_endpoints,
                    config_file_path=config_file_path,
                ),
            ),
        )
        for endpoint in combined_pass_through_endpoints
    ]
    served_methods: Final = _served_methods(_registered_pass_through_routes, visited_endpoints)
    kept_route_keys: Final = frozenset(visited_endpoints).union(
        *(
            _owned_route_keys(endpoint, registered_routes, served_methods)
            for endpoint, failure in failures
            if failure is not None
        )
    )

    # Drop stale registry entries by their exact route key. registered_routes is keyed by route key
    # ("{id}:{type}:{path}:{methods}"), not endpoint id, so remove_endpoint_routes
    # (which matches on endpoint_id) never matched and left the registry growing every reload cycle.
    # We pop the key directly and leave openai_routes alone: its append is path-deduped, and the path
    # is still owned by the live endpoint that was just re-registered under a new id this same cycle.
    for endpoint_key in registered_routes:
        if endpoint_key not in kept_route_keys:
            _registered_pass_through_routes.pop(endpoint_key, None)
        elif endpoint_key not in visited_endpoints:
            _registered_pass_through_routes[endpoint_key] = _leaving_served_methods(
                registered_routes[endpoint_key], served_methods
            )
    if not builtin_pass_through_routes_first():
        SafeRouteAdder.remove_unregistered_routes(app)
    return tuple(failure for _, failure in failures if failure is not None)


def _get_pass_through_endpoints_from_config() -> list[PassThroughGenericEndpoint]:
    """
    Get pass-through endpoints defined in the config file.
    These are read-only and cannot be edited via the UI.
    Malformed endpoints are logged and skipped; they do not crash the function.
    """
    from pydantic import ValidationError

    from litellm.proxy.proxy_server import config_passthrough_endpoints

    if config_passthrough_endpoints is None or len(config_passthrough_endpoints) == 0:
        return []

    returned_endpoints: Final[list[PassThroughGenericEndpoint]] = []
    for endpoint in config_passthrough_endpoints:
        try:
            if isinstance(endpoint, dict):
                endpoint_dict = dict(endpoint)
                endpoint_dict["is_from_config"] = True
                returned_endpoints.append(PassThroughGenericEndpoint.model_validate(endpoint_dict))
            elif isinstance(endpoint, PassThroughGenericEndpoint):
                # Create a copy with is_from_config=True
                endpoint_dict = endpoint.model_dump()
                endpoint_dict["is_from_config"] = True
                returned_endpoints.append(PassThroughGenericEndpoint.model_validate(endpoint_dict))
        except ValidationError as e:
            verbose_proxy_logger.warning(
                "Skipping malformed pass-through endpoint from config: %s",
                e,
                exc_info=False,
            )

    return returned_endpoints


class _IdentifiedEndpoint(Protocol):
    @property
    def id(self) -> object: ...


class _PopsIndex(Protocol):
    def pop(self, index: int, /) -> object: ...


def _stored_endpoint_id(endpoint: object) -> object:
    stored: Final = PassThroughGenericEndpoint.model_validate(endpoint) if isinstance(endpoint, dict) else endpoint
    return require_attributes(stored, _IdentifiedEndpoint, "id").id


def _request_app(request: Request) -> FastAPI:
    return request.app


async def _get_pass_through_endpoints_from_db(
    endpoint_id: str | None = None,
    user_api_key_dict: UserAPIKeyAuth | None = None,
) -> list[PassThroughGenericEndpoint]:
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.proxy_server import get_config_general_settings

    try:
        if user_api_key_dict is None:
            user_api_key_dict = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
        response: Final[ConfigFieldInfo] = await get_config_general_settings(
            field_name="pass_through_endpoints", user_api_key_dict=user_api_key_dict
        )
    except Exception:
        return []

    pass_through_endpoint_data: Final = response.field_value
    if pass_through_endpoint_data is None:
        return []

    returned_endpoints: Final[list[PassThroughGenericEndpoint]] = []
    if endpoint_id is None:
        # Return all endpoints from DB, mark as not from config
        for endpoint in iter_items(pass_through_endpoint_data):
            if isinstance(endpoint, dict):
                endpoint_dict = dict(endpoint)
                endpoint_dict["is_from_config"] = False
                returned_endpoints.append(PassThroughGenericEndpoint.model_validate(endpoint_dict))
            elif isinstance(endpoint, PassThroughGenericEndpoint):
                endpoint_dict = endpoint.model_dump()
                endpoint_dict["is_from_config"] = False
                returned_endpoints.append(PassThroughGenericEndpoint.model_validate(endpoint_dict))
    else:
        # Find specific endpoint by ID
        found_endpoint: Final = _find_endpoint_by_id(pass_through_endpoint_data, endpoint_id)
        if found_endpoint is not None:
            endpoint_dict = (
                found_endpoint.model_dump()
                if isinstance(found_endpoint, PassThroughGenericEndpoint)
                else dict(found_endpoint)
            )
            endpoint_dict["is_from_config"] = False
            returned_endpoints.append(PassThroughGenericEndpoint.model_validate(endpoint_dict))

    return returned_endpoints


async def _filter_endpoints_by_team_allowed_routes(
    team_id: str,
    pass_through_endpoints: list[PassThroughGenericEndpoint],
    prisma_client: object,
) -> list[PassThroughGenericEndpoint]:
    """
    Filter pass-through endpoints based on team's allowed_passthrough_routes and
    denied_passthrough_routes metadata.

    Args:
        team_id: The team ID to check permissions for
        pass_through_endpoints: List of endpoints to filter
        prisma_client: Database client

    Returns:
        Filtered list of endpoints based on team permissions

    Raises:
        HTTPException: If team is not found
    """
    # retrieve team from db
    team: Final = await TeamRepository(prisma_client).table.find_unique(
        where={"team_id": team_id},
    )
    if team is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "Team not found"},
        )

    # retrieve team metadata
    team_metadata: Final = cast(  # cast-ok: prisma types the Json column as str; reads hand back the decoded value
        "Mapping[str, object] | None", team.metadata
    )
    if team_metadata is None:
        return pass_through_endpoints

    from litellm.proxy.auth.route_checks import RouteChecks

    allowed_routes: Final = cast(  # cast-ok: team metadata stores this key as a list of route paths
        "Sequence[str] | None", team_metadata.get("allowed_passthrough_routes")
    )
    return [
        endpoint
        for endpoint in pass_through_endpoints
        if (allowed_routes is None or endpoint.path in allowed_routes)
        and not (
            endpoint.auth
            and RouteChecks.matching_denied_passthrough_route(route=endpoint.path, metadata_sources=(team_metadata,))
        )
    ]


@router.get(
    "/config/pass_through_endpoint",
    dependencies=[Depends(user_api_key_auth)],
    response_model=PassThroughEndpointResponse,
)
@router.get(
    "/config/pass_through_endpoint/team/{team_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_model=PassThroughEndpointResponse,
)
async def get_pass_through_endpoints(
    endpoint_id: str | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    team_id: str | None = None,
):
    """
    GET configured pass through endpoint.

    If no endpoint_id given, return all configured endpoints.
    """  ## Get existing pass-through endpoint field value
    from litellm.proxy._types import CommonProxyErrors
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    # Get endpoints from DB (editable via UI)
    db_endpoints: Final = await _get_pass_through_endpoints_from_db(
        endpoint_id=endpoint_id, user_api_key_dict=user_api_key_dict
    )

    # Get endpoints from config file (read-only, not editable via UI)
    config_endpoints: Final = _get_pass_through_endpoints_from_config()

    # Merge: config endpoints not in DB + all DB endpoints (DB overrides config for same path)
    db_paths: Final = {ep.path for ep in db_endpoints}
    config_only_endpoints: Final = [ep for ep in config_endpoints if ep.path not in db_paths]
    if endpoint_id is not None:
        # When filtering by endpoint_id, only return if found in DB (config endpoints use generated IDs)
        pass_through_endpoints = db_endpoints
    else:
        pass_through_endpoints = config_only_endpoints + db_endpoints

    if team_id is not None:
        pass_through_endpoints = await _filter_endpoints_by_team_allowed_routes(
            team_id=team_id,
            pass_through_endpoints=pass_through_endpoints,
            prisma_client=prisma_client,
        )

    return PassThroughEndpointResponse(endpoints=pass_through_endpoints)


@router.post(
    "/config/pass_through_endpoint/{endpoint_id}",
    dependencies=[Depends(user_api_key_auth)],
)
async def update_pass_through_endpoints(
    endpoint_id: str,
    data: PassThroughGenericEndpoint,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update a pass-through endpoint by ID.
    """
    from litellm.proxy.proxy_server import (
        get_config_general_settings,
        update_config_general_settings,
    )

    ## Get existing pass-through endpoint field value
    try:
        response: Final[ConfigFieldInfo] = await get_config_general_settings(
            field_name="pass_through_endpoints", user_api_key_dict=user_api_key_dict
        )
    except Exception:
        raise HTTPException(
            status_code=404,
            detail={"error": "No pass-through endpoints found"},
        )

    pass_through_endpoint_data: Final = response.field_value
    if pass_through_endpoint_data is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "No pass-through endpoints found"},
        )

    # Find the endpoint to update
    found_endpoint: Final = _find_endpoint_by_id(pass_through_endpoint_data, endpoint_id)

    if found_endpoint is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Endpoint with ID '{endpoint_id}' not found"},
        )

    # Find the index for updating the list
    endpoint_index = None
    for idx, endpoint in enumerate(iter_items(pass_through_endpoint_data)):
        if _stored_endpoint_id(endpoint) == endpoint_id:
            endpoint_index = idx
            break

    if endpoint_index is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Could not find index for endpoint with ID '{endpoint_id}'"},
        )

    # Only merge fields the caller explicitly sent so omitted fields keep their
    # stored value. Without exclude_unset, defaults like auth=True would overwrite
    # an existing auth=false entry on any unrelated edit.
    # Exclude is_from_config as it's a response-only field (computed at read time)
    update_data: Final = data.model_dump(exclude_unset=True, exclude_none=True, exclude={"is_from_config"})

    # Start with existing endpoint data
    endpoint_dict: Final = found_endpoint.model_dump()

    # Update with new data (only explicitly provided values)
    endpoint_dict.update(update_data)

    # Preserve existing ID if not provided in update and endpoint has ID
    if "id" not in update_data and found_endpoint.id is not None:
        endpoint_dict["id"] = found_endpoint.id

    # Remove is_from_config before saving - it's a response-only field (computed at read time)
    endpoint_dict.pop("is_from_config", None)

    # Create updated endpoint object
    updated_endpoint: Final = PassThroughGenericEndpoint.model_validate(endpoint_dict)

    # Update the list
    set_item(pass_through_endpoint_data, endpoint_index, endpoint_dict)
    replaced_llm_api_routes: Final = InitPassThroughEndpointHelpers.llm_api_routes_of_endpoint(endpoint_id)

    ## Update db
    updated_data: Final = ConfigFieldUpdate(
        field_name="pass_through_endpoints",
        field_value=pass_through_endpoint_data,
        config_type="general_settings",
    )

    await update_config_general_settings(data=updated_data, user_api_key_dict=user_api_key_dict)

    # Re-register the route with updated headers
    _custom_headers: dict[str, object] | None = updated_endpoint.headers or {}
    _custom_headers = await set_env_variables_in_header(custom_headers=_custom_headers)

    route_app: Final = _request_app(request)
    if updated_endpoint.include_subpath:
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=route_app,
            path=updated_endpoint.path,
            target=updated_endpoint.target,
            custom_headers=_custom_headers,
            forward_headers=None,  # Defaults not available in model? assuming None logic handles it
            merge_query_params=None,
            dependencies=None,
            cost_per_request=updated_endpoint.cost_per_request,
            endpoint_id=updated_endpoint.id or endpoint_id or "",
            guardrails=getattr(updated_endpoint, "guardrails", None),
            methods=updated_endpoint.methods,
            default_query_params=updated_endpoint.default_query_params,
            auth=updated_endpoint.auth,
            auth_opt_out=not updated_endpoint.auth,
            timeout=updated_endpoint.timeout,
            preserve_trace_context=updated_endpoint.preserve_trace_context,
            strip_litellm_params=updated_endpoint.strip_litellm_params,
        )
    else:
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=route_app,
            path=updated_endpoint.path,
            target=updated_endpoint.target,
            custom_headers=_custom_headers,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=updated_endpoint.cost_per_request,
            endpoint_id=updated_endpoint.id or endpoint_id or "",
            guardrails=getattr(updated_endpoint, "guardrails", None),
            methods=updated_endpoint.methods,
            default_query_params=updated_endpoint.default_query_params,
            auth=updated_endpoint.auth,
            auth_opt_out=not updated_endpoint.auth,
            timeout=updated_endpoint.timeout,
            preserve_trace_context=updated_endpoint.preserve_trace_context,
            strip_litellm_params=updated_endpoint.strip_litellm_params,
        )
    InitPassThroughEndpointHelpers.drop_llm_api_routes(
        replaced_llm_api_routes - InitPassThroughEndpointHelpers.auth_enforced_llm_api_routes()
    )

    return PassThroughEndpointResponse(endpoints=[updated_endpoint] if updated_endpoint else [])


@router.post(
    "/config/pass_through_endpoint",
    dependencies=[Depends(user_api_key_auth)],
)
async def create_pass_through_endpoints(
    data: PassThroughGenericEndpoint,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create new pass-through endpoint
    """
    from litellm._uuid import uuid
    from litellm.proxy.proxy_server import (
        get_config_general_settings,
        update_config_general_settings,
    )

    ## Get existing pass-through endpoint field value

    try:
        response: ConfigFieldInfo = await get_config_general_settings(
            field_name="pass_through_endpoints", user_api_key_dict=user_api_key_dict
        )
    except Exception:
        response = ConfigFieldInfo(field_name="pass_through_endpoints", field_value=None)

    ## Auto-generate ID if not provided
    # Exclude is_from_config as it's a response-only field (computed at read time)
    data_dict: Final = data.model_dump(exclude={"is_from_config"})
    if data_dict.get("id") is None:
        data_dict["id"] = str(uuid.uuid4())

    stored_endpoints: Final = response.field_value
    endpoints_to_store: Final = [data_dict] if stored_endpoints is None else stored_endpoints
    if stored_endpoints is None:
        response.field_value = endpoints_to_store
    elif isinstance(stored_endpoints, list):
        stored_endpoints.append(data_dict)

    ## Update db
    updated_data: Final = ConfigFieldUpdate(
        field_name="pass_through_endpoints",
        field_value=endpoints_to_store,
        config_type="general_settings",
    )
    await update_config_general_settings(data=updated_data, user_api_key_dict=user_api_key_dict)

    # Return the created endpoint with the generated ID
    created_endpoint: Final = PassThroughGenericEndpoint.model_validate(data_dict)

    # Register the new route
    _custom_headers: dict[str, object] | None = created_endpoint.headers or {}
    _custom_headers = await set_env_variables_in_header(custom_headers=_custom_headers)

    route_app: Final = _request_app(request)
    if created_endpoint.include_subpath:
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=route_app,
            path=created_endpoint.path,
            target=created_endpoint.target,
            custom_headers=_custom_headers,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=created_endpoint.cost_per_request,
            endpoint_id=created_endpoint.id or "",
            guardrails=getattr(created_endpoint, "guardrails", None),
            methods=created_endpoint.methods,
            default_query_params=created_endpoint.default_query_params,
            auth=created_endpoint.auth,
            auth_opt_out=not created_endpoint.auth,
            timeout=created_endpoint.timeout,
            preserve_trace_context=created_endpoint.preserve_trace_context,
            strip_litellm_params=created_endpoint.strip_litellm_params,
        )
    else:
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=route_app,
            path=created_endpoint.path,
            target=created_endpoint.target,
            custom_headers=_custom_headers,
            forward_headers=None,
            merge_query_params=None,
            dependencies=None,
            cost_per_request=created_endpoint.cost_per_request,
            endpoint_id=created_endpoint.id or "",
            guardrails=getattr(created_endpoint, "guardrails", None),
            methods=created_endpoint.methods,
            default_query_params=created_endpoint.default_query_params,
            auth=created_endpoint.auth,
            auth_opt_out=not created_endpoint.auth,
            timeout=created_endpoint.timeout,
            preserve_trace_context=created_endpoint.preserve_trace_context,
            strip_litellm_params=created_endpoint.strip_litellm_params,
        )

    return PassThroughEndpointResponse(endpoints=[created_endpoint])


@router.delete(
    "/config/pass_through_endpoint",
    dependencies=[Depends(user_api_key_auth)],
    response_model=PassThroughEndpointResponse,
)
async def delete_pass_through_endpoints(
    endpoint_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete a pass-through endpoint by ID.

    Returns - the deleted endpoint
    """
    from litellm.proxy.proxy_server import (
        app,
        get_config_general_settings,
        update_config_general_settings,
    )

    ## Get existing pass-through endpoint field value

    try:
        response: ConfigFieldInfo = await get_config_general_settings(
            field_name="pass_through_endpoints", user_api_key_dict=user_api_key_dict
        )
    except Exception:
        response = ConfigFieldInfo(field_name="pass_through_endpoints", field_value=None)

    ## Update field by removing endpoint
    pass_through_endpoint_data: Final = response.field_value
    if pass_through_endpoint_data is None:
        raise HTTPException(
            status_code=400,
            detail={"error": "There are no pass-through endpoints setup."},
        )

    # Find the endpoint to delete
    found_endpoint: Final = _find_endpoint_by_id(pass_through_endpoint_data, endpoint_id)

    if found_endpoint is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Endpoint with ID '{endpoint_id}' was not found in pass-through endpoint list."},
        )

    # Find the index for deleting from the list
    endpoint_index = None
    for idx, endpoint in enumerate(iter_items(pass_through_endpoint_data)):
        if _stored_endpoint_id(endpoint) == endpoint_id:
            endpoint_index = idx
            break

    if endpoint_index is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Could not find index for endpoint with ID '{endpoint_id}'"},
        )

    # Remove the endpoint
    require_attributes(pass_through_endpoint_data, _PopsIndex, "pop").pop(endpoint_index)
    response_obj: Final = found_endpoint

    # Remove routes from registry
    InitPassThroughEndpointHelpers.remove_endpoint_routes(endpoint_id)
    if not builtin_pass_through_routes_first():
        SafeRouteAdder.remove_unregistered_routes(app)

    ## Update db
    updated_data: Final = ConfigFieldUpdate(
        field_name="pass_through_endpoints",
        field_value=pass_through_endpoint_data,
        config_type="general_settings",
    )
    await update_config_general_settings(data=updated_data, user_api_key_dict=user_api_key_dict)

    return PassThroughEndpointResponse(endpoints=[response_obj])


def _find_endpoint_by_id(
    endpoints_data: object,
    endpoint_id: str,
) -> PassThroughGenericEndpoint | None:
    """
    Find an endpoint by ID.

    Args:
        endpoints_data: List of endpoint data (dicts or PassThroughGenericEndpoint objects)
        endpoint_id: ID to search for

    Returns:
        Found endpoint or None if not found
    """
    for endpoint in iter_items(endpoints_data):
        _endpoint: PassThroughGenericEndpoint | None = None
        if isinstance(endpoint, dict):
            _endpoint = PassThroughGenericEndpoint.model_validate(endpoint)
        elif isinstance(endpoint, PassThroughGenericEndpoint):
            _endpoint = endpoint

        # Only compare IDs to IDs
        if _endpoint is not None and _endpoint.id == endpoint_id:
            return _endpoint

    return None


async def initialize_pass_through_endpoints_in_db() -> tuple[PassThroughRouteFailure, ...]:
    """
    Gets all pass-through endpoints from db and initializes them in the proxy server.
    """
    pass_through_endpoints: Final = await _get_pass_through_endpoints_from_db()
    return await initialize_pass_through_endpoints(pass_through_endpoints=pass_through_endpoints)
