"""
OpenAI Passthrough Logging Handler

Handles cost tracking and logging for OpenAI passthrough endpoints, specifically /chat/completions.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final, Literal, TypeAlias
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.internal_call_metadata import is_background_response
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import (
    get_standard_logging_object_payload,
)
from litellm.litellm_core_utils.token_counter import high_detail_image_token_upper_bound
from litellm.llms.base_llm.base_model_iterator import BaseModelResponseIterator
from litellm.llms.openai.common_utils import is_openai_agents_api_path
from litellm.llms.openai.openai import OpenAIConfig
from litellm.llms.openai.openai import OpenAIConfig as OpenAIConfigType
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.proxy.pass_through_endpoints.background_response_polling import POLLABLE_BACKGROUND_RESPONSE_STATUSES
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.base_passthrough_logging_handler import (
    BasePassthroughLoggingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.types.decisions import OpenAIDecisionResponse
from litellm.types.llms.openai import ResponseCreatedEvent, ResponsesAPIResponse
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    SETTLES_BACKGROUND_RESPONSE_KWARG,
    BackgroundResponseSettlement,
    EndpointType,
    PassthroughStandardLoggingPayload,
)
from litellm.types.utils import (
    EmbeddingResponse,
    ImageResponse,
    LlmProviders,
    ModelInfo,
    ModelResponseStream,
    PassthroughCallTypes,
    StandardPassThroughResponseObject,
)
from litellm.utils import ModelResponse, TextCompletionResponse, convert_to_model_response_object

# Hostnames that route to OpenAI-compatible APIs.
#
# `api.openai.com` is OpenAI proper. The two Azure domains below are *shared by
# every Azure Cognitive Service* (Speech, Vision, Language, ...), not just Azure
# OpenAI: `openai.azure.com` is the classic Azure OpenAI domain, while
# `cognitiveservices.azure.com` is used by newer "Azure AI Foundry" /
# Cognitive Services-hosted Azure OpenAI deployments. Because the hostname alone
# cannot tell Azure OpenAI apart from the other Cognitive Services on those
# domains, requests there must additionally carry an OpenAI-style path segment.
_OPENAI_HOSTNAMES: Final = ("api.openai.com",)
_AZURE_OPENAI_HOSTNAMES: Final = ("openai.azure.com", "cognitiveservices.azure.com")
# Path markers that identify an Azure request as Azure OpenAI rather than Speech
# / Vision / Language / ... `/openai/` is the native Azure OpenAI path prefix;
# `/v1/` is the OpenAI-v1 surface used by LiteLLM's pass-through routing. Other
# Cognitive Services use service-named prefixes and versions like `/v3.1/`,
# `/v1.0/`, so they do not collide with these markers.
_AZURE_OPENAI_PATH_MARKERS: Final = ("/openai/", "/v1/")


def _hostname_matches(hostname: str, suffixes: tuple[str, ...]) -> bool:
    """True if hostname equals one of `suffixes` or is a subdomain of it.

    Uses suffix matching (not a bare substring test) so look-alikes such as
    `cognitiveservices.azure.com.attacker.example` are not accepted.
    """
    return any(hostname == suffix or hostname.endswith("." + suffix) for suffix in suffixes)


def _is_openai_compatible_host(hostname: str | None) -> bool:
    """True if the hostname is OpenAI proper or one of the Azure OpenAI domains.

    Hostname-only check, kept for the route-level helpers that additionally
    require a specific OpenAI path (e.g. `/v1/chat/completions`). When only the
    hostname would otherwise gate dispatch, use `_is_openai_compatible_url` so
    non-OpenAI Azure Cognitive Services on the shared domains are excluded.
    """
    if not hostname:
        return False
    return _hostname_matches(hostname, _OPENAI_HOSTNAMES) or _hostname_matches(hostname, _AZURE_OPENAI_HOSTNAMES)


def is_openai_compatible_url(url_route: str | None) -> bool:
    """True if the URL targets an OpenAI-compatible API surface.

    For the shared Azure Cognitive Services domains we additionally require an
    OpenAI-style path segment (`/openai/` or `/v1/`) so non-OpenAI Azure services
    (Speech, Vision, Language, ...) on the same domain are not misclassified as
    OpenAI routes.
    """
    if not url_route:
        return False
    parsed_url: Final = urlparse(url_route)
    hostname: Final = parsed_url.hostname
    if not hostname:
        return False
    if hostname == "chatgpt.com" and parsed_url.path.startswith("/backend-api/codex/"):
        return True
    if _hostname_matches(hostname, _OPENAI_HOSTNAMES):
        return True
    if _hostname_matches(hostname, _AZURE_OPENAI_HOSTNAMES):
        return any(marker in parsed_url.path for marker in _AZURE_OPENAI_PATH_MARKERS)
    return False


_is_openai_compatible_url: Final = is_openai_compatible_url


def targets_openai_api(url_route: str) -> bool:
    hostname: Final = urlparse(url_route).hostname
    return hostname is not None and _hostname_matches(hostname, _OPENAI_HOSTNAMES)


ResponsesCallBilling: TypeAlias = Literal["unbilled", "billed", "background_settlement"]


def is_finished_background_response(response_body: Mapping[str, object]) -> bool:
    return is_background_response(response_body) and response_body.get("usage") is not None


def _settles_background_response(terminal_response: ResponsesAPIResponse) -> bool:
    return is_background_response(terminal_response) and terminal_response.usage is not None


def _responses_sub_route(path: str) -> tuple[str, ...] | None:
    segments: Final = path.rstrip("/").split("/")
    anchor: Final = max((index for index, segment in enumerate(segments) if segment == "responses"), default=None)
    return None if anchor is None else tuple(segments[anchor + 1 :])


def deleted_response_id(path: str) -> str | None:
    match _responses_sub_route(path):
        case (response_id,) if response_id:
            return response_id
        case _:
            return None


def _created_response(chunk: str) -> ResponsesAPIResponse | None:
    try:
        return ResponseCreatedEvent.model_validate_json(chunk.removeprefix("data: ")).response
    except ValueError:
        return None


def _finishes_at_create(method: str, url_route: str, response_body: Mapping[str, object]) -> bool:
    return (
        method == "POST"
        and _responses_sub_route(urlparse(url_route).path) == ()
        and is_finished_background_response(response_body)
    )


_STR_MAPPING: Final = TypeAdapter(Mapping[str, object])
_DECODED_JSON: Final = TypeAdapter(object)


class _AgentConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str


class _AgentsApiBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent: _AgentConfig


class _AgentsApiSessionEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    session: _AgentsApiBody


_AGENTS_API_BODY: Final[TypeAdapter[_AgentsApiBody | _AgentConfig]] = TypeAdapter(_AgentsApiBody | _AgentConfig)


def _agent_model(body: Mapping[str, object]) -> str | None:
    try:
        parsed: Final = _AGENTS_API_BODY.validate_python(body)
    except ValidationError:
        return None
    return parsed.agent.model if isinstance(parsed, _AgentsApiBody) else parsed.model


def _session_event_model(chunk: str) -> str | None:
    event: Final = BaseModelResponseIterator.string_to_dict_parser(str_line=chunk)
    if event is None:
        return None
    try:
        return _AgentsApiSessionEvent.model_validate(event).session.agent.model
    except ValidationError:
        return None


def _streamed_agent_model(all_chunks: Sequence[str]) -> str | None:
    return next((model for chunk in all_chunks if (model := _session_event_model(chunk)) is not None), None)


def _is_remote_high_detail_image(part: object) -> bool:
    if not isinstance(part, Mapping) or part.get("type") != "image_url":
        return False
    image_url: Final = part.get("image_url")
    if not isinstance(image_url, Mapping):
        return False
    url: Final = image_url.get("url")
    return (
        isinstance(url, str) and url.lower().startswith(("http://", "https://")) and image_url.get("detail") == "high"
    )


def _content_parts(message: Mapping[str, object]) -> Sequence[object]:
    content: Final = message.get("content")
    return content if isinstance(content, list) else ()


def _without_remote_high_detail_images(message: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(message.get("content"), list):
        return message
    kept_parts: Final = [part for part in _content_parts(message) if not _is_remote_high_detail_image(part)]
    return {**message, "content": kept_parts}


def pricing_deployment_id(model: str | None, declared_provider: object, url_route: str) -> str | None:
    """
    Only the built-in OpenAI route declares its provider and sends the configured key upstream. A configured
    pass-through route forwards its own credential, so its account is unknown and it stays on the cost map
    """
    if declared_provider != LlmProviders.OPENAI.value or model is None:
        return None
    from litellm.proxy.pass_through_endpoints.passthrough_endpoint_router import PassthroughEndpointRouter

    return PassthroughEndpointRouter().get_openai_pricing_deployment_id(model=model, called_url=url_route)


def _registered_deployment_prices(router_model_id: str | None) -> ModelInfo | None:
    if router_model_id is None:
        return None
    try:
        return litellm.get_model_info(model=router_model_id)
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for ids it cannot resolve
        return None


def count_relayed_prompt_tokens(model: str, messages: Sequence[Mapping[str, object]] | None) -> int:
    if messages is None:
        return 0
    remote_high_detail_images: Final = sum(
        1 for message in messages for part in _content_parts(message) if _is_remote_high_detail_image(part)
    )
    local_messages: Final = [_without_remote_high_detail_images(message) for message in messages]
    return (
        litellm.token_counter(model=model, messages=local_messages)
        + high_detail_image_token_upper_bound() * remote_high_detail_images
    )


class OpenAIPassthroughLoggingHandler(BasePassthroughLoggingHandler):
    """
    OpenAI-specific passthrough logging handler that provides cost tracking for /chat/completions endpoints.
    """

    @property
    def llm_provider_name(self) -> LlmProviders:
        return LlmProviders.OPENAI

    def get_provider_config(self, model: str) -> OpenAIConfigType:
        """Get OpenAI provider configuration for the given model."""
        return OpenAIConfig()

    @staticmethod
    def is_openai_chat_completions_route(url_route: str) -> bool:
        """Check if the URL route is an OpenAI chat completions endpoint."""
        if not url_route:
            return False
        parsed_url: Final = urlparse(url_route)
        return _is_openai_compatible_host(parsed_url.hostname) and "/v1/chat/completions" in parsed_url.path

    @staticmethod
    def is_openai_image_generation_route(url_route: str) -> bool:
        """Check if the URL route is an OpenAI image generation endpoint."""
        if not url_route:
            return False
        parsed_url: Final = urlparse(url_route)
        return is_openai_compatible_url(url_route) and (
            "/v1/images/generations" in parsed_url.path or "/images/generations" in parsed_url.path
        )

    @staticmethod
    def is_openai_image_editing_route(url_route: str) -> bool:
        """Check if the URL route is an OpenAI image editing endpoint."""
        if not url_route:
            return False
        parsed_url: Final = urlparse(url_route)
        return is_openai_compatible_url(url_route) and (
            "/v1/images/edits" in parsed_url.path or "/images/edits" in parsed_url.path
        )

    @staticmethod
    def is_openai_responses_route(url_route: str) -> bool:
        """Check if the URL route is an OpenAI responses API endpoint."""
        if not url_route:
            return False
        parsed_url: Final = urlparse(url_route)
        return is_openai_compatible_url(url_route) and (
            "/v1/responses" in parsed_url.path or "/responses" in parsed_url.path
        )

    @staticmethod
    def openai_responses_call_billing(
        method: str, url_route: str, response_body: Mapping[str, object], settled_before: bool = False
    ) -> ResponsesCallBilling:
        if not OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route):
            return "unbilled"
        match (method, _responses_sub_route(urlparse(url_route).path)):
            case ("POST", ("input_tokens",)) | ("GET", (_, "input_items")) | ("DELETE", (_,)):
                return "unbilled"
            case ("GET", (_,)) | ("POST", (_, "cancel")):
                settles: Final = not settled_before and is_finished_background_response(response_body)
                return "background_settlement" if settles else "unbilled"
            case _:
                return "billed"

    @staticmethod
    def background_response_settled_by_call(
        method: str, url_route: str, response_body: Mapping[str, object]
    ) -> str | None:
        response_id: Final = response_body.get("id")
        billing: Final = OpenAIPassthroughLoggingHandler.openai_responses_call_billing(method, url_route, response_body)
        settles: Final = billing == "background_settlement" or _finishes_at_create(method, url_route, response_body)
        return response_id if settles and isinstance(response_id, str) else None

    @staticmethod
    def creates_pollable_background_response(
        method: str, url_route: str, request_body: Mapping[str, object], response_body: Mapping[str, object]
    ) -> bool:
        return (
            method == "POST"
            and OpenAIPassthroughLoggingHandler.creates_in_background(url_route, request_body)
            and response_body.get("status") in POLLABLE_BACKGROUND_RESPONSE_STATUSES
            and isinstance(response_body.get("id"), str)
        )

    @staticmethod
    def stream_may_settle_background_response(url_route: str, request_body: Mapping[str, object]) -> bool:
        sub_route: Final = _responses_sub_route(urlparse(url_route).path)
        creates_in_background: Final = sub_route == () and request_body.get("background") is True
        resumes_a_response: Final = sub_route is not None and len(sub_route) == 1
        return OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route) and (
            creates_in_background or resumes_a_response
        )

    @staticmethod
    def creates_in_background(url_route: str, request_body: Mapping[str, object]) -> bool:
        return (
            OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route)
            and _responses_sub_route(urlparse(url_route).path) == ()
            and request_body.get("background") is True
        )

    @staticmethod
    def background_response_left_unfinished_by_stream(all_chunks: Sequence[str]) -> ResponsesAPIResponse | None:
        if OpenAIResponsesAPIConfig.parse_terminal_event_from_stream_chunks(all_chunks) is not None:
            return None
        created: Final = (_created_response(chunk) for chunk in all_chunks if "response.created" in chunk)
        return next((response for response in created if response is not None), None)

    @staticmethod
    def background_response_settled_by_stream(all_chunks: Sequence[str]) -> ResponsesAPIResponse | None:
        terminal_response: Final = OpenAIResponsesAPIConfig.parse_terminal_response_from_stream_chunks(all_chunks)
        if terminal_response is None or not _settles_background_response(terminal_response):
            return None
        return terminal_response

    @staticmethod
    def is_openai_agents_route(url_route: str) -> bool:
        return is_openai_compatible_url(url_route) and is_openai_agents_api_path(urlparse(url_route).path)

    @staticmethod
    def is_openai_decisions_route(url_route: str) -> bool:
        return is_openai_compatible_url(url_route) and urlparse(url_route).path.rstrip("/").endswith("/v1/decisions")

    @staticmethod
    def handles_route(url_route: str) -> bool:
        return (
            OpenAIPassthroughLoggingHandler.is_openai_chat_completions_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_embeddings_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_image_generation_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_image_editing_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_agents_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_decisions_route(url_route)
        )

    @staticmethod
    def _unbilled_call_model(
        url_route: str, request_body: Mapping[str, object], response_body: Mapping[str, object]
    ) -> str | None:
        if OpenAIPassthroughLoggingHandler.is_openai_agents_route(url_route):
            return _agent_model(response_body) or _agent_model(request_body)
        response_model: Final = response_body.get("model")
        if OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route) and isinstance(response_model, str):
            return response_model
        return None

    @staticmethod
    def _label_model(logging_obj: LiteLLMLoggingObj, model: str | None) -> None:
        if model is not None:
            logging_obj.model_call_details["model"] = model  # rebind-ok: spend rows read the model from here

    @staticmethod
    def _label_unbilled_call(
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        request_body: Mapping[str, object],
        response_body: Mapping[str, object],
    ) -> None:
        OpenAIPassthroughLoggingHandler._label_model(
            logging_obj, OpenAIPassthroughLoggingHandler._unbilled_call_model(url_route, request_body, response_body)
        )

    @staticmethod
    def _log_agents_stream(
        litellm_logging_obj: LiteLLMLoggingObj, request_body: Mapping[str, object], all_chunks: Sequence[str]
    ) -> PassThroughEndpointLoggingTypedDict:
        OpenAIPassthroughLoggingHandler._label_model(
            litellm_logging_obj, _streamed_agent_model(all_chunks) or _agent_model(request_body)
        )
        return {"result": StandardPassThroughResponseObject(response="\n".join(all_chunks)), "kwargs": {}}

    @staticmethod
    def is_openai_embeddings_route(url_route: str) -> bool:
        """Check if the URL route is an OpenAI embeddings endpoint."""
        if not url_route:
            return False
        parsed_url: Final = urlparse(url_route)
        return _is_openai_compatible_host(parsed_url.hostname) and "/v1/embeddings" in parsed_url.path

    def _get_user_from_metadata(
        self,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
    ) -> str | None:
        """Extract user information from passthrough logging payload."""
        request_body: Final = passthrough_logging_payload.get("request_body")
        if request_body:
            return request_body.get("user")
        return None

    @staticmethod
    def _build_image_response(response_body: Mapping[str, object], model: str) -> ImageResponse:
        usage: Final = response_body.get("usage")
        data: Final = response_body.get("data", [])
        if isinstance(usage, Mapping):
            return ImageResponse(
                data=data,  # pyright: ignore[reportArgumentType]  # legacy untyped passthrough response dict
                model=model,
                usage=usage,  # pyright: ignore[reportArgumentType]  # openai Usage accepts dict at runtime
            )
        return ImageResponse(
            data=data,  # pyright: ignore[reportArgumentType]  # legacy untyped passthrough response dict
            model=model,
        )

    @staticmethod
    def _calculate_image_generation_cost(
        model: str,
        response_body: Mapping[str, object],
        request_body: Mapping[str, object],
        router_model_id: str | None = None,
    ) -> float:
        """Calculate cost for OpenAI image generation."""
        try:
            # Extract parameters from request
            raw_n: Final = request_body.get("n", 1)
            try:
                n = int(raw_n) if isinstance(raw_n, (int, str, float)) else 1
            except Exception:
                n = 1
            raw_size: Final = request_body.get("size", "1024x1024")
            size: Final[str | None] = raw_size if isinstance(raw_size, str) else "1024x1024"
            raw_quality: Final = request_body.get("quality", None)
            quality: Final[str | None] = raw_quality if isinstance(raw_quality, str) else None
            model_info: Final = _registered_deployment_prices(router_model_id)

            if isinstance(response_body.get("usage"), Mapping):
                from litellm.cost_calculator import CostCalculatorUtils

                image_response: Final = OpenAIPassthroughLoggingHandler._build_image_response(
                    response_body=response_body, model=model
                )
                return CostCalculatorUtils.route_image_generation_cost_calculator(
                    model=model,
                    custom_llm_provider="openai",
                    completion_response=image_response,
                    quality=quality,
                    n=n,
                    size=size,
                    optional_params=request_body,
                    call_type="image_generation",
                    model_info=model_info,
                )

            # Use LiteLLM's default image cost calculator
            from litellm.cost_calculator import default_image_cost_calculator

            cost: Final = default_image_cost_calculator(
                model=model,
                custom_llm_provider="openai",
                quality=quality,
                n=n,
                size=size,
                optional_params=request_body,
                model_info=model_info,
            )

            return cost
        except Exception as e:
            verbose_proxy_logger.warning("Error calculating image generation cost: %s", e)
            return 0.0

    @staticmethod
    def _calculate_image_editing_cost(
        model: str,
        response_body: Mapping[str, object],
        request_body: Mapping[str, object],
        router_model_id: str | None = None,
    ) -> float:
        """Calculate cost for OpenAI image editing."""
        try:
            # Extract parameters from request
            raw_n: Final = request_body.get("n", 1)
            # Image edit typically uses multipart/form-data (because of files), so all fields arrive as strings (e.g., n = "1").
            try:
                n = int(raw_n) if isinstance(raw_n, (int, str, float)) else 1
            except Exception:
                n = 1
            raw_size: Final = request_body.get("size", "1024x1024")
            size: Final[str | None] = raw_size if isinstance(raw_size, str) else "1024x1024"
            model_info: Final = _registered_deployment_prices(router_model_id)

            if isinstance(response_body.get("usage"), Mapping):
                from litellm.cost_calculator import CostCalculatorUtils

                image_response: Final = OpenAIPassthroughLoggingHandler._build_image_response(
                    response_body=response_body, model=model
                )
                return CostCalculatorUtils.route_image_generation_cost_calculator(
                    model=model,
                    custom_llm_provider="openai",
                    completion_response=image_response,
                    quality=None,
                    n=n,
                    size=size,
                    optional_params=request_body,
                    call_type="image_generation",
                    model_info=model_info,
                )

            # Use LiteLLM's default image cost calculator
            from litellm.cost_calculator import default_image_cost_calculator

            cost: Final = default_image_cost_calculator(
                model=model,
                custom_llm_provider="openai",
                quality=None,  # Image editing doesn't have quality parameter
                n=n,
                size=size,
                optional_params=request_body,
                model_info=model_info,
            )

            return cost
        except Exception as e:
            verbose_proxy_logger.warning("Error calculating image editing cost: %s", e)
            return 0.0

    @staticmethod
    def _calculate_embeddings_cost(
        litellm_model_response: EmbeddingResponse,
        model: str,
        custom_llm_provider: str,
        router_model_id: str | None = None,
    ) -> float:
        try:
            return litellm.completion_cost(
                completion_response=litellm_model_response,
                model=model,
                custom_llm_provider=custom_llm_provider,
                call_type="aembedding",
                custom_pricing=router_model_id is not None,
                router_model_id=router_model_id,
            )
        except Exception as e:  # noqa: BLE001  # completion_cost raises bare Exception for unmapped models; cost failure must never drop the spend log
            verbose_proxy_logger.warning(
                "Error calculating embeddings cost for model %s, logging spend with cost 0: %s", model, e
            )
            return 0.0

    @staticmethod
    def _build_responses_api_response_and_cost(
        model: str,
        httpx_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        custom_llm_provider: str,
        router_model_id: str | None = None,
    ) -> tuple[ResponsesAPIResponse, float]:
        """Transform a Responses API raw response into a ResponsesAPIResponse
        and compute its cost.

        The Responses API has a different on-the-wire shape from chat
        completions (`output: [...]` instead of `choices: [...]`), so the
        chat-completions `transform_response` raises KeyError 'choices' on
        a Responses payload. Use the dedicated Responses-API transformer
        (`OpenAIResponsesAPIConfig.transform_response_api_response`) here.

        Returns (litellm_model_response, response_cost) — symmetric with the
        chat-completions branch which produces the same two values inline,
        and analogous to the image branches' `_calculate_image_*_cost` helpers
        (which return cost only because the image-response object is trivial
        to build inline; the Responses payload needs a real transformer).
        """
        responses_config: Final = OpenAIResponsesAPIConfig()
        litellm_model_response: Final = responses_config.transform_response_api_response(
            model=model,
            raw_response=httpx_response,
            logging_obj=logging_obj,
        )
        response_cost: Final = litellm.completion_cost(
            completion_response=litellm_model_response,
            model=model,
            custom_llm_provider=custom_llm_provider,
            call_type="responses",
            custom_pricing=router_model_id is not None,
            router_model_id=router_model_id,
        )
        return litellm_model_response, response_cost

    @staticmethod
    def openai_passthrough_handler(
        httpx_response: httpx.Response,
        response_body: dict,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: dict,
        background_response_settled_before: bool = False,
        **kwargs,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Handle OpenAI passthrough logging with cost tracking for chat completions,
        embeddings, image generation, image editing, and responses API.
        """
        is_chat_completions: Final = OpenAIPassthroughLoggingHandler.is_openai_chat_completions_route(url_route)
        is_embeddings: Final = OpenAIPassthroughLoggingHandler.is_openai_embeddings_route(url_route)
        is_image_generation: Final = OpenAIPassthroughLoggingHandler.is_openai_image_generation_route(url_route)
        is_image_editing: Final = OpenAIPassthroughLoggingHandler.is_openai_image_editing_route(url_route)
        responses_billing: Final = OpenAIPassthroughLoggingHandler.openai_responses_call_billing(
            httpx_response.request.method, url_route, response_body, background_response_settled_before
        )
        is_responses: Final = responses_billing != "unbilled"
        is_decisions: Final = (
            httpx_response.request.method == "POST"
            and OpenAIPassthroughLoggingHandler.is_openai_decisions_route(url_route)
        )

        if not (
            is_chat_completions
            or is_embeddings
            or is_image_generation
            or is_image_editing
            or is_responses
            or is_decisions
        ):
            OpenAIPassthroughLoggingHandler._label_unbilled_call(
                logging_obj,
                url_route,
                request_body=_STR_MAPPING.validate_python(request_body),
                response_body=_STR_MAPPING.validate_python(response_body),
            )
            return {
                "result": None,
                "kwargs": kwargs,
            }

        model: Final = request_body.get("model", response_body.get("model", ""))
        if not model:
            verbose_proxy_logger.warning("No model found in request or response for OpenAI passthrough cost tracking")
            base_handler = OpenAIPassthroughLoggingHandler()
            return base_handler.passthrough_chat_handler(
                httpx_response=httpx_response,
                response_body=response_body,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )

        try:
            response_cost = 0.0
            litellm_model_response: (
                ModelResponse
                | TextCompletionResponse
                | EmbeddingResponse
                | ImageResponse
                | ResponsesAPIResponse
                | OpenAIDecisionResponse
                | None
            ) = None
            handler_instance: Final = OpenAIPassthroughLoggingHandler()

            logged_provider: Final = _DECODED_JSON.validate_python(
                logging_obj.model_call_details.get("custom_llm_provider")
            )
            declared_provider: Final = _DECODED_JSON.validate_python(kwargs.get("custom_llm_provider", logged_provider))
            custom_llm_provider: Final = TypeAdapter(str).validate_python(declared_provider or "openai")
            router_model_id: Final = pricing_deployment_id(
                model if isinstance(model, str) else None, declared_provider, url_route
            )

            if is_chat_completions:
                # Handle chat completions with existing logic
                provider_config: Final = handler_instance.get_provider_config(model=model)
                # Preserve existing litellm_params to maintain metadata tags
                existing_litellm_params: Final = kwargs.get("litellm_params", {}) or {}
                litellm_model_response = provider_config.transform_response(
                    raw_response=httpx_response,
                    model_response=litellm.ModelResponse(),
                    model=model,
                    messages=request_body.get("messages", []),
                    logging_obj=logging_obj,
                    optional_params=request_body.get("optional_params", {}),
                    api_key="",
                    request_data=request_body,
                    encoding=getattr(litellm, "encoding", None),
                    json_mode=request_body.get("response_format", {}).get("type") == "json_object",
                    litellm_params=existing_litellm_params,
                )

                # Calculate cost using LiteLLM's cost calculator
                response_cost = litellm.completion_cost(
                    completion_response=litellm_model_response,
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    custom_pricing=router_model_id is not None,
                    router_model_id=router_model_id,
                )
            elif is_embeddings:
                litellm_model_response = convert_to_model_response_object(
                    response_object=response_body,
                    model_response_object=EmbeddingResponse(),
                    response_type="embedding",
                )
                response_cost = OpenAIPassthroughLoggingHandler._calculate_embeddings_cost(
                    litellm_model_response=litellm_model_response,
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    router_model_id=router_model_id,
                )
                set_hidden_param(litellm_model_response, "response_cost", response_cost)
            elif is_image_generation:
                # Handle image generation cost calculation
                response_cost = OpenAIPassthroughLoggingHandler._calculate_image_generation_cost(
                    model=model,
                    response_body=response_body,
                    request_body=request_body,
                    router_model_id=router_model_id,
                )
                logging_obj.call_type = PassthroughCallTypes.passthrough_image_generation.value
                litellm_model_response = OpenAIPassthroughLoggingHandler._build_image_response(
                    response_body=response_body,
                    model=model,
                )
                # Set the calculated cost in _hidden_params to prevent recalculation
                set_hidden_param(litellm_model_response, "response_cost", response_cost)
            elif is_image_editing:
                # Handle image editing cost calculation
                response_cost = OpenAIPassthroughLoggingHandler._calculate_image_editing_cost(
                    model=model,
                    response_body=response_body,
                    request_body=request_body,
                    router_model_id=router_model_id,
                )
                logging_obj.call_type = PassthroughCallTypes.passthrough_image_generation.value
                litellm_model_response = OpenAIPassthroughLoggingHandler._build_image_response(
                    response_body=response_body,
                    model=model,
                )
                # Set the calculated cost in _hidden_params to prevent recalculation
                set_hidden_param(litellm_model_response, "response_cost", response_cost)
            elif is_responses:
                # Responses-API cost tracking — see
                # `_build_responses_api_response_and_cost` for why this needs
                # a dedicated transformer (the chat-completions transform
                # crashes on the Responses payload shape).
                (
                    litellm_model_response,
                    response_cost,
                ) = OpenAIPassthroughLoggingHandler._build_responses_api_response_and_cost(
                    model=model,
                    httpx_response=httpx_response,
                    logging_obj=logging_obj,
                    custom_llm_provider=custom_llm_provider,
                    router_model_id=router_model_id,
                )
            elif is_decisions:
                litellm_model_response = OpenAIDecisionResponse.model_validate(response_body)  # rebind-ok: elif-chain
                response_cost = litellm.completion_cost(  # rebind-ok: elif-chain
                    completion_response=litellm_model_response,
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    call_type="decisions",
                    custom_pricing=router_model_id is not None,
                    router_model_id=router_model_id,
                )

            # Update kwargs with cost information
            kwargs["response_cost"] = response_cost
            kwargs["model"] = model
            kwargs["custom_llm_provider"] = custom_llm_provider

            # Extract user information for tracking
            passthrough_logging_payload: Final[PassthroughStandardLoggingPayload | None] = kwargs.get(
                "passthrough_logging_payload"
            )
            if passthrough_logging_payload:
                user: Final = handler_instance._get_user_from_metadata(
                    passthrough_logging_payload=passthrough_logging_payload,
                )
                if user:
                    kwargs["litellm_params"].setdefault("proxy_server_request", {}).setdefault("body", {})["user"] = (
                        user
                    )

            effective_kwargs: Final[dict[str, object]] = (
                {**kwargs, "call_type": PassthroughCallTypes.passthrough_image_generation.value}
                if (is_image_generation or is_image_editing)
                else kwargs
            )

            # Create standard logging object
            if litellm_model_response is not None:
                get_standard_logging_object_payload(
                    kwargs=effective_kwargs,
                    init_response_obj=litellm_model_response,
                    start_time=start_time,
                    end_time=end_time,
                    logging_obj=logging_obj,
                    status="success",
                )

            # Update logging object with cost information
            logging_obj.model_call_details["model"] = model
            logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
            logging_obj.model_call_details["response_cost"] = response_cost
            if is_image_generation or is_image_editing:
                image_call_type: Final = PassthroughCallTypes.passthrough_image_generation.value
                logging_obj.model_call_details["call_type"] = image_call_type  # rebind-ok: spend rows read it here
            logging_obj.model_call_details[SETTLES_BACKGROUND_RESPONSE_KWARG] = (  # rebind-ok: spend rows read it here
                BackgroundResponseSettlement.SETTLES if responses_billing == "background_settlement" else None
            )

            endpoint_type: Final = (
                "chat_completions"
                if is_chat_completions
                else "embeddings"
                if is_embeddings
                else "image_generation"
                if is_image_generation
                else "image_editing"
                if is_image_editing
                else "decisions"
                if is_decisions
                else "responses"
            )
            verbose_proxy_logger.debug(
                f"OpenAI passthrough cost tracking - Endpoint: {endpoint_type}, Model: {model}, Cost: ${response_cost:.6f}"
            )

            return {
                "result": litellm_model_response,
                "kwargs": effective_kwargs,
            }

        except Exception as e:
            verbose_proxy_logger.error("Error in OpenAI passthrough cost tracking: %s", e)
            if not is_chat_completions:
                unbilled_result: Final[PassThroughEndpointLoggingTypedDict] = {
                    "result": None,
                    "kwargs": kwargs,
                }
                return unbilled_result
            # Fall back to base handler without cost tracking
            base_handler = OpenAIPassthroughLoggingHandler()
            return base_handler.passthrough_chat_handler(
                httpx_response=httpx_response,
                response_body=response_body,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )

    def _build_complete_streaming_response(
        self,
        all_chunks: Sequence[str],
        litellm_logging_obj: LiteLLMLoggingObj,
        model: str,
        messages: Sequence[Mapping[str, object]] | None = None,
    ) -> ModelResponse | TextCompletionResponse | None:
        """
        Builds complete response from raw chunks for OpenAI streaming responses.

        - Converts str chunks to generic chunks
        - Converts generic chunks to litellm chunks (OpenAI format)
        - Builds complete response from litellm chunks
        """
        try:
            # OpenAI's response iterator to parse chunks
            from litellm.llms.openai.openai import OpenAIChatCompletionResponseIterator

            openai_iterator: Final = OpenAIChatCompletionResponseIterator(
                streaming_response=None,
                sync_stream=False,
            )

            all_openai_chunks: Final[list[ModelResponseStream]] = []
            for chunk_str in all_chunks:
                try:
                    # Parse the string chunk using the base iterator's string parser
                    from litellm.llms.base_llm.base_model_iterator import (
                        BaseModelResponseIterator,
                    )

                    # Convert string chunk to dict
                    stripped_json_chunk = BaseModelResponseIterator.string_to_dict_parser(str_line=chunk_str)

                    if stripped_json_chunk:
                        # Parse the chunk using OpenAI's chunk parser
                        transformed_chunk = openai_iterator.chunk_parser(chunk=stripped_json_chunk)
                        if transformed_chunk is not None:
                            all_openai_chunks.append(transformed_chunk)

                except (StopIteration, StopAsyncIteration, Exception) as e:
                    verbose_proxy_logger.debug("Error parsing streaming chunk: %s", e)
                    continue

            if not all_openai_chunks:
                verbose_proxy_logger.warning("No valid chunks found in streaming response")
                return None

            # Build complete response from chunks
            complete_streaming_response: Final = litellm.stream_chunk_builder(
                chunks=all_openai_chunks,
                messages=messages,
                count_prompt_tokens=lambda: count_relayed_prompt_tokens(model, messages),
            )

            return complete_streaming_response

        except Exception as e:
            verbose_proxy_logger.error("Error building complete streaming response: %s", e)
            return None

    @staticmethod
    def handle_logging_openai_collected_chunks(
        litellm_logging_obj: LiteLLMLoggingObj,
        passthrough_success_handler_obj: PassThroughEndpointLogging,
        url_route: str,
        request_body: dict[str, object],
        endpoint_type: EndpointType,
        start_time: datetime,
        all_chunks: list[str],
        end_time: datetime,
        background_response_settled_before: bool = False,
    ) -> PassThroughEndpointLoggingTypedDict:
        """
        Handle logging for collected OpenAI streaming chunks with cost tracking.
        """
        if OpenAIPassthroughLoggingHandler.is_openai_agents_route(url_route):
            return OpenAIPassthroughLoggingHandler._log_agents_stream(
                litellm_logging_obj, _STR_MAPPING.validate_python(request_body), all_chunks
            )
        try:
            is_responses: Final = OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route)
            parsed_terminal_response: Final = (
                OpenAIResponsesAPIConfig.parse_terminal_response_from_stream_chunks(all_chunks=all_chunks)
                if is_responses
                else None
            )
            terminal_response: Final = (
                parsed_terminal_response.model_copy(update={"usage": None})
                if background_response_settled_before and parsed_terminal_response is not None
                else parsed_terminal_response
            )
            requested_model: Final[object] = request_body.get("model")
            model: Final = (
                requested_model
                if isinstance(requested_model, str) and requested_model
                else (terminal_response.model if terminal_response is not None else None) or "gpt-4o"
            )

            # Build complete response from chunks using our streaming handler
            handler: Final = OpenAIPassthroughLoggingHandler()
            handler_instance: Final = handler
            complete_response: Final = (
                terminal_response
                if is_responses
                else handler._build_complete_streaming_response(
                    all_chunks=all_chunks,
                    litellm_logging_obj=litellm_logging_obj,
                    model=model,
                )
            )

            if complete_response is None:
                verbose_proxy_logger.warning("Failed to build complete response from OpenAI streaming chunks")
                return {
                    "result": None,
                    "kwargs": {},
                }

            declared_provider: Final = litellm_logging_obj.model_call_details.get("custom_llm_provider")
            custom_llm_provider: Final = declared_provider or "openai"
            router_model_id: Final = pricing_deployment_id(model, declared_provider, url_route)
            # Calculate cost using LiteLLM's cost calculator
            response_cost: Final = (
                0.0
                if background_response_settled_before
                else litellm.completion_cost(
                    completion_response=complete_response,
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    call_type="responses",
                    custom_pricing=router_model_id is not None,
                    router_model_id=router_model_id,
                )
                if is_responses
                else litellm.completion_cost(
                    completion_response=complete_response,
                    model=model,
                    custom_llm_provider=custom_llm_provider,
                    custom_pricing=router_model_id is not None,
                    router_model_id=router_model_id,
                )
            )
            if router_model_id is not None:
                set_hidden_param(complete_response, "response_cost", response_cost)

            settles_background_response: Final = (
                BackgroundResponseSettlement.SETTLES
                if not background_response_settled_before
                and terminal_response is not None
                and _settles_background_response(terminal_response)
                else None
            )

            # Preserve existing litellm_params to maintain metadata tags
            existing_litellm_params: Final = litellm_logging_obj.model_call_details.get("litellm_params", {}) or {}
            litellm_params: Final = existing_litellm_params.copy()

            # Prepare kwargs for logging
            stream: Final = litellm_logging_obj.model_call_details.get("stream")
            kwargs: Final = {
                "response_cost": response_cost,
                SETTLES_BACKGROUND_RESPONSE_KWARG: settles_background_response,
                "model": model,
                "custom_llm_provider": custom_llm_provider,
                "call_type": litellm_logging_obj.call_type,
                "messages": litellm_logging_obj.model_call_details.get("messages"),
                "litellm_params": litellm_params,
                "litellm_call_id": litellm_logging_obj.model_call_details.get("litellm_call_id"),
                "stream": stream,
            }

            # Extract user information for tracking
            passthrough_logging_payload: Final[PassthroughStandardLoggingPayload | None] = (
                litellm_logging_obj.model_call_details.get("passthrough_logging_payload")
            )
            if passthrough_logging_payload:
                user: Final = handler_instance._get_user_from_metadata(
                    passthrough_logging_payload=passthrough_logging_payload,
                )
                if user:
                    litellm_params.setdefault("proxy_server_request", {}).setdefault("body", {})["user"] = user

            # Attach the payload to kwargs so the success handler adopts it;
            # its later rebuild runs on a copy whose Responses usage was
            # coerced to chat shape and serializes as total_tokens only,
            # zeroing the prompt/completion split in spend logs.
            standard_logging_object: Final = get_standard_logging_object_payload(
                kwargs={**kwargs, "complete_streaming_response": complete_response} if stream is True else kwargs,
                init_response_obj=complete_response,
                start_time=start_time,
                end_time=end_time,
                logging_obj=litellm_logging_obj,
                status="success",
            )
            if standard_logging_object is not None:
                kwargs["standard_logging_object"] = standard_logging_object

            # Update logging object with cost information
            litellm_logging_obj.model_call_details["model"] = model
            litellm_logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
            litellm_logging_obj.model_call_details["response_cost"] = response_cost
            litellm_logging_obj.model_call_details[SETTLES_BACKGROUND_RESPONSE_KWARG] = (  # rebind-ok: spend row id
                settles_background_response
            )

            verbose_proxy_logger.debug(
                f"OpenAI streaming passthrough cost tracking - Model: {model}, Cost: ${response_cost:.6f}"
            )

            return {
                "result": complete_response,
                "kwargs": kwargs,
            }

        except Exception as e:
            verbose_proxy_logger.error("Error in OpenAI streaming passthrough cost tracking: %s", e)
            return {
                "result": None,
                "kwargs": {},
            }

    _handle_logging_openai_collected_chunks = handle_logging_openai_collected_chunks
