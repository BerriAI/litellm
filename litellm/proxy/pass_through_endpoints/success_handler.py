import json
from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any, Final
from urllib.parse import urlparse

import httpx
from pydantic import TypeAdapter

from litellm.constants import AZURE_SPEECH_CUSTOM_LLM_PROVIDER
from litellm.litellm_core_utils.core_helpers import as_str_mapping, proxy_request_headers
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import billed_at_call_start
from litellm.proxy._types import PassThroughEndpointLoggingResultValues
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    PassthroughStandardLoggingPayload,
)
from litellm.types.utils import StandardPassThroughResponseObject

from .llm_provider_handlers.anthropic_passthrough_logging_handler import (
    AnthropicPassthroughLoggingHandler,
)
from .llm_provider_handlers.assembly_passthrough_logging_handler import (
    AssemblyAIPassthroughLoggingHandler,
)
from .llm_provider_handlers.cohere_passthrough_logging_handler import (
    CoherePassthroughLoggingHandler,
)
from .llm_provider_handlers.cursor_passthrough_logging_handler import (
    CursorPassthroughLoggingHandler,
)
from .llm_provider_handlers.deepgram_listen_passthrough_logging_handler import (
    DeepgramListenPassthroughLoggingHandler,
)
from .llm_provider_handlers.fal_ai_passthrough_logging_handler import (
    FalAIPassthroughLoggingHandler,
)
from .llm_provider_handlers.gemini_passthrough_logging_handler import (
    GeminiPassthroughLoggingHandler,
)
from .llm_provider_handlers.openai_agents_turn_billing import (
    AgentsTurnStart,
    DeferredAgentsRow,
    OpenAIAgentsTurnBiller,
    agents_turn_start_from_response,
    openai_agents_sessions_call,
    openai_agents_turn_biller,
)
from .llm_provider_handlers.tinyfish_passthrough_logging_handler import (
    TinyFishPassthroughLoggingHandler,
    is_tinyfish_agent_url,
)
from .llm_provider_handlers.transcribe_passthrough_logging_handler import (
    TRANSCRIBE_CUSTOM_LLM_PROVIDER,
    PassThroughLogDispatch,
    TranscribePassthroughLoggingHandler,
)
from .llm_provider_handlers.vertex_passthrough_logging_handler import (
    VertexPassthroughLoggingHandler,
)
from .upstream_usage_headers import has_upstream_reported_usage

cohere_passthrough_logging_handler: Final = CoherePassthroughLoggingHandler()
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])


def _safe_response_text(httpx_response: httpx.Response) -> str:
    """
    Streamed passthrough responses are relayed to the client without being read
    into memory, so accessing .text on them raises ResponseNotRead. Their body is
    intentionally uninspected; log an empty string instead of failing the row.
    """
    try:
        return httpx_response.text
    except httpx.ResponseNotRead:
        return ""


class PassThroughEndpointLogging:
    def __init__(
        self,
        transcribe_handler: TranscribePassthroughLoggingHandler | None = None,
        log_dispatch: PassThroughLogDispatch | None = None,
        agents_turn_biller: OpenAIAgentsTurnBiller | None = None,
    ):
        self.transcribe_passthrough_logging_handler: Final = (
            transcribe_handler if transcribe_handler is not None else TranscribePassthroughLoggingHandler()
        )
        self._injected_log_dispatch: Final = log_dispatch
        self._agents_turn_biller: Final = (
            agents_turn_biller if agents_turn_biller is not None else openai_agents_turn_biller
        )
        self.TRACKED_VERTEX_METHOD_ROUTES = (
            "generateContent",
            "streamGenerateContent",
            "predict",
            "rawPredict",
            "streamRawPredict",
            "search",
            "predictLongRunning",
            "embedContent",
            "batchEmbedContents",
        )
        self.TRACKED_VERTEX_RESOURCE_ROUTES = ("batchPredictionJobs",)

        # Anthropic
        self.TRACKED_ANTHROPIC_ROUTES = ["/messages", "/v1/messages/batches"]

        # Cohere
        self.TRACKED_COHERE_ROUTES = ["/v2/chat", "/v1/embed"]
        self.assemblyai_passthrough_logging_handler = AssemblyAIPassthroughLoggingHandler()

        # Langfuse
        self.TRACKED_LANGFUSE_ROUTES = ["/langfuse/"]

        # Gemini
        self.TRACKED_GEMINI_ROUTES = [
            "generateContent",
            "streamGenerateContent",
            "batchGenerateContent",
            "predictLongRunning",
        ]

        # Cursor Cloud Agents
        self.TRACKED_CURSOR_ROUTES = [
            "/v0/agents",
            "/v0/me",
            "/v0/models",
            "/v0/repositories",
        ]

        # Vertex AI Live API WebSocket
        self.TRACKED_VERTEX_AI_LIVE_ROUTES = ["/vertex_ai/live"]

    @property
    def _log_dispatch(self) -> PassThroughLogDispatch:
        return self._injected_log_dispatch if self._injected_log_dispatch is not None else self.handle_logging

    def defer_agents_turn_logging(
        self,
        turn_start: AgentsTurnStart,
        logging_obj: LiteLLMLoggingObj,
        standard_logging_response_object: PassThroughEndpointLoggingResultValues,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        kwargs: Mapping[str, object],
    ) -> None:
        logging_obj.set_priced_start(None)
        _ = self._agents_turn_biller.schedule(
            turn_start,
            DeferredAgentsRow(
                logging_obj=logging_obj,
                response_object=standard_logging_response_object,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                kwargs=kwargs,
                log=self._log_dispatch,
            ),
        )

    async def handle_logging(
        self,
        logging_obj: LiteLLMLoggingObj,
        standard_logging_response_object: StandardPassThroughResponseObject
        | PassThroughEndpointLoggingResultValues
        | dict,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        **kwargs,
    ) -> None:
        """Log pass-through success via the shared async dispatch path."""
        # Always reached from pass_through_async_success_handler, which runs in
        # an async context. call_type is "pass_through_endpoint" here, so the
        # passthrough guard in dispatch_success_handlers already forces the
        # async handler to run; pass prefer_async_handlers explicitly to match
        # the streaming sibling (_route_streaming_logging_to_handler) and keep
        # async-only loggers (e.g. the proxy spend logger) firing regardless of
        # how the call-type classification evolves.
        await logging_obj.dispatch_success_handlers(
            result=(json.dumps(result) if isinstance(result, dict) else standard_logging_response_object),
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
            prefer_async_handlers=True,
            **kwargs,
        )

    _handle_logging = handle_logging

    def normalize_llm_passthrough_logging_payload(
        self,
        httpx_response: httpx.Response,
        response_body: dict | list[dict[str, object]] | None,
        request_body: dict,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        custom_llm_provider: str | None = None,
        **kwargs,
    ):
        return_dict: Final = {
            "standard_logging_response_object": None,
            "kwargs": kwargs,
        }
        standard_logging_response_object: Any | None = None

        if self.is_gemini_route(url_route, custom_llm_provider):
            gemini_passthrough_logging_handler_result = GeminiPassthroughLoggingHandler.gemini_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = gemini_passthrough_logging_handler_result["result"]
            kwargs = gemini_passthrough_logging_handler_result["kwargs"]
        elif self.is_vertex_route(url_route):
            vertex_passthrough_logging_handler_result = VertexPassthroughLoggingHandler.vertex_passthrough_handler(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = vertex_passthrough_logging_handler_result["result"]
            kwargs = vertex_passthrough_logging_handler_result["kwargs"]
        elif self.is_anthropic_route(url_route):
            anthropic_passthrough_logging_handler_result: Final = (
                AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
                    httpx_response=httpx_response,
                    response_body=response_body if isinstance(response_body, dict) else {},
                    logging_obj=logging_obj,
                    url_route=url_route,
                    result=result,
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=cache_hit,
                    request_body=request_body,
                    **kwargs,
                )
            )

            standard_logging_response_object = anthropic_passthrough_logging_handler_result["result"]
            kwargs = anthropic_passthrough_logging_handler_result["kwargs"]
        elif self.is_cohere_route(url_route):
            cohere_passthrough_logging_handler_result = cohere_passthrough_logging_handler.cohere_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = cohere_passthrough_logging_handler_result["result"]
            kwargs = cohere_passthrough_logging_handler_result["kwargs"]
        elif self.is_openai_route(url_route) and self._is_supported_openai_endpoint(url_route):
            from .llm_provider_handlers.openai_passthrough_logging_handler import (
                OpenAIPassthroughLoggingHandler,
            )

            openai_passthrough_logging_handler_result = OpenAIPassthroughLoggingHandler.openai_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = openai_passthrough_logging_handler_result["result"]
            kwargs = openai_passthrough_logging_handler_result["kwargs"]

        elif self.is_cursor_route(url_route, custom_llm_provider):
            cursor_passthrough_logging_handler_result = CursorPassthroughLoggingHandler.cursor_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = cursor_passthrough_logging_handler_result["result"]
            kwargs = cursor_passthrough_logging_handler_result["kwargs"]
        elif self.is_comprehend_medical_route(custom_llm_provider):
            from .llm_provider_handlers.comprehend_medical_passthrough_logging_handler import (
                ComprehendMedicalPassthroughLoggingHandler,
            )

            comprehend_medical_handler_result: Final = (
                ComprehendMedicalPassthroughLoggingHandler.comprehend_medical_passthrough_handler(
                    httpx_response=httpx_response,
                    logging_obj=logging_obj,
                    url_route=url_route,
                    result=result,
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=cache_hit,
                    request_body=request_body,
                    **kwargs,
                )
            )
            standard_logging_response_object = comprehend_medical_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = comprehend_medical_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        elif self.is_tinyfish_route(url_route, custom_llm_provider):
            tinyfish_handler_result: Final = TinyFishPassthroughLoggingHandler.tinyfish_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else None,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = tinyfish_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = tinyfish_handler_result["kwargs"]  # rebind-ok: elif-chain contract

        elif self.is_azure_speech_route(custom_llm_provider):
            from .llm_provider_handlers.azure_speech_passthrough_logging_handler import (
                AzureSpeechPassthroughLoggingHandler,
            )

            azure_speech_handler_result: Final = AzureSpeechPassthroughLoggingHandler.azure_speech_passthrough_handler(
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
            standard_logging_response_object = azure_speech_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = azure_speech_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        elif self.is_transcribe_route(custom_llm_provider):
            transcribe_handler_result: Final = TranscribePassthroughLoggingHandler.transcribe_passthrough_handler(
                httpx_response=httpx_response,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                **kwargs,
            )
            standard_logging_response_object = transcribe_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = transcribe_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        elif (
            self.is_typesafe_route(custom_llm_provider)
            or custom_llm_provider in ("laya", "bespoke")
            or self.is_openrouter_decisions_route(url_route, custom_llm_provider)
        ):
            from .llm_provider_handlers.typesafe_passthrough_logging_handler import (
                TypeSafePassthroughLoggingHandler,
            )

            typesafe_handler_result: Final = TypeSafePassthroughLoggingHandler.typesafe_passthrough_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else MappingProxyType({}),
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                custom_llm_provider=custom_llm_provider or "",
                **kwargs,
            )
            standard_logging_response_object = typesafe_handler_result["result"]
            kwargs = typesafe_handler_result["kwargs"]

        elif self.is_vertex_ai_live_route(url_route):
            from .llm_provider_handlers.vertex_ai_live_passthrough_logging_handler import (
                VertexAILivePassthroughLoggingHandler,
            )

            vertex_ai_live_handler: Final = VertexAILivePassthroughLoggingHandler()

            # For WebSocket responses, response_body should be a list of messages
            websocket_messages: Final[list[dict[str, object]]] = (
                response_body if isinstance(response_body, list) else []
            )

            vertex_ai_live_handler_result: Final = vertex_ai_live_handler.vertex_ai_live_passthrough_handler(
                websocket_messages=websocket_messages,
                logging_obj=logging_obj,
                url_route=url_route,
                start_time=start_time,
                end_time=end_time,
                request_body=request_body,
                **kwargs,
            )

            standard_logging_response_object = vertex_ai_live_handler_result["result"]
            kwargs = vertex_ai_live_handler_result["kwargs"]
        elif DeepgramListenPassthroughLoggingHandler.is_deepgram_listen_route(url_route):
            deepgram_handler_result: Final = (
                DeepgramListenPassthroughLoggingHandler().deepgram_listen_passthrough_handler(
                    websocket_messages=tuple(
                        message
                        for message in (response_body if isinstance(response_body, list) else ())
                        if isinstance(message, dict)
                    ),
                    logging_obj=logging_obj,
                    upstream_url=str(httpx_response.request.url),
                    kwargs=kwargs,
                )
            )
            standard_logging_response_object = deepgram_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = deepgram_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        elif FalAIPassthroughLoggingHandler.is_fal_ai_route(url_route, custom_llm_provider):
            fal_ai_handler_result: Final = FalAIPassthroughLoggingHandler().fal_ai_passthrough_handler(
                response_body=response_body if isinstance(response_body, dict) else MappingProxyType({}),
                request_body=request_body,
                logging_obj=logging_obj,
                url_route=url_route,
                kwargs=kwargs,
            )
            standard_logging_response_object = fal_ai_handler_result["result"]  # rebind-ok: elif-chain
            kwargs = fal_ai_handler_result["kwargs"]  # rebind-ok: elif-chain contract
        return_dict["standard_logging_response_object"] = standard_logging_response_object

        return_dict["kwargs"] = kwargs
        return return_dict

    async def pass_through_async_success_handler(
        self,
        httpx_response: httpx.Response,
        response_body: dict | list[dict[str, object]] | None,
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        request_body: dict,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
        custom_llm_provider: str | None = None,
        **kwargs,
    ):
        standard_logging_response_object: PassThroughEndpointLoggingResultValues | None = None
        logging_obj.model_call_details["passthrough_logging_payload"] = passthrough_logging_payload
        if self.is_tinyfish_route(url_route, custom_llm_provider):
            # polls and cancels never write spend rows; run-async bills once from the background poller
            if not TinyFishPassthroughLoggingHandler.should_log_request(httpx_response.request.method, url_route):
                return
            if TinyFishPassthroughLoggingHandler.is_run_async_route(url_route):
                TinyFishPassthroughLoggingHandler.start_async_run_billing(
                    response_body=response_body if isinstance(response_body, dict) else None,
                    logging_obj=logging_obj,
                    result=result,
                    start_time=start_time,
                    cache_hit=cache_hit,
                    **kwargs,
                )
                return
        if self.is_assemblyai_route(url_route) and not self.is_azure_speech_route(custom_llm_provider):
            if AssemblyAIPassthroughLoggingHandler.should_log_request(httpx_response.request.method) is not True:
                return
            self.assemblyai_passthrough_logging_handler.assemblyai_passthrough_logging_handler(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else {},
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                **kwargs,
            )
            return
        elif self.is_langfuse_route(url_route):
            # Don't log langfuse pass-through requests
            return
        elif self.is_transcribe_route(custom_llm_provider) and TranscribePassthroughLoggingHandler.is_priced_job_start(
            httpx_response
        ):
            self.transcribe_passthrough_logging_handler.schedule_priced_job_logging(
                httpx_response=httpx_response,
                response_body=response_body if isinstance(response_body, dict) else None,
                logging_obj=logging_obj,
                url_route=url_route,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                request_body=request_body,
                log=self._log_dispatch,
                standard_pass_through_logging_payload=passthrough_logging_payload,
                **kwargs,
            )
            return
        else:
            priced_start: Final = (
                None if isinstance(response_body, list) and self.is_websocket_session_route(url_route) else start_time
            )
            logging_obj.set_priced_start(priced_start)
            with billed_at_call_start(priced_start):
                normalized_llm_passthrough_logging_payload: Final = self.normalize_llm_passthrough_logging_payload(
                    httpx_response=httpx_response,
                    response_body=response_body,
                    request_body=request_body,
                    logging_obj=logging_obj,
                    url_route=url_route,
                    result=result,
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=cache_hit,
                    custom_llm_provider=custom_llm_provider,
                    **kwargs,
                )
            standard_logging_response_object = normalized_llm_passthrough_logging_payload[
                "standard_logging_response_object"
            ]
            kwargs = normalized_llm_passthrough_logging_payload["kwargs"]
        if standard_logging_response_object is None:
            standard_logging_response_object = StandardPassThroughResponseObject(
                response=_safe_response_text(httpx_response)
            )

        kwargs = self._set_cost_per_request(
            logging_obj=logging_obj,
            passthrough_logging_payload=passthrough_logging_payload,
            kwargs=kwargs,
        )

        agents_call: Final = openai_agents_sessions_call(url_route, custom_llm_provider)
        agents_turn_start: Final = (
            None
            if agents_call is None
            else agents_turn_start_from_response(
                call=agents_call,
                httpx_response=httpx_response,
                request_body=_JSON_OBJECT.validate_python(request_body),
                request_headers=proxy_request_headers(
                    as_str_mapping(logging_obj.model_call_details.get("litellm_params"))
                ),
                response_body=_JSON_OBJECT.validate_python(response_body) if isinstance(response_body, dict) else None,
                start_time=start_time,
            )
        )
        if agents_turn_start is not None:
            self.defer_agents_turn_logging(
                turn_start=agents_turn_start,
                logging_obj=logging_obj,
                standard_logging_response_object=standard_logging_response_object,
                result=result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                kwargs={**kwargs, "standard_pass_through_logging_payload": passthrough_logging_payload},
            )
            return

        await self._log_dispatch(
            logging_obj=logging_obj,
            standard_logging_response_object=standard_logging_response_object,
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
            standard_pass_through_logging_payload=passthrough_logging_payload,
            **kwargs,
        )

    def is_vertex_route(self, url_route: str) -> bool:
        if any(f":{method}" in url_route for method in self.TRACKED_VERTEX_METHOD_ROUTES):
            return True
        if any(resource in url_route for resource in self.TRACKED_VERTEX_RESOURCE_ROUTES):
            return True
        return VertexPassthroughLoggingHandler.is_vertex_interactions_route(url_route)

    def is_anthropic_route(self, url_route: str):
        for route in self.TRACKED_ANTHROPIC_ROUTES:
            if route in url_route:
                return True
        return False

    def is_cohere_route(self, url_route: str) -> bool:
        for route in self.TRACKED_COHERE_ROUTES:
            if route not in url_route:
                continue
            if route == "/v1/embed" and "/v1/embeddings" in url_route:
                continue
            return True
        return False

    def is_assemblyai_route(self, url_route: str):
        parsed_url: Final = urlparse(url_route)
        if parsed_url.hostname == "api.assemblyai.com" or "/transcript" in parsed_url.path:
            return True
        return False

    def is_comprehend_medical_route(self, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == "comprehendmedical"

    def is_tinyfish_route(self, url_route: str, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == "tinyfish" or is_tinyfish_agent_url(url_route)

    def is_azure_speech_route(self, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == AZURE_SPEECH_CUSTOM_LLM_PROVIDER

    def is_transcribe_route(self, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == TRANSCRIBE_CUSTOM_LLM_PROVIDER

    def is_typesafe_route(self, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == "typesafe"

    def is_openrouter_decisions_route(self, url_route: str, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == "openrouter" and urlparse(url_route).path.endswith("/alpha/decisions")

    def is_langfuse_route(self, url_route: str):
        parsed_url: Final = urlparse(url_route)
        for route in self.TRACKED_LANGFUSE_ROUTES:
            if route in parsed_url.path:
                return True
        return False

    def is_vertex_ai_live_route(self, url_route: str):
        """Check if the URL route is a Vertex AI Live API WebSocket route."""
        if not url_route:
            return False
        for route in self.TRACKED_VERTEX_AI_LIVE_ROUTES:
            if route in url_route:
                return True
        return False

    def is_websocket_session_route(self, url_route: str) -> bool:
        return self.is_vertex_ai_live_route(
            url_route
        ) or DeepgramListenPassthroughLoggingHandler.is_deepgram_listen_route(url_route)

    def is_cursor_route(self, url_route: str, custom_llm_provider: str | None = None):
        """Check if the URL route is a Cursor Cloud Agents API route."""
        if custom_llm_provider == "cursor":
            return True
        parsed_url: Final = urlparse(url_route)
        if parsed_url.hostname and "api.cursor.com" in parsed_url.hostname:
            return True
        for route in self.TRACKED_CURSOR_ROUTES:
            if route in url_route:
                path = parsed_url.path if parsed_url.scheme else url_route
                if path.startswith("/v0/"):
                    return custom_llm_provider == "cursor"
        return False

    def is_openai_route(self, url_route: str):
        """Check if the URL route is an OpenAI API route.

        Uses the URL-aware helper so that non-OpenAI Azure Cognitive Services
        (Speech, Vision, Language, ...) sharing the `*.cognitiveservices.azure.com`
        / `*.openai.azure.com` domains are not misclassified as OpenAI routes.
        """
        if not url_route:
            return False
        from .llm_provider_handlers.openai_passthrough_logging_handler import (
            is_openai_compatible_url,
        )

        return is_openai_compatible_url(url_route)

    def is_gemini_route(self, url_route: str, custom_llm_provider: str | None = None):
        """Check if the URL route is a Gemini API route."""
        if custom_llm_provider != "gemini":
            return False
        if VertexPassthroughLoggingHandler.is_interactions_route(url_route):
            return True
        for route in self.TRACKED_GEMINI_ROUTES:
            if route in url_route:
                return True
        return False

    def _is_supported_openai_endpoint(self, url_route: str) -> bool:
        """Check if the OpenAI endpoint is supported by the passthrough logging handler.

        The Responses API route is included because
        `openai_passthrough_handler` has a dedicated `elif is_responses:`
        branch that knows how to extract usage + cost from the
        Responses-API on-the-wire shape. Without including it here, the
        outer dispatch filters Responses calls out before reaching the
        handler — the inner branch is then unreachable and Responses
        calls land in `LiteLLM_SpendLogs` with zero tokens / zero spend.
        """
        from .llm_provider_handlers.openai_passthrough_logging_handler import (
            OpenAIPassthroughLoggingHandler,
        )

        return (
            OpenAIPassthroughLoggingHandler.is_openai_chat_completions_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_embeddings_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_image_generation_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_image_editing_route(url_route)
            or OpenAIPassthroughLoggingHandler.is_openai_responses_route(url_route)
        )

    def _set_cost_per_request(
        self,
        logging_obj: LiteLLMLoggingObj,
        passthrough_logging_payload: PassthroughStandardLoggingPayload,
        kwargs: Mapping[str, object],
    ) -> Mapping[str, object]:
        """
        Helper function to set the cost per request in the logging object

        Only set the cost per request if it's set in the passthrough logging payload.
        If it's not set, don't set it in the logging object.

        An upstream that prices its own requests always wins: ``cost_per_request``
        is a flat per-request estimate for targets LiteLLM cannot price, and it
        defaults to 0.0 on every config-defined endpoint, so honoring it here
        would zero out the real cost the upstream reported. That holds even when
        the reported value was unusable, where the contract records 0 rather
        than billing an estimate the upstream just contradicted.
        """
        #########################################################
        # Check if cost per request is set
        #########################################################
        if has_upstream_reported_usage(logging_obj):
            return kwargs

        cost_per_request: Final = passthrough_logging_payload.get("cost_per_request")
        if cost_per_request is None:
            return kwargs
        logging_obj.model_call_details["response_cost"] = cost_per_request
        return {**kwargs, "response_cost": cost_per_request}
