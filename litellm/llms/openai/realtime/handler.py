"""
This file contains the calling OpenAI's `/v1/realtime` endpoint.

This requires websockets, and is currently only supported on LiteLLM Proxy.
"""

import asyncio
import ssl
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from pydantic import TypeAdapter

from litellm._logging import redact_string, verbose_logger
from litellm.constants import REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES
from litellm.exceptions import AuthenticationError
from litellm.responses.streaming_iterator import map_stream_error_to_exception
from litellm.types.realtime import RealtimeQueryParams

from ....litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from ....litellm_core_utils.realtime_errors import close_after_upstream_handshake_refusal
from ....litellm_core_utils.realtime_streaming import (
    RealtimeEventNormalizer,
    RealTimeStreaming,
    RealtimeUsageMeter,
    client_sent_openai_beta_realtime_header,
)
from ....llms.base_llm.realtime.transformation import RealtimeBackend
from ....llms.custom_httpx.http_handler import get_shared_realtime_ssl_context
from ..common_utils import is_openai_backed_api_base
from ..openai import OpenAIChatCompletion

if TYPE_CHECKING:
    from fastapi import WebSocket
    from openai.types.realtime import RealtimeError
    from websockets.asyncio.client import ClientConnection
    from websockets.typing import Subprotocol

_SERVER_EVENT_FIELDS: Final = TypeAdapter(Mapping[str, object])
_CREDENTIALS_ACCEPTED_FOR_A_NON_REALTIME_MODEL: Final = "invalid_model"
_CREDENTIALS_REJECTED: Final = "invalid_api_key"


def first_event_error(first_event: str | bytes) -> "RealtimeError | None":
    event: Final = _SERVER_EVENT_FIELDS.validate_json(first_event)
    if event.get("type") != "error":
        return None
    from openai.types.realtime import RealtimeErrorEvent

    return RealtimeErrorEvent.model_validate(event).error


def _confirm_first_event(
    first_event: str | bytes, model: str, sent_credentials: bool, model_listed_outside_realtime: bool
) -> Literal[True]:
    error: Final = first_event_error(first_event)
    if error is None or (
        error.code == _CREDENTIALS_ACCEPTED_FOR_A_NON_REALTIME_MODEL and not model_listed_outside_realtime
    ):
        return True
    if error.code == _CREDENTIALS_REJECTED or not sent_credentials:
        raise AuthenticationError(message=error.message, llm_provider="openai", model=model)
    raise map_stream_error_to_exception(error, model=model, custom_llm_provider="openai")


async def confirm_session_started(
    connection: "ClientConnection", model: str, sent_credentials: bool, model_listed_outside_realtime: bool
) -> Literal[True]:
    return _confirm_first_event(await connection.recv(), model, sent_credentials, model_listed_outside_realtime)


async def confirm_gateway_session_started(
    connection: "ClientConnection",
    model: str,
    sent_credentials: bool,
    model_listed_outside_realtime: bool,
    first_event_wait_seconds: float,
) -> Literal[True]:
    try:
        first_event: Final = await asyncio.wait_for(connection.recv(), first_event_wait_seconds)
    except asyncio.TimeoutError:
        return True
    return _confirm_first_event(first_event, model, sent_credentials, model_listed_outside_realtime)


class OpenAIRealtime(OpenAIChatCompletion):
    """
    Base handler for OpenAI-compatible realtime WebSocket connections.

    Subclasses can override template methods to customize:
    - _get_default_api_base(): Default API base URL
    - _get_additional_headers(): Extra headers beyond Authorization
    - _get_ssl_config(): SSL configuration for WebSocket connection
    """

    _PROVIDER_NAME: ClassVar[str] = "OpenAI"

    def _get_default_api_base(self) -> str:
        """
        Get the default API base URL for this provider.
        Override this in subclasses to set provider-specific defaults.
        """
        return "https://api.openai.com/"

    def _get_additional_headers(
        self,
        api_key: str,
        *,
        openai_beta_realtime: bool = False,
    ) -> dict[str, str]:
        """
        Headers for the upstream OpenAI Realtime WebSocket.

        When the client sent ``OpenAI-Beta: realtime=v1`` on the proxy WebSocket,
        ``openai_beta_realtime`` is True and the same header is forwarded upstream
        so the legacy beta API is used. GA clients omit that header on the client
        connection and must send GA-shaped ``session.update`` payloads.
        """
        headers: Final[dict[str, str]] = {"Authorization": f"Bearer {api_key}"}
        if openai_beta_realtime:
            headers["OpenAI-Beta"] = "realtime=v1"
        return headers

    def _get_ssl_config(self, url: str) -> bool | str | ssl.SSLContext | None:
        """
        Get SSL configuration for WebSocket connection.
        Override this in subclasses to customize SSL behavior.

        Args:
            url: WebSocket URL (ws:// or wss://)

        Returns:
            SSL configuration (None, True, or SSLContext)
        """
        if url.startswith("ws://"):
            return None

        # Use the shared SSL context which respects custom CA certs and SSL settings
        ssl_config: Final = get_shared_realtime_ssl_context()

        # If ssl_config is False (ssl_verify=False), websockets library needs True instead
        # to establish connection without verification (False would fail)
        if ssl_config is False:
            return True

        return ssl_config

    def _construct_url(self, api_base: str, query_params: RealtimeQueryParams, realtime_mode: str = "realtime") -> str:
        """
        Construct the backend websocket URL with the client's query parameters.

        `model` is left out for `intent=transcription` on OpenAI's own hosts: OpenAI
        reads `?model=` as selecting a conversation session and rejects transcription
        sessions with `invalid_model`. The transcription model is applied to the session
        instead (see `force_transcription_model`), mirroring the Azure GA handler. Any
        other `api_base` keeps `model`, since an OpenAI-compatible gateway may route on it.
        """
        from httpx import URL

        drops_model: Final = query_params.get("intent") == "transcription" and is_openai_backed_api_base(api_base)
        api_base = api_base.replace("https://", "wss://")
        api_base = api_base.replace("http://", "ws://")
        url = URL(api_base)
        # Set the correct path
        path: Final = "/v1/realtime/translations" if realtime_mode == "translation" else "/v1/realtime"
        url = url.copy_with(path=path)
        upstream_params: Final = tuple(
            (key, value) for key, value in query_params.items() if not (drops_model and key == "model")
        )
        if upstream_params:
            url = url.copy_with(params=upstream_params)
        return str(url)

    def construct_url(
        self,
        api_base: str,
        query_params: RealtimeQueryParams,
    ) -> str:
        return self._construct_url(api_base, query_params)

    def _make_event_normalizer(self) -> RealtimeEventNormalizer | None:
        """Return a per-session GA event normalizer, or None for passthrough.

        Subclasses (e.g. XAIRealtime) override this to supply a provider-specific
        normalizer instance.
        """
        return None

    def _make_usage_meter(self) -> RealtimeUsageMeter | None:
        """Return a per-session usage meter, or None when billing needs no metering."""
        return None

    def _subprotocols(self) -> "Sequence[Subprotocol] | None":
        return None

    def _wrap_backend(self, backend: "ClientConnection", *, drop_params: bool) -> "RealtimeBackend | ClientConnection":
        return backend

    def _forwards_response_instructions(self, *, drop_params: bool) -> bool:
        return True

    def _forwards_prompt_variables(self) -> bool:
        return True

    def _session_update_refusal(self, *, drop_params: bool) -> Callable[[Mapping[str, object]], bool] | None:
        return None

    async def async_realtime(
        self,
        model: str,
        websocket: "WebSocket",
        logging_obj: LiteLLMLogging,
        api_base: str | None = None,
        api_key: str | None = None,
        client: object | None = None,
        timeout: float | None = None,
        query_params: RealtimeQueryParams | None = None,
        user_api_key_dict: object | None = None,
        litellm_metadata: Mapping[str, object] | None = None,
        realtime_mode: str = "realtime",
        drop_params: bool = False,
        extra_headers: Mapping[str, str] | None = None,
        **kwargs: object,
    ):
        import websockets

        if api_base is None:
            api_base = self._get_default_api_base()
        if api_key is None:
            raise ValueError(f"api_key is required for {self._PROVIDER_NAME} realtime calls")

        # Use all query params if provided, else fallback to just model
        if query_params is None:
            query_params = {"model": model}
        url: Final = self._construct_url(api_base, query_params, realtime_mode=realtime_mode)

        try:
            # Get provider-specific SSL configuration
            ssl_config: Final = self._get_ssl_config(url)

            openai_beta_realtime: Final = realtime_mode != "translation" and client_sent_openai_beta_realtime_header(
                websocket
            )
            if not openai_beta_realtime:
                verbose_logger.debug(
                    "OpenAI Realtime: connecting with GA protocol (no OpenAI-Beta header). "
                    "If your client expects beta event names, add 'OpenAI-Beta: realtime=v1' "
                    "to the WebSocket headers sent to the LiteLLM proxy."
                )
            headers: Final = {
                **(extra_headers or {}),
                **self._get_additional_headers(api_key, openai_beta_realtime=openai_beta_realtime),
            }

            # Log a masked request preview consistent with other endpoints.
            logging_obj.pre_call(
                input=None,
                api_key=api_key,
                additional_args={
                    "api_base": url,
                    "headers": headers,
                    "complete_input_dict": {"query_params": query_params},
                },
            )
            async with websockets.connect(
                url,
                additional_headers=headers,
                max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
                ssl=ssl_config,
                subprotocols=self._subprotocols(),
            ) as backend_ws:
                realtime_streaming: Final = RealTimeStreaming(
                    websocket,
                    self._wrap_backend(backend_ws, drop_params=drop_params),
                    logging_obj,
                    model=model,
                    user_api_key_dict=user_api_key_dict,
                    request_data={"litellm_metadata": litellm_metadata or {}},
                    force_transcription_model=(
                        model if (query_params or {}).get("intent") == "transcription" else None
                    ),
                    event_normalizer=self._make_event_normalizer(),
                    usage_meter=self._make_usage_meter(),
                    translation_session=realtime_mode == "translation",
                    drop_params=drop_params,
                    listens_only=bool((query_params or {}).get("call_id")),
                    forwards_response_instructions=self._forwards_response_instructions(drop_params=drop_params),
                    forwards_prompt_variables=self._forwards_prompt_variables(),
                    refuses_session_update=self._session_update_refusal(drop_params=drop_params),
                )
                await realtime_streaming.bidirectional_forward()

        except websockets.exceptions.InvalidStatus as e:
            await close_after_upstream_handshake_refusal(websocket, e.response.status_code)
        except Exception as e:
            try:
                await websocket.close(code=1011, reason=redact_string(f"Internal server error: {e}"))
            except RuntimeError as close_error:
                if "already completed" in str(close_error) or "websocket.close" in str(close_error):
                    # The WebSocket is already closed or the response is completed, so we can ignore this error
                    pass
                else:
                    # If it's a different RuntimeError, we might want to log it or handle it differently
                    raise Exception(f"Unexpected error while closing WebSocket: {close_error}")
