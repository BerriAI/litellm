import asyncio
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from httpx import URL
from pydantic import TypeAdapter

from litellm.constants import REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES
from litellm.exceptions import AuthenticationError
from litellm.litellm_core_utils.realtime_errors import realtime_error_event
from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming
from litellm.llms.custom_httpx.http_handler import realtime_ssl_for_url
from litellm.llms.dashscope.common_utils import DASHSCOPE_DEFAULT_ORIGIN
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from fastapi import WebSocket

    from litellm.litellm_core_utils.litellm_logging import Logging


_SERVER_EVENT: Final = TypeAdapter(Mapping[str, object])


def _realtime_url(model: str, api_base: str | None) -> str:
    base: Final = URL(api_base or get_secret_str("DASHSCOPE_API_BASE") or DASHSCOPE_DEFAULT_ORIGIN)
    if base.scheme not in ("http", "https", "ws", "wss") or not base.host:
        raise ValueError("DashScope Realtime requires an HTTP or WebSocket base URL with a host")
    return str(
        base.copy_with(
            scheme="wss" if base.scheme in ("https", "wss") else "ws",
            path="/api-ws/v1/realtime",
            params=(("model", model),),
            fragment=None,
        )
    )


def _realtime_key(model: str, api_key: str | None) -> str:
    key: Final = api_key or get_secret_str("DASHSCOPE_API_KEY")
    if not key:
        raise AuthenticationError(
            message="Set api_key or DASHSCOPE_API_KEY for DashScope Realtime",
            model=model,
            llm_provider="dashscope",
        )
    return key


async def dashscope_realtime(
    *,
    model: str,
    api_base: str | None,
    api_key: str | None,
    websocket: "WebSocket",
    logging_obj: "Logging",
    user_api_key_dict: object,
    litellm_metadata: Mapping[str, object],
    transcription_only: bool,
    guardrails_configured: bool,
) -> None:
    from websockets.asyncio.client import connect

    if transcription_only or guardrails_configured:
        message: Final = (
            "DashScope Realtime does not support transcription-only sessions"
            if transcription_only
            else "DashScope Realtime cannot enforce configured realtime guardrails"
        )
        await websocket.send_text(realtime_error_event(message, error_type="invalid_request_error"))
        await websocket.close(code=1008, reason=message)
        return

    url: Final = _realtime_url(model, api_base)
    key: Final = _realtime_key(model, api_key)
    logging_obj.pre_call(input=None, api_key=key, additional_args={"api_base": url})
    async with connect(
        url,
        additional_headers={"Authorization": f"Bearer {key}"},
        max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
        ssl=realtime_ssl_for_url(url),
    ) as backend:
        await RealTimeStreaming(
            websocket,
            backend,
            logging_obj,
            model=model,
            user_api_key_dict=user_api_key_dict,
            request_data={"litellm_metadata": litellm_metadata},
            backend_uses_beta_protocol=True,
        ).bidirectional_forward()


async def dashscope_realtime_health_check(
    *, model: str, api_base: str | None, api_key: str | None, first_event_wait_seconds: float
) -> bool:
    from websockets.asyncio.client import connect

    url: Final = _realtime_url(model, api_base)
    key: Final = _realtime_key(model, api_key)
    async with connect(
        url,
        additional_headers={"Authorization": f"Bearer {key}"},
        max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
        ssl=realtime_ssl_for_url(url),
    ) as backend:
        first_event: Final = _SERVER_EVENT.validate_json(
            await asyncio.wait_for(backend.recv(), first_event_wait_seconds)
        )
        if first_event.get("type") != "session.created":
            raise ValueError("DashScope Realtime did not return a session.created event")
        return True
