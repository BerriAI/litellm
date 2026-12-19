"""Zoom AI Voice Agent on the `/v1/realtime` endpoint. This requires websockets and runs only on the LiteLLM Proxy."""

import asyncio
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Final

from litellm.constants import REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES, ZOOM_AI_VOICE_AGENT_URL
from litellm.litellm_core_utils.core_helpers import as_str_mapping, loads_json_object
from litellm.llms.base_llm.realtime.transformation import RealtimeBackend
from litellm.secret_managers.main import get_secret_str
from litellm.types.realtime import RealtimeQueryParams

from ...openai.realtime.handler import OpenAIRealtime
from ..common_utils import zoom_ai_tracking_id
from .transformation import (
    ZOOM_AI_VOICE_AGENT_SUBPROTOCOL,
    ZoomAIThinkProvider,
    ZoomAIVoiceAgentBackend,
    zoom_refuses_session,
)

_TEXT_ONLY_SESSION_UPDATE: Final = '{"type": "session.update", "session": {"output_modalities": ["text"]}}'

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection
    from websockets.typing import Subprotocol


class ZoomAIRealtime(OpenAIRealtime):
    """One per session, since each deployment can bring its own LLM"""

    _PROVIDER_NAME: ClassVar[str] = "Zoom AI"

    def __init__(self, think_provider: ZoomAIThinkProvider | None = None) -> None:
        super().__init__()
        self._think_provider: Final = think_provider

    def _get_default_api_base(self) -> str:
        return ZOOM_AI_VOICE_AGENT_URL

    def _construct_url(self, api_base: str, query_params: RealtimeQueryParams, realtime_mode: str = "realtime") -> str:
        return api_base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)

    def _get_additional_headers(
        self, api_key: str, *, openai_beta_realtime: bool = False
    ) -> dict[str, str]:  # mutable-ok: matches the OpenAI handler's signature
        return {"Authorization": f"Bearer {api_key}", "x-zm-trackingid": zoom_ai_tracking_id()}

    def _subprotocols(self) -> "Sequence[Subprotocol]":
        from websockets.typing import Subprotocol

        return (Subprotocol(ZOOM_AI_VOICE_AGENT_SUBPROTOCOL),)

    def _wrap_backend(self, backend: "ClientConnection", *, drop_params: bool) -> RealtimeBackend:
        return ZoomAIVoiceAgentBackend(backend, think_provider=self._think_provider, drop_params=drop_params)

    def _forwards_response_instructions(self, *, drop_params: bool) -> bool:
        return not drop_params

    def _forwards_prompt_variables(self) -> bool:
        return False

    def _session_update_refusal(self, *, drop_params: bool) -> Callable[[Mapping[str, object]], bool]:
        return functools.partial(zoom_refuses_session, drop_params=drop_params)

    async def health_check(
        self, api_base: str | None, api_key: str | None, *, session_reply_wait_seconds: float
    ) -> bool:
        import websockets

        url: Final = self._construct_url(api_base or self._get_default_api_base(), {})
        async with websockets.connect(
            url,
            additional_headers=self._get_additional_headers(api_key or get_secret_str("ZOOM_AI_API_KEY") or ""),
            max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
            ssl=self._get_ssl_config(url),
            subprotocols=self._subprotocols(),
        ) as zoom:
            if self._think_provider is None:
                return True
            return await _zoom_accepts_think_provider(
                self._wrap_backend(zoom, drop_params=False), session_reply_wait_seconds
            )


def _refusal_reason(error_event: Mapping[str, object]) -> object:
    return (as_str_mapping(error_event.get("error")) or {}).get("message") or "Zoom gave no reason"


async def _zoom_accepts_think_provider(zoom: RealtimeBackend, reply_wait_seconds: float) -> bool:
    await zoom.send(_TEXT_ONLY_SESSION_UPDATE)
    try:
        return await asyncio.wait_for(_zoom_answer_to_session_update(zoom), reply_wait_seconds)
    except asyncio.TimeoutError:
        raise ValueError(f"Zoom did not answer the deployment's byol_* LLM within {reply_wait_seconds}s") from None


async def _zoom_answer_to_session_update(zoom: RealtimeBackend) -> bool:
    while True:
        match as_str_mapping(loads_json_object(await zoom.recv())) or {}:
            case {"type": "session.updated"}:
                return True
            case {"type": "error"} as error_event:
                raise ValueError(f"Zoom refused the deployment's byol_* LLM: {_refusal_reason(error_event)}")
            case _:
                continue
