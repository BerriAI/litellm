"""Zoom AI Voice Agent on the `/v1/realtime` endpoint.

The Voice Agent follows the OpenAI Realtime event model, so this reuses the OpenAI handler and adapts the
connection and the session shape. This requires websockets and is only supported on the LiteLLM Proxy.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from litellm.constants import ZOOM_AI_VOICE_AGENT_URL
from litellm.llms.base_llm.realtime.transformation import RealtimeBackend
from litellm.types.realtime import RealtimeQueryParams

from ...openai.realtime.handler import OpenAIRealtime
from ..common_utils import zoom_ai_tracking_id
from .transformation import ZOOM_AI_VOICE_AGENT_SUBPROTOCOL, ZoomAIVoiceAgentBackend

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection
    from websockets.typing import Subprotocol


class ZoomAIRealtime(OpenAIRealtime):
    def _get_default_api_base(self) -> str:
        return ZOOM_AI_VOICE_AGENT_URL

    def _construct_url(self, api_base: str, query_params: RealtimeQueryParams, realtime_mode: str = "realtime") -> str:
        """`api_base` is the full Voice Agent URL. The model goes in the session, not the query string."""
        return api_base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)

    def _get_additional_headers(
        self, api_key: str, *, openai_beta_realtime: bool = False
    ) -> dict[str, str]:  # mutable-ok: matches the OpenAI handler's signature
        return {"Authorization": f"Bearer {api_key}", "x-zm-trackingid": zoom_ai_tracking_id()}

    def _get_subprotocols(self) -> "Sequence[Subprotocol]":
        from websockets.typing import Subprotocol

        return (Subprotocol(ZOOM_AI_VOICE_AGENT_SUBPROTOCOL),)

    def _wrap_backend(self, backend: "ClientConnection", model: str) -> RealtimeBackend:
        return ZoomAIVoiceAgentBackend(backend, model)
