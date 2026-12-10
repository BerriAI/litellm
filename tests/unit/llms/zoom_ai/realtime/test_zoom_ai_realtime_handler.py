from typing import Final

from litellm.constants import ZOOM_AI_VOICE_AGENT_URL
from litellm.llms.zoom_ai.common_utils import ZOOM_AI_TRACKING_ID_PREFIX
from litellm.llms.zoom_ai.realtime.handler import ZoomAIRealtime


def test_the_voice_agent_url_ignores_the_model_query() -> None:
    url: Final = ZoomAIRealtime().construct_url(ZOOM_AI_VOICE_AGENT_URL, {"model": "voice-agent"})

    assert url == "wss://api.zoom.us/v2/ws/aiservices/voice-agent/live"


def test_an_https_api_base_is_opened_as_a_websocket() -> None:
    url: Final = ZoomAIRealtime().construct_url("https://zoom.example.test/v2/ws/aiservices/voice-agent/live", {})

    assert url == "wss://zoom.example.test/v2/ws/aiservices/voice-agent/live"


def test_each_session_carries_the_key_and_a_community_tracking_id() -> None:
    headers: Final = ZoomAIRealtime()._get_additional_headers(  # pyright: ignore[reportPrivateUsage]  # the handler hook under test
        "<API_KEY>"
    )

    assert headers["Authorization"] == "Bearer <API_KEY>"
    assert headers["x-zm-trackingid"].startswith(ZOOM_AI_TRACKING_ID_PREFIX)


def test_the_documented_subprotocol_is_offered() -> None:
    subprotocols: Final = ZoomAIRealtime()._get_subprotocols()  # pyright: ignore[reportPrivateUsage]  # the handler hook under test

    assert subprotocols == ("voice-agent.zoom.v2",)
