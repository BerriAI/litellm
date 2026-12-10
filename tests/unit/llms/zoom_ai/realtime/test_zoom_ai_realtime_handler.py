import asyncio
import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import TypeAdapter
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request
from websockets.typing import Subprotocol

from litellm.llms.zoom_ai.common_utils import ZOOM_AI_TRACKING_ID_PREFIX
from litellm.llms.zoom_ai.realtime.handler import ZoomAIRealtime
from litellm.llms.zoom_ai.realtime.transformation import ZoomAIThinkProvider

_JSON: Final = TypeAdapter(object)
_ADDRESS: Final = TypeAdapter(tuple[str, int])


class _FakeVoiceAgent:
    def __init__(self) -> None:
        self.handshakes: list[Request] = []  # mutable-ok: records each handshake the server sees
        self.subprotocols: list[str | None] = []  # mutable-ok: records each negotiated subprotocol
        self.received: list[object] = []  # mutable-ok: records each event the server receives

    def record_handshake(self, connection: ServerConnection, request: Request) -> None:
        self.handshakes.append(request)

    async def handle(self, connection: ServerConnection) -> None:
        self.subprotocols.append(connection.subprotocol)
        await connection.send(
            json.dumps({"type": "session.created", "session": {"id": "sess_1", "think": {}, "speak": {"voice": "jenna"}}})
        )
        self.received.extend([_JSON.validate_json(await connection.recv()) for _ in range(2)])


@pytest.mark.asyncio
async def test_a_session_opens_the_v2_voice_agent_and_starts_it_with_the_deployment_llm() -> None:
    voice_agent: Final = _FakeVoiceAgent()
    client_sent: Final = asyncio.Event()
    client_received: Final[list[str]] = []  # mutable-ok: records what the proxy relays to the client

    async def receive_text() -> str:
        if client_sent.is_set():
            await asyncio.Event().wait()
        client_sent.set()
        return json.dumps({"type": "response.create"})

    client: Final = MagicMock(
        scope={"headers": []},
        receive_text=receive_text,
        send_text=AsyncMock(side_effect=client_received.append),
        close=AsyncMock(),
    )
    byol: Final = ZoomAIThinkProvider.model_validate(
        {"type": "openai", "model": "gpt-5.5", "api_key": "<BYOL_KEY>"}
    )

    async with serve(
        voice_agent.handle,
        "127.0.0.1",
        0,
        subprotocols=[Subprotocol("voice-agent.zoom.v1"), Subprotocol("voice-agent.zoom.v2")],
        process_request=voice_agent.record_handshake,
    ) as server:
        _, port = _ADDRESS.validate_python(next(iter(server.sockets)).getsockname())
        await asyncio.wait_for(
            ZoomAIRealtime(think_provider=byol).async_realtime(
                model="voice-agent",
                websocket=client,
                logging_obj=MagicMock(dispatch_success_handlers=AsyncMock(), dispatch_failure_handlers=AsyncMock()),
                api_base=f"http://127.0.0.1:{port}/v2/ws/aiservices/voice-agent/live",
                api_key="<ZOOM_KEY>",
            ),
            timeout=10,
        )

    assert voice_agent.handshakes[0].path == "/v2/ws/aiservices/voice-agent/live"
    assert voice_agent.handshakes[0].headers["Authorization"] == "Bearer <ZOOM_KEY>"
    assert voice_agent.handshakes[0].headers["x-zm-trackingid"].startswith(ZOOM_AI_TRACKING_ID_PREFIX)
    assert voice_agent.subprotocols == ["voice-agent.zoom.v2"]
    assert voice_agent.received == [
        {
            "type": "session.update",
            "session": {
                "think": {"provider": {"type": "openai", "model": "gpt-5.5", "headers": {"X-Api-Key": "<BYOL_KEY>"}}},
                "speak": {},
            },
        },
        {"type": "response.create"},
    ]
    assert _JSON.validate_json(client_received[0]) == {
        "type": "session.created",
        "session": {
            "type": "realtime",
            "object": "realtime.session",
            "id": "sess_1",
            "model": "voice-agent-byol",
            "output_modalities": ["audio"],
            "audio": {"output": {"voice": "jenna"}},
        },
    }
