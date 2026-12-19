import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.asyncio.server import ServerConnection, serve

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.realtime_api.main import realtime_health_check
from tests.integration._support.tls import server_context, write_self_signed_cert

MODEL: Final = "eleven_v4_turbo"
VOICE: Final = "dialogue-voice"


class DialogueClient:
    def __init__(self) -> None:
        self.scope: Final = {"headers": ()}
        self.requests: Final = asyncio.Queue[str]()
        self.events: Final = asyncio.Queue[str]()
        self.close_code: int | None = None

    async def receive_text(self) -> str:
        return await self.requests.get()

    async def send_text(self, data: str) -> None:
        self.events.put_nowait(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.close_code = code

    def append(self, text: str) -> None:
        item: Final = {"role": "user", "type": "message", "content": [{"type": "input_text", "text": text}]}
        self.requests.put_nowait(json.dumps({"type": "conversation.item.create", "item": item}))


async def test_router_streams_audio_before_flush_and_drains_a_second_turn_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cert, key = write_self_signed_cert(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.setattr("litellm.llms.custom_httpx.http_handler._shared_realtime_ssl_context", None)
    client: Final = DialogueClient()
    accepted: Final = asyncio.Event()
    costs: Final = asyncio.Queue[object]()

    class SpendLog(CustomLogger):
        async def async_log_success_event(
            self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            if kwargs.get("call_type") == "_arealtime":
                costs.put_nowait(kwargs.get("response_cost"))

    litellm.logging_callback_manager.add_litellm_async_success_callback(SpendLog())

    async def provider(socket: ServerConnection) -> None:
        assert socket.request is not None
        url: Final = urlsplit(socket.request.path)
        assert url.path == "/v1/text-to-dialogue/stream-input"
        assert parse_qs(url.query) == {"model_id": [MODEL], "output_format": ["pcm_24000"], "language_code": ["en"]}
        assert socket.request.headers["xi-api-key"] == "<API_KEY>"
        assert json.loads(await socket.recv()) == {"voices": [VOICE]}
        assert json.loads(await socket.recv()) == {"inputs": [{"text": "Hi ", "voice_id": VOICE}]}
        await socket.send('{"audio":"AQI="}')
        assert json.loads(await socket.recv()) == {"inputs": [{"text": "there.", "voice_id": VOICE}]}
        assert json.loads(await socket.recv()) == {"flush": True}
        await socket.send('{"audio":"AwQ="}')
        await socket.send('{"is_final_audio_for_turn":true}')
        assert json.loads(await socket.recv()) == {"inputs": [{"text": "Bye.", "voice_id": VOICE, "new_turn": True}]}
        assert json.loads(await socket.recv()) == {"close_socket": True}
        await socket.send('{"audio":"BQY="}')
        await socket.send('{"is_final":true}')
        accepted.set()

    async with serve(provider, "127.0.0.1", 0, ssl=server_context(cert, key)) as server:
        port: Final = server.sockets[0].getsockname()[1]
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "narrator",
                    "model_info": {"mode": "realtime"},
                    "litellm_params": {
                        "model": f"elevenlabs/{MODEL}",
                        "api_base": f"https://127.0.0.1:{port}",
                        "api_key": "<API_KEY>",
                        "language_code": "en",
                    },
                }
            ]
        )
        session: Final = asyncio.create_task(router._arealtime(model="narrator", websocket=client))
        try:
            created: Final = json.loads(await asyncio.wait_for(client.events.get(), 10))
            assert created["type"] == "session.created"
            client.requests.put_nowait(
                json.dumps({"type": "session.update", "session": {"audio": {"output": {"voice": VOICE}}}})
            )
            updated: Final = json.loads(await asyncio.wait_for(client.events.get(), 10))
            assert updated["type"] == "session.updated"
            assert updated["session"]["voice"] == VOICE
            client.append("Hi ")
            initial: Final = tuple([json.loads(await asyncio.wait_for(client.events.get(), 10)) for _ in range(4)])
            assert tuple(event["type"] for event in initial) == (
                "response.created",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_audio.delta",
            )
            first: Final = initial[-1]
            assert (first["type"], first["delta"]) == ("response.output_audio.delta", "AQI=")
            client.append("there.")
            client.requests.put_nowait('{"type":"response.create"}')
            for text, chunk in (("Hi there.", "AwQ="), ("Bye.", "BQY=")):
                turn: Final = tuple(
                    [
                        json.loads(await asyncio.wait_for(client.events.get(), 10))
                        for _ in (range(5) if text == "Hi there." else range(8))
                    ]
                )
                delta: Final = next(event for event in turn if event["type"] == "response.output_audio.delta")
                audio_done: Final = next(event for event in turn if event["type"] == "response.output_audio.done")
                done: Final = turn[-1]
                assert (delta["type"], delta["delta"]) == ("response.output_audio.delta", chunk)
                assert audio_done["type"] == "response.output_audio.done"
                assert tuple(event["type"] for event in turn[-4:]) == (
                    "response.output_audio.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.done",
                )
                assert delta["response_id"] == audio_done["response_id"] == done["response"]["id"]
                assert done["response"]["usage"]["input_characters"] == len(text)
                if text == "Hi there.":
                    assert delta["response_id"] == first["response_id"]
                    client.append("Bye.")
                    client.requests.put_nowait('{"type":"session.close"}')
                else:
                    assert delta["response_id"] != first["response_id"]
            await asyncio.wait_for(session, 10)
            assert accepted.is_set()
            assert client.close_code == 1000
            assert client.events.empty()
            await GLOBAL_LOGGING_WORKER.flush()
            rate: Final = litellm.get_model_info(f"elevenlabs/{MODEL}")["input_cost_per_character"]
            assert costs.get_nowait() == pytest.approx(len("Hi there.Bye.") * rate)
            assert costs.empty()
        finally:
            session.cancel()
            await asyncio.gather(session, return_exceptions=True)


async def test_realtime_health_check_registers_the_deployment_voice_without_sending_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cert, key = write_self_signed_cert(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    monkeypatch.setattr("litellm.llms.custom_httpx.http_handler._shared_realtime_ssl_context", None)

    async def provider(socket: ServerConnection) -> None:
        assert socket.request is not None
        assert urlsplit(socket.request.path).path == "/v1/text-to-dialogue/stream-input"
        assert socket.request.headers["xi-api-key"] == "<API_KEY>"
        assert json.loads(await socket.recv()) == {"voices": [VOICE]}
        assert json.loads(await socket.recv()) == {"close_socket": True}
        await socket.send('{"is_final":true}')

    async with serve(provider, "127.0.0.1", 0, ssl=server_context(cert, key)) as server:
        port: Final = server.sockets[0].getsockname()[1]
        assert await realtime_health_check(
            model=MODEL,
            custom_llm_provider="elevenlabs",
            api_key="<API_KEY>",
            api_base=f"https://127.0.0.1:{port}",
            model_params={"voice": VOICE},
        )
