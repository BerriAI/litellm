import asyncio
import hashlib
import json
from math import isclose
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import pytest
from integration._support.client import eventually, gateway_from_environment
from integration._support.process import graceful_stop_seconds, owned_proxy
from pydantic import JsonValue, TypeAdapter
from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import InvalidStatus

MODEL: Final = "soniox/stt-rt-v5"
AUDIO: Final = b"\x00\xfb\x00\xfc"
FINALIZE: Final = '{ "type": "finalize" }'
TRANSCRIPT: Final = '{ "tokens": [{"text": "hello", "is_final": true}], "total_audio_proc_ms": 2500 }'
FINISHED: Final = '{"finished":true,"total_audio_proc_ms":2500}'
PROVIDER_KEY: Final = "<Soniox API key>"
PEER_ADDRESS: Final = TypeAdapter(tuple[str, int])
JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
EXPECTED_SPEND: Final = 2.5 * 0.00003333
pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)


def _matches_spend(spend: JsonValue) -> bool:
    return isinstance(spend, (int, float)) and isclose(spend, EXPECTED_SPEND)


@pytest.mark.parametrize(
    ("end_of_stream", "terminal", "expected_status"),
    [
        pytest.param("", FINISHED, "success", id="empty_text"),
        pytest.param(b"", FINISHED, "success", id="empty_binary"),
        pytest.param(
            "",
            '{"error_code":503,"error_message":"Service unavailable","total_audio_proc_ms":2500}',
            "failure",
            id="provider_error_after_audio",
        ),
        pytest.param("", None, "failure", id="provider_closes_abnormally"),
    ],
)
async def test_soniox_relays_native_frames_and_charges_the_virtual_key(
    tmp_path: Path, end_of_stream: str | bytes, terminal: str | None, expected_status: str
) -> None:
    calls: Final = asyncio.Queue[
        tuple[str, str | None, str | None, str | bytes, str | bytes, str | bytes, str | bytes]
    ]()
    config: Final = {"model": "stt-rt-v5", "audio_format": "auto", "api_key": "<client value>"}

    async def soniox(upstream: ServerConnection) -> None:
        assert upstream.request is not None
        setup: Final = await upstream.recv()
        audio: Final = await upstream.recv()
        finalize: Final = await upstream.recv()
        await upstream.send(TRANSCRIPT)
        await upstream.send(AUDIO)
        empty: Final = await upstream.recv()
        calls.put_nowait(
            (
                upstream.request.path,
                upstream.request.headers.get("Authorization"),
                upstream.request.headers.get("api-key"),
                setup,
                audio,
                finalize,
                empty,
            )
        )
        if terminal is None:
            await upstream.close(code=1011, reason="Service unavailable")
        else:
            await upstream.send(terminal)

    async with serve(soniox, "127.0.0.1", 0) as peer:
        _, port = PEER_ADDRESS.validate_python(next(iter(peer.sockets)).getsockname())
        provider_env: Final = {
            "SONIOX_API_KEY": PROVIDER_KEY,
            "SONIOX_REALTIME_API_BASE": f"ws://127.0.0.1:{port}/transcribe-websocket",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }
        with (
            gateway_from_environment() as base,
            owned_proxy(base, tmp_path, provider_env) as proxy,
            proxy.scenario() as scenario,
        ):
            scenario.model(name=MODEL, model=MODEL)
            other: Final = scenario.model()
            restricted: Final = scenario.key(models=[other])
            key: Final = scenario.key(models=[MODEL], max_budget=0.00005, metadata={"tags": ["soniox-wire"]})
            endpoint: Final = f"ws://{urlsplit(str(proxy.client.base_url)).netloc}/soniox"
            headers: Final = {"Authorization": f"Bearer {key}"}

            with pytest.raises(InvalidStatus) as denied:
                async with connect(endpoint, additional_headers={"api-key": restricted}):
                    pytest.fail("A key without Soniox access upgraded the socket")
            assert denied.value.response.status_code == 403

            async with asyncio.timeout(15), connect(endpoint, additional_headers=headers) as client:
                await client.send(json.dumps(config))
                await client.send(AUDIO)
                await client.send(FINALIZE)
                assert await client.recv() == TRANSCRIPT
                assert await client.recv() == AUDIO
                await client.send(end_of_stream)
                if terminal is not None:
                    assert await client.recv() == terminal
                await client.wait_closed()
                assert client.close_code == (1011 if terminal is None else 1000)

            path, bearer, api_key, setup, audio, finalize, empty = calls.get_nowait()
            assert (path, bearer, api_key) == ("/transcribe-websocket", None, None)
            assert JSON_OBJECT.validate_json(setup) == {**config, "api_key": PROVIDER_KEY}
            assert (audio, finalize, empty) == (AUDIO, FINALIZE, end_of_stream)
            key_hash: Final = hashlib.sha256(key.encode()).hexdigest()
            (row,) = eventually(
                lambda: proxy.rows(
                    "SELECT model, custom_llm_provider, spend, request_tags, status "
                    'FROM "LiteLLM_SpendLogs" WHERE api_key = %s',
                    (key_hash,),
                ),
                bool,
                seconds=70,
            )
            assert (row["model"], row["custom_llm_provider"]) == (MODEL, "soniox")
            assert row["status"] == expected_status, row
            assert _matches_spend(row["spend"]), row
            tags: Final = row["request_tags"]
            assert isinstance(tags, list) and "soniox-wire" in tags
            eventually(
                lambda: proxy.rows('SELECT spend FROM "LiteLLM_VerificationToken" WHERE token = %s', (key_hash,)),
                lambda rows: bool(rows) and _matches_spend(rows[0]["spend"]),
                seconds=70,
            )
            with pytest.raises(InvalidStatus) as exhausted:
                async with connect(endpoint, additional_headers=headers):
                    pytest.fail("An over-budget key upgraded the socket")
            assert exhausted.value.response.status_code == 403
            assert calls.empty()
