import asyncio
import json
from collections.abc import Mapping
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.http11 import Request
from websockets.typing import Subprotocol

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.realtime_guardrails import guardrail_voice_prompt_events
from litellm.llms.openai.realtime.handler import OpenAIRealtime
from litellm.llms.zoom_ai.common_utils import ZOOM_AI_TRACKING_ID_PREFIX
from litellm.llms.zoom_ai.realtime.handler import ZoomAIRealtime
from litellm.realtime_api.main import realtime_health_check
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs

_JSON: Final = TypeAdapter(object)
_EVENT: Final = TypeAdapter(Mapping[str, object])
_ADDRESS: Final = TypeAdapter(tuple[str, int])


class _FakeVoiceAgent:
    def __init__(self, session_update_reply: Mapping[str, object] | None = None) -> None:
        self.handshakes: list[Request] = []  # mutable-ok: records each handshake the server sees
        self.subprotocols: list[str | None] = []  # mutable-ok: records each negotiated subprotocol
        self.received: list[object] = []  # mutable-ok: records each event the server receives
        self._session_update_reply: Final = session_update_reply

    def record_handshake(self, connection: ServerConnection, request: Request) -> None:
        self.handshakes.append(request)

    async def handle(self, connection: ServerConnection) -> None:
        self.subprotocols.append(connection.subprotocol)
        await connection.send(
            json.dumps(
                {"type": "session.created", "session": {"id": "sess_1", "think": {}, "speak": {"voice": "jenna"}}}
            )
        )
        async for message in connection:
            self.received.append(_JSON.validate_json(message))
            if self._session_update_reply is not None:
                await connection.send(json.dumps(self._session_update_reply))
            if len(self.received) == 2:
                return

    def serve(self) -> "serve":
        return serve(
            self.handle,
            "127.0.0.1",
            0,
            subprotocols=[Subprotocol("voice-agent.zoom.v1"), Subprotocol("voice-agent.zoom.v2")],
            process_request=self.record_handshake,
        )


def _voice_agent_url(server: Server) -> str:
    _, port = _ADDRESS.validate_python(next(iter(server.sockets)).getsockname())
    return f"http://127.0.0.1:{port}/v2/ws/aiservices/voice-agent/live"


@pytest.mark.asyncio
async def test_a_session_opens_the_v2_voice_agent_and_starts_it_with_the_deployment_llm() -> None:
    voice_agent: Final = _FakeVoiceAgent(session_update_reply={"type": "session.updated", "session": {"id": "sess_1"}})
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
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom-byol",
                    "litellm_params": {
                        "model": "zoom_ai/voice-agent-byol",
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                        "byol_provider": "openai",
                        "byol_model": "gpt-5.5",
                        "byol_api_key": "<BYOL_KEY>",
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="zoom-byol", websocket=client), timeout=10)

    assert voice_agent.handshakes[0].path == "/v2/ws/aiservices/voice-agent/live"
    assert voice_agent.handshakes[0].headers["Authorization"] == "Bearer <ZOOM_KEY>"
    assert voice_agent.handshakes[0].headers["x-zm-trackingid"].startswith(ZOOM_AI_TRACKING_ID_PREFIX)
    assert voice_agent.subprotocols == ["voice-agent.zoom.v2"]
    assert voice_agent.received == [
        {
            "type": "session.update",
            "session": {
                "listen": {"format": {"type": "pcm16", "rate": 24000}},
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
            "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "jenna"}},
        },
    }


@pytest.mark.asyncio
async def test_a_beta_client_gets_an_invalid_request_error_and_close_1008_before_a_zoom_session_opens() -> None:
    voice_agent: Final = _FakeVoiceAgent()
    client: Final = MagicMock(
        scope={"headers": [(b"openai-beta", b"realtime=v1")]},
        receive_text=AsyncMock(return_value=json.dumps({"type": "response.create"})),
        send_text=AsyncMock(),
        close=AsyncMock(),
    )
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom",
                    "litellm_params": {
                        "model": "zoom_ai/voice-agent",
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="zoom", websocket=client), timeout=10)

    assert _JSON.validate_json(client.send_text.await_args.args[0]) == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "Zoom AI Voice Agent supports only the GA realtime protocol. Connect without the OpenAI-Beta header",
        },
    }
    assert client.close.await_args.kwargs["code"] == 1008
    assert voice_agent.handshakes == []


@pytest.mark.asyncio
async def test_a_transcription_intent_gets_an_invalid_request_error_and_close_1008_before_a_zoom_session_opens() -> (
    None
):
    voice_agent: Final = _FakeVoiceAgent()
    client: Final = MagicMock(
        scope={"headers": []},
        receive_text=AsyncMock(return_value=json.dumps({"type": "response.create"})),
        send_text=AsyncMock(),
        close=AsyncMock(),
    )
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom",
                    "litellm_params": {
                        "model": "zoom_ai/voice-agent",
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                    },
                }
            ]
        )
        await asyncio.wait_for(
            router._arealtime(model="zoom", websocket=client, query_params={"intent": "transcription"}), timeout=10
        )

    assert _JSON.validate_json(client.send_text.await_args.args[0]) == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "Zoom AI Voice Agent does not support intent=transcription. Connect without the intent query parameter",
        },
    }
    assert client.close.await_args.kwargs["code"] == 1008
    assert voice_agent.handshakes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["whisper", "zoom-scribe-en", "Voice-Agent-BYOL", "zoom_ai/voice-agent-byol"])
async def test_a_zoom_model_other_than_voice_agent_gets_an_invalid_request_error_before_a_zoom_session_opens(
    model: str,
) -> None:
    voice_agent: Final = _FakeVoiceAgent()
    client: Final = MagicMock(
        scope={"headers": []},
        receive_text=AsyncMock(side_effect=asyncio.Event().wait),
        send_text=AsyncMock(),
        close=AsyncMock(),
    )
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom",
                    "litellm_params": {
                        "model": f"zoom_ai/{model}",
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="zoom", websocket=client), timeout=10)

    assert _JSON.validate_json(client.send_text.await_args.args[0]) == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": f"zoom_ai/{model} does not support /v1/realtime."
            " Use zoom_ai/voice-agent or zoom_ai/voice-agent-byol",
        },
    }
    assert client.close.await_args.kwargs["code"] == 1008
    assert voice_agent.handshakes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["whisper", "voice-agent-v2", "Voice-Agent", "zoom_ai/voice-agent"])
async def test_the_health_check_refuses_a_zoom_model_other_than_voice_agent_without_opening_zoom(model: str) -> None:
    voice_agent: Final = _FakeVoiceAgent()

    async with voice_agent.serve() as server:
        with pytest.raises(ValueError, match=rf"zoom_ai/{model} does not support /v1/realtime"):
            await realtime_health_check(
                model=model, custom_llm_provider="zoom_ai", api_key="<ZOOM_KEY>", api_base=_voice_agent_url(server)
            )

    assert voice_agent.handshakes == []


_REALTIME_PREVIEW_ENTRY: Final = {
    "zoom_ai/voice-agent-preview": {
        "litellm_provider": "zoom_ai",
        "mode": "realtime",
        "supported_endpoints": ["/v1/realtime"],
    }
}


async def _session_through_a_router(zoom_model: str) -> _FakeVoiceAgent:
    voice_agent: Final = _FakeVoiceAgent(session_update_reply={"type": "session.updated", "session": {"id": "sess_1"}})
    client_sent: Final = asyncio.Event()

    async def receive_text() -> str:
        if client_sent.is_set():
            await asyncio.Event().wait()
        client_sent.set()
        return json.dumps({"type": "response.create"})

    client: Final = MagicMock(
        scope={"headers": []}, receive_text=receive_text, send_text=AsyncMock(), close=AsyncMock()
    )
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom",
                    "litellm_params": {
                        "model": zoom_model,
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="zoom", websocket=client), timeout=10)
    return voice_agent


@pytest.mark.asyncio
async def test_a_session_opens_the_voice_agent_for_a_zoom_model_the_cost_map_lists_on_v1_realtime() -> None:
    litellm.register_model(_REALTIME_PREVIEW_ENTRY)

    voice_agent: Final = await _session_through_a_router("zoom_ai/voice-agent-preview")

    assert voice_agent.handshakes[0].path == "/v2/ws/aiservices/voice-agent/live"
    assert voice_agent.received[1] == {"type": "response.create"}


@pytest.mark.asyncio
async def test_a_session_opens_voice_agent_through_a_router_whose_cost_map_has_no_zoom_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(litellm.model_cost, "zoom_ai/voice-agent")
    litellm.get_model_info.cache_clear()

    voice_agent: Final = await _session_through_a_router("zoom_ai/voice-agent")

    assert voice_agent.handshakes[0].path == "/v2/ws/aiservices/voice-agent/live"
    assert voice_agent.received[1] == {"type": "response.create"}


@pytest.mark.asyncio
async def test_a_session_opens_voice_agent_through_a_router_whose_cost_map_keys_it_without_the_zoom_ai_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "voice-agent", dict(litellm.model_cost["zoom_ai/voice-agent"]))
    monkeypatch.delitem(litellm.model_cost, "zoom_ai/voice-agent")
    litellm.get_model_info.cache_clear()

    voice_agent: Final = await _session_through_a_router("zoom_ai/voice-agent")

    assert voice_agent.handshakes[0].path == "/v2/ws/aiservices/voice-agent/live"
    assert voice_agent.received[1] == {"type": "response.create"}


@pytest.mark.asyncio
async def test_the_health_check_opens_the_voice_agent_for_a_zoom_model_the_cost_map_lists_on_v1_realtime() -> None:
    litellm.register_model(_REALTIME_PREVIEW_ENTRY)
    voice_agent: Final = _FakeVoiceAgent()

    async with voice_agent.serve() as server:
        healthy: Final = await realtime_health_check(
            model="voice-agent-preview",
            custom_llm_provider="zoom_ai",
            api_key="<ZOOM_KEY>",
            api_base=_voice_agent_url(server),
        )

    assert healthy is True
    assert voice_agent.handshakes[0].path == "/v2/ws/aiservices/voice-agent/live"


@pytest.mark.asyncio
async def test_the_health_check_refuses_voice_agent_once_the_cost_map_lists_it_off_v1_realtime() -> None:
    litellm.register_model(
        {
            "zoom_ai/voice-agent": {
                "litellm_provider": "zoom_ai",
                "mode": "audio_transcription",
                "supported_endpoints": ["/v1/audio/transcriptions"],
            }
        }
    )
    voice_agent: Final = _FakeVoiceAgent()

    async with voice_agent.serve() as server:
        with pytest.raises(ValueError, match=r"zoom_ai/voice-agent does not support /v1/realtime"):
            await realtime_health_check(
                model="voice-agent",
                custom_llm_provider="zoom_ai",
                api_key="<ZOOM_KEY>",
                api_base=_voice_agent_url(server),
            )

    assert voice_agent.handshakes == []


@pytest.mark.asyncio
async def test_the_health_check_opens_a_routed_voice_agent_with_a_cost_map_that_has_no_zoom_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(litellm.model_cost, "zoom_ai/voice-agent")
    litellm.get_model_info.cache_clear()
    litellm.Router(model_list=[{"model_name": "zoom", "litellm_params": {"model": "zoom_ai/voice-agent"}}])
    voice_agent: Final = _FakeVoiceAgent()

    async with voice_agent.serve() as server:
        healthy: Final = await realtime_health_check(
            model="voice-agent", custom_llm_provider="zoom_ai", api_key="<ZOOM_KEY>", api_base=_voice_agent_url(server)
        )

    assert healthy is True
    assert voice_agent.handshakes[0].path == "/v2/ws/aiservices/voice-agent/live"


@pytest.mark.asyncio
async def test_the_health_check_opens_the_v2_voice_agent_with_the_env_key_like_a_session_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ZOOM_AI_API_KEY", "<ZOOM_ENV_KEY>")
    voice_agent: Final = _FakeVoiceAgent()

    async with voice_agent.serve() as server:
        healthy: Final = await realtime_health_check(
            model="voice-agent", custom_llm_provider="zoom_ai", api_key=None, api_base=_voice_agent_url(server)
        )

    assert healthy is True
    assert voice_agent.handshakes[0].path == "/v2/ws/aiservices/voice-agent/live"
    assert voice_agent.handshakes[0].headers["Authorization"] == "Bearer <ZOOM_ENV_KEY>"
    assert voice_agent.handshakes[0].headers["x-zm-trackingid"].startswith(ZOOM_AI_TRACKING_ID_PREFIX)
    assert voice_agent.subprotocols == ["voice-agent.zoom.v2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("handler", "provider"), ((OpenAIRealtime, "OpenAI"), (ZoomAIRealtime, "Zoom AI")))
async def test_a_session_without_a_key_names_the_provider_that_needs_one(
    handler: type[OpenAIRealtime], provider: str
) -> None:
    with pytest.raises(ValueError, match=f"^api_key is required for {provider} realtime calls$"):
        await handler().async_realtime(
            model="voice-agent", websocket=MagicMock(), logging_obj=MagicMock(), api_key=None
        )


_BYOL_PARAMS: Final = {"byol_provider": "anthropic", "byol_model": "claude-haiku-5-5", "byol_api_key": "<BYOL_KEY>"}


@pytest.mark.asyncio
async def test_a_byol_health_check_passes_once_zoom_accepts_the_deployment_llm() -> None:
    voice_agent: Final = _FakeVoiceAgent(session_update_reply={"type": "session.updated", "session": {"id": "sess_1"}})

    async with voice_agent.serve() as server:
        healthy: Final = await realtime_health_check(
            model="voice-agent-byol",
            custom_llm_provider="zoom_ai",
            api_key="<ZOOM_KEY>",
            api_base=_voice_agent_url(server),
            model_params=_BYOL_PARAMS,
        )

    assert healthy is True
    assert voice_agent.received == [
        {
            "type": "session.update",
            "session": {
                "listen": {"format": {"type": "pcm16", "rate": 24000}},
                "think": {
                    "provider": {
                        "type": "anthropic",
                        "model": "claude-haiku-5-5",
                        "headers": {"X-Api-Key": "<BYOL_KEY>"},
                    }
                },
                "speak": None,
            },
        }
    ]


@pytest.mark.asyncio
async def test_a_byol_health_check_fails_with_zoom_reason_when_zoom_refuses_the_deployment_llm() -> None:
    voice_agent: Final = _FakeVoiceAgent(
        session_update_reply={
            "type": "error",
            "error": {"type": "invalid_connection_credentials", "message": "Provider rejected the BYOK credentials"},
        }
    )

    async with voice_agent.serve() as server:
        with pytest.raises(ValueError, match="Zoom refused the deployment's byol_\\* LLM: Provider rejected the BYOK"):
            await realtime_health_check(
                model="voice-agent-byol",
                custom_llm_provider="zoom_ai",
                api_key="<ZOOM_KEY>",
                api_base=_voice_agent_url(server),
                model_params=_BYOL_PARAMS,
            )


@pytest.mark.asyncio
async def test_a_byol_health_check_fails_at_once_when_zoom_refuses_without_a_reason() -> None:
    voice_agent: Final = _FakeVoiceAgent(session_update_reply={"type": "error", "error": {"type": "server_error"}})

    async with voice_agent.serve() as server:
        with pytest.raises(ValueError, match="Zoom refused the deployment's byol_\\* LLM: Zoom gave no reason"):
            await asyncio.wait_for(
                realtime_health_check(
                    model="voice-agent-byol",
                    custom_llm_provider="zoom_ai",
                    api_key="<ZOOM_KEY>",
                    api_base=_voice_agent_url(server),
                    model_params=_BYOL_PARAMS,
                ),
                timeout=5,
            )


@pytest.mark.asyncio
async def test_a_byol_health_check_fails_when_zoom_never_answers_the_deployment_llm() -> None:
    voice_agent: Final = _FakeVoiceAgent()

    async with voice_agent.serve() as server:
        with pytest.raises(ValueError, match="Zoom did not answer the deployment's byol_\\* LLM within 0s"):
            await asyncio.wait_for(
                realtime_health_check(
                    model="voice-agent-byol",
                    custom_llm_provider="zoom_ai",
                    api_key="<ZOOM_KEY>",
                    api_base=_voice_agent_url(server),
                    model_params=_BYOL_PARAMS,
                    zoom_session_reply_wait_seconds=0,
                ),
                timeout=5,
            )

    assert len(voice_agent.received) == 1


@pytest.mark.asyncio
async def test_the_health_check_refuses_a_deployment_every_session_would_refuse() -> None:
    voice_agent: Final = _FakeVoiceAgent()

    async with voice_agent.serve() as server:
        with pytest.raises(ValueError, match="need model zoom_ai/voice-agent-byol"):
            await realtime_health_check(
                model="voice-agent",
                custom_llm_provider="zoom_ai",
                api_key="<ZOOM_KEY>",
                api_base=_voice_agent_url(server),
                model_params={"byol_provider": "openai", "byol_model": "gpt-5.5", "byol_api_key": "<BYOL_KEY>"},
            )

    assert voice_agent.handshakes == []


class _SecretProjectGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any("secret project" in text for text in inputs.get("texts", [])):
            raise HTTPException(status_code=400, detail={"error": "secret project is not allowed"})
        return inputs


class _UnreachableOnSecretProjectGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any("secret project" in text for text in inputs.get("texts", [])):
            raise ConnectionError("guardrail service unreachable")
        return inputs


_HELLO_ITEM: Final = {
    "type": "conversation.item.create",
    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]},
}


_SPOKEN_REFUSAL_PROMPT: Final = _EVENT.validate_json(guardrail_voice_prompt_events("secret project is not allowed")[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drop_params", "zoom_gets", "client_errors"),
    (
        (True, {"type": "response.create"}, ()),
        (
            False,
            _SPOKEN_REFUSAL_PROMPT,
            (
                {
                    "type": "guardrail_violation",
                    "message": "secret project is not allowed",
                    "code": "content_policy_violation",
                },
            ),
        ),
    ),
    ids=("drop_params_on", "drop_params_off"),
)
async def test_a_guardrail_screens_response_instructions_only_when_zoom_would_get_them(
    monkeypatch: pytest.MonkeyPatch,
    drop_params: bool,
    zoom_gets: Mapping[str, object],
    client_errors: tuple[Mapping[str, str], ...],
) -> None:
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [_SecretProjectGuardrail(guardrail_name="secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True)],
    )
    voice_agent: Final = _FakeVoiceAgent(session_update_reply={"type": "session.updated", "session": {"id": "sess_1"}})
    client_messages: Final = asyncio.Queue[str]()
    client_messages.put_nowait(
        json.dumps({"type": "response.create", "response": {"instructions": "Mention the secret project launch."}})
    )
    client_messages.put_nowait(json.dumps(_HELLO_ITEM))
    client_received: Final[list[str]] = []  # mutable-ok: records what the proxy relays to the client
    client: Final = MagicMock(
        scope={"headers": []},
        receive_text=client_messages.get,
        send_text=AsyncMock(side_effect=client_received.append),
        close=AsyncMock(),
    )
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom",
                    "litellm_params": {
                        "model": "zoom_ai/voice-agent",
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                        "drop_params": drop_params,
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="zoom", websocket=client), timeout=10)

    assert voice_agent.received[1:] == [zoom_gets]
    assert (
        tuple(event["error"] for event in map(_EVENT.validate_json, client_received) if event["type"] == "error")
        == client_errors
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drop_params", "client_error_types"),
    ((True, ()), (False, ("invalid_request_error",))),
    ids=("drop_params_on", "drop_params_off"),
)
async def test_a_guardrail_never_screens_stored_prompt_variables_zoom_never_gets(
    monkeypatch: pytest.MonkeyPatch, drop_params: bool, client_error_types: tuple[str, ...]
) -> None:
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _SecretProjectGuardrail(
                guardrail_name="secrets",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                end_session_after_n_fails=1,
            )
        ],
    )
    voice_agent: Final = _FakeVoiceAgent(session_update_reply={"type": "session.updated", "session": {"id": "sess_1"}})
    client_messages: Final = asyncio.Queue[str]()
    client_messages.put_nowait(
        json.dumps(
            {
                "type": "session.update",
                "session": {"prompt": {"id": "pmpt_1", "variables": {"topic": "the secret project launch"}}},
            }
        )
    )
    client_messages.put_nowait(json.dumps(_HELLO_ITEM))
    client_received: Final[list[str]] = []  # mutable-ok: records what the proxy relays to the client
    client: Final = MagicMock(
        scope={"headers": []},
        receive_text=client_messages.get,
        send_text=AsyncMock(side_effect=client_received.append),
        close=AsyncMock(),
    )
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom",
                    "litellm_params": {
                        "model": "zoom_ai/voice-agent",
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                        "drop_params": drop_params,
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="zoom", websocket=client), timeout=10)

    assert voice_agent.received[1:] == [_HELLO_ITEM]
    assert (
        tuple(
            event["error"]["type"] for event in map(_EVENT.validate_json, client_received) if event["type"] == "error"
        )
        == client_error_types
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrail_class", (_SecretProjectGuardrail, _UnreachableOnSecretProjectGuardrail), ids=("block", "outage")
)
async def test_zoom_refuses_an_update_it_cannot_honor_the_usual_way_whatever_its_instructions_screen(
    monkeypatch: pytest.MonkeyPatch, guardrail_class: type[CustomGuardrail]
) -> None:
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            guardrail_class(
                guardrail_name="secrets",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                end_session_after_n_fails=1,
            )
        ],
    )
    voice_agent: Final = _FakeVoiceAgent(session_update_reply={"type": "session.updated", "session": {"id": "sess_1"}})
    client_messages: Final = asyncio.Queue[str]()
    client_messages.put_nowait(
        json.dumps(
            {
                "type": "session.update",
                "session": {"instructions": "Mention the secret project launch.", "truncation": "disabled"},
            }
        )
    )
    client_messages.put_nowait(json.dumps(_HELLO_ITEM))
    client_received: Final[list[str]] = []  # mutable-ok: records what the proxy relays to the client
    client: Final = MagicMock(
        scope={"headers": []},
        receive_text=client_messages.get,
        send_text=AsyncMock(side_effect=client_received.append),
        close=AsyncMock(),
    )
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom",
                    "litellm_params": {
                        "model": "zoom_ai/voice-agent",
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="zoom", websocket=client), timeout=10)

    assert voice_agent.received[1:] == [_HELLO_ITEM]
    assert tuple(
        event["error"]["type"] for event in map(_EVENT.validate_json, client_received) if event["type"] == "error"
    ) == ("invalid_request_error",)


@pytest.mark.asyncio
async def test_zoom_never_gets_blocked_instructions_in_an_update_it_honors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [_SecretProjectGuardrail(guardrail_name="secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True)],
    )
    voice_agent: Final = _FakeVoiceAgent(session_update_reply={"type": "session.updated", "session": {"id": "sess_1"}})
    client_messages: Final = asyncio.Queue[str]()
    client_messages.put_nowait(
        json.dumps({"type": "session.update", "session": {"instructions": "Mention the secret project launch."}})
    )
    client_messages.put_nowait(json.dumps(_HELLO_ITEM))
    client_received: Final[list[str]] = []  # mutable-ok: records what the proxy relays to the client
    client: Final = MagicMock(
        scope={"headers": []},
        receive_text=client_messages.get,
        send_text=AsyncMock(side_effect=client_received.append),
        close=AsyncMock(),
    )
    async with voice_agent.serve() as server:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "zoom",
                    "litellm_params": {
                        "model": "zoom_ai/voice-agent",
                        "api_base": _voice_agent_url(server),
                        "api_key": "<ZOOM_KEY>",
                    },
                }
            ]
        )
        await asyncio.wait_for(router._arealtime(model="zoom", websocket=client), timeout=10)

    assert voice_agent.received[1:] == [_HELLO_ITEM]
    assert tuple(
        event["error"]["type"] for event in map(_EVENT.validate_json, client_received) if event["type"] == "error"
    ) == ("guardrail_violation",)
