import json
from collections.abc import Iterator, Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm

API_BASE: Final = "http://localhost:12346"
MODEL: Final = "elevenlabs/eleven_text_to_sound_v3"

pytestmark = pytest.mark.usefixtures("local_model_cost_map")


@pytest.fixture
def elevenlabs(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.Route]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    yield respx_mock.post(url__regex=rf"{API_BASE}/.*").mock(
        return_value=httpx.Response(status_code=200, content=b"audio", headers={"content-type": "audio/mpeg"})
    )


def _generate(model: str = MODEL, **params: object) -> litellm.HttpxBinaryResponseContent:
    return litellm.speech(model=model, input="door knock", api_base=API_BASE, api_key="<API_KEY>", **params)


def _cost(response: litellm.HttpxBinaryResponseContent) -> float:
    return litellm.completion_cost(
        completion_response=response,
        model=MODEL,
        custom_llm_provider="elevenlabs",
        call_type="speech",
        prompt="door knock",
    )


def _sent_body(route: respx.Route) -> Mapping[str, object]:
    return json.loads(route.calls.last.request.content)


def test_a_sound_effect_goes_to_sound_generation_with_its_own_fields_and_no_voice(elevenlabs: respx.Route) -> None:
    response: Final = _generate(duration_seconds=1.5, loop=True, prompt_influence=0.7, response_format="wav")

    assert response.read() == b"audio"
    sent: Final = elevenlabs.calls.last.request
    assert sent.url.path == "/v1/sound-generation"
    assert dict(sent.url.params) == {"output_format": "wav_24000"}
    assert sent.headers["xi-api-key"] == "<API_KEY>"
    assert _sent_body(elevenlabs) == {
        "text": "door knock",
        "model_id": "eleven_text_to_sound_v3",
        "duration_seconds": 1.5,
        "loop": True,
        "prompt_influence": 0.7,
    }


@pytest.mark.asyncio
async def test_an_async_sound_effect_accepts_and_ignores_the_voice_openai_clients_must_send(
    elevenlabs: respx.Route,
) -> None:
    response: Final = await litellm.aspeech(
        model=MODEL, input="door knock", voice="alloy", api_base=API_BASE, api_key="<API_KEY>"
    )

    assert response.read() == b"audio"
    assert elevenlabs.calls.last.request.url.path == "/v1/sound-generation"
    assert _sent_body(elevenlabs) == {"text": "door knock", "model_id": "eleven_text_to_sound_v3"}


def test_extra_body_adds_fields_but_never_replaces_the_prompt_or_the_model(elevenlabs: respx.Route) -> None:
    _generate(extra_body={"duration_seconds": 2, "text": "other", "model_id": "other"})

    assert _sent_body(elevenlabs) == {
        "text": "door knock",
        "model_id": "eleven_text_to_sound_v3",
        "duration_seconds": 2,
    }


@pytest.mark.parametrize("param", ({"speed": 2.0}, {"instructions": "whisper"}))
def test_an_openai_speech_param_sound_effects_lack_is_refused_unless_dropped(
    elevenlabs: respx.Route, param: Mapping[str, object]
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match=next(iter(param))):
        _generate(**param)
    assert not elevenlabs.called

    _generate(drop_params=True, **param)
    assert _sent_body(elevenlabs) == {"text": "door knock", "model_id": "eleven_text_to_sound_v3"}


def test_the_global_drop_params_setting_drops_a_param_sound_effects_lack(
    elevenlabs: respx.Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)

    _generate(speed=2.0)

    assert "speed" not in _sent_body(elevenlabs)


def test_a_caller_cannot_add_query_parameters_through_the_internal_key(elevenlabs: respx.Route) -> None:
    _generate(__elevenlabs_query_params__={"enable_logging": "false"})

    assert not elevenlabs.calls.last.request.url.params


def test_the_default_openai_speed_is_not_refused(elevenlabs: respx.Route) -> None:
    _generate(speed=1.0)

    assert "speed" not in _sent_body(elevenlabs)


@pytest.mark.usefixtures("elevenlabs")
@pytest.mark.parametrize("params", ({"duration_seconds": 12}, {"extra_body": {"duration_seconds": 12}}))
def test_a_sound_effect_bills_the_requested_seconds(params: Mapping[str, object]) -> None:
    per_second: Final = litellm.model_cost[MODEL]["output_cost_per_second"]

    assert _cost(_generate(**params)) == pytest.approx(12 * per_second)


@pytest.mark.usefixtures("elevenlabs")
@pytest.mark.parametrize("params", ({}, {"extra_body": {"duration_seconds": None}}))
def test_a_sound_effect_without_a_duration_bills_a_flat_price(params: Mapping[str, object]) -> None:
    unspecified: Final = _cost(_generate(**params))

    assert unspecified > 0
    # Source: the character-cost header of https://api.elevenlabs.io/v1/sound-generation, 2026-12-31. It read 100
    # without a duration and 20 per requested second.
    assert unspecified == pytest.approx(_cost(_generate(duration_seconds=5)))


def test_the_cost_map_flag_and_not_the_model_name_selects_sound_generation(
    elevenlabs: respx.Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: Final = {"litellm_provider": "elevenlabs", "mode": "audio_speech"}
    monkeypatch.setitem(
        litellm.model_cost, "elevenlabs/eleven_v9_effects", {**row, "elevenlabs_supports_sound_generation": True}
    )
    monkeypatch.setitem(litellm.model_cost, MODEL, row)

    _generate(model="elevenlabs/eleven_v9_effects")
    assert elevenlabs.calls.last.request.url.path == "/v1/sound-generation"

    _generate(voice="speaker")
    assert elevenlabs.calls.last.request.url.path == "/v1/text-to-speech/speaker"


def test_the_configured_api_base_serves_sound_effects(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ELEVENLABS_API_BASE", "https://elevenlabs.gateway.internal")
    route: Final = respx_mock.post("https://elevenlabs.gateway.internal/v1/sound-generation").mock(
        return_value=httpx.Response(status_code=200, content=b"audio")
    )

    litellm.speech(model=MODEL, input="door knock", api_key="<API_KEY>")

    assert route.called


def test_a_rejected_sound_effect_keeps_the_status_elevenlabs_answered(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{API_BASE}/v1/sound-generation").mock(
        return_value=httpx.Response(status_code=400, json={"detail": {"message": "Invalid setting"}})
    )

    with pytest.raises(Exception, match="Invalid setting") as raised:
        _generate(duration_seconds=31)

    assert getattr(raised.value, "status_code", None) == 400
