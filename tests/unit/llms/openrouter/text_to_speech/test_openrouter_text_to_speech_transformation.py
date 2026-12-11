from typing import Final

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm

_AUDIO: Final = b"openrouter-pcm-audio"
_URL: Final = "https://openrouter.ai/api/v1/audio/speech"
_MODEL: Final = "openrouter/google/gemini-3.1-flash-tts-preview"
_UPSTREAM_MODEL: Final = "google/gemini-3.1-flash-tts-preview"
_JSON_BODY: Final = TypeAdapter(dict[str, object])


@pytest.fixture(autouse=True)
def openrouter_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    for name in ("OPENROUTER_API_KEY", "OR_API_KEY", "OPENROUTER_API_BASE", "OR_SITE_URL", "OR_APP_NAME"):
        monkeypatch.delenv(name, raising=False)


def _sent_body(route: respx.Route) -> dict[str, object]:
    return _JSON_BODY.validate_json(route.calls[-1].request.content)


def test_speech_posts_the_openai_shaped_request_to_openrouter_and_returns_its_audio():
    with respx.mock:
        route: Final = respx.post(_URL).mock(
            return_value=httpx.Response(200, content=_AUDIO, headers={"content-type": "audio/pcm"})
        )

        response: Final = litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            response_format="wav",
            speed=1.25,
            instructions="say it cheerfully",
            api_key="deployment-key",
        )

    assert response.content == _AUDIO
    assert route.calls[-1].request.headers["authorization"] == "Bearer deployment-key"
    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Hello world",
        "voice": "Kore",
        "response_format": "wav",
        "speed": 1.25,
        "instructions": "say it cheerfully",
    }


@pytest.mark.asyncio
async def test_aspeech_posts_to_openrouter_and_returns_its_audio():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        response: Final = await litellm.aspeech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="deployment-key",
        )

    assert response.content == _AUDIO
    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Hello world",
        "voice": "Kore",
        "response_format": "mp3",
    }


@pytest.mark.parametrize("env_var", ["OPENROUTER_API_KEY", "OR_API_KEY"])
def test_speech_reads_the_openrouter_key_from_the_environment(monkeypatch: pytest.MonkeyPatch, env_var: str):
    monkeypatch.setenv(env_var, "env-key")
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore")

    assert route.calls[-1].request.headers["authorization"] == "Bearer env-key"


def test_speech_sends_the_deployment_key_over_the_environment_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore", api_key="deployment-key")

    assert route.calls[-1].request.headers["authorization"] == "Bearer deployment-key"


def test_speech_posts_to_the_deployment_api_base():
    with respx.mock:
        route: Final = respx.post("https://gateway.example/api/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=_AUDIO)
        )

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="deployment-key",
            api_base="https://gateway.example/api/v1/",
        )

    assert route.called


def test_speech_posts_to_the_openrouter_api_base_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_BASE", "https://env-gateway.example/api/v1")
    with respx.mock:
        route: Final = respx.post("https://env-gateway.example/api/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=_AUDIO)
        )

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore", api_key="deployment-key")

    assert route.called


@pytest.mark.parametrize(
    "routing_kwargs",
    [
        {"provider": {"only": ["google-vertex"], "allow_fallbacks": False}},
        {"extra_body": {"provider": {"only": ["google-vertex"], "allow_fallbacks": False}}},
    ],
)
def test_speech_forwards_openrouter_routing_preferences(routing_kwargs: dict[str, object]):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore", api_key="deployment-key", **routing_kwargs)

    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Hello world",
        "voice": "Kore",
        "response_format": "mp3",
        "provider": {"only": ["google-vertex"], "allow_fallbacks": False},
    }


def test_speech_keeps_litellm_settings_out_of_the_openrouter_body():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            response_format="mp3",
            api_key="deployment-key",
            user="end-user-1",
            metadata={"team": "audio"},
            drop_params=True,
            priority=1,
            extra_headers={"X-Trace": "abc"},
            extra_body={"model": "openai/gpt-4o-mini-tts", "response_format": "wav"},
        )

    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Hello world",
        "voice": "Kore",
        "response_format": "mp3",
    }


def test_speech_leaves_the_deployment_additional_drop_params_out_of_the_openrouter_body():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            speed=1.5,
            provider={"only": ["google-vertex"], "allow_fallbacks": False},
            api_key="deployment-key",
            additional_drop_params=["speed", "provider.only"],
        )

    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Hello world",
        "voice": "Kore",
        "response_format": "mp3",
        "provider": {"allow_fallbacks": False},
    }


def test_speech_sends_only_documented_openrouter_fields_from_call_kwargs_and_everything_in_extra_body():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="deployment-key",
            session_id="session-1",
            aws_role_name="speech-role",
            custom_field="from-kwargs",
            extra_body={"custom_field": "from-extra-body"},
        )

    assert _sent_body(route) == {
        "model": _UPSTREAM_MODEL,
        "input": "Hello world",
        "voice": "Kore",
        "response_format": "mp3",
        "session_id": "session-1",
        "custom_field": "from-extra-body",
    }


@pytest.mark.parametrize(
    ("format_kwargs", "sent_format"),
    [
        ({}, "mp3"),
        ({"response_format": "pcm"}, "pcm"),
        ({"extra_body": {"response_format": "wav"}}, "wav"),
        ({"additional_drop_params": ["response_format"]}, None),
    ],
)
def test_speech_asks_openrouter_for_mp3_unless_the_caller_or_deployment_decides_the_format(
    format_kwargs: dict[str, object], sent_format: str | None
):
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore", api_key="deployment-key", **format_kwargs)

    assert _sent_body(route).get("response_format") == sent_format


def test_speech_forwards_user_and_priority_only_when_the_caller_puts_them_in_extra_body():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="deployment-key",
            user="proxy-key-user",
            priority=1,
        )
        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="deployment-key",
            user="proxy-key-user",
            priority=1,
            extra_body={"user": "end-user-1", "priority": 2},
        )

    sent: Final = tuple(
        {key: body.get(key) for key in ("user", "priority")}
        for body in (_JSON_BODY.validate_json(call.request.content) for call in route.calls)
    )
    assert sent == ({"user": None, "priority": None}, {"user": "end-user-1", "priority": 2})


@pytest.mark.asyncio
async def test_speech_keeps_the_deployment_key_and_json_content_type_when_caller_headers_name_them():
    caller_headers: Final = {
        "authorization": "Bearer caller-key",
        "Content-Type": "text/plain",
        "X-Request-Tag": "tag-1",
    }
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model=_MODEL, input="Hello world", voice="Kore", api_key="deployment-key", extra_headers=caller_headers
        )
        await litellm.aspeech(
            model=_MODEL, input="Hello world", voice="Kore", api_key="deployment-key", extra_headers=caller_headers
        )

    sent: Final = tuple(
        (
            call.request.headers.get_list("authorization"),
            call.request.headers.get_list("content-type"),
            call.request.headers.get("x-request-tag"),
        )
        for call in route.calls
    )
    assert sent == ((["Bearer deployment-key"], ["application/json"], "tag-1"),) * 2


def test_speech_sends_litellm_attribution_headers_by_default():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore", api_key="deployment-key")

    sent_headers: Final = route.calls[-1].request.headers
    assert (sent_headers["http-referer"], sent_headers["x-title"]) == ("https://litellm.ai", "liteLLM")


def test_speech_takes_attribution_headers_from_the_environment_and_lets_callers_override_them(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("OR_SITE_URL", "https://audio-app.example")
    monkeypatch.setenv("OR_APP_NAME", "Audio App")
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", voice="Kore", api_key="deployment-key")
        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="deployment-key",
            extra_headers={"X-Title": "Caller App"},
        )

    from_env: Final = route.calls[0].request.headers
    overridden: Final = route.calls[1].request.headers
    assert (from_env["http-referer"], from_env["x-title"]) == ("https://audio-app.example", "Audio App")
    assert (overridden["http-referer"], overridden["x-title"]) == ("https://audio-app.example", "Caller App")


def test_speech_sends_one_attribution_header_when_a_caller_overrides_it_in_another_case():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice="Kore",
            api_key="deployment-key",
            extra_headers={"x-title": "Caller App", "http-referer": "https://caller.example"},
        )

    sent_headers: Final = route.calls[-1].request.headers
    assert sent_headers.get_list("x-title") == ["Caller App"]
    assert sent_headers.get_list("http-referer") == ["https://caller.example"]


def test_speech_leaves_voice_out_for_models_that_need_none():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(model=_MODEL, input="Hello world", api_key="deployment-key")

    assert _sent_body(route) == {"model": _UPSTREAM_MODEL, "input": "Hello world", "response_format": "mp3"}


def test_speech_rejects_a_structured_voice_before_calling_openrouter():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(litellm.BadRequestError, match="voice"):
            litellm.speech(
                model=_MODEL,
                input="Hello world",
                voice={"voice_id": "Kore"},
                api_key="deployment-key",
            )

    assert not route.called


def test_speech_rejects_a_list_of_speaker_turns_before_calling_openrouter():
    speaker_turns: Final[object] = [{"text": "Hello world", "voice": "Kore"}]
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(litellm.BadRequestError, match="input"):
            litellm.speech(
                model=_MODEL,
                input=speaker_turns,  # pyright: ignore[reportArgumentType]  # proxy callers can send non-string JSON
                api_key="deployment-key",
            )

    assert not route.called


def test_speech_drops_a_structured_voice_when_the_deployment_drops_params():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        litellm.speech(
            model=_MODEL,
            input="Hello world",
            voice={"voice_id": "Kore"},
            api_key="deployment-key",
            drop_params=True,
        )

    assert _sent_body(route) == {"model": _UPSTREAM_MODEL, "input": "Hello world", "response_format": "mp3"}


def test_speech_without_any_openrouter_key_fails_before_calling_openrouter():
    with respx.mock:
        route: Final = respx.post(_URL).mock(return_value=httpx.Response(200, content=_AUDIO))

        with pytest.raises(litellm.AuthenticationError, match="OPENROUTER_API_KEY"):
            litellm.speech(model=_MODEL, input="Hello world", voice="Kore")

    assert not route.called


@pytest.mark.parametrize(
    ("status_code", "exception_class"),
    [(400, litellm.BadRequestError), (401, litellm.AuthenticationError), (429, litellm.RateLimitError)],
)
def test_speech_maps_openrouter_errors_to_litellm_exceptions(status_code: int, exception_class: type[Exception]):
    error_body: Final = {"error": {"code": status_code, "message": "voice Nope is not available"}}
    with respx.mock:
        respx.post(_URL).mock(return_value=httpx.Response(status_code, json=error_body))

        with pytest.raises(exception_class, match="voice Nope is not available"):
            litellm.speech(model=_MODEL, input="Hello world", voice="Nope", api_key="deployment-key", num_retries=0)
