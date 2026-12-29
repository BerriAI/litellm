import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Final, NoReturn

import pytest
from google.auth.credentials import AnonymousCredentials
from google.auth.exceptions import DefaultCredentialsError
from google.cloud.aiplatform import gapic

import litellm

FILE_FAILURE = "Unable to load the vertex credentials file. LiteLLM's log names the path and the reason."

LANGUAGE_MODELS_WITHOUT_GEMINI_IN_THEIR_ID: Final = ("medlm-large", "medlm-medium", "deep-research-pro-preview-12-2025")
VERTEX_PLACE: Final = {"vertex_project": "test-project", "vertex_location": "us-central1"}
MESSAGES: Final = [{"role": "user", "content": "hi"}]
ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID: Final = "1403456789"


def _complete_on_the_legacy_route(vertex_credentials: str) -> None:
    litellm.completion(
        model="vertex_ai/chat-bison",
        messages=[{"role": "user", "content": "hi"}],
        vertex_credentials=vertex_credentials,
        vertex_project="p",
        vertex_location="us-central1",
    )


def test_a_missing_key_file_is_reported_as_a_file_failure(tmp_path, caplog):
    missing = tmp_path / "vertexai.json"

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        with pytest.raises(litellm.APIConnectionError, match=FILE_FAILURE):
            _complete_on_the_legacy_route(str(missing))

    assert repr(str(missing)) in caplog.text
    assert "No such file or directory" in caplog.text


def test_a_key_file_is_read_and_handed_to_google_auth(tmp_path, caplog):
    not_a_key = tmp_path / "settings.json"
    not_a_key.write_text('{"hello": "world"}')

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        with pytest.raises(litellm.APIConnectionError, match=FILE_FAILURE):
            _complete_on_the_legacy_route(str(not_a_key))

    assert f"the credentials file at {str(not_a_key)!r} holds credentials that cannot be used" in caplog.text


def _no_google_credentials(*args: object, **kwargs: object) -> NoReturn:
    raise DefaultCredentialsError("no credentials in this test")


@pytest.fixture
def google_credentials_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("google.auth.default", _no_google_credentials)


@pytest.fixture(params=LANGUAGE_MODELS_WITHOUT_GEMINI_IN_THEIR_ID)
def language_model(request: pytest.FixtureRequest) -> str:
    model: Final[str] = request.param
    assert model in litellm.vertex_language_models, (
        f"{model} left vertex_language_models (the price map listed it as vertex_ai-language-models on 2026-12-19), "
        "so it no longer tests the vision mode"
    )
    return model


@pytest.mark.usefixtures("google_credentials_unavailable")
@pytest.mark.parametrize("stream", [False, True])
def test_a_language_model_the_legacy_handler_has_no_mode_for_fails_naming_the_model_and_mode(
    language_model: str, stream: bool
) -> None:
    with pytest.raises(litellm.NotFoundError, match=rf"vertex_ai/{language_model}\b.*'vision'"):
        litellm.completion(model=f"vertex_ai/{language_model}", messages=MESSAGES, stream=stream, **VERTEX_PLACE)


@pytest.mark.usefixtures("google_credentials_unavailable")
@pytest.mark.parametrize("stream", [False, True])
async def test_an_async_call_of_a_language_model_the_legacy_handler_has_no_mode_for_fails(
    language_model: str, stream: bool
) -> None:
    with pytest.raises(litellm.NotFoundError, match=rf"vertex_ai/{language_model}\b.*'vision'"):
        await litellm.acompletion(model=f"vertex_ai/{language_model}", messages=MESSAGES, stream=stream, **VERTEX_PLACE)


@pytest.mark.usefixtures("google_credentials_unavailable")
def test_a_vision_model_whose_id_holds_a_status_code_still_fails_as_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "vertex_vision_models", {*litellm.vertex_vision_models, "legacy-vision-403"})

    with pytest.raises(litellm.NotFoundError, match=r"vertex_ai/legacy-vision-403\b.*'vision'"):
        litellm.completion(model="vertex_ai/legacy-vision-403", messages=MESSAGES, **VERTEX_PLACE)


@pytest.mark.usefixtures("google_credentials_unavailable")
def test_a_model_outside_the_vision_lists_reaches_credential_setup_and_not_the_refusal() -> None:
    assert "chat-bison" not in litellm.vertex_language_models

    with pytest.raises(litellm.APIConnectionError) as raised:
        litellm.completion(model="vertex_ai/chat-bison", messages=MESSAGES, **VERTEX_PLACE)

    assert "no credentials in this test" in str(raised.value)
    assert "'vision'" not in str(raised.value)


@pytest.fixture
def custom_endpoint(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[object]], None]:
    monkeypatch.setattr("google.auth.default", lambda *args, **kwargs: (AnonymousCredentials(), "test-project"))
    monkeypatch.setattr("vertexai.init", lambda **kwargs: None)

    def answers(predictions: list[object]) -> None:
        async def predict(self: object, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(predictions=predictions)

        monkeypatch.setattr(
            gapic.PredictionServiceClient, "predict", lambda self, **kwargs: SimpleNamespace(predictions=predictions)
        )
        monkeypatch.setattr(gapic.PredictionServiceAsyncClient, "predict", predict)

    return answers


@pytest.mark.parametrize("predictions", [[None], []])
@pytest.mark.parametrize("stream", [False, True])
def test_an_endpoint_that_returns_no_prediction_fails_as_a_server_error(
    custom_endpoint: Callable[[list[object]], None], predictions: list[object], stream: bool
) -> None:
    custom_endpoint(predictions)

    with pytest.raises(
        litellm.InternalServerError, match=rf"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}\b.*no pred"
    ):
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=stream, **VERTEX_PLACE
        )


@pytest.mark.parametrize("predictions", [[None], []])
@pytest.mark.parametrize("stream", [False, True])
async def test_an_async_call_of_an_endpoint_that_returns_no_prediction_fails_as_a_server_error(
    custom_endpoint: Callable[[list[object]], None], predictions: list[object], stream: bool
) -> None:
    custom_endpoint(predictions)

    with pytest.raises(
        litellm.InternalServerError, match=rf"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}\b.*no pred"
    ):
        await litellm.acompletion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=stream, **VERTEX_PLACE
        )


@pytest.mark.parametrize(("prediction", "content"), [("control", "control"), (False, "False"), ("", "")])
def test_an_endpoint_prediction_is_the_answer_even_when_it_is_falsy(
    custom_endpoint: Callable[[list[object]], None], prediction: object, content: str
) -> None:
    custom_endpoint([prediction])

    response: Final = litellm.completion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
    )

    assert response.choices[0].message.content == content


@pytest.mark.parametrize(("prediction", "content"), [("control", "control"), (False, "False"), ("", "")])
async def test_an_async_endpoint_prediction_is_the_answer_even_when_it_is_falsy(
    custom_endpoint: Callable[[list[object]], None], prediction: object, content: str
) -> None:
    custom_endpoint([prediction])

    response: Final = await litellm.acompletion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
    )

    assert response.choices[0].message.content == content


async def test_a_mode_provider_option_does_not_replace_the_handlers_own_mode(
    custom_endpoint: Callable[[list[object]], None],
) -> None:
    custom_endpoint(["control"])

    response: Final = await litellm.acompletion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, mode="bogus", **VERTEX_PLACE
    )

    assert response.choices[0].message.content == "control"


@pytest.mark.usefixtures("google_credentials_unavailable")
async def test_the_router_raises_not_found_and_cools_the_deployment_down() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "medlm-large",
                "litellm_params": {"model": "vertex_ai/medlm-large", **VERTEX_PLACE},
                "model_info": {"id": "legacy-route-medlm-large"},
            }
        ],
        cooldown_time=60,
        num_retries=2,
    )

    with pytest.raises(litellm.NotFoundError):
        await router.acompletion(model="medlm-large", messages=MESSAGES)

    active: Final = router.cooldown_cache.get_active_cooldowns(
        model_ids=["legacy-route-medlm-large"], parent_otel_span=None
    )
    assert [entry[0] for entry in active] == ["legacy-route-medlm-large"]
