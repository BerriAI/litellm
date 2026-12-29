import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Final

import pytest
from google.auth.credentials import AnonymousCredentials
from google.cloud.aiplatform import gapic
from google.cloud.aiplatform_v1.types import PredictResponse

import litellm

VERTEX_PLACE: Final = {"vertex_project": "test-project", "vertex_location": "us-central1"}
MESSAGES: Final = [{"role": "user", "content": "hi"}]
ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID: Final = "1403456789"

FILE_FAILURE = "Unable to load the vertex credentials file. LiteLLM's log names the path and the reason."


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


STREAMED_TEXT_CASES: Final = (
    (" \tfirst  word\nsecond\tthird ", " \tfirst  word\nsecond\tthird "),
    ("   ", "   "),
    ("", ""),
    ("abc " * 105, "abc " * 105),
    ("the prompt\nOutput:\n  the answer ", "  the answer "),
    ("the prompt\nOutput:\n", ""),
    ("None", "None"),
    ("the prompt\nOutput:\nNone", "None"),
    ("403", "403"),
)


@pytest.mark.parametrize(("prediction", "streamed"), STREAMED_TEXT_CASES)
def test_a_streamed_endpoint_prediction_keeps_every_character(
    custom_endpoint: Callable[[list[object]], None], prediction: str, streamed: str
) -> None:
    custom_endpoint([prediction])

    chunks: Final = list(
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=True, **VERTEX_PLACE
        )
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == streamed
    assert chunks[-1].choices[0].finish_reason == "stop"


@pytest.mark.parametrize(("prediction", "streamed"), STREAMED_TEXT_CASES)
async def test_an_async_streamed_endpoint_prediction_keeps_every_character(
    custom_endpoint: Callable[[list[object]], None], prediction: str, streamed: str
) -> None:
    custom_endpoint([prediction])

    stream: Final = await litellm.acompletion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=True, **VERTEX_PLACE
    )
    chunks: Final = [chunk async for chunk in stream]

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == streamed
    assert chunks[-1].choices[0].finish_reason == "stop"


NON_TEXT_PREDICTIONS: Final = ((False, "bool"), (7.5, "float"), ({"text": "hi"}, "dict"), (None, "NoneType"))
ENDPOINT_NAMED_403: Final = "403"


@pytest.mark.parametrize(("prediction", "type_name"), NON_TEXT_PREDICTIONS)
def test_a_streamed_endpoint_prediction_that_is_not_text_fails_naming_the_model_mode_and_type(
    custom_endpoint: Callable[[list[object]], None], prediction: object, type_name: str
) -> None:
    custom_endpoint([prediction])

    with pytest.raises(
        litellm.InternalServerError,
        match=rf"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}\b.*'custom'.*returned {type_name}\b",
    ):
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=True, **VERTEX_PLACE
        )


@pytest.mark.parametrize(("prediction", "type_name"), NON_TEXT_PREDICTIONS)
async def test_an_async_streamed_endpoint_prediction_that_is_not_text_fails_naming_the_model_mode_and_type(
    custom_endpoint: Callable[[list[object]], None], prediction: object, type_name: str
) -> None:
    custom_endpoint([prediction])

    with pytest.raises(
        litellm.InternalServerError,
        match=rf"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}\b.*'custom'.*returned {type_name}\b",
    ):
        await litellm.acompletion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, stream=True, **VERTEX_PLACE
        )


def test_a_non_stream_call_keeps_answering_a_prediction_that_is_not_text(
    custom_endpoint: Callable[[list[object]], None],
) -> None:
    custom_endpoint([False])

    response: Final = litellm.completion(
        model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
    )

    assert response.choices[0].message.content == "False"


def test_a_non_text_prediction_from_an_endpoint_named_403_still_fails_as_a_server_error(
    custom_endpoint: Callable[[list[object]], None],
) -> None:
    custom_endpoint([False])

    with pytest.raises(litellm.InternalServerError, match=r"vertex_ai/403\b.*'custom'.*returned bool\b") as raised:
        litellm.completion(model=f"vertex_ai/{ENDPOINT_NAMED_403}", messages=MESSAGES, stream=True, **VERTEX_PLACE)

    assert raised.value.status_code == 500


_PROTO_STRUCT: Final = PredictResponse.from_json('{"predictions": [{"content": "hi"}]}').predictions[0]
_PROTO_LIST: Final = PredictResponse.from_json('{"predictions": [["hi"]]}').predictions[0]
STRUCTURED_PREDICTIONS: Final = (
    ({"content": "hi"}, "dict"),
    (["hi"], "list"),
    (_PROTO_STRUCT, type(_PROTO_STRUCT).__name__),
    (_PROTO_LIST, type(_PROTO_LIST).__name__),
)


@pytest.mark.parametrize(("prediction", "type_name"), STRUCTURED_PREDICTIONS)
def test_a_structured_prediction_fails_naming_the_model_mode_and_type_instead_of_its_python_text(
    custom_endpoint: Callable[[list[object]], None], prediction: object, type_name: str
) -> None:
    custom_endpoint([prediction])

    with pytest.raises(
        litellm.InternalServerError,
        match=rf"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}\b.*'custom'.*returned {type_name}\b",
    ):
        litellm.completion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
        )


@pytest.mark.parametrize(("prediction", "type_name"), STRUCTURED_PREDICTIONS)
async def test_an_async_structured_prediction_fails_naming_the_model_mode_and_type_instead_of_its_python_text(
    custom_endpoint: Callable[[list[object]], None], prediction: object, type_name: str
) -> None:
    custom_endpoint([prediction])

    with pytest.raises(
        litellm.InternalServerError,
        match=rf"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}\b.*'custom'.*returned {type_name}\b",
    ):
        await litellm.acompletion(
            model=f"vertex_ai/{ENDPOINT_WITH_A_STATUS_CODE_IN_ITS_ID}", messages=MESSAGES, **VERTEX_PLACE
        )


async def test_an_async_structured_prediction_from_an_endpoint_named_403_still_fails_as_a_server_error(
    custom_endpoint: Callable[[list[object]], None],
) -> None:
    custom_endpoint([{"content": "hi"}])

    with pytest.raises(litellm.InternalServerError, match=r"vertex_ai/403\b.*'custom'.*returned dict\b") as raised:
        await litellm.acompletion(model=f"vertex_ai/{ENDPOINT_NAMED_403}", messages=MESSAGES, **VERTEX_PLACE)

    assert raised.value.status_code == 500
