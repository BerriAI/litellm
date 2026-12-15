import traceback
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.huggingface.common_utils import HuggingFaceError
from litellm.llms.huggingface.embedding.transformation import HuggingFaceEmbeddingConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse


def _transform(
    body: object, *, task: str | None = None, optional_params: dict[str, object] | None = None
) -> ModelResponse:
    return HuggingFaceEmbeddingConfig().transform_response(
        model="tgi-endpoint",
        raw_response=httpx.Response(200, json=body),
        model_response=ModelResponse(),
        logging_obj=Logging(
            model="tgi-endpoint",
            messages=[{"role": "user", "content": "Capital of France?"}],
            stream=False,
            call_type="completion",
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            litellm_call_id="huggingface-transform",
            function_id="huggingface-transform",
        ),
        request_data={"inputs": "Capital of France?"},
        messages=[{"role": "user", "content": "Capital of France?"}],
        optional_params={} if optional_params is None else optional_params,
        litellm_params={} if task is None else {"task": task},
        encoding=None,
    )


def test_tgi_response_strips_chat_tokens_and_sums_the_token_logprobs() -> None:
    response: Final = _transform(
        [
            {
                "generated_text": "<s>Paris</s>",
                "details": {
                    "finish_reason": "length",
                    "tokens": [{"logprob": -0.5}, {"logprob": None}, {"logprob": -0.25}],
                },
            }
        ]
    )

    assert response.choices[0].message.content == "Paris"
    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].message._logprob == -0.75


def test_tgi_response_with_best_of_adds_one_choice_per_extra_sequence() -> None:
    response: Final = _transform(
        [
            {
                "generated_text": "Paris",
                "details": {
                    "finish_reason": "length",
                    "tokens": [{"logprob": -0.5}],
                    "best_of_sequences": [
                        {
                            "generated_text": "<s>Lyon",
                            "finish_reason": "length",
                            "tokens": [{"logprob": -1.0}, {"logprob": None}, {"logprob": -0.5}],
                        },
                        {"generated_text": "", "finish_reason": "stop", "tokens": []},
                    ],
                },
            }
        ],
        optional_params={"best_of": 2},
    )

    assert [(choice.index, choice.message.content, choice.finish_reason) for choice in response.choices] == [
        (0, "Paris", "length"),
        (1, "Lyon", "length"),
        (2, None, "stop"),
    ]
    assert response.choices[1].message.logprobs == -1.5


def test_text_generation_task_reads_the_first_generated_text() -> None:
    response: Final = _transform([{"generated_text": "<|assistant|>Paris"}], task="text-generation")

    assert response.choices[0].message.content == "Paris"


@pytest.mark.parametrize(
    ("body", "error"),
    [
        pytest.param([{"generated_text": 42}], TypeError, id="generated-text-without-a-length"),
        pytest.param([{"generated_text": ["Paris"]}], AttributeError, id="generated-text-that-is-not-a-string"),
        pytest.param(
            [{"generated_text": "Paris", "details": {"finish_reason": "length", "tokens": [{"logprob": "-0.5"}]}}],
            TypeError,
            id="logprob-that-is-not-a-number",
        ),
    ],
)
def test_tgi_response_with_malformed_fields_raises_the_python_error_for_that_field(
    body: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        _transform(body)


_SPOKEN_QUESTION: Final = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What does the audio say?"},
            {
                "type": "input_audio",
                "input_audio": {"data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=", "format": "wav"},
            },
        ],
    }
]
_TEXT_ONLY: Final = [{"role": "user", "content": [_SPOKEN_QUESTION[0]["content"][0]]}]


def test_tgi_estimated_usage_leaves_out_the_audio_it_never_sends() -> None:
    def prompt_tokens(messages: list[AllMessageValues]) -> int:
        return (
            HuggingFaceEmbeddingConfig()
            .transform_response(
                model="tgi-endpoint",
                raw_response=httpx.Response(200, json=[{"generated_text": "Silence"}]),
                model_response=ModelResponse(),
                logging_obj=Logging(
                    model="tgi-endpoint",
                    messages=messages,
                    stream=False,
                    call_type="completion",
                    start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    litellm_call_id="huggingface-transform",
                    function_id="huggingface-transform",
                ),
                request_data={"inputs": "What does the audio say?"},
                messages=messages,
                optional_params={},
                litellm_params={},
                encoding=None,
            )
            .usage.prompt_tokens
        )

    assert prompt_tokens(_SPOKEN_QUESTION) == prompt_tokens(_TEXT_ONLY)


def test_tgi_unparseable_reply_stays_out_of_the_error() -> None:
    reply_text: Final = "CANARY-REPLY-TEXT"
    with pytest.raises(HuggingFaceError) as raised:
        HuggingFaceEmbeddingConfig().transform_response(
            model="tgi-endpoint",
            raw_response=httpx.Response(
                200,
                content=f'[{{"generated_text": "{reply_text}'.encode(),
                headers={"content-type": "application/json"},
                request=httpx.Request("POST", "https://example.invalid"),
            ),
            model_response=ModelResponse(),
            logging_obj=Logging(
                model="tgi-endpoint",
                messages=[{"role": "user", "content": "Capital of France?"}],
                stream=False,
                call_type="completion",
                start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
                litellm_call_id="huggingface-transform",
                function_id="huggingface-transform",
            ),
            request_data={"inputs": "Capital of France?"},
            messages=[{"role": "user", "content": "Capital of France?"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    assert raised.value.status_code == 200
    assert "could not be parsed" in str(raised.value)
    assert reply_text not in str(raised.value)
    assert reply_text not in "".join(traceback.format_exception(raised.value))


@pytest.mark.parametrize(
    "body",
    [{"note": "CANARY-REPLY-TEXT"}, ["CANARY-REPLY-TEXT"]],
    ids=["no_generated_text", "not_an_object"],
)
def test_tgi_reply_with_the_wrong_shape_stays_out_of_the_error(body: object) -> None:
    with pytest.raises(HuggingFaceError, match=r"^response is not in expected format") as raised:
        _transform(body)

    assert raised.value.status_code == 422
    assert "CANARY-REPLY-TEXT" not in str(raised.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(raised.value))
