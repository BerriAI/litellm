import asyncio
import base64
import json
import struct
from collections.abc import Mapping
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.llms.sagemaker.common_utils import SagemakerError
from litellm.llms.sagemaker.embedding.transformation import SagemakerEmbeddingConfig
from litellm.types.utils import EmbeddingResponse
from litellm.utils import token_counter

ENDPOINT: Final = "my-jumpstart-endpoint"
MODEL: Final = f"sagemaker/jumpstart/{ENDPOINT}"
AWS_PARAMS: Final = {
    "aws_region_name": "us-east-1",
    "aws_access_key_id": "test-key",
    "aws_secret_access_key": "test-secret",
}
VECTORS: Final = [[0.25, -0.5, 1.0], [2.0, -4.0, 0.125]]


def fake_sagemaker_session(response_body: object) -> tuple[MagicMock, MagicMock]:
    client: Final = MagicMock()
    client.invoke_endpoint.return_value = {
        "Body": MagicMock(read=MagicMock(return_value=json.dumps(response_body).encode()))
    }
    session: Final = MagicMock()
    session.client.return_value = client
    return session, client


def run_embedding(call: str, **kwargs: object) -> EmbeddingResponse:
    return asyncio.run(litellm.aembedding(**kwargs)) if call == "async" else litellm.embedding(**kwargs)


def embed(call: str, response_body: object, **kwargs: object) -> tuple[EmbeddingResponse, MagicMock]:
    session, client = fake_sagemaker_session(response_body)
    with patch("boto3.Session", return_value=session):
        result: Final = run_embedding(call, **{"model": MODEL, **AWS_PARAMS, **kwargs})
    return result, client


def sent(client: MagicMock) -> Mapping[str, object]:
    client.invoke_endpoint.assert_called_once()
    return client.invoke_endpoint.call_args.kwargs


def sent_body(client: MagicMock) -> Mapping[str, object]:
    return json.loads(sent(client)["Body"])


def float32s(encoded: str) -> list[float]:
    raw: Final = base64.b64decode(encoded)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


@pytest.mark.parametrize("call", ["sync", "async"])
@pytest.mark.parametrize(
    ("input", "text_inputs"),
    [
        ("hello big world", ["hello big world"]),
        (["hello big world", "good morning"], ["hello big world", "good morning"]),
        (
            ["这是一个用于测试的中文句子，它包含了很多个汉字和标点符号。"],
            ["这是一个用于测试的中文句子，它包含了很多个汉字和标点符号。"],
        ),
    ],
)
def test_input_goes_out_as_a_text_inputs_list_in_embedding_mode_to_the_bare_endpoint(
    call: str, input: str | list[str], text_inputs: list[str]
) -> None:
    result, client = embed(call, {"embedding": VECTORS[: len(text_inputs)]}, input=input)
    tokens: Final = sum(token_counter(text=text) for text in text_inputs)

    assert sent(client)["EndpointName"] == ENDPOINT
    assert sent_body(client) == {"text_inputs": text_inputs, "mode": "embedding"}
    assert result.object == "list"
    assert result.model == ENDPOINT
    assert [(row["object"], row["index"], row["embedding"]) for row in result.data] == [
        ("embedding", index, vector) for index, vector in enumerate(VECTORS[: len(text_inputs)])
    ]
    assert result.usage is not None
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (
        tokens,
        0,
        tokens,
    )


@pytest.mark.parametrize("call", ["sync", "async"])
@pytest.mark.parametrize(
    ("input", "reason"),
    [
        ([1985, 505, 13], "only takes text input"),
        ([[1985, 505, 13, 1137]], "only takes text input"),
        (["hello", 505], "only takes text input"),
        ([], "input cannot be an empty list"),
    ],
)
def test_input_the_container_cannot_embed_answers_400_without_calling_the_endpoint(
    call: str, input: list[object], reason: str
) -> None:
    session, client = fake_sagemaker_session({"embedding": []})
    with patch("boto3.Session", return_value=session), pytest.raises(litellm.BadRequestError) as rejected:
        run_embedding(call, model=MODEL, input=input, **AWS_PARAMS)

    client.invoke_endpoint.assert_not_called()
    assert rejected.value.status_code == 400
    assert reason in rejected.value.message


@pytest.mark.parametrize(
    ("caller_fields", "expected_body"),
    [
        ({"top_k": 3}, {"top_k": 3, "text_inputs": ["hello"], "mode": "embedding"}),
        ({"mode": "embedding"}, {"text_inputs": ["hello"], "mode": "embedding"}),
        (
            {"extra_body": {"return_text": True, "mode": "embedding", "text_inputs": ["other"]}},
            {"return_text": True, "text_inputs": ["hello"], "mode": "embedding"},
        ),
    ],
)
def test_caller_fields_add_to_the_body_but_never_replace_text_inputs(
    caller_fields: Mapping[str, object], expected_body: Mapping[str, object]
) -> None:
    _, client = embed("sync", {"embedding": VECTORS[:1]}, input=["hello"], **caller_fields)

    assert sent_body(client) == expected_body


@pytest.mark.parametrize("call", ["sync", "async"])
@pytest.mark.parametrize("caller_fields", [{"mode": "nn_corpus"}, {"extra_body": {"mode": "nn_train_data"}}])
def test_a_caller_mode_other_than_embedding_answers_400_without_calling_the_endpoint(
    call: str, caller_fields: Mapping[str, object]
) -> None:
    session, client = fake_sagemaker_session({"embedding": VECTORS[:1]})
    with patch("boto3.Session", return_value=session), pytest.raises(litellm.BadRequestError) as rejected:
        run_embedding(call, model=MODEL, input=["hello"], **AWS_PARAMS, **caller_fields)

    client.invoke_endpoint.assert_not_called()
    assert rejected.value.status_code == 400
    assert "only serves mode 'embedding'" in rejected.value.message


@pytest.mark.parametrize("call", ["sync", "async"])
@pytest.mark.parametrize(
    ("caller_fields", "expected_body"),
    [
        ({"additional_drop_params": ["mode"]}, {"text_inputs": ["hello"]}),
        ({"additional_drop_params": ("mode",)}, {"text_inputs": ["hello"]}),
        ({"additional_drop_params": ["mode"], "mode": "nn_corpus"}, {"text_inputs": ["hello"]}),
        ({"additional_drop_params": ["mode"], "extra_body": {"mode": "nn_corpus"}}, {"text_inputs": ["hello"]}),
        (
            {"additional_drop_params": ["top_k"], "top_k": 3, "extra_body": {"top_k": 3, "normalize": False}},
            {"normalize": False, "text_inputs": ["hello"], "mode": "embedding"},
        ),
    ],
)
def test_additional_drop_params_removes_those_fields_from_the_body_sent(
    call: str, caller_fields: Mapping[str, object], expected_body: Mapping[str, object]
) -> None:
    result, client = embed(call, {"embedding": VECTORS[:1]}, input=["hello"], **caller_fields)

    assert sent_body(client) == expected_body
    assert [row["embedding"] for row in result.data] == VECTORS[:1]


@pytest.mark.parametrize("call", ["sync", "async"])
def test_additional_drop_params_never_removes_the_input_text_or_its_usage(call: str) -> None:
    result, client = embed(
        call, {"embedding": VECTORS[:1]}, input=["hello big world"], additional_drop_params=["text_inputs", "mode"]
    )
    tokens: Final = token_counter(text="hello big world")

    assert sent_body(client) == {"text_inputs": ["hello big world"]}
    assert result.usage is not None
    assert (result.usage.prompt_tokens, result.usage.total_tokens) == (tokens, tokens)


@pytest.mark.parametrize("call", ["sync", "async"])
@pytest.mark.parametrize("encoding_format", [None, "float"])
def test_float_encoding_returns_the_container_floats_without_sending_encoding_format(
    call: str, encoding_format: str | None
) -> None:
    result, client = embed(call, {"embedding": VECTORS}, input=["a", "b"], encoding_format=encoding_format)

    assert sent_body(client) == {"text_inputs": ["a", "b"], "mode": "embedding"}
    assert [row["embedding"] for row in result.data] == VECTORS


@pytest.mark.parametrize("call", ["sync", "async"])
def test_base64_encoding_returns_the_container_floats_as_little_endian_float32_without_sending_it(call: str) -> None:
    result, client = embed(call, {"embedding": VECTORS}, input=["a", "b"], encoding_format="base64")
    rows: Final = result.model_dump()["data"]

    assert sent_body(client) == {"text_inputs": ["a", "b"], "mode": "embedding"}
    assert [row["index"] for row in rows] == [0, 1]
    assert [float32s(row["embedding"]) for row in rows] == VECTORS


@pytest.mark.parametrize("param", [{"dimensions": 3}, {"user": "caller-1"}])
def test_other_openai_params_raise_without_drop_params_and_are_dropped_with_it(param: Mapping[str, object]) -> None:
    session, rejected_client = fake_sagemaker_session({"embedding": VECTORS[:1]})
    with patch("boto3.Session", return_value=session), pytest.raises(UnsupportedParamsError):
        litellm.embedding(model=MODEL, input=["hello"], **AWS_PARAMS, **param)
    rejected_client.invoke_endpoint.assert_not_called()

    _, client = embed("sync", {"embedding": VECTORS[:1]}, input=["hello"], drop_params=True, **param)

    assert sent_body(client) == {"text_inputs": ["hello"], "mode": "embedding"}


def test_an_unknown_encoding_format_raises_without_drop_params_and_is_dropped_with_it() -> None:
    session, rejected_client = fake_sagemaker_session({"embedding": VECTORS[:1]})
    with patch("boto3.Session", return_value=session), pytest.raises(UnsupportedParamsError) as rejected:
        litellm.embedding(model=MODEL, input=["hello"], encoding_format="binary", **AWS_PARAMS)
    rejected_client.invoke_endpoint.assert_not_called()

    result, client = embed(
        "sync", {"embedding": VECTORS[:1]}, input=["hello"], encoding_format="binary", drop_params=True
    )

    assert rejected.value.status_code == 400
    assert sent_body(client) == {"text_inputs": ["hello"], "mode": "embedding"}
    assert [row["embedding"] for row in result.data] == VECTORS[:1]


@pytest.mark.parametrize("endpoint", ["cohere-embed-endpoint", "voyage-embed-endpoint"])
def test_jumpstart_route_wins_over_provider_names_in_the_endpoint(endpoint: str) -> None:
    session, client = fake_sagemaker_session({"embedding": VECTORS[:1]})
    with patch("boto3.Session", return_value=session):
        result: Final = litellm.embedding(model=f"sagemaker/jumpstart/{endpoint}", input=["hello"], **AWS_PARAMS)

    assert sent(client)["EndpointName"] == endpoint
    assert sent_body(client) == {"text_inputs": ["hello"], "mode": "embedding"}
    assert [row["embedding"] for row in result.data] == VECTORS[:1]


@pytest.mark.parametrize(
    ("model", "endpoint"),
    [
        ("jumpstart/my-endpoint", "my-endpoint"),
        ("openai/my-endpoint", "my-endpoint"),
        ("my-jumpstart/endpoint", "my-jumpstart/endpoint"),
        ("my-endpoint", "my-endpoint"),
    ],
)
def test_endpoint_name_strips_only_a_leading_route(model: str, endpoint: str) -> None:
    assert SagemakerEmbeddingConfig.get_endpoint_name(model) == endpoint


@pytest.mark.parametrize(
    "body",
    [
        {"embedding": [0.25, -0.5]},
        [[0.25, -0.5]],
        {"data": [{"index": 0, "embedding": [0.25, -0.5]}]},
        {"embedding": "AACAPg=="},
    ],
)
def test_a_response_that_is_not_the_jumpstart_shape_raises(body: object) -> None:
    config: Final = SagemakerEmbeddingConfig.get_model_config(f"jumpstart/{ENDPOINT}")

    with pytest.raises(SagemakerError) as raised:
        config.transform_embedding_response(
            model=ENDPOINT,
            raw_response=httpx.Response(200, json=body),
            model_response=EmbeddingResponse(),
            logging_obj=MagicMock(),
            api_key=None,
            request_data={"text_inputs": ["hello"], "mode": "embedding"},
            optional_params={},
            litellm_params={},
        )

    assert raised.value.status_code == 422
    assert "Expected {'embedding': [[...]]}" in raised.value.message


@pytest.mark.parametrize("request_data", [None, {}, {"text_inputs": [1985, 505]}])
def test_usage_is_zero_when_the_request_has_no_text_to_count(request_data: Mapping[str, object] | None) -> None:
    config: Final = SagemakerEmbeddingConfig.get_model_config(f"jumpstart/{ENDPOINT}")

    result: Final = config.transform_embedding_response(
        model=ENDPOINT,
        raw_response=httpx.Response(200, json={"embedding": VECTORS[:1]}),
        model_response=EmbeddingResponse(),
        logging_obj=MagicMock(),
        api_key=None,
        request_data=request_data,
        optional_params={},
        litellm_params={},
    )

    assert result.usage is not None
    assert (result.usage.prompt_tokens, result.usage.total_tokens) == (0, 0)
    assert [row["embedding"] for row in result.data] == VECTORS[:1]


def test_config_reports_errors_as_sagemaker_errors_and_sends_json() -> None:
    config: Final = SagemakerEmbeddingConfig.get_model_config(f"jumpstart/{ENDPOINT}")

    error: Final = config.get_error_class("container said no", 424, {})
    headers: Final = config.validate_environment(
        headers={}, model=ENDPOINT, messages=[], optional_params={}, litellm_params={}
    )

    assert isinstance(error, SagemakerError)
    assert (error.status_code, error.message) == (424, "container said no")
    assert headers == {"Content-Type": "application/json"}
