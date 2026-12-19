import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Final

import httpx
import openai
import pytest
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

_ACCESS_KEY: Final = "unit-test-access-key"
_SECRET_KEY: Final = "unit-test-secret-key"
_QUERY: Final = "Which city is the capital of France?"
_DOCUMENTS: Final = ["Carson City is the capital of Nevada.", "Paris is the capital of France.", "Pandas eat bamboo."]
_TEI_REPLY: Final = [
    {"index": 1, "score": 0.97259945},
    {"index": 0, "score": 0.00405077},
    {"index": 2, "score": 0.000949522},
]
_EU_WEST_1_INVOCATIONS: Final = "https://runtime.sagemaker.eu-west-1.amazonaws.com/endpoints/bge-reranker/invocations"


@pytest.fixture(autouse=True)
def _no_ambient_aws(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    for name in (
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_REGION",
        "AWS_REGION_NAME",
        "AWS_DEFAULT_REGION",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


def _endpoint(captured: list[httpx.Request], reply: Callable[[], httpx.Response]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return reply()

    return httpx.MockTransport(handle)


def _tei_reply() -> httpx.Response:
    return httpx.Response(200, json=_TEI_REPLY)


def _verified_sigv4_scope(request: httpx.Request) -> str:
    authorization: Final = request.headers["authorization"].removeprefix("AWS4-HMAC-SHA256 ")
    credential, signed_headers, signature = authorization.split(", ")
    _, _, region, service, _ = credential.removeprefix("Credential=").split("/")
    header_names: Final = signed_headers.removeprefix("SignedHeaders=").split(";")
    replay: Final = AWSRequest(
        method=request.method,
        url=str(request.url),
        data=request.content,
        headers={name: request.headers[name] for name in header_names if name != "host"},
    )
    replay.context["timestamp"] = request.headers["x-amz-date"]
    signer: Final = SigV4Auth(Credentials(_ACCESS_KEY, _SECRET_KEY), service, region)
    expected: Final = signer.signature(signer.string_to_sign(replay, signer.canonical_request(replay)), replay)
    return f"{region}/{service}" if signature.removeprefix("Signature=") == expected else "signature does not verify"


def test_rerank_posts_the_tei_body_to_the_regional_endpoint_signed_for_sagemaker() -> None:
    captured: Final[list[httpx.Request]] = []

    response: Final = litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        top_n=2,
        return_documents=True,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert str(request.url) == _EU_WEST_1_INVOCATIONS
    assert json.loads(request.content) == {"query": _QUERY, "texts": _DOCUMENTS}
    assert _verified_sigv4_scope(request) == "eu-west-1/sagemaker"
    assert response.results == [
        {"index": 1, "relevance_score": 0.97259945, "document": {"text": _DOCUMENTS[1]}},
        {"index": 0, "relevance_score": 0.00405077, "document": {"text": _DOCUMENTS[0]}},
    ]


@pytest.mark.asyncio
async def test_arerank_posts_the_tei_body_to_the_regional_endpoint_signed_for_sagemaker() -> None:
    captured: Final[list[httpx.Request]] = []
    async_client: Final = httpx.AsyncClient(transport=_endpoint(captured, _tei_reply))

    response: Final = await litellm.arerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        top_n=1,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=AsyncHTTPHandler(client=async_client),
    )
    await async_client.aclose()

    (request,) = captured
    assert str(request.url) == _EU_WEST_1_INVOCATIONS
    assert json.loads(request.content) == {"query": _QUERY, "texts": _DOCUMENTS}
    assert _verified_sigv4_scope(request) == "eu-west-1/sagemaker"
    assert response.results == [{"index": 1, "relevance_score": 0.97259945}]


def test_bedrock_bearer_token_in_the_environment_does_not_replace_sigv4_for_sagemaker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bearer_token: Final = "unit-test-bedrock-bearer"
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", bearer_token)
    captured: Final[list[httpx.Request]] = []

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        aws_region_name="us-east-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert _verified_sigv4_scope(request) == "us-east-1/sagemaker"
    assert all(bearer_token not in value for value in request.headers.values()), dict(request.headers)


def test_model_id_is_sent_as_the_signed_inference_component_header() -> None:
    captured: Final[list[httpx.Request]] = []

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        model_id="bge-reranker-component",
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert request.headers["x-amzn-sagemaker-inference-component"] == "bge-reranker-component"
    assert "x-amzn-sagemaker-inference-component" in request.headers["authorization"]
    assert _verified_sigv4_scope(request) == "eu-west-1/sagemaker"


def test_caller_headers_reach_the_endpoint_and_api_base_replaces_the_regional_url() -> None:
    captured: Final[list[httpx.Request]] = []
    api_base: Final = "https://sagemaker-gateway.example.com/endpoints/bge-reranker/invocations"

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        api_base=api_base,
        extra_headers={"X-Request-Tag": "nightly-eval"},
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert str(request.url) == api_base
    assert request.headers["x-request-tag"] == "nightly-eval"
    assert _verified_sigv4_scope(request) == "eu-west-1/sagemaker"


@pytest.mark.parametrize(
    ("status_code", "exception_class"),
    [(400, litellm.BadRequestError), (429, litellm.RateLimitError)],
)
def test_an_upstream_error_status_surfaces_with_that_status_and_the_endpoint_message(
    status_code: int, exception_class: type[openai.APIStatusError]
) -> None:
    captured: Final[list[httpx.Request]] = []
    tei_error: Final = "Input validation error: `texts` cannot be empty"
    error_body: Final = {"error": tei_error, "error_type": "Validation"}

    with pytest.raises(exception_class) as raised:
        litellm.rerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            documents=_DOCUMENTS,
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            client=HTTPHandler(
                client=httpx.Client(transport=_endpoint(captured, lambda: httpx.Response(status_code, json=error_body)))
            ),
        )

    assert raised.value.status_code == status_code
    assert tei_error in str(raised.value)


def test_an_endpoint_timeout_surfaces_as_a_408_timeout() -> None:
    def time_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("endpoint did not answer", request=request)

    with pytest.raises(litellm.Timeout) as raised:
        litellm.rerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            documents=_DOCUMENTS,
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(time_out))),
        )

    assert raised.value.status_code == 408


_PARAMS_TEI_LACKS: Final = [
    {"rank_fields": ["text"]},
    {"max_chunks_per_doc": 4},
    {"max_tokens_per_doc": 512},
    {"instruction": "Rank by relevance to geography"},
]


@pytest.mark.parametrize("param_tei_lacks", _PARAMS_TEI_LACKS)
def test_a_param_tei_lacks_answers_400_without_drop_params(param_tei_lacks: dict[str, object]) -> None:
    captured: Final[list[httpx.Request]] = []

    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        litellm.rerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            documents=_DOCUMENTS,
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
            **param_tei_lacks,
        )

    assert raised.value.status_code == 400
    assert next(iter(param_tei_lacks)) in str(raised.value)
    assert captured == []


@pytest.mark.parametrize("param_tei_lacks", _PARAMS_TEI_LACKS)
def test_drop_params_drops_a_param_tei_lacks(param_tei_lacks: dict[str, object]) -> None:
    captured: Final[list[httpx.Request]] = []

    response: Final = litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        drop_params=True,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
        **param_tei_lacks,
    )

    (request,) = captured
    assert json.loads(request.content) == {"query": _QUERY, "texts": _DOCUMENTS}
    assert [result["index"] for result in response.results] == [1, 0, 2]


def test_an_endpoint_missing_from_the_cost_map_costs_nothing_and_logs_no_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR):
        response: Final = litellm.rerank(
            model="sagemaker/endpoint-not-in-the-cost-map",
            query=_QUERY,
            documents=_DOCUMENTS,
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            client=HTTPHandler(client=httpx.Client(transport=_endpoint([], _tei_reply))),
        )

    assert response._hidden_params["response_cost"] == 0.0
    assert [record.getMessage() for record in caplog.records] == []
