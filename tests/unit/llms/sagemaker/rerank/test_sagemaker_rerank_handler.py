import asyncio
import hashlib
import json
import logging
import math
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import httpx2 as httpx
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


def test_neither_model_id_nor_extra_headers_pick_an_inference_component_or_variant() -> None:
    captured: Final[list[httpx.Request]] = []

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        model_id="bge-reranker-component",
        extra_headers={
            "X-Amzn-SageMaker-Inference-Component": "other-component",
            "X-Amzn-SageMaker-Target-Variant": "other-variant",
            "X-Request-Tag": "nightly-eval",
        },
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert not [name for name in request.headers if name.lower().startswith("x-amzn-sagemaker-")]
    assert "x-amzn-sagemaker-" not in request.headers["authorization"]
    assert request.headers["x-request-tag"] == "nightly-eval"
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


def test_a_null_caller_header_is_left_out_and_a_number_is_sent_as_text() -> None:
    captured: Final[list[httpx.Request]] = []

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        extra_headers={"X-Trace-Id": None, "X-Retry-Count": 3},
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert "x-trace-id" not in request.headers
    assert request.headers["x-retry-count"] == "3"
    assert _verified_sigv4_scope(request) == "eu-west-1/sagemaker"


def _batched_documents() -> tuple[str, ...]:
    return tuple(f"Filler passage number {index}." for index in range(70))


_RELEVANT_SCORES: Final = {5: 0.91, 40: 0.95, 65: 0.83}


def _scoring_endpoint(
    captured: list[httpx.Request], documents: tuple[str, ...]
) -> Callable[[httpx.Request], httpx.Response]:
    scores_by_text: Final = {text: _RELEVANT_SCORES.get(index, 0.01) for index, text in enumerate(documents)}

    def score(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        texts: Final = json.loads(request.content)["texts"]
        ranked: Final = sorted(enumerate(texts), key=lambda pair: scores_by_text[pair[1]], reverse=True)
        return httpx.Response(200, json=[{"index": index, "score": scores_by_text[text]} for index, text in ranked])

    return score


def _expected_batched_results(documents: tuple[str, ...]) -> list[dict[str, object]]:
    return [
        {"index": 40, "relevance_score": 0.95, "document": {"text": documents[40]}},
        {"index": 5, "relevance_score": 0.91, "document": {"text": documents[5]}},
        {"index": 65, "relevance_score": 0.83, "document": {"text": documents[65]}},
    ]


def test_more_documents_than_tei_takes_per_call_are_sent_in_signed_batches_of_32_and_ranked_together() -> None:
    documents: Final = _batched_documents()
    captured: Final[list[httpx.Request]] = []

    response: Final = litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=list(documents),
        top_n=3,
        return_documents=True,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_scoring_endpoint(captured, documents)))),
    )

    assert [json.loads(request.content) for request in captured] == [
        {"query": _QUERY, "texts": list(documents[0:32])},
        {"query": _QUERY, "texts": list(documents[32:64])},
        {"query": _QUERY, "texts": list(documents[64:70])},
    ]
    assert [_verified_sigv4_scope(request) for request in captured] == ["eu-west-1/sagemaker"] * 3
    assert response.results == _expected_batched_results(documents)


@pytest.mark.asyncio
async def test_async_rerank_sends_every_batch_and_ranks_them_together() -> None:
    documents: Final = _batched_documents()
    captured: Final[list[httpx.Request]] = []
    async_client: Final = httpx.AsyncClient(transport=httpx.MockTransport(_scoring_endpoint(captured, documents)))

    response: Final = await litellm.arerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=list(documents),
        top_n=3,
        return_documents=True,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=AsyncHTTPHandler(client=async_client),
    )
    await async_client.aclose()

    assert sorted(len(json.loads(request.content)["texts"]) for request in captured) == [6, 32, 32]
    assert all(_verified_sigv4_scope(request) == "eu-west-1/sagemaker" for request in captured)
    assert response.results == _expected_batched_results(documents)


@pytest.mark.asyncio
async def test_async_rerank_waits_for_each_batch_before_sending_the_next() -> None:
    documents: Final = _batched_documents()
    captured: Final[list[httpx.Request]] = []
    score: Final = _scoring_endpoint(captured, documents)
    open_calls: Final[set[int]] = set()
    open_calls_seen_by_each_call: Final[list[int]] = []

    async def score_after_yielding(request: httpx.Request) -> httpx.Response:
        open_calls.add(id(request))
        open_calls_seen_by_each_call.append(len(open_calls))
        await asyncio.sleep(0)
        open_calls.discard(id(request))
        return score(request)

    async_client: Final = httpx.AsyncClient(transport=httpx.MockTransport(score_after_yielding))
    response: Final = await litellm.arerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=list(documents),
        top_n=3,
        return_documents=True,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=AsyncHTTPHandler(client=async_client),
    )
    await async_client.aclose()

    assert open_calls_seen_by_each_call == [1, 1, 1]
    assert response.results == _expected_batched_results(documents)


@pytest.mark.asyncio
async def test_a_failed_batch_stops_the_async_batches_after_it() -> None:
    captured: Final[list[httpx.Request]] = []

    async def reject_after_yielding(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        await asyncio.sleep(0)
        return httpx.Response(400, json={"error": "Input validation error", "error_type": "Validation"})

    async_client: Final = httpx.AsyncClient(transport=httpx.MockTransport(reject_after_yielding))
    with pytest.raises(litellm.BadRequestError):
        await litellm.arerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            documents=list(_batched_documents()),
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            client=AsyncHTTPHandler(client=async_client),
        )
    await async_client.aclose()

    assert [len(json.loads(request.content)["texts"]) for request in captured] == [32]


_SLOW_REPLY_SECONDS: Final = 1.05


def _signed_at(request: httpx.Request) -> float:
    return datetime.strptime(request.headers["x-amz-date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc).timestamp()


def test_each_sync_batch_is_signed_after_the_previous_reply_so_slow_batches_keep_a_valid_signature() -> None:
    documents: Final = _batched_documents()[:33]
    captured: Final[list[httpx.Request]] = []
    score: Final = _scoring_endpoint(captured, documents)
    replied_at: Final[list[float]] = []

    def score_slowly(request: httpx.Request) -> httpx.Response:
        time.sleep(_SLOW_REPLY_SECONDS)
        replied_at.append(time.time())
        return score(request)

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=list(documents),
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(score_slowly))),
    )

    first, second = captured
    assert _signed_at(second) >= math.floor(replied_at[0]) > _signed_at(first)
    assert _verified_sigv4_scope(second) == "eu-west-1/sagemaker"


@pytest.mark.asyncio
async def test_each_async_batch_is_signed_after_the_previous_reply_so_slow_batches_keep_a_valid_signature() -> None:
    documents: Final = _batched_documents()[:33]
    captured: Final[list[httpx.Request]] = []
    score: Final = _scoring_endpoint(captured, documents)
    replied_at: Final[list[float]] = []

    async def score_slowly(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(_SLOW_REPLY_SECONDS)
        replied_at.append(time.time())
        return score(request)

    async_client: Final = httpx.AsyncClient(transport=httpx.MockTransport(score_slowly))
    await litellm.arerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=list(documents),
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=AsyncHTTPHandler(client=async_client),
    )
    await async_client.aclose()

    first, second = captured
    assert _signed_at(second) >= math.floor(replied_at[0]) > _signed_at(first)
    assert _verified_sigv4_scope(second) == "eu-west-1/sagemaker"


_TIMED_REPLY_SECONDS: Final = 1000.0
_TIMEOUT_FOR_BOTH_BATCHES: Final = _TIMED_REPLY_SECONDS * 4
_TIMEOUT_FOR_ONE_BATCH: Final = _TIMED_REPLY_SECONDS / 2


class _SkippableClock:
    """The real monotonic clock plus whatever a test skipped, so a reply can take 1000 seconds without the test waiting."""

    def __init__(self) -> None:
        self._real: Final = time.monotonic
        self._skipped = 0.0

    def monotonic(self) -> float:
        return self._real() + self._skipped

    def skip(self, seconds: float) -> None:
        self._skipped += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _SkippableClock:
    skippable: Final = _SkippableClock()
    monkeypatch.setattr(time, "monotonic", skippable.monotonic)
    return skippable


def _read_timeout(request: httpx.Request) -> float:
    return request.extensions["timeout"]["read"]


def _sync_rerank_of_33_slow_documents(timeout: float, captured: list[httpx.Request], clock: _SkippableClock) -> None:
    documents: Final = _batched_documents()[:33]
    score: Final = _scoring_endpoint(captured, documents)

    def score_slowly(request: httpx.Request) -> httpx.Response:
        clock.skip(_TIMED_REPLY_SECONDS)
        return score(request)

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=list(documents),
        timeout=timeout,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(score_slowly))),
    )


async def _async_rerank_of_33_slow_documents(
    timeout: float, captured: list[httpx.Request], clock: _SkippableClock
) -> None:
    documents: Final = _batched_documents()[:33]
    score: Final = _scoring_endpoint(captured, documents)

    async def score_slowly(request: httpx.Request) -> httpx.Response:
        clock.skip(_TIMED_REPLY_SECONDS)
        return score(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(score_slowly)) as async_client:
        await litellm.arerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            documents=list(documents),
            timeout=timeout,
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            client=AsyncHTTPHandler(client=async_client),
        )


def test_each_sync_batch_gets_only_the_time_left_of_the_timeout(clock: _SkippableClock) -> None:
    captured: Final[list[httpx.Request]] = []

    _sync_rerank_of_33_slow_documents(_TIMEOUT_FOR_BOTH_BATCHES, captured, clock)

    first, second = captured
    assert _read_timeout(first) <= _TIMEOUT_FOR_BOTH_BATCHES
    assert _read_timeout(second) <= _TIMEOUT_FOR_BOTH_BATCHES - _TIMED_REPLY_SECONDS


def test_a_sync_rerank_whose_timeout_runs_out_between_batches_answers_timeout_without_sending_the_rest(
    clock: _SkippableClock,
) -> None:
    captured: Final[list[httpx.Request]] = []

    with pytest.raises(litellm.Timeout):
        _sync_rerank_of_33_slow_documents(_TIMEOUT_FOR_ONE_BATCH, captured, clock)

    assert len(captured) == 1


@pytest.mark.asyncio
async def test_each_async_batch_gets_only_the_time_left_of_the_timeout(clock: _SkippableClock) -> None:
    captured: Final[list[httpx.Request]] = []

    await _async_rerank_of_33_slow_documents(_TIMEOUT_FOR_BOTH_BATCHES, captured, clock)

    first, second = captured
    assert _read_timeout(first) <= _TIMEOUT_FOR_BOTH_BATCHES
    assert _read_timeout(second) <= _TIMEOUT_FOR_BOTH_BATCHES - _TIMED_REPLY_SECONDS


@pytest.mark.asyncio
async def test_an_async_rerank_whose_timeout_runs_out_between_batches_answers_timeout_without_sending_the_rest(
    clock: _SkippableClock,
) -> None:
    captured: Final[list[httpx.Request]] = []

    with pytest.raises(litellm.Timeout):
        await _async_rerank_of_33_slow_documents(_TIMEOUT_FOR_ONE_BATCH, captured, clock)

    assert len(captured) == 1


_REFRESH_GIVES_UP_AFTER_SECONDS: Final = 30
_CREDENTIAL_PROCESS_HELD_BY_THE_EVENT_LOOP: Final = f"""
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

here = Path(__file__).parent
(here / f"refreshing-{{os.getpid()}}").touch()
gives_up_at = time.monotonic() + {_REFRESH_GIVES_UP_AFTER_SECONDS}
while not (here / f"event_loop_ran-{{os.getpid()}}").exists():
    if time.monotonic() > gives_up_at:
        sys.exit("the event loop did not run while the credentials were refreshing")
    time.sleep(0.01)
print(json.dumps({{
    "Version": 1,
    "AccessKeyId": "{_ACCESS_KEY}",
    "SecretAccessKey": "{_SECRET_KEY}",
    "SessionToken": "unit-test-session-token",
    "Expiration": (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat(),
}}))
"""


async def _let_every_refresh_finish_from_the_event_loop(directory: Path, rerank: "asyncio.Future[object]") -> None:
    while not rerank.done():
        for refreshing in directory.glob("refreshing-*"):
            (directory / refreshing.name.replace("refreshing", "event_loop_ran")).touch()
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_async_rerank_signs_off_the_event_loop_so_a_slow_credential_refresh_does_not_stall_it(
    tmp_path: Path,
) -> None:
    credential_process: Final = tmp_path / "slow_credentials.py"
    credential_process.write_text(_CREDENTIAL_PROCESS_HELD_BY_THE_EVENT_LOOP)
    (tmp_path / "config").write_text(
        f"[profile slow-refresh]\ncredential_process = {sys.executable} {credential_process}\n"
    )
    captured: Final[list[httpx.Request]] = []
    async_client: Final = httpx.AsyncClient(transport=_endpoint(captured, _tei_reply))
    await litellm.arerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=AsyncHTTPHandler(client=async_client),
    )

    rerank: Final = asyncio.ensure_future(
        litellm.arerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            documents=_DOCUMENTS,
            aws_region_name="eu-west-1",
            aws_profile_name="slow-refresh",
            client=AsyncHTTPHandler(client=async_client),
        )
    )
    await _let_every_refresh_finish_from_the_event_loop(tmp_path, rerank)
    await rerank
    await async_client.aclose()

    _, request = captured
    assert _verified_sigv4_scope(request) == "eu-west-1/sagemaker"


def test_tei_options_the_caller_sets_reach_every_batch() -> None:
    documents: Final = _batched_documents()[:40]
    captured: Final[list[httpx.Request]] = []

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=list(documents),
        truncate=True,
        truncation_direction="Left",
        raw_scores=True,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_scoring_endpoint(captured, documents)))),
    )

    tei_options: Final = {"truncate": True, "truncation_direction": "Left", "raw_scores": True}
    assert [json.loads(request.content) for request in captured] == [
        {"query": _QUERY, "texts": list(documents[0:32]), **tei_options},
        {"query": _QUERY, "texts": list(documents[32:40]), **tei_options},
    ]


@pytest.mark.parametrize(
    "request_tei_rejects",
    [{"documents": []}, {"documents": _DOCUMENTS, "truncation_direction": "Middle"}],
)
def test_a_request_tei_would_reject_answers_400_without_calling_the_endpoint(
    request_tei_rejects: dict[str, object],
) -> None:
    captured: Final[list[httpx.Request]] = []

    with pytest.raises(litellm.BadRequestError) as raised:
        litellm.rerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
            **request_tei_rejects,
        )

    assert raised.value.status_code == 400
    assert "validation error" not in str(raised.value)
    assert captured == []


def test_sagemaker_base_url_replaces_the_regional_url() -> None:
    captured: Final[list[httpx.Request]] = []
    private_url: Final = (
        "https://vpce-0abc.runtime.sagemaker.eu-west-1.vpce.amazonaws.com/endpoints/bge-reranker/invocations"
    )

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        sagemaker_base_url=private_url,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert str(request.url) == private_url
    assert _verified_sigv4_scope(request) == "eu-west-1/sagemaker"


def test_sagemaker_base_url_wins_over_api_base_like_sagemaker_chat() -> None:
    captured: Final[list[httpx.Request]] = []
    private_url: Final = (
        "https://vpce-0abc.runtime.sagemaker.eu-west-1.vpce.amazonaws.com/endpoints/bge-reranker/invocations"
    )

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        sagemaker_base_url=private_url,
        api_base="https://gateway.example.com/rerank",
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert str(request.url) == private_url


def test_the_global_litellm_api_base_does_not_receive_signed_sagemaker_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "api_base", "https://another-provider.example.com/v1")
    captured: Final[list[httpx.Request]] = []

    litellm.rerank(
        model="sagemaker/bge-reranker",
        query=_QUERY,
        documents=_DOCUMENTS,
        aws_region_name="eu-west-1",
        aws_access_key_id=_ACCESS_KEY,
        aws_secret_access_key=_SECRET_KEY,
        client=HTTPHandler(client=httpx.Client(transport=_endpoint(captured, _tei_reply))),
    )

    (request,) = captured
    assert str(request.url) == _EU_WEST_1_INVOCATIONS


@pytest.mark.parametrize(
    "reply",
    [
        {"error": "Model is overloaded"},
        [{"index": 0}],
        [{"index": -1, "score": 0.5}],
        [{"index": 3, "score": 0.5}],
        [],
        [{"index": 0, "score": 0.5}, {"index": 1, "score": 0.4}],
        [{"index": 0, "score": 0.5}, {"index": 0, "score": 0.4}, {"index": 1, "score": 0.3}],
    ],
)
def test_a_reply_that_is_not_a_tei_rerank_list_answers_502_bad_gateway(reply: object) -> None:
    with pytest.raises(litellm.BadGatewayError) as raised:
        litellm.rerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            documents=_DOCUMENTS,
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            client=HTTPHandler(client=httpx.Client(transport=_endpoint([], lambda: httpx.Response(200, json=reply)))),
        )

    assert raised.value.status_code == 502
    assert "did not return a TEI rerank list" in str(raised.value)
    assert "validation error" not in str(raised.value)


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


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))


def _rejecting_the_signature(request: httpx.Request) -> httpx.Response:
    canonical_request: Final = (
        f"POST\n{request.url.path}\n\nhost:{request.url.host}\n"
        f"x-amz-security-token:{request.headers['x-amz-security-token']}\n\nhost;x-amz-security-token\n"
        f"{hashlib.sha256(request.content).hexdigest()}"
    )
    return httpx.Response(
        403,
        json={
            "message": "The request signature we calculated does not match the signature you provided."
            f"\n\nThe Canonical String for this request should have been\n'{canonical_request}'\n"
        },
    )


def test_a_signature_rejection_keeps_the_signing_details_out_of_the_error() -> None:
    with pytest.raises(litellm.PermissionDeniedError) as raised:
        litellm.rerank(
            model="sagemaker/bge-reranker",
            query=_QUERY,
            documents=_DOCUMENTS,
            aws_region_name="eu-west-1",
            aws_access_key_id=_ACCESS_KEY,
            aws_secret_access_key=_SECRET_KEY,
            aws_session_token=_AWS_SESSION_TOKEN,
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_rejecting_the_signature))),
        )

    reported: Final = f"{raised.value}{raised.value.response.text}"
    signing_details: Final = (_AWS_SESSION_TOKEN, "x-amz-security-token:", "host;x-amz-security-token")
    assert raised.value.status_code == 403
    assert "should have been\\nREDACTED" in raised.value.message
    assert [detail for detail in signing_details if detail in reported] == []
    assert re.search("[0-9a-f]{64}", reported) is None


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
