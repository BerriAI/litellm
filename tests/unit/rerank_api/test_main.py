import asyncio
import json
import logging
import queue
import threading
from collections.abc import Mapping
from datetime import datetime
from functools import reduce
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx


import litellm
from litellm.caching.caching import Cache
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.secret_redaction import REDACTED
from litellm.litellm_core_utils import sensitive_data_masker
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.rerank import RerankResponse
from litellm.utils import ProviderConfigManager

MARKER_QUERY = "MARKER_QUERY_do_not_log_at_info"
MARKER_DOC = "MARKER_DOC_sensitive_customer_text"
COHERE_RERANK_RESPONSE: Final = {
    "id": "rerank-1",
    "results": [
        {"index": 0, "relevance_score": 0.95, "document": {"text": "hello"}},
        {"index": 1, "relevance_score": 0.1, "document": {"text": "world"}},
    ],
    "meta": {"api_version": {"version": "2"}, "billed_units": {"search_units": 1}},
}


class RespxAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, router: respx.MockRouter) -> None:
        self.router = router

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.router.async_handler(request)


async def _cohere_rerank(sync_mode: bool, router: respx.MockRouter, top_n: int | None) -> RerankResponse:
    if sync_mode:
        return litellm.rerank(
            model="cohere/rerank-v4.0-pro",
            query="hello",
            documents=["hello", "world"],
            top_n=top_n,
            api_key="test-api-key",
        )
    client: Final = AsyncHTTPHandler(transport=RespxAsyncTransport(router))
    response: Final = await litellm.arerank(
        model="cohere/rerank-v4.0-pro",
        query="hello",
        documents=["hello", "world"],
        top_n=top_n,
        api_key="test-api-key",
        client=client,
    )
    await client.client.aclose()
    return response


def _mock_cohere_response() -> MagicMock:
    mock_response = MagicMock()

    def return_val():
        return {
            "id": "cmpl-mockid",
            "results": [{"index": 0, "relevance_score": 0.95}],
            "meta": {
                "api_version": {"version": "1.0"},
                "billed_units": {"search_units": 1},
            },
        }

    mock_response.json = return_val
    mock_response.headers = {"key": "value"}
    mock_response.status_code = 200
    return mock_response


def test_rerank_does_not_log_request_content_at_info(caplog):
    """Regression for #32525: rerank must not emit query/documents to logs at INFO.

    The mapped ``optional_rerank_params`` (which always contains ``query`` and
    ``documents``) bypasses ``turn_off_message_logging`` / ``redact_messages``,
    so logging it at INFO leaks raw request content into stdout and any log sink.
    """
    litellm.cohere_key = "test_api_key"
    caplog.set_level(logging.DEBUG, logger="LiteLLM")

    with patch(
        "litellm.llms.custom_httpx.http_handler.HTTPHandler.post",
        return_value=_mock_cohere_response(),
    ):
        litellm.rerank(
            model="cohere/rerank-english-v3.0",
            query=MARKER_QUERY,
            documents=[MARKER_DOC, "unrelated"],
            top_n=2,
        )

    litellm_records = [r for r in caplog.records if r.name == "LiteLLM"]

    info_or_above = [
        r.getMessage()
        for r in litellm_records
        if r.levelno >= logging.INFO and (MARKER_QUERY in r.getMessage() or MARKER_DOC in r.getMessage())
    ]
    assert not info_or_above, f"rerank leaked request content at INFO+: {info_or_above}"

    optional_params_logs = [r for r in litellm_records if "optional_rerank_params" in r.getMessage()]
    assert optional_params_logs, "expected the optional_rerank_params line to be logged"
    assert all(r.levelno == logging.DEBUG for r in optional_params_logs), (
        "optional_rerank_params must be logged at DEBUG, not INFO"
    )


TOGETHER_RERANK_BODY = {
    "id": "rerank-mock-id",
    "results": [{"index": 0, "relevance_score": 0.95}],
    "usage": {"prompt_tokens": 10, "total_tokens": 10},
}


def test_together_rerank_defaults_to_together_ai_host(respx_mock: respx.MockRouter, monkeypatch):
    """Regression for the Together host migration: rerank used to hardcode
    https://api.together.xyz/v1/rerank. The default must now be api.together.ai."""
    monkeypatch.delenv("TOGETHER_AI_API_BASE", raising=False)

    mock_route = respx_mock.post("https://api.together.ai/v1/rerank")
    mock_route.return_value = httpx.Response(200, json=TOGETHER_RERANK_BODY)

    response = litellm.rerank(
        model="together_ai/mixedbread-ai/mxbai-rerank-large-v2",
        query=MARKER_QUERY,
        documents=[MARKER_DOC],
        api_key="fake-together-key",
    )

    assert mock_route.called
    assert response.results[0]["relevance_score"] == 0.95


def test_together_rerank_honors_api_base(respx_mock: respx.MockRouter):
    """Regression: a custom api_base was silently ignored by the Together rerank handler."""
    mock_route = respx_mock.post("https://custom-together.example/v1/rerank")
    mock_route.return_value = httpx.Response(200, json=TOGETHER_RERANK_BODY)

    litellm.rerank(
        model="together_ai/mixedbread-ai/mxbai-rerank-large-v2",
        query=MARKER_QUERY,
        documents=[MARKER_DOC],
        api_key="fake-together-key",
        api_base="https://custom-together.example/v1",
    )

    assert mock_route.called
    assert mock_route.calls[0].request.headers["authorization"] == "Bearer fake-together-key"


DASHSCOPE_RERANK_BODY = {
    "object": "list",
    "results": [{"index": 0, "relevance_score": 0.95}],
    "model": "qwen3-rerank",
    "id": "rerank-mock-id",
    "usage": {"total_tokens": 10},
}


def test_dashscope_rerank_defaults_to_live_rerank_route(respx_mock: respx.MockRouter, monkeypatch):
    """Regression for the dead default endpoint: get_llm_provider always returns the
    chat base for dashscope, which used to hijack rerank onto the dead
    /compatible-mode/v1/reranks route."""
    monkeypatch.delenv("DASHSCOPE_API_BASE", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_BASE_RERANK", raising=False)

    mock_route = respx_mock.post("https://dashscope.aliyuncs.com/compatible-api/v1/reranks")
    mock_route.return_value = httpx.Response(200, json=DASHSCOPE_RERANK_BODY)

    response = litellm.rerank(
        model="dashscope/qwen3-rerank",
        query=MARKER_QUERY,
        documents=[MARKER_DOC],
        api_key="fake-dashscope-key",
    )

    assert mock_route.called
    assert response.results[0]["relevance_score"] == 0.95


def test_dashscope_rerank_chat_env_base_keeps_host_and_rerank_route(respx_mock: respx.MockRouter, monkeypatch):
    """Regression: a chat-style DASHSCOPE_API_BASE must not hijack rerank onto the
    chat path, while its host (the region) is preserved."""
    monkeypatch.setenv("DASHSCOPE_API_BASE", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    monkeypatch.delenv("DASHSCOPE_API_BASE_RERANK", raising=False)

    mock_route = respx_mock.post("https://dashscope-intl.aliyuncs.com/compatible-api/v1/reranks")
    mock_route.return_value = httpx.Response(200, json=DASHSCOPE_RERANK_BODY)

    litellm.rerank(
        model="dashscope/qwen3-rerank",
        query=MARKER_QUERY,
        documents=[MARKER_DOC],
        api_key="fake-dashscope-key",
    )

    assert mock_route.called


def test_dashscope_rerank_explicit_api_base_wins(respx_mock: respx.MockRouter, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_BASE", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")

    mock_route = respx_mock.post("https://custom-rerank.example/v1/reranks")
    mock_route.return_value = httpx.Response(200, json=DASHSCOPE_RERANK_BODY)

    litellm.rerank(
        model="dashscope/qwen3-rerank",
        query=MARKER_QUERY,
        documents=[MARKER_DOC],
        api_key="fake-dashscope-key",
        api_base="https://custom-rerank.example/v1",
    )

    assert mock_route.called


DASHSCOPE_404_BODY = {
    "error": {
        "message": "The model `does-not-exist` does not exist or you do not have access to it.",
        "type": "invalid_request_error",
        "param": None,
        "code": "model_not_found",
    },
    "request_id": "mock-request-id",
}


def test_rerank_error_names_provider_and_keeps_body(respx_mock: respx.MockRouter, monkeypatch):
    """Regression for the rerank error path mapping with the unresolved provider param:
    a provider 404 surfaced as 'None - ' instead of naming the provider and its error body."""
    monkeypatch.delenv("DASHSCOPE_API_BASE", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_BASE_RERANK", raising=False)

    mock_route = respx_mock.post("https://dashscope.example/v1/reranks")
    mock_route.return_value = httpx.Response(404, json=DASHSCOPE_404_BODY)

    with pytest.raises(litellm.NotFoundError) as exc_info:
        litellm.rerank(
            model="dashscope/does-not-exist",
            query=MARKER_QUERY,
            documents=[MARKER_DOC],
            api_key="fake-dashscope-key",
            api_base="https://dashscope.example/v1",
        )

    assert mock_route.called
    assert "DashscopeException" in str(exc_info.value)
    assert "does not exist or you do not have access to it" in str(exc_info.value)
    assert "None - " not in str(exc_info.value)


@pytest.mark.asyncio
async def test_arerank_error_is_mapped_to_litellm_exception(respx_mock: respx.MockRouter, monkeypatch):
    """Regression for arerank's bare re-raise: provider errors escaped as raw
    provider exception classes instead of the mapped litellm exception contract."""
    monkeypatch.delenv("DASHSCOPE_API_BASE", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_BASE_RERANK", raising=False)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")

    mock_route = respx_mock.post("https://dashscope.example/v1/reranks")
    mock_route.return_value = httpx.Response(404, json=DASHSCOPE_404_BODY)

    with pytest.raises(litellm.NotFoundError) as exc_info:
        await litellm.arerank(
            model="dashscope/does-not-exist",
            query=MARKER_QUERY,
            documents=[MARKER_DOC],
            api_key="fake-dashscope-key",
            api_base="https://dashscope.example/v1",
        )

    assert mock_route.called
    assert "DashscopeException" in str(exc_info.value)
    assert "does not exist or you do not have access to it" in str(exc_info.value)
    assert "None - " not in str(exc_info.value)


@pytest.mark.asyncio
async def test_arerank_declared_authenticating_provider_skips_resolution(monkeypatch):
    """Regression for the event-loop hazard in arerank's provider pre-resolution:
    get_llm_provider runs the blocking OAuth device flow for github_copilot/chatgpt,
    so arerank must adopt the declared provider instead of resolving it, while the
    except path still maps with that declared provider."""
    from litellm.llms.base_llm.chat.transformation import BaseLLMException

    resolution_calls = []

    def record_resolution(*args, **kwargs):
        resolution_calls.append((args, kwargs))
        return "gpt-4o", "github_copilot", None, None

    def rerank_raises_provider_error(*args, **kwargs):
        raise BaseLLMException(status_code=401, message='{"error":"bad key"}')

    monkeypatch.setattr(litellm, "get_llm_provider", record_resolution)
    monkeypatch.setattr(
        "litellm.litellm_core_utils.llm_response_utils.get_api_base.get_llm_provider", record_resolution
    )
    monkeypatch.setattr("litellm.rerank_api.main.rerank", rerank_raises_provider_error)

    with pytest.raises(litellm.AuthenticationError) as exc_info:
        await litellm.arerank(
            model="github_copilot/gpt-4o",
            query=MARKER_QUERY,
            documents=[MARKER_DOC],
        )

    assert resolution_calls == []
    assert "Github_copilotException" in str(exc_info.value)
    assert "None - " not in str(exc_info.value)


@pytest.mark.asyncio
async def test_together_rerank_async_honors_env_api_base(respx_mock: respx.MockRouter, monkeypatch):
    """Regression: TOGETHER_AI_API_BASE was honored by chat but ignored by rerank."""
    monkeypatch.setenv("TOGETHER_AI_API_BASE", "https://env-together.example/v1")
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")

    mock_route = respx_mock.post("https://env-together.example/v1/rerank")
    mock_route.return_value = httpx.Response(200, json=TOGETHER_RERANK_BODY)

    response = await litellm.arerank(
        model="together_ai/mixedbread-ai/mxbai-rerank-large-v2",
        query=MARKER_QUERY,
        documents=[MARKER_DOC],
        api_key="fake-together-key",
    )

    assert mock_route.called
    assert response.results[0]["relevance_score"] == 0.95


def test_cohere_rerank_v2_client():
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    client = HTTPHandler()
    litellm.api_base = "http://localhost:4000"
    litellm.set_verbose = True

    text = "Hello there!"
    list_texts = ["Hello there!", "How are you?", "How do you do?"]

    rerank_model = "rerank-multilingual-v3.0"

    with patch.object(client, "post") as mock_post:
        mock_response = MagicMock()
        mock_response.text = json.dumps(
            {
                "id": "cmpl-mockid",
                "results": [
                    {"index": 0, "relevance_score": 0.95},
                    {"index": 1, "relevance_score": 0.75},
                    {"index": 2, "relevance_score": 0.65},
                ],
                "usage": {"prompt_tokens": 100, "total_tokens": 150},
            }
        )
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.json = lambda: json.loads(mock_response.text)

        mock_post.return_value = mock_response

        response = litellm.rerank(
            model=rerank_model,
            query=text,
            documents=list_texts,
            custom_llm_provider="cohere",
            max_tokens_per_doc=3,
            top_n=2,
            api_key="fake-api-key",
            client=client,
        )

        # Ensure Cohere API is called with the expected params
        mock_post.assert_called_once()
        assert mock_post.call_args.kwargs["url"] == "http://localhost:4000/v2/rerank"

        request_data = json.loads(mock_post.call_args.kwargs["data"])
        assert request_data["model"] == rerank_model
        assert request_data["query"] == text
        assert request_data["documents"] == list_texts
        assert request_data["max_tokens_per_doc"] == 3
        assert request_data["top_n"] == 2

        # Ensure litellm response is what we expect
        assert response["results"] == mock_response.json()["results"]


@pytest.mark.usefixtures("fake_provider_credentials")
def test_rerank_infer_region_from_model_arn(monkeypatch):

    mock_response = MagicMock()

    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    args = {
        "model": "bedrock/arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0",
        "query": "hello",
        "documents": ["hello", "world"],
    }

    def return_val():
        return {
            "results": [
                {"index": 0, "relevanceScore": 0.6716859340667725},
                {"index": 1, "relevanceScore": 0.0004994205664843321},
            ]
        }

    mock_response.json = return_val
    mock_response.headers = {"key": "value"}
    mock_response.status_code = 200

    client = HTTPHandler()

    with patch.object(client, "post", return_value=mock_response) as mock_post:
        litellm.rerank(
            model=args["model"],
            query=args["query"],
            documents=args["documents"],
            client=client,
        )

        mock_post.assert_called_once()
        print(f"mock_post.call_args: {mock_post.call_args.kwargs}")
        assert "us-west-2" in mock_post.call_args.kwargs["url"]
        assert "us-east-1" not in mock_post.call_args.kwargs["url"]


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_cohere_rerank_parses_results_from_provider_response(
    sync_mode: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post("https://api.cohere.com/v2/rerank")
    route.return_value = httpx.Response(200, json=COHERE_RERANK_RESPONSE)

    response: Final = await _cohere_rerank(sync_mode, respx_mock, top_n=2)

    assert response.model_dump() == COHERE_RERANK_RESPONSE


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_top_n", "provider_calls", "second_is_cache_hit"),
    [(2, 1, True), (None, 2, False)],
)
async def test_cohere_rerank_cache_hit_requires_identical_top_n(
    second_top_n: int | None,
    provider_calls: int,
    second_is_cache_hit: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    route: Final = respx_mock.post("https://api.cohere.com/v2/rerank")
    route.return_value = httpx.Response(200, json=COHERE_RERANK_RESPONSE)

    first_response: Final = await _cohere_rerank(True, respx_mock, top_n=2)
    second_response: Final = await _cohere_rerank(True, respx_mock, top_n=second_top_n)

    assert len(route.calls) == provider_calls
    assert ("cache_key" in second_response._hidden_params) is second_is_cache_hit
    assert second_response.results == first_response.results


@pytest.mark.respx(assert_all_called=True)
def test_cohere_rerank_completes_global_root_api_base_to_v2_route(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "api_base", "http://localhost:4000")
    route: Final = respx_mock.post("http://localhost:4000/v2/rerank")
    route.return_value = httpx.Response(200, json=COHERE_RERANK_RESPONSE)

    litellm.rerank(
        model="cohere/rerank-v4.0-pro",
        query="hello",
        documents=["hello", "world"],
        custom_llm_provider="cohere",
        api_key="test-api-key",
    )

    assert route.calls[0].request.url == "http://localhost:4000/v2/rerank"


@pytest.mark.respx(assert_all_called=True)
def test_cohere_rerank_sends_return_documents_and_preserves_text(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.cohere.com/v2/rerank")
    route.return_value = httpx.Response(200, json=COHERE_RERANK_RESPONSE)

    response: Final = litellm.rerank(
        model="cohere/rerank-v4.0-pro",
        query="hello",
        documents=["hello", "world"],
        return_documents=True,
        top_n=2,
        api_key="test-api-key",
    )

    request_body: Final = json.loads(route.calls[0].request.content)
    assert request_body == {
        "model": "rerank-v4.0-pro",
        "query": "hello",
        "documents": ["hello", "world"],
        "top_n": 2,
        "return_documents": True,
    }
    assert [result["document"]["text"] for result in response.results] == ["hello", "world"]


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("api_base", "endpoint"),
    [
        ("https://cohere.example/v1/rerank", "https://cohere.example/v1/rerank"),
        ("https://cohere.example", "https://cohere.example/v2/rerank"),
    ],
)
def test_cohere_rerank_custom_api_base_selects_versioned_route(
    api_base: str, endpoint: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(endpoint)
    route.return_value = httpx.Response(200, json=COHERE_RERANK_RESPONSE)

    litellm.rerank(
        model="cohere/rerank-v4.0-pro",
        query="hello",
        documents=["hello", "world"],
        top_n=2,
        api_base=api_base,
        api_key="test-api-key",
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "rerank-v4.0-pro",
        "query": "hello",
        "documents": ["hello", "world"],
        "top_n": 2,
        "return_documents": True,
    }


class _SuccessCostRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged = asyncio.Event()
        self.response_cost: object = None

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.response_cost = kwargs["response_cost"]
        self.logged.set()


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=True)
async def test_cohere_rerank_success_callback_receives_search_unit_cost(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder: Final = _SuccessCostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    route: Final = respx_mock.post("https://api.cohere.com/v2/rerank")
    route.return_value = httpx.Response(200, json=COHERE_RERANK_RESPONSE)

    response: Final = await _cohere_rerank(False, respx_mock, top_n=2)
    await asyncio.wait_for(recorder.logged.wait(), timeout=10)

    search_units: Final = COHERE_RERANK_RESPONSE["meta"]["billed_units"]["search_units"]
    expected_cost: Final = litellm.model_cost["rerank-v4.0-pro"]["input_cost_per_query"] * search_units
    assert expected_cost > 0
    assert recorder.response_cost == expected_cost
    assert response._hidden_params["response_cost"] == expected_cost


_CALLBACK_DEADLOCK_GUARD_SECONDS: Final = 30
_BILLED_SEARCH_UNITS: Final = 3
_COHERE_RERANK_RESPONSE_BILLING_SEARCH_UNITS: Final = {
    **COHERE_RERANK_RESPONSE,
    "meta": {"api_version": {"version": "2"}, "billed_units": {"search_units": _BILLED_SEARCH_UNITS}},
}


def _expected_rerank_cost() -> float:
    return litellm.model_cost["rerank-v4.0-pro"]["input_cost_per_query"] * _BILLED_SEARCH_UNITS


@pytest.mark.respx(assert_all_called=True)
def test_rerank_returns_cost_while_plain_success_callback_is_held_off_the_caller_thread(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post("https://api.cohere.com/v2/rerank").return_value = httpx.Response(
        200, json=_COHERE_RERANK_RESPONSE_BILLING_SEARCH_UNITS
    )
    entered: Final = threading.Event()
    release: Final = threading.Event()
    done: Final = threading.Event()
    ledger: Final[queue.SimpleQueue[tuple[int, object]]] = queue.SimpleQueue()

    def record_cost(
        kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        entered.set()
        try:
            if release.wait(_CALLBACK_DEADLOCK_GUARD_SECONDS):
                ledger.put((threading.get_ident(), kwargs["response_cost"]))
        finally:
            done.set()

    try:
        response: Final = litellm.rerank(
            model="cohere/rerank-v4.0-pro",
            query="hello",
            documents=["hello", "world"],
            api_key="test-api-key",
            success_callback=[record_cost],
        )
        returned_cost: Final = response._hidden_params.get("response_cost")
        assert entered.wait(_CALLBACK_DEADLOCK_GUARD_SECONDS)
        assert ledger.empty()
    finally:
        release.set()
        if entered.is_set():
            assert done.wait(_CALLBACK_DEADLOCK_GUARD_SECONDS)

    assert done.is_set()
    callback_thread, callback_cost = ledger.get_nowait()
    assert _expected_rerank_cost() > 0
    assert returned_cost == _expected_rerank_cost()
    assert callback_cost == returned_cost
    assert callback_thread != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.respx(assert_all_called=True)
async def test_arerank_returns_cost_while_async_success_callback_is_held(respx_mock: respx.MockRouter) -> None:
    respx_mock.post("https://api.cohere.com/v2/rerank").return_value = httpx.Response(
        200, json=_COHERE_RERANK_RESPONSE_BILLING_SEARCH_UNITS
    )
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    done: Final = asyncio.Event()
    ledger: Final[asyncio.Queue[object]] = asyncio.Queue()

    async def record_cost(
        kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        entered.set()
        try:
            await asyncio.wait_for(release.wait(), timeout=_CALLBACK_DEADLOCK_GUARD_SECONDS)
            ledger.put_nowait(kwargs["response_cost"])
        finally:
            done.set()

    client: Final = AsyncHTTPHandler(transport=RespxAsyncTransport(respx_mock))
    try:
        response: Final = await litellm.arerank(
            model="cohere/rerank-v4.0-pro",
            query="hello",
            documents=["hello", "world"],
            api_key="test-api-key",
            client=client,
            success_callback=[record_cost],
        )
        returned_cost: Final = response._hidden_params.get("response_cost")
        await asyncio.wait_for(entered.wait(), timeout=_CALLBACK_DEADLOCK_GUARD_SECONDS)
        assert ledger.empty()
    finally:
        release.set()
        try:
            if entered.is_set():
                await asyncio.wait_for(done.wait(), timeout=_CALLBACK_DEADLOCK_GUARD_SECONDS)
        finally:
            await client.client.aclose()

    assert done.is_set()
    callback_cost: Final = ledger.get_nowait()
    assert _expected_rerank_cost() > 0
    assert returned_cost == _expected_rerank_cost()
    assert callback_cost == returned_cost


def test_rerank_omits_instruction_that_is_not_a_string_from_the_provider_request(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("http://vllm.test/rerank")
    route.return_value = httpx.Response(200, json=COHERE_RERANK_RESPONSE)

    litellm.rerank(
        model="hosted_vllm/reranker",
        query="hello",
        documents=["hello", "world"],
        api_base="http://vllm.test",
        instruction=123,
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert sent == {
        "model": "reranker",
        "query": "hello",
        "documents": ["hello", "world"],
        "return_documents": True,
    }, sent


@pytest.mark.asyncio
async def test_arerank_resolves_provider_without_api_base_that_is_not_a_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.base_llm.chat.transformation import BaseLLMException

    resolved_api_bases: Final[list[object]] = []

    def record_resolution(*args: object, **kwargs: object) -> tuple[str, str, None, None]:
        resolved_api_bases.append(kwargs.get("api_base"))
        return "rerank-v4.0-pro", "cohere", None, None

    def rerank_raises_provider_error(*args: object, **kwargs: object) -> None:
        raise BaseLLMException(status_code=401, message='{"error":"bad key"}')

    monkeypatch.setattr(litellm, "get_llm_provider", record_resolution)
    monkeypatch.setattr("litellm.rerank_api.main.rerank", rerank_raises_provider_error)

    with pytest.raises(litellm.AuthenticationError):
        await litellm.arerank(model="cohere/rerank-v4.0-pro", query="hello", documents=["hello"], api_base=123)

    assert resolved_api_bases[0] is None, resolved_api_bases


_PER_CALL_IDENTIFIERS: Final = frozenset(("litellm_call_id", "litellm_logging_obj"))


def _without_per_call_identifiers(optional_params: object) -> dict[str, object]:
    return {name: value for name, value in dict(optional_params).items() if name not in _PER_CALL_IDENTIFIERS}


class _RerankCallbackParamsRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.optional_params: dict[str, dict[str, object]] = {}
        self.outcome_logged: Final = threading.Event()

    def log_pre_api_call(self, model: str, messages: object, kwargs: dict[str, object]) -> None:
        self.optional_params["pre_call"] = _without_per_call_identifiers(kwargs["optional_params"])

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.optional_params["success"] = _without_per_call_identifiers(kwargs["optional_params"])
        self.outcome_logged.set()

    def log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.optional_params["failure"] = _without_per_call_identifiers(kwargs["optional_params"])
        self.outcome_logged.set()


def _runtime_built_credential(provider: str) -> str:
    return "-".join(("rerank", provider, "credential", "that", "must", "stay", "out", "of", "callbacks"))


@pytest.mark.parametrize(
    ("model", "url", "expected_params"),
    [
        (
            "nvidia_nim/nvidia/rerank-qa-mistral-4b",
            "https://nim.example/v1/retrieval/nvidia/rerank-qa-mistral-4b/reranking",
            {
                "query": "hello",
                "documents": ["hello", "world"],
                "api_base": "https://nim.example",
                "return_documents": True,
                "top_k": 1,
                "top_n": 1,
                "truncate": "END",
            },
        ),
        (
            "nvidia_nim/ranking/nvidia/llama-3.2-nv-rerankqa-1b-v2",
            "https://nim.example/v1/ranking",
            {
                "query": "hello",
                "documents": ["hello", "world"],
                "api_base": "https://nim.example",
                "return_documents": True,
                "top_n": 1,
                "truncate": "END",
            },
        ),
    ],
)
@pytest.mark.parametrize(
    ("status_code", "event"), [(500, "failure"), (200, "success")], ids=["provider_error", "provider_success"]
)
def test_nvidia_nim_rerank_callbacks_receive_request_params_without_the_provider_key(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    url: str,
    expected_params: dict[str, object],
    status_code: int,
    event: str,
) -> None:
    recorder: Final = _RerankCallbackParamsRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post(url).return_value = httpx.Response(
        status_code, json={"rankings": [{"index": 0, "logit": 1.0}], "error": {"message": "provider failed"}}
    )

    def call_rerank() -> None:
        litellm.rerank(
            model=model,
            query="hello",
            documents=["hello", "world"],
            top_n=1,
            truncate="END",
            api_key=_runtime_built_credential("nvidia_nim"),
            api_base="https://nim.example",
        )

    if status_code == 200:
        call_rerank()
    else:
        with pytest.raises(litellm.InternalServerError):
            call_rerank()

    assert recorder.outcome_logged.wait(_CALLBACK_DEADLOCK_GUARD_SECONDS)
    assert recorder.optional_params == {"pre_call": expected_params, event: expected_params}, recorder.optional_params


_EVERY_CALLER_FIELD: Final = ("api_key", "extra_headers", "headers", "organization", "provider_specific_header")


@pytest.mark.parametrize(
    ("caller_fields", "expected_fields"),
    [(_EVERY_CALLER_FIELD, _EVERY_CALLER_FIELD), (("unknown",), ("*******",))],
    ids=["proxy_field_names", "unknown_field_name"],
)
@pytest.mark.parametrize(
    ("status_code", "event"), [(500, "failure"), (200, "success")], ids=["provider_error", "provider_success"]
)
def test_nvidia_nim_rerank_callbacks_keep_call_settings_and_get_nested_credentials_masked(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caller_fields: tuple[str, ...],
    expected_fields: tuple[str, ...],
    status_code: int,
    event: str,
) -> None:
    recorder: Final = _RerankCallbackParamsRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post("https://nim.example/v1/ranking").return_value = httpx.Response(
        status_code, json={"rankings": [{"index": 0, "logit": 1.0}], "error": {"message": "provider failed"}}
    )
    credential: Final = _runtime_built_credential("nvidia_nim")
    masked: Final = "*" * len(credential)
    documents: Final = [{"text": "hello", "key": "doc-1"}, {"text": "world", "key": "doc-2"}]
    proxy_identity: Final = {
        "user_api_key": "hashed-virtual-key",
        "user_api_key_hash": "hashed-virtual-key",
        "user_api_key_alias": "search-team-key",
        "user_api_key_team_id": "team-1",
        "user_api_key_user_id": "user-1",
        "user_api_key_object_permission_id": "key-permission-1",
        "user_api_key_team_object_permission_id": "team-permission-1",
        "user_api_key_request_route": "/v1/rerank",
    }
    metadata: Final = {
        "session_id": "thread-1",
        "cache_key": "search-results",
        "token_count": "7",
        "token_limit": "256",
        "return_token_count": "false",
        **proxy_identity,
        "user_api_key_matched_model_access_groups": ["search-team"],
        "user_api_key_exact_cache_partition": "c" * 64,
        "user_api_key_customer_usage": '{"customer_org_id":"org-1"}',
        "user_api_key_user_alias": "search-user",
        "user_api_key_budget_reset_at": "2027-01-01T00:00:00Z",
        "user_api_key_team_budget_reset_at": "2027-01-02T00:00:00Z",
        "user_api_key_user_budget_reset_at": "2027-01-03T00:00:00Z",
        "key_id": "caller-key-id",
        "requester_metadata": {"key_alias": "caller-alias", "mcp_access_groups": ["caller-group"]},
        "user_api_key_auth": {
            "key_alias": "search-team-key",
            "key_type": "llm_api",
            "key_id": "key-1",
            "key_rotation_at": "2027-02-01T00:00:00Z",
            "access_group_ids": ["group-1"],
            "matched_model_access_groups": ["search-team"],
            "object_permission": {
                "mcp_access_groups": ["mcp-group"],
                "agent_access_groups": ["agent-group"],
                "mcp_auth_profiles": {"github": "default"},
            },
            "token": credential,
            "api_key": credential,
            "key_name": credential,
            "committed_budget_spend": {"key": credential},
        },
        "headers": {"authorization": credential},
    }
    proxy_server_request: Final = {
        "method": "POST",
        "caller_credential_fields": caller_fields,
        "credential_fields": caller_fields,
        "headers": {"x-api-key": credential, "content-type": "application/json"},
        "token": credential,
        "body": {
            "model": "rerank",
            "query": "hello",
            "documents": documents,
            "pwd": credential,
            "metadata": metadata,
        },
    }

    def call_rerank() -> None:
        litellm.rerank(
            model="nvidia_nim/ranking/nvidia/llama-3.2-nv-rerankqa-1b-v2",
            query="hello",
            documents=documents,
            api_key=credential,
            api_base="https://nim.example",
            model_info={"access_groups": ["search-team"]},
            sort_key="score",
            partition_key="region",
            token_count=13,
            token_limit=128,
            return_token_count=True,
            metadata=metadata,
            proxy_server_request=proxy_server_request,
            extra_headers={"x-gateway-auth": credential},
            extra_body={
                "priority": "high",
                "apiKey": credential,
                "upstreams": [{"name": "a", "access_token": credential}],
            },
            routing_hints={"jwt": credential, "region": "us"},
            apikey=credential,
            pwd=credential,
        )

    if status_code == 200:
        call_rerank()
    else:
        with pytest.raises(litellm.InternalServerError):
            call_rerank()

    expected_metadata: Final = {
        **metadata,
        "key_id": "*" * len("caller-key-id"),
        "requester_metadata": {
            "key_alias": "*" * len("caller-alias"),
            "mcp_access_groups": ["*" * len("caller-group")],
        },
        "user_api_key_auth": {
            **metadata["user_api_key_auth"],
            "token": masked,
            "api_key": masked,
            "key_name": masked,
            "committed_budget_spend": {"key": masked},
        },
        "headers": {"authorization": masked},
    }
    expected_params: Final = {
        "query": "hello",
        "documents": documents,
        "api_base": "https://nim.example",
        "model_info": {"access_groups": ["search-team"]},
        "sort_key": "score",
        "partition_key": "region",
        "token_count": 13,
        "token_limit": 128,
        "return_token_count": True,
        "metadata": expected_metadata,
        "proxy_server_request": {
            "method": "POST",
            "caller_credential_fields": expected_fields,
            "credential_fields": expected_fields,
            "headers": {"x-api-key": masked, "content-type": "application/json"},
            "token": masked,
            "body": {
                "model": "rerank",
                "query": "hello",
                "documents": documents,
                "metadata": expected_metadata,
            },
        },
        "extra_body": {"priority": "high", "apiKey": masked, "upstreams": [{"name": "a", "access_token": masked}]},
        "routing_hints": {"jwt": masked, "region": "us"},
        "return_documents": True,
    }
    assert recorder.outcome_logged.wait(_CALLBACK_DEADLOCK_GUARD_SECONDS)
    assert recorder.optional_params == {"pre_call": expected_params, event: expected_params}, recorder.optional_params


def _logged_nvidia_nim_rerank_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, **params: object
) -> dict[str, object]:
    recorder: Final = _RerankCallbackParamsRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post("https://nim.example/v1/ranking").return_value = httpx.Response(
        200, json={"rankings": [{"index": 0, "logit": 1.0}]}
    )
    litellm.rerank(
        model="nvidia_nim/ranking/nvidia/llama-3.2-nv-rerankqa-1b-v2",
        query="hello",
        documents=["hello"],
        api_key=_runtime_built_credential("nvidia_nim"),
        api_base="https://nim.example",
        **params,
    )
    assert recorder.outcome_logged.wait(_CALLBACK_DEADLOCK_GUARD_SECONDS)
    assert recorder.optional_params["pre_call"] == recorder.optional_params["success"], recorder.optional_params
    return recorder.optional_params["success"]


def test_nvidia_nim_rerank_callbacks_mask_values_written_under_proxy_field_names_outside_proxy_positions(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    credential: Final = _runtime_built_credential("nvidia_nim")
    masked: Final = "*" * len(credential)
    caller_metadata: Final = {
        "vendor": {
            "user_api_key_user_alias": credential,
            "user_api_key_exact_cache_partition": credential,
            "user_api_key_team_budget_reset_at": credential,
        }
    }
    masked_caller_metadata: Final = {
        "vendor": {
            "user_api_key_user_alias": masked,
            "user_api_key_exact_cache_partition": masked,
            "user_api_key_team_budget_reset_at": masked,
        }
    }

    logged: Final = _logged_nvidia_nim_rerank_params(
        respx_mock,
        monkeypatch,
        metadata={
            "requester_metadata": caller_metadata,
            "user_api_key_auth": {
                "key_alias": "search-team-key",
                "metadata": {"vendor": {"key_id": credential, "key_alias": credential, "key": credential}},
                "team_metadata": {"key_alias": credential, "access_group_ids": [credential]},
                "project_metadata": {"key_type": credential},
                "organization_metadata": {"key_rotation_at": credential},
            },
        },
        proxy_server_request={"method": "POST", "body": {"model": "rerank", "metadata": caller_metadata}},
    )

    assert logged["metadata"] == {
        "requester_metadata": masked_caller_metadata,
        "user_api_key_auth": {
            "key_alias": "search-team-key",
            "metadata": {"vendor": {"key_id": masked, "key_alias": masked, "key": masked}},
            "team_metadata": {"key_alias": masked, "access_group_ids": [masked]},
            "project_metadata": {"key_type": masked},
            "organization_metadata": {"key_rotation_at": masked},
        },
    }, logged
    assert logged["proxy_server_request"] == {
        "method": "POST",
        "body": {"model": "rerank", "metadata": masked_caller_metadata},
    }, logged


def _nested_under(path: tuple[str | int, ...], value: object) -> object:
    return reduce(lambda inner, step: [inner] if isinstance(step, int) else {step: inner}, reversed(path), value)


def _wrapped_in_next(times: int, value: object) -> object:
    return reduce(lambda inner, _: {"next": inner}, range(times), value)


@pytest.mark.parametrize(
    "path",
    [
        ("vendor",),
        ("user_api_key_customer_usage",),
        ("user_api_key_auth", "metadata"),
        ("user_api_key_auth", "object_permission", "mcp_access_groups"),
        ("user_api_key_customer_hierarchy", "scopes", 0, "key"),
        ("user_api_key_auth", 0),
        ("user_api_key_customer_hierarchy", "scopes"),
    ],
    ids=[
        "caller_field",
        "readable_field",
        "key_record_field",
        "permission_record_field",
        "customer_scope_field",
        "key_record_sent_as_a_list",
        "customer_scopes_sent_as_a_mapping",
    ],
)
def test_nvidia_nim_rerank_callbacks_redact_metadata_nested_past_the_masking_depth_limit(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, path: tuple[str | int, ...]
) -> None:
    levels_below_path: Final = DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER - len(path)
    metadata: Final = _nested_under(path, _wrapped_in_next(levels_below_path, {"leaf_note": "visible"}))

    logged: Final = _logged_nvidia_nim_rerank_params(
        respx_mock,
        monkeypatch,
        metadata=metadata,
        proxy_server_request={"method": "POST", "body": {"model": "rerank", "metadata": metadata}},
    )

    expected: Final = _nested_under(path, _wrapped_in_next(levels_below_path, REDACTED))
    assert logged["metadata"] == expected, logged
    assert logged["proxy_server_request"]["body"]["metadata"] == expected, logged


_KEY_RECORD_WITH_CUSTOMER_SCOPES: Final = {
    "user_api_key_auth": {
        "key_alias": "search-team-key",
        "customer_hierarchy": {"scopes": [{"key": "customer_org", "scope_type": "org"}]},
    }
}


@pytest.mark.parametrize(
    ("masking_depth_limit", "expected"),
    [
        (1, {"user_api_key_auth": REDACTED}),
        (2, {"user_api_key_auth": {"key_alias": "search-team-key", "customer_hierarchy": REDACTED}}),
        (3, {"user_api_key_auth": {"key_alias": "search-team-key", "customer_hierarchy": {"scopes": REDACTED}}}),
        (
            4,
            {"user_api_key_auth": {"key_alias": "search-team-key", "customer_hierarchy": {"scopes": [REDACTED]}}},
        ),
    ],
    ids=["key_record_at_limit", "customer_hierarchy_at_limit", "customer_scopes_at_limit", "customer_scope_at_limit"],
)
def test_nvidia_nim_rerank_callbacks_redact_proxy_records_at_a_lowered_masking_depth_limit(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, masking_depth_limit: int, expected: object
) -> None:
    monkeypatch.setattr(sensitive_data_masker, "DEFAULT_MAX_RECURSE_DEPTH_SENSITIVE_DATA_MASKER", masking_depth_limit)

    logged: Final = _logged_nvidia_nim_rerank_params(
        respx_mock,
        monkeypatch,
        metadata=_KEY_RECORD_WITH_CUSTOMER_SCOPES,
        proxy_server_request={
            "method": "POST",
            "body": {"model": "rerank", "metadata": _KEY_RECORD_WITH_CUSTOMER_SCOPES},
        },
    )

    assert logged["metadata"] == expected, logged
    assert logged["proxy_server_request"]["body"]["metadata"] == expected, logged


def test_nvidia_nim_rerank_callbacks_mask_a_key_record_passed_as_a_string(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    credential: Final = _runtime_built_credential("nvidia_nim")

    logged: Final = _logged_nvidia_nim_rerank_params(
        respx_mock, monkeypatch, metadata={"user_api_key_auth": credential}
    )

    assert logged["metadata"] == {"user_api_key_auth": "*" * len(credential)}, logged


def test_nvidia_nim_rerank_callbacks_keep_customer_scope_types_readable(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="org-1",
        customer_team_id="team-1",
        scopes=(
            CustomerScopeAuth(key="customer_org", entity_id="org-1", alias="Org One", max_budget=10.0),
            CustomerScopeAuth(key="customer_team", entity_id="team-1"),
        ),
        team_scopes=(CustomerScopeAuth(key="customer_team", entity_id="team-1"),),
    )

    logged: Final = _logged_nvidia_nim_rerank_params(
        respx_mock,
        monkeypatch,
        metadata={
            "user_api_key_customer_hierarchy": hierarchy.model_dump(mode="json"),
            "user_api_key_auth": UserAPIKeyAuth(customer_hierarchy=hierarchy),
        },
    )

    assert logged["metadata"]["user_api_key_customer_hierarchy"] == hierarchy.model_dump(mode="json"), logged
    assert logged["metadata"]["user_api_key_auth"]["customer_hierarchy"] == hierarchy.model_dump(), logged


@pytest.mark.parametrize("credentials_param", ["vertex_credentials", "vertex_ai_credentials"])
def test_vertex_ai_rerank_callbacks_receive_request_params_without_vertex_credentials(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, credentials_param: str
) -> None:
    recorder: Final = _RerankCallbackParamsRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    credentials_seen_by_google_auth: Final[list[object]] = []

    def google_auth(credentials: object, project_id: object, custom_llm_provider: str) -> tuple[str, str]:
        credentials_seen_by_google_auth.append(credentials)
        return "access-token", str(project_id)

    vertex_config: Final = ProviderConfigManager.get_provider_rerank_config(
        model="semantic-ranker-default@latest",
        provider=litellm.LlmProviders.VERTEX_AI,
        api_base=None,
        present_version_params=[],
    )
    monkeypatch.setattr(vertex_config, "_ensure_access_token", google_auth)
    respx_mock.post(
        "https://discoveryengine.googleapis.com/v1/projects/rerank-project/locations/global/rankingConfigs/default_ranking_config:rank"
    ).return_value = httpx.Response(500, json={"error": {"message": "provider failed"}})
    vertex_credentials: Final = _runtime_built_credential("vertex_ai")

    with pytest.raises(litellm.InternalServerError):
        litellm.rerank(
            model="vertex_ai/semantic-ranker-default@latest",
            query="hello",
            documents=["hello", "world"],
            top_n=1,
            vertex_project="rerank-project",
            **{credentials_param: vertex_credentials},
        )

    expected_params: Final = {
        "query": "hello",
        "documents": ["hello", "world"],
        "top_n": 1,
        "return_documents": True,
        "vertex_project": "rerank-project",
    }
    assert set(credentials_seen_by_google_auth) == {vertex_credentials}, "the provider call must still authenticate"
    assert recorder.outcome_logged.wait(_CALLBACK_DEADLOCK_GUARD_SECONDS)
    assert recorder.optional_params == {"pre_call": expected_params, "failure": expected_params}, (
        recorder.optional_params
    )


def test_nvidia_nim_rerank_returns_when_a_param_holds_itself_twice(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder: Final = _RerankCallbackParamsRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post("https://nim.example/v1/ranking").return_value = httpx.Response(
        200, json={"rankings": [{"index": 0, "logit": 1.0}]}
    )
    routing_hints: Final[dict[str, object]] = {"region": "us"}
    routing_hints.update(first=routing_hints, second=routing_hints)
    proxy_server_request: Final[dict[str, object]] = {"method": "POST"}
    proxy_server_request.update(body={"model": "rerank", "proxy_server_request": proxy_server_request})

    response: Final = litellm.rerank(
        model="nvidia_nim/ranking/nvidia/llama-3.2-nv-rerankqa-1b-v2",
        query="hello",
        documents=["hello"],
        api_key=_runtime_built_credential("nvidia_nim"),
        api_base="https://nim.example",
        routing_hints=routing_hints,
        proxy_server_request=proxy_server_request,
    )

    expected_params: Final = {
        "query": "hello",
        "documents": ["hello"],
        "api_base": "https://nim.example",
        "return_documents": True,
        "routing_hints": {"region": "us", "first": REDACTED, "second": REDACTED},
        "proxy_server_request": {
            "method": "POST",
            "body": {
                "model": "rerank",
                "proxy_server_request": {
                    "method": "POST",
                    "body": {"model": "rerank", "proxy_server_request": REDACTED},
                },
            },
        },
    }
    assert [result["index"] for result in response.results or []] == [0], response
    assert recorder.outcome_logged.wait(_CALLBACK_DEADLOCK_GUARD_SECONDS)
    assert recorder.optional_params == {"pre_call": expected_params, "success": expected_params}, (
        recorder.optional_params
    )
