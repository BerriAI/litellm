import contextlib

"""
Tests for HuggingFace rerank functionality.
Based on the test patterns from other rerank providers and the current HuggingFace implementation.
"""

import asyncio
import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2 as httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import HTTPHandler


def assert_response_shape(response, custom_llm_provider):
    """Helper function to validate response structure"""
    assert hasattr(response, "id")
    assert hasattr(response, "results")
    assert hasattr(response, "meta")
    assert isinstance(response.results, list)

    for result in response.results:
        assert "index" in result
        assert "relevance_score" in result
        assert isinstance(result["index"], int)
        assert isinstance(result["relevance_score"], (int, float))


@pytest.mark.parametrize("sync_mode", [True, False])
@patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post")
@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_basic_rerank_huggingface(mock_sync_post, mock_async_post, sync_mode):
    """Test basic HuggingFace rerank functionality."""
    # Mock response data that matches HuggingFace rerank API format
    mock_response_data = [{"index": 0, "score": 0.9}, {"index": 1, "score": 0.1}]

    def return_val():
        return mock_response_data

    api_key = "test_hf_api_key"

    if sync_mode:
        # Create mock response object for sync
        mock_response = MagicMock()
        mock_response.json = return_val
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_sync_post.return_value = mock_response

        response = litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=["hello", "world"],
            top_n=2,
            api_key=api_key,
        )
        mock_sync_post.assert_called_once()
    else:
        # Create mock response object for async
        mock_response = AsyncMock()

        def return_val():
            return mock_response_data

        mock_response.json = return_val
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_async_post.return_value = mock_response

        response = asyncio.run(
            litellm.arerank(
                model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
                query="hello",
                documents=["hello", "world"],
                top_n=2,
                api_key=api_key,
            )
        )
        mock_async_post.assert_called_once()

    assert response.results is not None
    assert len(response.results) == 2
    assert response.results[0]["index"] == 0
    assert response.results[0]["relevance_score"] == 0.9

    assert_response_shape(response, custom_llm_provider="huggingface")


@pytest.mark.parametrize("sync_mode", [True, False])
@patch("litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post")
@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_huggingface_rerank_custom_api_base(mock_sync_post, mock_async_post, sync_mode):
    """Test HuggingFace rerank with custom API base."""
    mock_response_data = [{"index": 0, "score": 0.9}, {"index": 1, "score": 0.1}]

    def return_val():
        return mock_response_data

    if sync_mode:
        mock_response = MagicMock()
        mock_response.json = return_val
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_sync_post.return_value = mock_response

        response = litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=["hello", "world"],
            top_n=2,
            api_base="https://my-custom-hf-endpoint.com",
            api_key="test_api_key",
        )

        mock_sync_post.assert_called_once()
        call_url = mock_sync_post.call_args.kwargs["url"]
        assert "my-custom-hf-endpoint.com" in call_url
        assert response.results is not None
        assert len(response.results) == 2
    else:
        mock_response = AsyncMock()

        def return_val():
            return mock_response_data

        mock_response.json = return_val
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_async_post.return_value = mock_response

        response = asyncio.run(
            litellm.arerank(
                model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
                query="hello",
                documents=["hello", "world"],
                top_n=2,
                api_base="https://my-custom-hf-endpoint.com",
                api_key="test_api_key",
            )
        )

        mock_async_post.assert_called_once()
        call_url = mock_async_post.call_args.kwargs["url"]
        assert "my-custom-hf-endpoint.com" in call_url
        assert response.results is not None
        assert len(response.results) == 2


@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_huggingface_rerank_with_env_vars(mock_post, monkeypatch):
    """Test HuggingFace rerank with environment variable configuration."""
    monkeypatch.setenv("HUGGINGFACE_API_KEY", "env_test_key")
    monkeypatch.setenv("HUGGINGFACE_API_BASE", "https://env-hf-endpoint.com")

    mock_response_data = [{"index": 0, "score": 0.9}, {"index": 1, "score": 0.1}]

    def return_val():
        return mock_response_data

    mock_response = MagicMock()
    mock_response.json = return_val
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_post.return_value = mock_response

    response = litellm.rerank(
        model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
        query="hello",
        documents=["hello", "world"],
        top_n=2,
    )

    mock_post.assert_called_once()
    call_url = mock_post.call_args.kwargs["url"]
    assert "env-hf-endpoint.com" in call_url

    headers = mock_post.call_args.kwargs.get("headers", {})
    assert "env_test_key" in str(headers.get("Authorization", ""))

    assert response.results is not None
    assert len(response.results) == 2


@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_huggingface_rerank_return_documents(mock_post):
    """Test HuggingFace rerank with return_documents=True."""
    mock_response_data = [
        {"index": 0, "score": 0.9, "text": "hello"},
        {"index": 1, "score": 0.1, "text": "world"},
    ]

    def return_val():
        return mock_response_data

    mock_response = MagicMock()
    mock_response.json = return_val
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_post.return_value = mock_response

    response = litellm.rerank(
        model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
        query="hello",
        documents=["hello", "world"],
        top_n=2,
        return_documents=True,
        api_key="test_api_key",
    )

    mock_post.assert_called_once()
    request_data = json.loads(mock_post.call_args.kwargs["data"])
    assert request_data["parameters"]["return_text"] is True

    assert response.results is not None
    assert len(response.results) == 2
    # Check that documents are included in response
    for result in response.results:
        if "document" in result:
            assert "text" in result["document"]


def test_huggingface_rerank_config() -> None:
    """Test HuggingFaceRerankConfig class functionality."""
    from litellm.llms.huggingface.rerank.transformation import HuggingFaceRerankConfig

    config: Final = HuggingFaceRerankConfig()

    # Test complete URL generation
    assert config.get_complete_url(None, "org/test") == "https://router.huggingface.co/hf-inference/models/org/test"

    # Test custom API base
    custom_url = config.get_complete_url("https://custom.huggingface.co", "test")
    assert custom_url == "https://custom.huggingface.co/rerank"

    # Test supported parameters
    supported_params: Final = config.get_supported_cohere_rerank_params("test")
    assert "query" in supported_params
    assert "documents" in supported_params
    assert "top_n" in supported_params
    assert "return_documents" in supported_params
    assert "truncate" in supported_params
    assert "truncation_direction" in supported_params

    # Test parameter mapping
    params: Final = config.map_cohere_rerank_params(
        non_default_params={
            "query": "hello",
            "documents": ["hello", "world"],
            "top_n": 2,
            "return_documents": True,
        },
        model="test",
        drop_params=False,
        query="hello",
        documents=["hello", "world"],
    )
    print(f"params: {params}")
    assert params["query"] == "hello"
    assert params["texts"] == ["hello", "world"]
    assert params["top_n"] == 2
    assert params["return_text"] is True


def test_request_transformation() -> None:
    """Test request transformation logic."""
    from litellm.llms.huggingface.rerank.transformation import HuggingFaceRerankConfig
    from litellm.types.rerank import OptionalRerankParams

    config: Final = HuggingFaceRerankConfig()

    optional_params: Final = OptionalRerankParams(query="hello", texts=["hello", "world"], top_n=2, return_text=True)

    request_body: Final = config.transform_rerank_request(
        model="test",
        optional_rerank_params=optional_params,
        headers={},
        litellm_params={"api_base": "https://tei.example.com"},
    )

    expected_request: Final = {
        "query": "hello",
        "texts": ["hello", "world"],
        "top_n": 2,
        "return_text": True,
        "raw_scores": False,
        "truncation_direction": "Right",
    }
    assert request_body == expected_request


def test_response_transformation():
    """Test response transformation logic."""
    from litellm.llms.huggingface.rerank.transformation import HuggingFaceRerankConfig
    from litellm.types.rerank import RerankResponse

    config = HuggingFaceRerankConfig()

    # Mock HuggingFace response
    hf_response_data = [
        {"index": 0, "score": 0.9, "text": "hello"},
        {"index": 1, "score": 0.1, "text": "world"},
    ]

    def return_val():
        return hf_response_data

    # Create mock httpx response
    mock_response = MagicMock()
    mock_response.json = return_val

    model_response = RerankResponse()

    transformed_response = config.transform_rerank_response(
        model="test",
        raw_response=mock_response,
        model_response=model_response,
        logging_obj=None,
        request_data={"return_text": True},
    )

    assert transformed_response.results is not None
    assert len(transformed_response.results) == 2
    assert transformed_response.results[0]["index"] == 0
    assert transformed_response.results[0]["relevance_score"] == 0.9
    assert transformed_response.results[1]["index"] == 1
    assert transformed_response.results[1]["relevance_score"] == 0.1

    # Check documents are included when return_text is True
    for result in transformed_response.results:
        if "document" in result:
            assert "text" in result["document"]


def test_validate_environment():
    """Test environment validation logic."""
    from litellm.llms.huggingface.rerank.transformation import HuggingFaceRerankConfig

    config = HuggingFaceRerankConfig()

    # Test with API key
    headers = config.validate_environment(headers={}, model="test", api_key="test_key")

    assert "Authorization" in headers
    assert "Bearer test_key" in headers["Authorization"]
    assert headers["accept"] == "application/json"
    assert headers["content-type"] == "application/json"

    # Test headers override
    custom_headers = {"custom": "header"}
    headers = config.validate_environment(headers=custom_headers, model="test", api_key="test_key")

    assert "custom" in headers
    assert headers["custom"] == "header"


@patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
def test_huggingface_rerank_request_payload(mock_post: MagicMock) -> None:
    """Test that the request payload is correctly formatted for HuggingFace API."""
    mock_response_data: Final = [{"index": 0, "score": 0.9}, {"index": 1, "score": 0.1}]

    def return_val():
        return mock_response_data

    mock_response: Final = MagicMock()
    mock_response.json = return_val
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_post.return_value = mock_response

    response: Final = litellm.rerank(
        model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
        query="hello",
        documents=["hello", "world"],
        api_key="test_api_key",
        top_n=2,
        return_documents=True,
    )

    mock_post.assert_called_once()

    # Verify URL
    call_url: Final = mock_post.call_args.kwargs["url"]
    assert call_url == "https://router.huggingface.co/hf-inference/models/cross-encoder/ms-marco-MiniLM-L6-v2"

    # Verify headers
    headers: Final = mock_post.call_args.kwargs["headers"]
    assert "Bearer test_api_key" in headers["Authorization"]
    assert headers["content-type"] == "application/json"

    # Verify request body
    request_data: Final = json.loads(mock_post.call_args.kwargs["data"])
    expected_request: Final = {
        "inputs": {"query": "hello", "texts": ["hello", "world"]},
        "parameters": {"return_text": True, "top_n": 2},
    }

    assert request_data == expected_request

    assert response.results is not None
    assert [result["document"] for result in response.results] == [{"text": "hello"}, {"text": "world"}]


@pytest.mark.parametrize(
    ("configured_by", "expected_url", "expected_request"),
    [
        (
            None,
            "https://router.huggingface.co/hf-inference/models/cross-encoder/ms-marco-MiniLM-L6-v2",
            {
                "inputs": {"query": "hello", "texts": ["hello", "world"]},
                "parameters": {"return_text": False, "truncate": True, "truncation_direction": "Left"},
            },
        ),
        *(
            (
                configured_by,
                "https://tei.example.com/rerank",
                {
                    "query": "hello",
                    "texts": ["hello", "world"],
                    "raw_scores": False,
                    "return_text": False,
                    "truncation_direction": "Left",
                    "truncate": True,
                },
            )
            for configured_by in ("api_base", "HF_API_BASE", "HUGGINGFACE_API_BASE")
        ),
    ],
)
def test_huggingface_rerank_forwards_truncate_options(
    monkeypatch: pytest.MonkeyPatch,
    configured_by: str | None,
    expected_url: str,
    expected_request: dict[str, object],
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)
    if configured_by is not None and configured_by != "api_base":
        monkeypatch.setenv(configured_by, "https://tei.example.com")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url == expected_url
        assert request.headers["Authorization"] == "Bearer test_api_key"
        assert json.loads(request.content) == expected_request
        return httpx.Response(200, json=[{"index": 0, "score": 0.9}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        response: Final = litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=["hello", "world"],
            api_key="test_api_key",
            return_documents=False,
            truncate=True,
            truncation_direction="Left",
            api_base="https://tei.example.com" if configured_by == "api_base" else None,
            client=HTTPHandler(client=http_client),
        )

    assert response.results is not None
    assert response.results[0]["relevance_score"] == 0.9


def test_huggingface_rerank_without_api_base_applies_top_n(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        response: Final = litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=["world", "hello"],
            api_key="test_api_key",
            top_n=1,
            client=HTTPHandler(client=http_client),
        )

    assert response.results == [{"index": 1, "relevance_score": 0.9, "document": {"text": "hello"}}]


@pytest.mark.parametrize(
    ("model", "expected_paths"),
    [
        ("BAAI/../other-org/other-model", []),
        ("BAAI//model", []),
        ("BAAI/model?x=1", ["/hf-inference/models/BAAI/model%3Fx%3D1"]),
        ("BAAI/model#frag", ["/hf-inference/models/BAAI/model%23frag"]),
    ],
)
def test_huggingface_rerank_without_api_base_keeps_the_model_inside_its_path(
    monkeypatch: pytest.MonkeyPatch, model: str, expected_paths: list[str]
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)
    requested_paths: Final[list[str]] = []  # mutable-ok: records what the transport saw

    def respond(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.raw_path.decode())
        return httpx.Response(200, json=[{"index": 0, "score": 0.9}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client, contextlib.suppress(Exception):
        litellm.rerank(
            model=f"huggingface/{model}",
            query="hello",
            documents=["hello"],
            api_key="test_api_key",
            client=HTTPHandler(client=http_client),
        )

    assert requested_paths == expected_paths


@pytest.mark.parametrize("top_n", [1.5, "abc", -1, 0])
def test_huggingface_rerank_with_api_base_returns_the_endpoint_ranking_for_any_top_n(
    monkeypatch: pytest.MonkeyPatch, top_n: object
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        response: Final = litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=["world", "hello"],
            api_key="test_api_key",
            api_base="https://tei.example.com",
            top_n=top_n,
            return_documents=False,
            client=HTTPHandler(client=http_client),
        )

    assert response.results == [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]


@pytest.mark.parametrize(
    ("model", "documents", "top_n"),
    [
        ("cross-encoder/ms-marco-MiniLM-L6-v2", ["hello"], 1.5),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", ["hello"], "abc"),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", ["hello"], -1),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", ["hello"], 0),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", [{"title": "no text"}], None),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", ["hello", ""], None),
        ("BAAI/../other-org/other-model", ["hello"], None),
    ],
)
def test_huggingface_rerank_without_api_base_rejects_a_bad_request_before_sending_it(
    monkeypatch: pytest.MonkeyPatch, model: str, documents: list[str | dict[str, object]], top_n: object
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)
    requested_paths: Final[list[str]] = []  # mutable-ok: records what the transport saw

    def respond(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.raw_path.decode())
        return httpx.Response(200, json=[{"index": 0, "score": 0.9}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client, pytest.raises(litellm.BadRequestError):
        litellm.rerank(
            model=f"huggingface/{model}",
            query="hello",
            documents=documents,
            api_key="test_api_key",
            top_n=top_n,
            client=HTTPHandler(client=http_client),
        )

    assert requested_paths == []


def test_huggingface_rerank_without_api_base_sends_the_text_of_object_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)
    sent_inputs: Final[list[object]] = []  # mutable-ok: records what the transport saw

    def respond(request: httpx.Request) -> httpx.Response:
        sent_inputs.append(json.loads(request.content)["inputs"])
        return httpx.Response(200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        response: Final = litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=[{"text": "world"}, "hello"],
            api_key="test_api_key",
            client=HTTPHandler(client=http_client),
        )

    assert sent_inputs == [{"query": "hello", "texts": ["world", "hello"]}]
    assert response.results == [
        {"index": 1, "relevance_score": 0.9, "document": {"text": "hello"}},
        {"index": 0, "relevance_score": 0.1, "document": {"text": "world"}},
    ]


def test_huggingface_rerank_authenticates_with_hf_token_when_no_other_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "huggingface_key", None)
    monkeypatch.setenv("HF_TOKEN", "token-from-hf-token")
    sent_authorization: Final[list[str | None]] = []  # mutable-ok: records what the transport saw

    def respond(request: httpx.Request) -> httpx.Response:
        sent_authorization.append(request.headers.get("authorization"))
        return httpx.Response(200, json=[{"index": 0, "score": 0.9}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=["hello"],
            client=HTTPHandler(client=http_client),
        )

    assert sent_authorization == ["Bearer token-from-hf-token"]


@pytest.mark.parametrize("api_base_source", ["api_base", "HF_API_BASE", "HUGGINGFACE_API_BASE"])
def test_huggingface_rerank_keeps_hf_token_away_from_a_configured_api_base(
    monkeypatch: pytest.MonkeyPatch, api_base_source: str
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "huggingface_key", None)
    monkeypatch.setenv("HF_TOKEN", "token-from-hf-token")
    if api_base_source != "api_base":
        monkeypatch.setenv(api_base_source, "http://my-tei.internal")
    sent_authorization: Final[list[str | None]] = []  # mutable-ok: records what the transport saw

    def respond(request: httpx.Request) -> httpx.Response:
        sent_authorization.append(request.headers.get("authorization"))
        return httpx.Response(200, json=[{"index": 0, "score": 0.9}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=["hello"],
            api_base="http://my-tei.internal" if api_base_source == "api_base" else None,
            client=HTTPHandler(client=http_client),
        )

    assert sent_authorization == [None]


def test_huggingface_rerank_sends_hf_token_wherever_the_request_goes_to_hugging_face(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "huggingface_key", None)
    monkeypatch.setattr(litellm, "api_base", "http://unrelated-global-base.internal")
    monkeypatch.setenv("HF_TOKEN", "token-from-hf-token")
    sent: Final[list[tuple[str, str | None]]] = []  # mutable-ok: records what the transport saw

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append((request.url.host, request.headers.get("authorization")))
        return httpx.Response(200, json=[{"index": 0, "score": 0.9}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        litellm.rerank(
            model="huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
            query="hello",
            documents=["hello"],
            client=HTTPHandler(client=http_client),
        )

    assert sent == [("router.huggingface.co", "Bearer token-from-hf-token")]


def test_huggingface_rerank_says_to_pass_an_api_base_when_hugging_face_serves_the_model_for_another_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)
    provider_error: Final = "Input keys ['query', 'texts'] not supported for task `text-classification`."

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": provider_error})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        with pytest.raises(litellm.BadRequestError) as raised:
            litellm.rerank(
                model="huggingface/BAAI/bge-reranker-base",
                query="hello",
                documents=["hello"],
                client=HTTPHandler(client=http_client),
                num_retries=0,
            )

    assert "text-classification" in str(raised.value)
    assert "Pass an api_base" in str(raised.value)


def test_huggingface_rerank_leaves_other_provider_errors_as_the_provider_wrote_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_API_BASE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_BASE", raising=False)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "Model not supported by provider hf-inference"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        with pytest.raises(litellm.BadRequestError) as raised:
            litellm.rerank(
                model="huggingface/unknown/model",
                query="hello",
                documents=["hello"],
                client=HTTPHandler(client=http_client),
                num_retries=0,
            )

    assert "Model not supported by provider hf-inference" in str(raised.value)
    assert "Pass an api_base" not in str(raised.value)
