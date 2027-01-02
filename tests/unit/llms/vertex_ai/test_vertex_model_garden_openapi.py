"""Vertex Model Garden: OpenAPI base URL for publisher/model ids vs per-endpoint path."""

import json
import os
import sys
from collections.abc import Callable
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.exception_mapping_utils import exception_type
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.vertex_ai.common_utils import (
    VertexAIError,
    vertex_model_garden_model_id_in_json_body,
)
from litellm.llms.vertex_ai.vertex_model_garden.main import (
    VertexAIModelGardenModels,
    create_vertex_url,
)
from litellm.types.utils import ModelResponse


@pytest.mark.parametrize(
    "model,expect_openapi_base",
    [
        ("xai/grok-4.1-fast-reasoning", True),
        ("openai/foo/bar", True),
        ("5464397967697903616", False),
        ("gpt-oss-20b-maas", False),
    ],
)
def test_create_vertex_url_openapi_vs_deployed_endpoint(
    model: str, expect_openapi_base: bool
) -> None:
    url = create_vertex_url(
        vertex_location="us-central1",
        vertex_project="my-project",
        stream=False,
        model=model,
    )
    if expect_openapi_base:
        assert "/v1/projects/my-project/locations/us-central1/endpoints/openapi" in url
    else:
        assert (
            "/v1beta1/projects/my-project/locations/us-central1/endpoints/"
            f"{model}" in url
        )
        assert "openapi" not in url


def test_model_id_in_json_body_heuristic() -> None:
    assert vertex_model_garden_model_id_in_json_body("xai/grok-4.1-fast-reasoning") is True
    assert vertex_model_garden_model_id_in_json_body("5464397967697903616") is False


@pytest.fixture
def _reset_litellm_http_client_cache():
    from litellm import in_memory_llm_clients_cache

    in_memory_llm_clients_cache.flush_cache()
    yield
    in_memory_llm_clients_cache.flush_cache()


@pytest.fixture
def clean_vertex_env():
    saved_env = {}
    env_vars_to_clear = [
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_CLOUD_PROJECT",
        "VERTEXAI_PROJECT",
        "VERTEXAI_LOCATION",
        "VERTEXAI_CREDENTIALS",
        "VERTEX_PROJECT",
        "VERTEX_LOCATION",
        "VERTEX_AI_PROJECT",
    ]
    for var in env_vars_to_clear:
        if var in os.environ:
            saved_env[var] = os.environ[var]
            del os.environ[var]

    yield

    for var, value in saved_env.items():
        os.environ[var] = value


def _mock_chat_completion_response(model_in_response: str) -> MagicMock:
    response = MagicMock()
    response.status_code = 200
    response.headers = {}
    response.json.return_value = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1234567890,
        "model": model_in_response,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    return response


async def _invoke_model_garden_completion(
    *,
    model: str,
    api_base,
    mock_response: MagicMock,
):
    """Drive litellm.acompletion through the Vertex Model Garden route and return
    the patched AsyncHTTPHandler so callers can inspect the outbound HTTP call."""
    mock_vertexai = MagicMock()
    mock_vertexai.preview = MagicMock()
    mock_vertexai.preview.language_models = MagicMock()

    with (
        patch(
            "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler"
        ) as mock_http_handler,
        patch(
            "litellm.llms.vertex_ai.vertex_model_garden.main.VertexAIModelGardenModels._ensure_access_token",
            return_value=("fake-token", "test-project"),
        ),
        patch.dict(
            sys.modules,
            {"vertexai": mock_vertexai, "vertexai.preview": mock_vertexai.preview},
        ),
    ):
        mock_http_handler.return_value.post = AsyncMock(return_value=mock_response)

        kwargs = dict(
            model=model,
            messages=[{"role": "user", "content": "hello"}],
            vertex_ai_location="us-central1",
            vertex_ai_project="test-project",
        )
        if api_base is not None:
            kwargs["api_base"] = api_base

        await litellm.acompletion(**kwargs)

        return mock_http_handler


@pytest.mark.asyncio
async def test_user_supplied_api_base_passes_through_unchanged(
    clean_vertex_env, _reset_litellm_http_client_cache
):
    """A user-supplied api_base must reach the OpenAI-like handler unchanged,
    with only its own '/chat/completions' suffix appended."""
    user_api_base = "https://my-endpoint.example.com/v1"
    mock_http_handler = await _invoke_model_garden_completion(
        model="vertex_ai/openai/5464397967697903616",
        api_base=user_api_base,
        mock_response=_mock_chat_completion_response("5464397967697903616"),
    )

    mock_http_handler.return_value.post.assert_called_once()
    call_args = mock_http_handler.return_value.post.call_args
    called_url = call_args.kwargs.get("url") or call_args.args[0]
    request_body = json.loads(call_args.kwargs["data"])

    assert called_url == f"{user_api_base}/chat/completions"
    assert ":" not in called_url.replace("https://", "")
    assert "aiplatform.googleapis.com" not in called_url
    assert request_body["model"] == ""


@pytest.mark.asyncio
async def test_user_supplied_api_base_passthrough_for_publisher_model(
    clean_vertex_env, _reset_litellm_http_client_cache
):
    """User-supplied api_base is forwarded unchanged for publisher/catalog
    models too; the publisher model id stays in the JSON body."""
    user_api_base = "https://my-endpoint.example.com/v1"
    mock_http_handler = await _invoke_model_garden_completion(
        model="vertex_ai/openai/xai/grok-4.1-fast-reasoning",
        api_base=user_api_base,
        mock_response=_mock_chat_completion_response("xai/grok-4.1-fast-reasoning"),
    )

    mock_http_handler.return_value.post.assert_called_once()
    call_args = mock_http_handler.return_value.post.call_args
    called_url = call_args.kwargs.get("url") or call_args.args[0]
    request_body = json.loads(call_args.kwargs["data"])

    assert called_url == f"{user_api_base}/chat/completions"
    assert "aiplatform.googleapis.com" not in called_url
    assert request_body["model"] == "xai/grok-4.1-fast-reasoning"


@pytest.mark.asyncio
async def test_default_api_base_when_none_provided_single_segment(
    clean_vertex_env, _reset_litellm_http_client_cache
):
    """With no api_base, single-segment endpoint ids must hit the per-endpoint
    Vertex URL and send an empty model field in the body."""
    mock_http_handler = await _invoke_model_garden_completion(
        model="vertex_ai/openai/5464397967697903616",
        api_base=None,
        mock_response=_mock_chat_completion_response("5464397967697903616"),
    )

    mock_http_handler.return_value.post.assert_called_once()
    call_args = mock_http_handler.return_value.post.call_args
    called_url = call_args.kwargs.get("url") or call_args.args[0]
    request_body = json.loads(call_args.kwargs["data"])

    assert called_url == (
        "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/"
        "test-project/locations/us-central1/endpoints/5464397967697903616/chat/completions"
    )
    assert request_body["model"] == ""


@pytest.mark.asyncio
async def test_default_api_base_when_none_provided_publisher_model(
    clean_vertex_env, _reset_litellm_http_client_cache
):
    """With no api_base, publisher/catalog models must hit the shared OpenAPI
    URL and send the publisher model id in the body."""
    mock_http_handler = await _invoke_model_garden_completion(
        model="vertex_ai/openai/xai/grok-4.1-fast-reasoning",
        api_base=None,
        mock_response=_mock_chat_completion_response("xai/grok-4.1-fast-reasoning"),
    )

    mock_http_handler.return_value.post.assert_called_once()
    call_args = mock_http_handler.return_value.post.call_args
    called_url = call_args.kwargs.get("url") or call_args.args[0]
    request_body = json.loads(call_args.kwargs["data"])

    assert called_url == (
        "https://us-central1-aiplatform.googleapis.com/v1/projects/"
        "test-project/locations/us-central1/endpoints/openapi/chat/completions"
    )
    assert request_body["model"] == "xai/grok-4.1-fast-reasoning"


class _ModelGardenWithFakeToken(VertexAIModelGardenModels):
    def _ensure_access_token(self, credentials, project_id, custom_llm_provider) -> tuple[str, str]:
        return "fake-token", "test-project"


def _read_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("Read timed out", request=request)


def _bad_request(request: httpx.Request) -> httpx.Response:
    return httpx.Response(400, json={"error": {"message": "max_tokens is too large"}}, request=request)


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize(
    "upstream,status,mapped",
    [(_read_timeout, 408, litellm.Timeout), (_bad_request, 400, litellm.BadRequestError)],
    ids=["read_timeout", "bad_request"],
)
def test_sync_endpoint_error_keeps_its_status(
    upstream: Callable[[httpx.Request], httpx.Response], status: int, mapped: type[Exception], stream: bool
) -> None:
    with pytest.raises(VertexAIError) as raised:
        _ModelGardenWithFakeToken().completion(
            model="5464397967697903616",
            messages=[{"role": "user", "content": "hello"}],
            model_response=ModelResponse(),
            print_verbose=print,
            encoding=None,
            logging_obj=MagicMock(),
            api_base=None,
            optional_params={"stream": stream},
            custom_prompt_dict={},
            headers=None,
            timeout=8.0,
            litellm_params={},
            vertex_project="test-project",
            vertex_location="us-central1",
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
        )

    assert raised.value.status_code == status
    with pytest.raises(mapped):
        exception_type(
            model="5464397967697903616",
            custom_llm_provider="vertex_ai",
            original_exception=raised.value,
        )


def _answer_and_record(sent_urls: list[str]) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        sent_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "test",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            request=request,
        )

    return answer


# On 2026-12-30 Vertex AI answered 400 "Publisher model 'xai/<id>' in region 'us-central1' is only available via
# global endpoint." for the grok rows, and Google's model pages listed the US multi-region and global for grok-4.6
# and grok-4.7 and only global for grok-4.3 and grok-4.20
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("model", "vertex_location", "sent_location"),
    [
        ("xai/grok-4.7", None, "us"),
        ("xai/grok-4.20-non-reasoning", None, "global"),
        ("xai/grok-4.3", None, "global"),
        ("xai/grok-4.6", "global", "global"),
        ("xai/grok-4.3", "europe-west4", "europe-west4"),
        ("xai/grok-4.1-fast-reasoning", None, "us-central1"),
    ],
)
def test_a_publisher_model_with_no_location_is_called_in_the_first_region_its_cost_map_row_lists(
    model: str, vertex_location: str | None, sent_location: str
) -> None:
    sent_urls: list[str] = []
    _ModelGardenWithFakeToken().completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        model_response=ModelResponse(),
        print_verbose=print,
        encoding=None,
        logging_obj=MagicMock(),
        api_base=None,
        optional_params={},
        custom_prompt_dict={},
        headers=None,
        timeout=8.0,
        litellm_params={},
        vertex_project="test-project",
        vertex_location=vertex_location,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_answer_and_record(sent_urls)))),
    )

    assert len(sent_urls) == 1
    assert f"/locations/{sent_location}/endpoints/openapi/chat/completions" in sent_urls[0]
