import gzip
import itertools
import json
import logging
import traceback
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final, Literal, cast
from unittest.mock import MagicMock, Mock

import httpx
import pytest
import respx

import litellm
from litellm.utils import get_prompt_cache_min_tokens
from litellm._logging import verbose_logger
from litellm.constants import MAX_IMAGE_URL_DOWNLOAD_SIZE_MB
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import CONVERTED_SYSTEM_NOTE
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.gemini.chat.transformation import GoogleAIStudioGeminiConfig
from litellm.llms.vertex_ai.gemini import transformation
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    VertexGeminiConfig,
)
from litellm.types.llms import openai
from litellm.types import completion
from litellm.types.llms.vertex_ai import ContentType, RequestBody
from tests.unit.conftest import AsyncOnlyImageFetch


@pytest.mark.asyncio
async def test__transform_request_body_labels():
    """
    Test that Vertex AI requests use the optional Vertex AI
    "labels" parameters sent by client.
    """

    # Set up the test parameters
    model = "vertex_ai/gemini-1.5-pro"
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello! How can I assist you today?"},
        {"role": "user", "content": "hi"},
    ]
    optional_params = {"labels": {"lparam1": "lvalue1", "lparam2": "lvalue2"}}
    litellm_params = {}
    transform_request_params = {
        "messages": messages,
        "model": model,
        "optional_params": optional_params,
        "custom_llm_provider": "vertex_ai",
        "litellm_params": litellm_params,
        "cached_content": None,
    }

    rb: RequestBody = transformation.transform_request_body(**transform_request_params)

    # Check URL
    assert rb["contents"] == [
        {"parts": [{"text": "hi"}], "role": "user"},
        {"parts": [{"text": "Hello! How can I assist you today?"}], "role": "model"},
        {"parts": [{"text": "hi"}], "role": "user"},
    ]
    assert "labels" in rb and rb["labels"] == {
        "lparam1": "lvalue1",
        "lparam2": "lvalue2",
    }


@pytest.mark.asyncio
async def test__transform_request_body_metadata():
    """
    Test that Vertex AI requests use the optional Open AI
    "metadata" parameters sent by client.
    """

    # Set up the test parameters
    model = "vertex_ai/gemini-1.5-pro"
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello! How can I assist you today?"},
        {"role": "user", "content": "hi"},
    ]
    optional_params = {}
    litellm_params = {"metadata": {"requester_metadata": {"rparam1": "rvalue1", "rparam2": "rvalue2"}}}
    transform_request_params = {
        "messages": messages,
        "model": model,
        "optional_params": optional_params,
        "custom_llm_provider": "vertex_ai",
        "litellm_params": litellm_params,
        "cached_content": None,
    }

    rb: RequestBody = transformation.transform_request_body(**transform_request_params)

    # Check URL
    assert rb["contents"] == [
        {"parts": [{"text": "hi"}], "role": "user"},
        {"parts": [{"text": "Hello! How can I assist you today?"}], "role": "model"},
        {"parts": [{"text": "hi"}], "role": "user"},
    ]
    assert "labels" in rb and rb["labels"] == {
        "rparam1": "rvalue1",
        "rparam2": "rvalue2",
    }


@pytest.mark.asyncio
async def test__transform_request_body_labels_and_metadata():
    """
    Test that Vertex AI requests use the optional Vertex AI
    "labels" parameters sent by client and that the "metadata"
    optional Open AI parameters are ignored if the client uses
    "labels" parameters.
    """

    # Set up the test parameters
    model = "vertex_ai/gemini-1.5-pro"
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello! How can I assist you today?"},
        {"role": "user", "content": "hi"},
    ]
    optional_params = {"labels": {"lparam1": "lvalue1", "lparam2": "lvalue2"}}
    litellm_params = {"metadata": {"requester_metadata": {"rparam1": "rvalue1", "rparam2": "rvalue2"}}}
    transform_request_params = {
        "messages": messages,
        "model": model,
        "optional_params": optional_params,
        "custom_llm_provider": "vertex_ai",
        "litellm_params": litellm_params,
        "cached_content": None,
    }

    rb: RequestBody = transformation.transform_request_body(**transform_request_params)

    # Check URL
    assert rb["contents"] == [
        {"parts": [{"text": "hi"}], "role": "user"},
        {"parts": [{"text": "Hello! How can I assist you today?"}], "role": "model"},
        {"parts": [{"text": "hi"}], "role": "user"},
    ]
    assert "labels" in rb and rb["labels"] == {
        "lparam1": "lvalue1",
        "lparam2": "lvalue2",
    }


@pytest.mark.asyncio
async def test__transform_request_body_image_config():
    """
    Test that Vertex AI Gemini supports the imageConfig parameter for gemini-2.5-flash-image model.
    """
    model = "gemini-2.5-flash-image"
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Create a picture of a nano banana dish in a fancy restaurant with a Gemini theme",
                }
            ],
        }
    ]
    optional_params = {
        "imageConfig": {"aspectRatio": "16:9"},
        "responseModalities": ["Image"],
    }
    litellm_params = {}
    transform_request_params = {
        "messages": messages,
        "model": model,
        "optional_params": optional_params,
        "custom_llm_provider": "gemini",
        "litellm_params": litellm_params,
        "cached_content": None,
    }

    rb: RequestBody = transformation.transform_request_body(**transform_request_params)

    assert "generationConfig" in rb
    assert "imageConfig" in rb["generationConfig"]
    assert rb["generationConfig"]["imageConfig"] == {"aspectRatio": "16:9"}


@pytest.mark.asyncio
async def test__transform_request_body_image_config_snake_case():
    """
    Test that Vertex AI Gemini supports the image_config parameter (snake_case) for gemini-2.5-flash-image model.
    This should be transformed to imageConfig with aspectRatio.
    """
    model = "gemini-2.5-flash-image"
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Create a picture of a nano banana dish in a fancy restaurant with a Gemini theme",
                }
            ],
        }
    ]
    optional_params = {"image_config": {"aspect_ratio": "16:9"}}
    litellm_params = {}
    transform_request_params = {
        "messages": messages,
        "model": model,
        "optional_params": optional_params,
        "custom_llm_provider": "gemini",
        "litellm_params": litellm_params,
        "cached_content": None,
    }

    rb: RequestBody = transformation.transform_request_body(**transform_request_params)

    assert "generationConfig" in rb
    assert "image_config" in rb["generationConfig"]
    assert rb["generationConfig"]["image_config"] == {"aspect_ratio": "16:9"}


@pytest.mark.asyncio
async def test__transform_request_body_image_config_with_image_size():
    """Test imageSize parameter support in imageConfig"""
    model = "gemini-3-pro-image-preview"
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Generate a 4K image of Tokyo skyline"}],
        }
    ]
    optional_params = {
        "imageConfig": {"aspectRatio": "16:9", "imageSize": "4K"},
        "responseModalities": ["Image"],
    }
    litellm_params = {}
    transform_request_params = {
        "messages": messages,
        "model": model,
        "optional_params": optional_params,
        "custom_llm_provider": "gemini",
        "litellm_params": litellm_params,
        "cached_content": None,
    }

    rb: RequestBody = transformation.transform_request_body(**transform_request_params)

    assert "generationConfig" in rb
    assert "imageConfig" in rb["generationConfig"]
    assert rb["generationConfig"]["imageConfig"]["aspectRatio"] == "16:9"
    assert rb["generationConfig"]["imageConfig"]["imageSize"] == "4K"


def test__transform_request_body_google_maps_json_schema_uses_response_format():
    """googleMaps + JSON schema must use responseFormat, not response_mime_type."""
    messages = [{"role": "user", "content": "Find restaurants in Mumbai"}]
    schema = {
        "type": "object",
        "properties": {"places": {"type": "array"}},
        "required": ["places"],
    }
    optional_params = {
        "tools": [{"googleMaps": {}}],
        "response_mime_type": "application/json",
        "response_json_schema": schema,
    }
    transform_request_params = {
        "messages": messages,
        "model": "gemini/gemini-3.1-flash-lite",
        "optional_params": optional_params,
        "custom_llm_provider": "gemini",
        "litellm_params": {},
        "cached_content": None,
    }

    rb: RequestBody = transformation.transform_request_body(**transform_request_params)

    gen = rb["generationConfig"]
    assert "responseFormat" in gen
    assert gen["responseFormat"]["text"]["mimeType"] == "APPLICATION_JSON"
    assert gen["responseFormat"]["text"]["schema"] == schema
    assert "response_mime_type" not in gen
    assert "response_json_schema" not in gen


def test_map_function_google_search_snake_case():
    """
    Test that google_search tool (snake_case) is properly mapped to googleSearch.
    Fixes issue where tools=[{"google_search": {}}] was being stripped.
    """
    config = VertexGeminiConfig()
    optional_params = {}

    # Test snake_case google_search
    tools = [{"google_search": {}}]
    result = config.map_function(tools, optional_params)

    assert len(result) == 1
    assert "googleSearch" in result[0]
    assert result[0]["googleSearch"] == {}


def test_map_function_google_search_camel_case():
    """
    Test that googleSearch tool (camelCase) still works.
    """
    config = VertexGeminiConfig()
    optional_params = {}

    # Test camelCase googleSearch
    tools = [{"googleSearch": {}}]
    result = config.map_function(tools, optional_params)

    assert len(result) == 1
    assert "googleSearch" in result[0]
    assert result[0]["googleSearch"] == {}


def test_map_function_google_search_retrieval_snake_case():
    """
    Test that google_search_retrieval tool (snake_case) is properly mapped.
    """
    config = VertexGeminiConfig()
    optional_params = {}

    tools = [{"google_search_retrieval": {"dynamic_retrieval_config": {"mode": "MODE_DYNAMIC"}}}]
    result = config.map_function(tools, optional_params)

    assert len(result) == 1
    assert "googleSearchRetrieval" in result[0]


def test_map_function_enterprise_web_search_snake_case():
    """
    Test that enterprise_web_search tool (snake_case) is properly mapped.
    """
    config = VertexGeminiConfig()
    optional_params = {}

    tools = [{"enterprise_web_search": {}}]
    result = config.map_function(tools, optional_params)

    assert len(result) == 1
    assert "enterpriseWebSearch" in result[0]


async def test_gemini_ai_studio_async_completion_inlines_remote_images_off_the_event_loop(async_only_image_fetch):
    image_url = f"http://img.example/{uuid.uuid4()}.png"
    captured = {}

    def handle(request):
        captured["body"] = request.content.decode()
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Green"}], "role": "model"}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model="gemini/gemini-3.8-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What colour is this?"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        api_key="fake-gemini-key",
        client=client,
    )

    assert response.choices[0].message.content == "Green"
    assert async_only_image_fetch.fetched == [image_url]
    assert image_url not in captured["body"]
    assert async_only_image_fetch.base64_png in captured["body"]


async def test_gemini_ai_studio_async_completion_passes_files_api_uris_through_unfetched(async_only_image_fetch):
    files_api_pdf = f"https://generativelanguage.googleapis.com/v1beta/files/{uuid.uuid4().hex}"
    files_api_image = f"https://generativelanguage.googleapis.com/v1beta/files/{uuid.uuid4().hex}"
    captured = {}

    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "A report"}], "role": "model"}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model="gemini/gemini-3.8-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize these"},
                    {"type": "file", "file": {"file_id": files_api_pdf, "format": "application/pdf"}},
                    {"type": "image_url", "image_url": {"url": files_api_image, "format": "image/png"}},
                ],
            }
        ],
        api_key="fake-gemini-key",
        client=client,
    )

    assert response.choices[0].message.content == "A report"
    assert async_only_image_fetch.fetched == []
    file_parts = [part["file_data"] for part in captured["body"]["contents"][0]["parts"] if "file_data" in part]
    assert file_parts == [
        {"mime_type": "application/pdf", "file_uri": files_api_pdf},
        {"mime_type": "image/png", "file_uri": files_api_image},
    ]


async def test_vertex_ai_async_transform_inlines_only_the_urls_gemini_cannot_fetch_itself(async_only_image_fetch):
    plain_http_png = f"http://img.example/{uuid.uuid4()}.png"
    extensionless_https = f"https://cdn.example/files/{uuid.uuid4().hex}"
    https_png = f"https://img.example/{uuid.uuid4()}.png"
    hinted_extensionless = f"https://cdn.example/files/{uuid.uuid4().hex}"
    files_api_pdf = f"https://generativelanguage.googleapis.com/v1beta/files/{uuid.uuid4().hex}"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe these"},
                {"type": "image_url", "image_url": {"url": plain_http_png}},
                {"type": "image_url", "image_url": {"url": extensionless_https}},
                {"type": "image_url", "image_url": {"url": https_png}},
                {"type": "image_url", "image_url": {"url": hinted_extensionless, "mime_type": "image/webp"}},
                {"type": "file", "file": {"file_id": files_api_pdf, "format": "application/pdf"}},
            ],
        }
    ]

    body = await transformation.async_transform_request_body(
        gemini_api_key=None,
        messages=messages,
        api_base=None,
        model="gemini-3.8-flash",
        client=None,
        timeout=None,
        extra_headers=None,
        optional_params={},
        logging_obj=Mock(),
        custom_llm_provider="vertex_ai",
        litellm_params={},
        vertex_project="qa-project",
        vertex_location="us-central1",
        vertex_auth_header=None,
    )

    inlined = {"inline_data": {"mime_type": "image/png", "data": async_only_image_fetch.base64_png}}
    assert body["contents"][0]["parts"] == [
        {"text": "Describe these"},
        inlined,
        inlined,
        {"file_data": {"mime_type": "image/png", "file_uri": https_png}},
        {"file_data": {"mime_type": "image/webp", "file_uri": hinted_extensionless}},
        {"file_data": {"mime_type": "application/pdf", "file_uri": files_api_pdf}},
    ]
    assert sorted(async_only_image_fetch.fetched) == sorted([plain_http_png, extensionless_https])


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
async def test_async_transform_rejects_a_resolution_the_model_cannot_take_before_downloading(
    monkeypatch: pytest.MonkeyPatch, async_only_image_fetch: AsyncOnlyImageFetch, custom_llm_provider: str
) -> None:
    model: Final = "gemini-3-pro-image"
    monkeypatch.setitem(litellm.model_cost, f"{custom_llm_provider}/{model}", {"supports_part_media_resolution": False})
    image_url: Final = f"http://img.example/{uuid.uuid4()}.png"

    with pytest.raises(litellm.BadRequestError, match="takes no per-image media resolution"):
        await transformation.async_transform_request_body(
            gemini_api_key=None,
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": image_url, "detail": "high"}}],
                }
            ],
            api_base=None,
            model=model,
            client=None,
            timeout=None,
            extra_headers=None,
            optional_params={},
            logging_obj=Mock(),
            custom_llm_provider=custom_llm_provider,
            litellm_params={},
            vertex_project="qa-project",
            vertex_location="us-central1",
            vertex_auth_header=None,
        )

    assert async_only_image_fetch.fetched == []


def test_sync_transform_rejects_a_resolution_the_model_cannot_take_before_creating_a_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = "gemini-3-pro-image"
    monkeypatch.setitem(litellm.model_cost, f"gemini/{model}", {"supports_part_media_resolution": False})
    client: Final = Mock(spec=HTTPHandler)

    with pytest.raises(litellm.BadRequestError, match="takes no per-image media resolution"):
        transformation.sync_transform_request_body(
            gemini_api_key="fake-gemini-key",
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Long context " * 600, "cache_control": {"type": "ephemeral"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"},
                        }
                    ],
                },
            ],
            api_base=None,
            model=model,
            client=client,
            timeout=None,
            extra_headers=None,
            optional_params={},
            logging_obj=Mock(),
            custom_llm_provider="gemini",
            litellm_params={},
            vertex_project=None,
            vertex_location=None,
            vertex_auth_header=None,
        )

    assert client.method_calls == []


def _echo_request_parts(request: httpx.Request) -> httpx.Response:
    parts: Final = json.loads(request.content)["contents"][0]["parts"]
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(parts)}], "role": "model"}, "finishReason": "STOP"}
            ],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        },
    )


def _echo_every_request_part(request: httpx.Request) -> httpx.Response:
    parts: Final = list(chain.from_iterable(content["parts"] for content in json.loads(request.content)["contents"]))
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(parts)}], "role": "model"}, "finishReason": "STOP"}
            ],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        },
    )


_IMAGE_WITH_DETAIL: Final = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64,aW1hZ2U=", "detail": "high"},
}
_LEADING_SYSTEM_IMAGE_MESSAGES: Final[list[openai.AllMessageValues]] = [
    {"role": "system", "content": [{"type": "text", "text": "Match this style"}, _IMAGE_WITH_DETAIL]},
    {"role": "user", "content": "Draw a pelican"},
]


def test_a_leading_system_image_with_detail_reaches_a_model_without_media_resolution_as_text_only() -> None:
    response: Final = litellm.completion(
        model="gemini/gemini-3-pro-image",
        messages=_LEADING_SYSTEM_IMAGE_MESSAGES,
        api_key="fake-gemini-key",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_echo_request_parts))),
    )

    assert json.loads(response.choices[0].message.content) == [{"text": "Draw a pelican"}]


async def test_async_leading_system_image_with_detail_reaches_a_model_without_media_resolution_as_text_only() -> None:
    response: Final = await litellm.acompletion(
        model="gemini/gemini-3-pro-image",
        messages=_LEADING_SYSTEM_IMAGE_MESSAGES,
        api_key="fake-gemini-key",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(_echo_request_parts)),
    )

    assert json.loads(response.choices[0].message.content) == [{"text": "Draw a pelican"}]


def test_a_mid_conversation_system_image_with_detail_reaches_a_model_without_media_resolution_as_text_only() -> None:
    response: Final = litellm.completion(
        model="gemini/gemini-3-pro-image",
        messages=[
            {"role": "user", "content": "Draw a pelican"},
            {"role": "assistant", "content": "Here is a pelican"},
            {"role": "system", "content": [{"type": "text", "text": "Match this style"}, _IMAGE_WITH_DETAIL]},
            {"role": "user", "content": "Draw it again"},
        ],
        api_key="fake-gemini-key",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_echo_every_request_part))),
    )

    sent_parts: Final = json.loads(response.choices[0].message.content)
    assert {"text": "Match this style"} in sent_parts
    assert not any("inline_data" in part for part in sent_parts)


def test_a_user_image_with_detail_after_a_mid_conversation_system_message_still_needs_drop_params() -> None:
    with pytest.raises(litellm.BadRequestError, match="takes no per-image media resolution"):
        litellm.completion(
            model="gemini/gemini-3-pro-image",
            messages=[
                {"role": "user", "content": "Draw a pelican"},
                {"role": "assistant", "content": "Here is a pelican"},
                {"role": "system", "content": "Match this style"},
                {"role": "user", "content": [{"type": "text", "text": "Draw it again"}, _IMAGE_WITH_DETAIL]},
            ],
            api_key="fake-gemini-key",
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_echo_request_parts))),
        )


async def test_gemini_ai_studio_async_completion_sends_a_video_url_part_as_video(
    async_only_image_fetch: AsyncOnlyImageFetch,
) -> None:
    video_url: Final = f"https://videos.example/{uuid.uuid4()}.mp4"
    response: Final = await litellm.acompletion(
        model="gemini/gemini-3.8-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the clip"},
                    {"type": "video_url", "video_url": {"url": video_url}},
                ],
            }
        ],
        api_key="fake-gemini-key",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(_echo_request_parts)),
    )

    assert json.loads(response.choices[0].message.content) == [
        {"text": "Describe the clip"},
        {"file_data": {"mime_type": "video/mp4", "file_uri": video_url}},
    ]
    assert async_only_image_fetch.fetched == []


@pytest.mark.parametrize(
    "video_part, expected_part",
    [
        pytest.param(
            {"type": "video_url", "video_url": "https://videos.example/clip.mov"},
            {"file_data": {"mime_type": "video/mov", "file_uri": "https://videos.example/clip.mov"}},
            id="bare-url-string",
        ),
        pytest.param(
            {"type": "video_url", "video_url": {"url": "gs://qa-bucket/clip.mp4"}},
            {"file_data": {"mime_type": "video/mp4", "file_uri": "gs://qa-bucket/clip.mp4"}},
            id="gcs-uri",
        ),
        pytest.param(
            {"type": "video_url", "video_url": {"url": "data:video/webm;base64,GkXfow=="}},
            {"inline_data": {"mime_type": "video/webm", "data": "GkXfow=="}},
            id="data-url",
        ),
        pytest.param(
            {
                "type": "video_url",
                "video_url": {
                    "url": "https://cdn.example/v/abc",
                    "format": "video/mp4",
                    "detail": "low",
                    "video_metadata": {"fps": 2},
                },
            },
            {
                "file_data": {"mime_type": "video/mp4", "file_uri": "https://cdn.example/v/abc"},
                "media_resolution": {"level": "MEDIA_RESOLUTION_LOW"},
                "video_metadata": {"fps": 2},
            },
            id="format-detail-and-metadata",
        ),
        pytest.param(
            {"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=aqz-KE-bpKQ"}},
            {"file_data": {"mime_type": "video/mp4", "file_uri": "https://www.youtube.com/watch?v=aqz-KE-bpKQ"}},
            id="youtube-link",
        ),
        pytest.param(
            {"type": "video_url", "video_url": {"url": "HTTPS://WWW.YouTube.com/watch?v=aqz-KE-bpKQ"}},
            {"file_data": {"mime_type": "video/mp4", "file_uri": "https://www.youtube.com/watch?v=aqz-KE-bpKQ"}},
            id="youtube-link-in-capitals",
        ),
        pytest.param(
            {"type": "video_url", "video_url": {"url": "https://youtu.be:443/aqz-KE-bpKQ"}},
            {"file_data": {"mime_type": "video/mp4", "file_uri": "https://youtu.be/aqz-KE-bpKQ"}},
            id="youtube-link-with-port",
        ),
        pytest.param(
            {"type": "video_url", "video_url": {"url": "https://www.youtube.com/shorts/aqz-KE-bpKQ"}},
            {"file_data": {"mime_type": "video/mp4", "file_uri": "https://www.youtube.com/shorts/aqz-KE-bpKQ"}},
            id="youtube-short",
        ),
        pytest.param(
            {"type": "video_url", "video_url": {"url": "https://www.youtube.com/embed/aqz-KE-bpKQ"}},
            {"file_data": {"mime_type": "video/mp4", "file_uri": "https://www.youtube.com/embed/aqz-KE-bpKQ"}},
            id="youtube-embed",
        ),
    ],
)
def test_a_video_url_part_reaches_gemini_as_video(
    video_part: Mapping[str, object], expected_part: Mapping[str, object]
) -> None:
    contents: Final = transformation.gemini_convert_messages_with_history(
        [{"role": "user", "content": [{"type": "text", "text": "Describe the clip"}, video_part]}],
        model="gemini-3.8-flash",
        custom_llm_provider="vertex_ai",
    )

    assert contents[0]["parts"] == [{"text": "Describe the clip"}, expected_part]


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
async def test_async_transform_lets_gemini_fetch_youtube_links_itself(
    async_only_image_fetch: AsyncOnlyImageFetch, custom_llm_provider: str
) -> None:
    watch_link: Final = "https://www.youtube.com/watch?v=aqz-KE-bpKQ"
    short_link: Final = "https://youtu.be/aqz-KE-bpKQ"

    body: Final = await transformation.async_transform_request_body(
        gemini_api_key=None,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe these"},
                    {"type": "video_url", "video_url": {"url": watch_link}},
                    {"type": "file", "file": {"file_id": short_link}},
                ],
            }
        ],
        api_base=None,
        model="gemini-3.8-flash",
        client=None,
        timeout=None,
        extra_headers=None,
        optional_params={},
        logging_obj=Mock(),
        custom_llm_provider=custom_llm_provider,
        litellm_params={},
        vertex_project="qa-project",
        vertex_location="us-central1",
        vertex_auth_header=None,
    )

    assert body["contents"][0]["parts"] == [
        {"text": "Describe these"},
        {"file_data": {"mime_type": "video/mp4", "file_uri": watch_link}},
        {"file_data": {"mime_type": "video/mp4", "file_uri": short_link}},
    ]
    assert async_only_image_fetch.fetched == []


def test_gemini_ai_studio_sync_completion_lets_gemini_fetch_youtube_links_itself(
    async_only_image_fetch: AsyncOnlyImageFetch,
) -> None:
    watch_link: Final = "https://www.youtube.com/watch?v=aqz-KE-bpKQ"
    short_link: Final = "https://youtu.be/aqz-KE-bpKQ"
    response: Final = litellm.completion(
        model="gemini/gemini-3.8-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe these"},
                    {"type": "video_url", "video_url": {"url": watch_link}},
                    {"type": "file", "file": {"file_id": short_link}},
                ],
            }
        ],
        api_key="fake-gemini-key",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_echo_request_parts))),
    )

    assert json.loads(response.choices[0].message.content) == [
        {"text": "Describe these"},
        {"file_data": {"mime_type": "video/mp4", "file_uri": watch_link}},
        {"file_data": {"mime_type": "video/mp4", "file_uri": short_link}},
    ]


_WEB_PAGE_LINKS: Final = (
    "https://www.youtube.com/live/aqz-KE-bpKQ",
    "https://www.youtube.com/@Google",
    "https://vimeo.com/76979871",
)


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
@pytest.mark.parametrize("page_url", _WEB_PAGE_LINKS)
def test_a_video_url_linking_a_web_page_is_a_bad_request_instead_of_sending_the_html(
    monkeypatch: pytest.MonkeyPatch, page_url: str, custom_llm_provider: str
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    messages: Final = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Describe the clip"}, {"type": "video_url", "video_url": page_url}],
        }
    ]

    with respx.mock:
        respx.get(page_url).mock(
            return_value=httpx.Response(200, text="<html>clip</html>", headers={"content-type": "text/html"})
        )
        with pytest.raises(litellm.BadRequestError, match="but it holds text/html") as excinfo:
            transformation.gemini_convert_messages_with_history(
                messages, model="gemini-3.8-flash", custom_llm_provider=custom_llm_provider
            )
        dropped: Final = transformation.gemini_convert_messages_with_history(
            messages,
            model="gemini-3.8-flash",
            custom_llm_provider=custom_llm_provider,
            litellm_params={"drop_params": True},
        )

    assert (excinfo.value.llm_provider, excinfo.value.model) == (custom_llm_provider, "gemini-3.8-flash")
    assert dropped[0]["parts"] == [{"text": "Describe the clip"}]


_SYSTEM_MESSAGE_WITH_VIDEO: Final[openai.ChatCompletionSystemMessage] = {
    "role": "system",
    "content": [
        {"type": "text", "text": "Be brief"},
        {"type": "video_url", "video_url": {"url": "https://videos.example/clip.mp4"}},
    ],
}


@pytest.mark.parametrize(
    "messages",
    [
        [_SYSTEM_MESSAGE_WITH_VIDEO, {"role": "user", "content": "Describe the clip"}],
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            _SYSTEM_MESSAGE_WITH_VIDEO,
            {"role": "user", "content": "Describe the clip"},
        ],
    ],
    ids=["leading", "mid_conversation"],
)
def test_a_linked_video_in_a_system_message_is_a_bad_request_naming_the_model_and_provider(
    messages: list[openai.AllMessageValues],
) -> None:
    with pytest.raises(litellm.BadRequestError, match="system instructions take text only") as excinfo:
        transformation.transform_request_body(
            messages=messages,
            model="gemini-3.8-flash",
            optional_params={},
            custom_llm_provider="vertex_ai",
            litellm_params={},
            cached_content=None,
        )

    assert (excinfo.value.llm_provider, excinfo.value.model) == ("vertex_ai", "gemini-3.8-flash")


def test_gemini_completion_rejects_a_video_url_part_without_a_url_instead_of_dropping_it() -> None:
    with pytest.raises(litellm.BadRequestError, match="'video_url' but it has no 'url'"):
        litellm.completion(
            model="gemini/gemini-flash-latest",
            api_key="fake-gemini-key",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Describe the clip"}, {"type": "video_url", "video_url": {}}],
                }
            ],
        )


def test_drop_params_drops_a_video_url_part_without_a_url() -> None:
    contents: Final = transformation.gemini_convert_messages_with_history(
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Describe the clip"}, {"type": "video_url", "video_url": {}}],
            }
        ],
        model="gemini-3.8-flash",
        litellm_params={"drop_params": True},
    )

    assert contents[0]["parts"] == [{"text": "Describe the clip"}]


_FIND_CLIP_CALL: Final = {"id": "call_1", "type": "function", "function": {"name": "find_clip", "arguments": "{}"}}
_URL_LESS_VIDEO: Final = {"type": "video_url", "video_url": {}}


def _turns_with_a_url_less_video(role: str) -> list[Mapping[str, object]]:
    ask: Final = {"role": "user", "content": "Find the clip"}
    if role == "system":
        return [{"role": "system", "content": [{"type": "text", "text": "Be brief"}, _URL_LESS_VIDEO]}, ask]
    if role == "assistant":
        return [ask, {"role": "assistant", "content": [{"type": "text", "text": "Here it is"}, _URL_LESS_VIDEO]}]
    return [
        ask,
        {"role": "assistant", "content": None, "tool_calls": [_FIND_CLIP_CALL]},
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "text", "text": '{"ok":true}'}, _URL_LESS_VIDEO],
        },
    ]


_MIB: Final = 1024 * 1024


@dataclass(slots=True)
class _OversizedVideoHost:
    sent_bytes: int = 0

    def body(self) -> Iterator[bytes]:
        for chunk in itertools.repeat(b"\0" * _MIB, int(2 * MAX_IMAGE_URL_DOWNLOAD_SIZE_MB)):
            self.sent_bytes += len(chunk)
            yield chunk


def _turns_with_a_linked_video(role: str, url: str) -> list[Mapping[str, object]]:
    video: Final = {"type": "video_url", "video_url": {"url": url}}
    if role == "user":
        return [{"role": "user", "content": [{"type": "text", "text": "Describe the clip"}, video]}]
    return [
        {"role": "user", "content": "Find the clip"},
        {"role": "assistant", "content": None, "tool_calls": [_FIND_CLIP_CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": [video]},
    ]


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
@pytest.mark.parametrize("role", ["user", "tool"])
def test_an_oversized_linked_video_stops_downloading_at_the_size_limit(role: str, custom_llm_provider: str) -> None:
    video_url: Final = f"https://8.8.8.8/{uuid.uuid4()}"
    host: Final = _OversizedVideoHost()

    with respx.mock as router:
        router.get(video_url).mock(
            side_effect=lambda _: httpx.Response(200, headers={"content-type": "video/mp4"}, content=host.body())
        )
        with pytest.raises(litellm.BadRequestError):
            transformation.gemini_convert_messages_with_history(
                _turns_with_a_linked_video(role, video_url),
                model="gemini-3.8-flash",
                custom_llm_provider=custom_llm_provider,
            )

    assert 0 < host.sent_bytes <= MAX_IMAGE_URL_DOWNLOAD_SIZE_MB * _MIB + _MIB


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
@pytest.mark.parametrize("role", ["user", "tool"])
def test_a_compressed_linked_video_is_a_bad_request_without_unpacking_it(role: str, custom_llm_provider: str) -> None:
    video_url: Final = f"https://8.8.8.8/{uuid.uuid4()}"

    with respx.mock as router:
        route: Final = router.get(video_url).respond(
            200, headers={"content-type": "video/mp4", "content-encoding": "gzip"}, content=gzip.compress(b"\0" * _MIB)
        )
        with pytest.raises(litellm.BadRequestError):
            transformation.gemini_convert_messages_with_history(
                _turns_with_a_linked_video(role, video_url),
                model="gemini-3.8-flash",
                custom_llm_provider=custom_llm_provider,
            )

    assert route.calls.last.request.headers["accept-encoding"] == "identity"


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
def test_a_message_video_that_fails_to_download_is_a_bad_request_without_its_link_or_dropped_under_drop_params(
    custom_llm_provider: str,
) -> None:
    signature: Final = uuid.uuid4().hex
    video_url: Final = f"https://8.8.8.8/{uuid.uuid4()}?X-Goog-Signature={signature}"
    turns: Final = _turns_with_a_linked_video("user", video_url)

    with respx.mock as router:
        router.get(video_url).respond(404)
        with pytest.raises(litellm.BadRequestError) as excinfo:
            transformation.gemini_convert_messages_with_history(
                turns, model="gemini-3.8-flash", custom_llm_provider=custom_llm_provider
            )
        dropped: Final = transformation.gemini_convert_messages_with_history(
            turns,
            model="gemini-3.8-flash",
            custom_llm_provider=custom_llm_provider,
            litellm_params={"drop_params": True},
        )

    assert (excinfo.value.llm_provider, excinfo.value.model) == (custom_llm_provider, "gemini-3.8-flash")
    assert signature not in "".join(traceback.format_exception(excinfo.value))
    assert dropped[0]["parts"] == [{"text": "Describe the clip"}]


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
def test_a_message_image_that_fails_to_download_still_raises_its_fetch_error(custom_llm_provider: str) -> None:
    image_url: Final = f"https://8.8.8.8/{uuid.uuid4()}"
    turns: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe it"},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }
    ]

    with respx.mock as router:
        router.get(image_url).respond(404)
        with pytest.raises(litellm.ImageFetchError):
            transformation.gemini_convert_messages_with_history(
                turns, model="gemini-3.8-flash", custom_llm_provider=custom_llm_provider
            )


@pytest.mark.parametrize("role", ["system", "assistant", "tool"])
def test_a_url_less_video_url_part_in_any_role_is_a_bad_request_instead_of_a_silent_drop(role: str) -> None:
    with pytest.raises(litellm.BadRequestError):
        litellm.completion(
            model="gemini/gemini-flash-latest", api_key="fake-gemini-key", messages=_turns_with_a_url_less_video(role)
        )


@pytest.mark.parametrize(
    "role, expected_last_turn, expected_system",
    [
        pytest.param(
            "system",
            {"role": "user", "parts": [{"text": "Find the clip"}]},
            {"parts": [{"text": "Be brief"}]},
            id="system",
        ),
        pytest.param("assistant", {"role": "model", "parts": [{"text": "Here it is"}]}, None, id="assistant"),
        pytest.param(
            "tool",
            {
                "role": "user",
                "parts": [{"function_response": {"name": "find_clip", "response": {"ok": True}, "id": "call_1"}}],
            },
            None,
            id="tool",
        ),
    ],
)
def test_drop_params_drops_a_url_less_video_url_part_in_any_role(
    role: str, expected_last_turn: Mapping[str, object], expected_system: Mapping[str, object] | None
) -> None:
    body: Final = transformation.transform_request_body(
        messages=_turns_with_a_url_less_video(role),
        model="gemini-3.8-flash",
        optional_params={},
        custom_llm_provider="gemini",
        litellm_params={"drop_params": True},
        cached_content=None,
    )

    assert body["contents"][-1] == expected_last_turn
    assert body.get("system_instruction") == expected_system


def test_image_only_user_content_logs_the_blank_text_fixup_at_debug(caplog: pytest.LogCaptureFixture) -> None:
    messages: Final = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}
    ]

    with caplog.at_level(logging.DEBUG, logger=verbose_logger.name):
        contents: Final = transformation.gemini_convert_messages_with_history(messages)

    fixups: Final = tuple(r for r in caplog.records if "No text in user content" in r.getMessage())
    assert tuple(r.levelno for r in fixups) == (logging.DEBUG,)
    assert contents[0]["parts"][-1] == {"text": " "}


_EMPTY_USER_MESSAGES: Final = (
    pytest.param({"role": "user", "content": ""}, id="empty_string"),
    pytest.param({"role": "user", "content": []}, id="empty_list"),
    pytest.param({"role": "user", "content": None}, id="null"),
    pytest.param({"role": "user"}, id="missing"),
    pytest.param({"role": "user", "content": [{"type": "text", "text": ""}]}, id="empty_text_block"),
)


@pytest.mark.parametrize("empty_user_message", _EMPTY_USER_MESSAGES)
def test_an_empty_trailing_user_message_still_ends_the_request_on_a_user_turn(
    empty_user_message: openai.AllMessageValues,
) -> None:
    contents: Final = transformation.gemini_convert_messages_with_history(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello! How can I help?"},
            empty_user_message,
        ]
    )

    assert contents == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello! How can I help?"}]},
        {"role": "user", "parts": [{"text": " "}]},
    ]


@pytest.mark.parametrize("malformed_content", [pytest.param(0, id="int"), pytest.param({}, id="object")])
def test_a_trailing_user_message_with_malformed_content_gets_no_blank_user_turn(malformed_content: object) -> None:
    contents: Final = transformation.gemini_convert_messages_with_history(
        cast(
            list[openai.AllMessageValues],
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": malformed_content},
            ],
        )
    )

    assert contents == [
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"text": "Hello!"}]},
    ]


_WEATHER_TOOL_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ],
}
_WEATHER_TOOL_RESULT: Final = {"role": "tool", "tool_call_id": "call_weather", "content": "Sunny"}


def _all_parts(contents: list[ContentType]) -> list[object]:
    return list(chain.from_iterable(content["parts"] for content in contents))


@pytest.mark.parametrize(
    "later_turns",
    [
        pytest.param(
            [{"role": "assistant", "content": "Still there?"}, {"role": "user", "content": "Yes"}],
            id="assistant_reply",
        ),
        pytest.param([_WEATHER_TOOL_CALL, _WEATHER_TOOL_RESULT], id="function_call"),
    ],
)
@pytest.mark.parametrize("empty_user_message", _EMPTY_USER_MESSAGES)
def test_an_empty_user_message_before_later_turns_gets_no_blank_user_turn(
    empty_user_message: openai.AllMessageValues, later_turns: list[openai.AllMessageValues]
) -> None:
    contents: Final = transformation.gemini_convert_messages_with_history(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            empty_user_message,
            *later_turns,
        ]
    )

    assert {"text": " "} not in _all_parts(contents)


@pytest.mark.parametrize("empty_user_message", _EMPTY_USER_MESSAGES)
def test_an_empty_user_message_after_tool_results_gets_no_blank_user_turn(
    empty_user_message: openai.AllMessageValues,
) -> None:
    contents: Final = transformation.gemini_convert_messages_with_history(
        [{"role": "user", "content": "Weather in Paris?"}, _WEATHER_TOOL_CALL, _WEATHER_TOOL_RESULT, empty_user_message]
    )

    assert [tuple(part) for part in contents[2]["parts"]] == [("function_response",)]
    assert {"text": " "} not in _all_parts(contents)


@pytest.mark.parametrize("custom_llm_provider, expected_provider", [("gemini", "gemini"), (None, "vertex_ai")])
def test_tool_call_conversion_error_names_the_calling_provider(
    custom_llm_provider: str | None, expected_provider: str
) -> None:
    messages: Final = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ["Boston"]}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]

    with pytest.raises(litellm.BadRequestError) as exc_info:
        transformation.gemini_convert_messages_with_history(messages, custom_llm_provider=custom_llm_provider)

    assert exc_info.value.llm_provider == expected_provider


def test_tool_call_arguments_gemini_cannot_use_are_dropped_when_drop_params_is_set() -> None:
    messages: Final = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ["Boston"]}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]

    contents: Final = transformation.gemini_convert_messages_with_history(
        messages, litellm_params={"drop_params": True}, custom_llm_provider="gemini"
    )

    assert contents[1]["parts"] == [{"function_call": {"name": "get_weather", "args": {}}}]


def test_gemini_completion_reports_a_tool_call_it_cannot_convert_as_a_gemini_bad_request() -> None:
    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.completion(
            model="gemini/gemini-flash-latest",
            api_key="test-key",
            messages=[
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": {"location": "Boston"}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ],
        )

    assert exc_info.value.llm_provider == "gemini"
    assert "must be a JSON string, got dict" in str(exc_info.value)


_LOOKUP_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "anyOf": [
                {"type": "object", "properties": {"a": {"type": "integer", "enum": [1, 2]}}, "required": ["a"]},
                {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]},
            ]
        },
    },
}
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _declarations(model: str, tool_choice: str, extra_body: dict[str, object] | None) -> list[dict[str, object]]:
    optional_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": [_LOOKUP_TOOL, _WEATHER_TOOL], "tool_choice": tool_choice},
        optional_params={},
        model=model,
        drop_params=False,
    )
    body: Final = transformation.transform_request_body(
        messages=[{"role": "user", "content": "Find the record named Atlas"}],
        model=model,
        optional_params={**optional_params, **({} if extra_body is None else {"extra_body": extra_body})},
        custom_llm_provider="gemini",
        litellm_params={},
        cached_content=None,
    )
    return body["tools"][0]["function_declarations"]


@pytest.mark.parametrize(
    ("extra_body", "forced"),
    [
        ({"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}, True),
        ({"tool_config": {"function_calling_config": {"mode": "VALIDATED"}}}, True),
        ({"toolConfig": {"functionCallingConfig": {"mode": "any"}}}, True),
        ({"toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["lookup"]}}}, True),
        ({"toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowed_function_names": ["weather"]}}}, False),
        ({"toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}}, False),
        ({"toolConfig": {"retrievalConfig": {"languageCode": "en"}}}, False),
        (None, False),
    ],
    ids=[
        "any",
        "validated-snake-case",
        "lowercase-any",
        "any-named-union-tool",
        "any-named-other-tool",
        "auto",
        "no-mode",
        "none",
    ],
)
@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-4-argon"])
def test_a_tool_call_forced_through_extra_body_keeps_a_bare_root_union_tool_as_tool_choice_does(
    model: str, extra_body: dict[str, object] | None, forced: bool
) -> None:
    lookup, weather = _declarations(model, "auto", extra_body)
    forced_lookup, forced_weather = _declarations(model, "required", None)
    free_lookup, _ = _declarations(model, "auto", None)

    assert "parameters" in forced_lookup and "parametersJsonSchema" in free_lookup
    assert lookup == (forced_lookup if forced else free_lookup)
    assert weather == forced_weather


@pytest.mark.parametrize("provider", ["gemini", "vertex_ai"])
@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(("choice", "mode"), [("validated", "VALIDATED"), ("required", "ANY")])
def test_gemini_serializes_schema_constrained_tool_choice(
    provider: Literal["gemini", "vertex_ai"], drop_params: bool, choice: str, mode: str
) -> None:
    model: Final = "gemini-3.8-flash"
    config: Final = GoogleAIStudioGeminiConfig() if provider == "gemini" else VertexGeminiConfig()
    params: Final = config.map_openai_params(
        non_default_params={"tools": [_LOOKUP_TOOL], "tool_choice": choice},
        optional_params={},
        model=model,
        drop_params=drop_params,
    )
    body: Final = transformation.transform_request_body(
        messages=[{"role": "user", "content": "Find the record named Atlas"}],
        model=model,
        optional_params=params,
        custom_llm_provider=provider,
        litellm_params={},
        cached_content=None,
    )

    assert body["toolConfig"]["functionCallingConfig"]["mode"] == mode
    assert "parameters" in body["tools"][0]["function_declarations"][0]


@pytest.mark.parametrize(
    ("tool_choice", "caller_calling", "expected"),
    [
        (
            "required",
            {"streamFunctionCallArguments": True},
            {"mode": "ANY", "streamFunctionCallArguments": True},
        ),
        (
            {"type": "function", "function": {"name": "lookup"}},
            {"streamFunctionCallArguments": True},
            {"mode": "ANY", "allowed_function_names": ["lookup"], "streamFunctionCallArguments": True},
        ),
        (
            "required",
            {"mode": "AUTO", "streamFunctionCallArguments": True},
            {"mode": "AUTO", "streamFunctionCallArguments": True},
        ),
        (
            {"type": "function", "function": {"name": "lookup"}},
            {"allowedFunctionNames": ["weather"]},
            {"allowedFunctionNames": ["weather"]},
        ),
    ],
    ids=["flag-only-keeps-required", "flag-only-keeps-named-function", "caller-mode-wins", "caller-names-win"],
)
def test_an_extra_body_function_calling_config_keeps_the_tool_choice_it_does_not_override(
    tool_choice: str | dict[str, object], caller_calling: dict[str, object], expected: dict[str, object]
) -> None:
    model: Final = "gemini-3.8-flash"
    params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": [_LOOKUP_TOOL], "tool_choice": tool_choice},
        optional_params={},
        model=model,
        drop_params=False,
    )
    body: Final = transformation.transform_request_body(
        messages=[{"role": "user", "content": "Find the record named Atlas"}],
        model=model,
        optional_params={**params, "extra_body": {"toolConfig": {"functionCallingConfig": caller_calling}}},
        custom_llm_provider="vertex_ai",
        litellm_params={},
        cached_content=None,
    )

    assert body["toolConfig"]["functionCallingConfig"] == expected


_RECORD_SCHEMA_PAST_THE_ENUM_BUDGET: Final = {
    "type": "object",
    "properties": {
        "record_id": {"type": "integer", "enum": [1, 2]},
        "region": {"type": "string", "enum": [f"region_{n:03d}".ljust(32, "x") for n in range(70)]},
    },
    "required": ["record_id"],
}
_RECORD_PARAMETERS: Final[Mapping[str, Mapping[str, object]]] = {
    "plain-parameters": _RECORD_SCHEMA_PAST_THE_ENUM_BUDGET,
    "root-anyof-parameters-json-schema": {
        "anyOf": [
            _RECORD_SCHEMA_PAST_THE_ENUM_BUDGET,
            {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
        ]
    },
}
_LEVEL_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "set_level",
        "parameters": {"type": "object", "properties": {"level": {"type": "integer", "enum": [1, 2, 5]}}},
    },
}
_ANSWER_SCHEMA_FORMAT: Final = {
    "type": "json_schema",
    "json_schema": {"name": "answer", "schema": {"type": "object", "properties": {"answer": {"type": "string"}}}},
}


@pytest.mark.parametrize(
    ("map_params", "caller_calling", "kept"),
    [
        ({}, {"mode": "ANY"}, False),
        ({}, {"mode": "any", "allowedFunctionNames": ["set_level"]}, True),
        ({}, {"mode": "ANY", "allowed_function_names": ["open_record"]}, False),
        ({}, {"mode": "AUTO"}, True),
        ({}, {"streamFunctionCallArguments": True}, True),
        ({"tool_choice": "none"}, {"mode": "AUTO"}, False),
        ({"tool_choice": "none", "response_format": _ANSWER_SCHEMA_FORMAT}, {"mode": "AUTO"}, False),
        (
            {"tool_choice": "none", "response_format": _ANSWER_SCHEMA_FORMAT},
            {"streamFunctionCallArguments": True},
            False,
        ),
    ],
    ids=[
        "any",
        "any-allowing-the-small-tool",
        "any-allowing-the-large-tool",
        "auto",
        "no-mode",
        "auto-over-none",
        "auto-over-none-with-response-schema",
        "no-mode-over-none-with-response-schema",
    ],
)
@pytest.mark.parametrize("record_shape", list(_RECORD_PARAMETERS))
def test_an_extra_body_tool_mode_drops_integer_enums_only_when_the_declarations_it_constrains_pass_the_enum_budget(
    map_params: dict[str, object], caller_calling: dict[str, object], kept: bool, record_shape: str
) -> None:
    model: Final = "gemini-3.8-flash"
    record_tool: Final = {
        "type": "function",
        "function": {"name": "open_record", "parameters": _RECORD_PARAMETERS[record_shape]},
    }
    params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": [record_tool, _LEVEL_TOOL], **map_params},
        optional_params={},
        model=model,
        drop_params=False,
    )

    body: Final = transformation.transform_request_body(
        messages=[{"role": "user", "content": "Open record 1000000000000"}],
        model=model,
        optional_params={**params, "extra_body": {"toolConfig": {"functionCallingConfig": caller_calling}}},
        custom_llm_provider="vertex_ai",
        litellm_params={},
        cached_content=None,
    )

    level_declaration: Final = body["tools"][0]["function_declarations"][1]
    assert level_declaration["name"] == "set_level"
    assert level_declaration["parameters"]["properties"]["level"] == (
        {"type": "integer", "enum": ["1", "2", "5"]} if kept else {"type": "integer"}
    )


def _late_forcing_tool(name: str, properties: dict[str, object], required: Sequence[str] = ()) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": properties, "required": list(required)},
        },
    }


_PINNED_ENTRY_TOOLS: Final = [
    _late_forcing_tool(
        "pick_region", {"region": {"type": "string", "enum": [f"region-{n:03d}-zone-abcd" for n in range(30)]}}
    ),
    _late_forcing_tool(
        "record_entry",
        {
            "mode": {"type": "string", "const": "fast"},
            "count": {"type": "integer", "const": 5},
            "entry": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "enum": [f"c{n:06d}" for n in range(30)]},
                    "kind": {"type": "string"},
                },
                "required": ["code", "kind"],
                "anyOf": [{"properties": {"kind": {"const": "a"}}}, {"properties": {"kind": {"const": "b"}}}],
            },
        },
        required=("mode", "count", "entry"),
    ),
    _late_forcing_tool("set_tier", {"tier": {"type": "integer", "enum": list(range(500000, 500250))}}),
    _late_forcing_tool(
        "assign_owner",
        {
            "owner": {
                "type": ["string", "null"],
                "anyOf": [{"enum": [f"h{n:05d}" for n in range(20)]}, {"pattern": "^user-[0-9]{4}$"}],
            }
        },
    ),
]


@pytest.mark.parametrize(
    "late_params",
    [
        {
            "extra_body": {
                "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["record_entry"]}}
            }
        },
        {"extra_body": {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}},
    ],
    ids=["extra-body-any-naming-the-tool", "extra-body-any"],
)
def test_a_late_forced_tool_keeps_the_pins_the_whole_request_count_keeps(late_params: dict[str, object]) -> None:
    model: Final = "gemini-3.8-flash"
    params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": _PINNED_ENTRY_TOOLS}, optional_params={}, model=model, drop_params=False
    )

    body: Final = transformation.transform_request_body(
        messages=[{"role": "user", "content": "Record an entry in mode slow"}],
        model=model,
        optional_params={**params, **late_params},
        custom_llm_provider="vertex_ai",
        litellm_params={},
        cached_content=None,
    )

    record_entry: Final = body["tools"][0]["function_declarations"][1]
    assert record_entry["name"] == "record_entry"
    assert record_entry["parameters"]["properties"]["mode"] == {"type": "string", "enum": ["fast"]}


def test_a_late_forced_mode_keeps_the_integer_enums_a_request_under_the_budget_sends() -> None:
    model: Final = "gemini-3.8-flash"
    tools: Final = [
        _late_forcing_tool(
            "pick_region", {"region": {"type": "string", "enum": [f"region-{n:03d}-zone-abcd" for n in range(70)]}}
        ),
        _late_forcing_tool("set_tier", {"tier": {"type": "integer", "enum": list(range(500000, 500095))}}),
        _late_forcing_tool(
            "route_order",
            {"lane": {"type": "string", "const": "express-overnight-priority-lane"}, "note": {"type": "string"}},
        ),
    ]
    params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model=model, drop_params=False
    )

    body: Final = transformation.transform_request_body(
        messages=[{"role": "user", "content": "Set the highest tier"}],
        model=model,
        optional_params={**params, "extra_body": {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}},
        custom_llm_provider="vertex_ai",
        litellm_params={},
        cached_content=None,
    )

    set_tier: Final = body["tools"][0]["function_declarations"][1]
    assert set_tier["name"] == "set_tier"
    assert set_tier["parameters"]["properties"]["tier"]["enum"][-1] == "500094"


_ANSWER_SCHEMA: Final = {"type": "object", "properties": {"answer": {"type": "string"}}}


@pytest.mark.parametrize(
    ("sent_params", "kept"),
    [
        ({}, True),
        ({"response_mime_type": "application/json"}, False),
        ({"response_mime_type": "text/plain"}, True),
        ({"extra_body": {"generationConfig": {"responseMimeType": "application/json"}}}, False),
        ({"extra_body": {"generationConfig": {"responseFormat": {"text": {"mimeType": "APPLICATION_JSON"}}}}}, False),
        ({"responseFormat": {"text": {"mimeType": "TEXT_PLAIN", "schema": _ANSWER_SCHEMA}}}, False),
        ({"extra_body": {"generationConfig": {"responseFormat": {"text": {"mimeType": "TEXT_PLAIN"}}}}}, True),
        ({"response_schema": _ANSWER_SCHEMA, "response_mime_type": "application/json"}, False),
        ({"extra_body": {"generationConfig": {"responseSchema": _ANSWER_SCHEMA}}}, False),
        ({"extra_body": {"generation_config": {"response_json_schema": _ANSWER_SCHEMA}}}, False),
        (
            {
                "extra_body": {
                    "generationConfig": {"responseJsonSchema": _ANSWER_SCHEMA},
                    "toolConfig": {"functionCallingConfig": {"mode": "NONE"}},
                }
            },
            False,
        ),
    ],
    ids=[
        "no-schema",
        "json-mime-type-only",
        "text-mime-type",
        "extra-body-json-mime-type",
        "extra-body-gemini-json-response-format",
        "top-level-gemini-response-format-schema",
        "extra-body-gemini-text-response-format",
        "top-level-response-schema",
        "extra-body-response-schema",
        "extra-body-snake-case-response-json-schema",
        "extra-body-response-schema-with-mode-none",
    ],
)
def test_a_json_output_the_map_step_did_not_see_counts_every_tool_toward_the_enum_budget(
    sent_params: dict[str, object], kept: bool
) -> None:
    model: Final = "gemini-3.8-flash"
    record_tool: Final = {
        "type": "function",
        "function": {"name": "open_record", "parameters": _RECORD_SCHEMA_PAST_THE_ENUM_BUDGET},
    }
    params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": [record_tool, _LEVEL_TOOL]},
        optional_params={},
        model=model,
        drop_params=False,
    )

    body: Final = transformation.transform_request_body(
        messages=[{"role": "user", "content": "Open record 1000000000000"}],
        model=model,
        optional_params={**params, **sent_params},
        custom_llm_provider="vertex_ai",
        litellm_params={},
        cached_content=None,
    )

    declarations: Final = body["tools"][0]["function_declarations"]
    assert declarations[1]["parameters"]["properties"]["level"] == (
        {"type": "integer", "enum": ["1", "2", "5"]} if kept else {"type": "integer"}
    )
    assert ("enum" in declarations[0]["parameters"]["properties"]["record_id"]) is kept


@pytest.mark.parametrize(
    ("sent_params", "kept"),
    [
        ({}, True),
        ({"extra_body": {"generationConfig": {"responseSchema": _ANSWER_SCHEMA}}}, False),
        ({"response_schema": _ANSWER_SCHEMA, "response_mime_type": "application/json"}, False),
    ],
    ids=["no-schema", "extra-body-response-schema", "top-level-response-schema"],
)
def test_a_context_cache_stores_the_tools_the_sent_request_budget_allows(
    sent_params: dict[str, object], kept: bool
) -> None:
    model: Final = "gemini-3.8-flash"
    record_tool: Final = {
        "type": "function",
        "function": {"name": "open_record", "parameters": _RECORD_SCHEMA_PAST_THE_ENUM_BUDGET},
    }
    params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": [record_tool, _LEVEL_TOOL]},
        optional_params={},
        model=model,
        drop_params=False,
    )
    prefix: Final = f"{uuid.uuid4()} cacheable prefix " * int(get_prompt_cache_min_tokens(model=f"vertex_ai/{model}"))
    client: Final = MagicMock(spec=HTTPHandler)
    client.get.return_value = MagicMock(json=lambda: {"cachedContents": []})
    client.post.return_value = MagicMock(
        json=lambda: {"name": "cachedContents/1", "expireTime": "2100-01-01T00:00:00.000000Z"}
    )

    transformation.sync_transform_request_body(
        gemini_api_key=None,
        messages=[
            {"role": "system", "content": [{"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "Open record 1000000000000"},
        ],
        api_base=None,
        model=model,
        client=client,
        timeout=30.0,
        extra_headers=None,
        optional_params={**params, **sent_params},
        logging_obj=MagicMock(model_call_details={}),
        custom_llm_provider="vertex_ai",
        litellm_params={},
        vertex_project="qa-project",
        vertex_location="us-central1",
        vertex_auth_header="token",
    )

    cached_declarations: Final = client.post.call_args.kwargs["json"]["tools"][0]["function_declarations"]
    assert cached_declarations[1]["parameters"]["properties"]["level"] == (
        {"type": "integer", "enum": ["1", "2", "5"]} if kept else {"type": "integer"}
    )


_GEMINI_ANSWER: Final = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": "Hi"}]}, "finishReason": "STOP", "index": 0}],
    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
}


def _gemini_reply(stream: bool) -> httpx.Response:
    if stream:
        return httpx.Response(
            200,
            content=f"data: {json.dumps(_GEMINI_ANSWER)}\r\n\r\n".encode(),
            headers={"content-type": "text/event-stream"},
        )
    return httpx.Response(200, json=_GEMINI_ANSWER)


@pytest.mark.parametrize(
    "flag_body",
    [
        {"toolConfig": {"functionCallingConfig": {"streamFunctionCallArguments": True}}},
        {"tool_config": {"function_calling_config": {"stream_function_call_arguments": True}}},
    ],
    ids=["camel-case", "snake-case"],
)
@pytest.mark.parametrize("with_tools", [True, False], ids=["tools", "no-tools"])
@pytest.mark.parametrize(
    ("stream", "drop_params", "sends_flag"),
    [(False, True, False), (False, False, True), (True, True, True)],
    ids=["unary-drop-params", "unary-keeps-flag", "stream-keeps-flag"],
)
def test_a_deployment_wide_streamed_arguments_flag_leaves_unary_calls_under_drop_params(
    flag_body: dict[str, object], with_tools: bool, stream: bool, drop_params: bool, sends_flag: bool
) -> None:
    tool_params: Final = {"tools": [_LOOKUP_TOOL], "tool_choice": "required"} if with_tools else {}
    with respx.mock:
        route: Final = respx.post(url__regex=r"https://generativelanguage\.googleapis\.com/.*").mock(
            return_value=_gemini_reply(stream)
        )
        response: Final = litellm.completion(
            model="gemini/gemini-3.5-flash",
            messages=[{"role": "user", "content": "Find the record named Atlas"}],
            stream=stream,
            api_key="test-gemini-key",
            drop_params=drop_params,
            extra_body=flag_body,
            **tool_params,
        )
        if stream:
            assert [chunk for chunk in response]
        sent_body: Final = json.loads(route.calls.last.request.content)

    sent: Final = json.dumps(sent_body)
    assert ("streamFunctionCallArguments" in sent or "stream_function_call_arguments" in sent) is sends_flag
    assert not with_tools or sent_body["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"
    assert with_tools or sends_flag or not {"toolConfig", "tool_config"} & sent_body.keys()


def test_gemini_rejects_unknown_tool_choice_even_with_dropping_enabled() -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="validatd") as error:
        VertexGeminiConfig().map_openai_params(
            non_default_params={"tool_choice": "validatd"},
            optional_params={},
            model="gemini-3.8-flash",
            drop_params=True,
        )

    assert error.value.status_code == 400


def _gemini_request_body(messages: list[openai.AllMessageValues]) -> RequestBody:
    return transformation.transform_request_body(
        messages=messages,
        model="gemini-3.8-flash",
        optional_params={},
        custom_llm_provider="vertex_ai",
        litellm_params={},
        cached_content=None,
    )


def _exchange_with_a_reminder(turn: int) -> tuple[openai.AllMessageValues, ...]:
    return (
        {"role": "user", "content": f"question {turn}"},
        {"role": "system", "content": f"{turn} of 8 turns used"},
        {"role": "assistant", "content": f"answer {turn}"},
    )


def _conversation_with_a_reminder_after_each_user_turn(user_turns: int) -> list[openai.AllMessageValues]:
    exchanges: Final = tuple(chain.from_iterable(map(_exchange_with_a_reminder, range(1, user_turns + 1))))
    return [{"role": "system", "content": "You are terse."}, *exchanges[:-1]]


def test_a_reminder_after_each_user_turn_keeps_the_gemini_prompt_prefix_stable_across_turns():
    turn_three: Final = _gemini_request_body(_conversation_with_a_reminder_after_each_user_turn(3))
    turn_four: Final = _gemini_request_body(_conversation_with_a_reminder_after_each_user_turn(4))

    assert turn_three["system_instruction"] == {"parts": [{"text": "You are terse."}]}
    assert turn_four["system_instruction"] == turn_three["system_instruction"]
    assert len(turn_four["contents"]) > len(turn_three["contents"])
    assert turn_four["contents"][: len(turn_three["contents"])] == turn_three["contents"]


def test_a_mid_conversation_system_message_reaches_gemini_as_a_user_part_after_the_operator_note():
    messages: Final = [
        {"role": "system", "content": "You are terse."},
        {"role": "system", "content": [{"type": "text", "text": "Answer in "}, {"type": "text", "text": "French."}]},
        {"role": "user", "content": "question 1"},
        {"role": "system", "content": "1 of 8 turns used"},
    ]
    sent: Final = json.loads(json.dumps(messages))

    body: Final = _gemini_request_body(messages)

    assert body["system_instruction"] == {"parts": [{"text": "You are terse."}, {"text": "Answer in French."}]}
    assert body["contents"] == [
        {
            "role": "user",
            "parts": [{"text": "question 1"}, {"text": CONVERTED_SYSTEM_NOTE}, {"text": "1 of 8 turns used"}],
        }
    ]
    assert messages == sent


def test_a_leading_system_message_with_no_content_sends_only_the_rest_of_the_conversation():
    body: Final = _gemini_request_body([{"role": "system"}, {"role": "user", "content": "question 1"}])

    assert "system_instruction" not in body
    assert body["contents"] == [{"role": "user", "parts": [{"text": "question 1"}]}]


def test_a_system_message_between_a_tool_call_and_its_result_goes_after_the_function_response():
    body: Final = _gemini_request_body(
        [
            {"role": "user", "content": "weather in Boston?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Boston"}'},
                    }
                ],
            },
            {"role": "system", "content": "Tool results are authoritative."},
            {"role": "tool", "tool_call_id": "call_1", "content": "72F"},
        ]
    )

    contents: Final = body["contents"]
    assert "system_instruction" not in body
    assert [content["role"] for content in contents] == ["user", "model", "user", "user"]
    assert contents[1]["parts"][0]["function_call"]["name"] == "get_weather"
    assert contents[2]["parts"][0]["function_response"]["response"] == {"content": "72F"}
    assert contents[3]["parts"] == [{"text": CONVERTED_SYSTEM_NOTE}, {"text": "Tool results are authoritative."}]


def test_reminders_between_parallel_tool_results_go_after_the_last_function_response():
    def call(call_id: str, name: str) -> openai.ChatCompletionAssistantToolCall:
        return {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}

    body: Final = _gemini_request_body(
        [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "weather and time in Boston?"},
            {"role": "assistant", "content": None, "tool_calls": [call("a", "get_weather"), call("b", "get_time")]},
            {"role": "system", "content": "reminder 1"},
            {"role": "tool", "tool_call_id": "a", "content": "72F"},
            {"role": "system", "content": "reminder 2"},
            {"role": "tool", "tool_call_id": "b", "content": "3pm"},
            {"role": "user", "content": "thanks"},
        ]
    )

    contents: Final = body["contents"]
    assert [content["role"] for content in contents] == ["user", "model", "user", "user"]
    assert [part["function_response"]["name"] for part in contents[2]["parts"]] == ["get_weather", "get_time"]
    assert contents[3]["parts"] == [
        {"text": CONVERTED_SYSTEM_NOTE},
        {"text": "reminder 1"},
        {"text": CONVERTED_SYSTEM_NOTE},
        {"text": "reminder 2"},
        {"text": "thanks"},
    ]


@pytest.mark.parametrize("model", ["gemini-3.8-flash", "gemini-2.5-flash"])
def test_tool_results_answer_calls_from_every_assistant_message_merged_into_one_model_turn(model: str) -> None:
    signature: Final = "c2lnLWNhbGwtYQ=="
    messages: Final = [
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_a__thought__{signature}",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {
            "role": "assistant",
            "reasoning_content": "Now Rome too.",
            "tool_calls": [
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": '{"city": "Rome"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": f"call_a__thought__{signature}", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_b", "content": "noon"},
    ]

    contents: Final = transformation.gemini_convert_messages_with_history(messages=messages, model=model)

    assert [content["role"] for content in contents] == ["user", "model", "user"]
    calls: Final = [part for part in contents[1]["parts"] if "function_call" in part]
    assert [call["function_call"]["name"] for call in calls] == ["get_weather", "get_time"]
    assert calls[0]["thoughtSignature"] == signature
    assert calls[1].get("thoughtSignature") != signature
    responses: Final = [part["function_response"] for part in contents[2]["parts"]]
    assert [response["name"] for response in responses] == ["get_weather", "get_time"]
    assert [response.get("id") for response in responses] == [call["function_call"].get("id") for call in calls]


def _weather_call(city: str) -> dict[str, object]:
    return {
        "id": f"call_{city}",
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
    }


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-3.8-flash"])
def test_parallel_tool_results_sent_out_of_call_order_reach_gemini_in_call_order(model: str) -> None:
    messages: Final = [
        {"role": "user", "content": "Weather in Paris, Rome, and Oslo?"},
        {"role": "assistant", "content": None, "tool_calls": [_weather_call(c) for c in ("Paris", "Rome", "Oslo")]},
        {"role": "tool", "tool_call_id": "call_Oslo", "content": "2C"},
        {"role": "tool", "tool_call_id": "call_Paris", "content": "18C"},
        {"role": "tool", "tool_call_id": "call_Rome", "content": "24C"},
    ]

    contents: Final = transformation.gemini_convert_messages_with_history(messages=messages, model=model)

    assert [part["function_call"]["args"]["city"] for part in contents[1]["parts"]] == ["Paris", "Rome", "Oslo"]
    assert [part["function_response"]["response"] for part in contents[2]["parts"]] == [
        {"content": "18C"},
        {"content": "24C"},
        {"content": "2C"},
    ]


def test_a_tool_result_that_names_no_call_keeps_its_place_among_reordered_results() -> None:
    messages: Final = [
        {"role": "user", "content": "Weather in Paris, Rome, and Oslo?"},
        {"role": "assistant", "content": None, "tool_calls": [_weather_call(c) for c in ("Paris", "Rome", "Oslo")]},
        {"role": "function", "name": "get_weather", "content": "18C"},
        {"role": "tool", "tool_call_id": "call_Oslo", "content": "2C"},
        {"role": "tool", "tool_call_id": "call_Rome", "content": "24C"},
    ]

    contents: Final = transformation.gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-flash")

    assert [part["function_response"]["response"] for part in contents[2]["parts"]] == [
        {"content": "18C"},
        {"content": "24C"},
        {"content": "2C"},
    ]


@pytest.mark.parametrize(
    ("call_ids", "result_ids", "sent"),
    [
        pytest.param(
            ("call_a", "call_b", "call_a"),
            ("call_a", "call_b", "call_a"),
            ("18C", "24C", "2C"),
            id="two calls share an id",
        ),
        pytest.param(
            ("call_a", "call_a", "call_a"),
            ("call_a", "call_a", "call_a"),
            ("18C", "24C", "2C"),
            id="every call shares an id",
        ),
        pytest.param(
            ("call_a", "call_b", "call_c"),
            ("call_a", "call_a", "call_c"),
            ("18C", "24C", "2C"),
            id="one call answered twice",
        ),
        pytest.param(
            ("call_a", "call_b", "call_a"),
            ("unknown", "call_b", "call_a"),
            ("18C", "24C", "2C"),
            id="shared and unknown ids",
        ),
        pytest.param(
            ("call_a", "call_a", "call_b"),
            ("call_b", "call_a", "call_a"),
            ("24C", "2C", "18C"),
            id="shared ids arrive late",
        ),
    ],
)
def test_tool_results_whose_ids_repeat_answer_the_calls_sharing_that_id_in_order(
    call_ids: Sequence[str], result_ids: Sequence[str], sent: Sequence[str]
) -> None:
    cities: Final = ("Paris", "Rome", "Oslo")
    messages: Final = [
        {"role": "user", "content": "Weather in Paris, Rome, and Oslo?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{**_weather_call(city), "id": call_id} for city, call_id in zip(cities, call_ids)],
        },
        *(
            {"role": "tool", "tool_call_id": result_id, "name": "get_weather", "content": content}
            for result_id, content in zip(result_ids, ("18C", "24C", "2C"))
        ),
    ]

    contents: Final = transformation.gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-flash")

    assert [part["function_response"]["response"]["content"] for part in contents[2]["parts"]] == list(sent)


def test_tool_results_for_different_tools_that_share_an_id_each_carry_the_name_of_their_call() -> None:
    messages: Final = [
        {"role": "user", "content": "Weather and time in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {**_weather_call("Paris"), "id": "call_a"},
                {"id": "call_a", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "content": "18C"},
        {"role": "tool", "tool_call_id": "call_a", "content": "noon"},
    ]

    contents: Final = transformation.gemini_convert_messages_with_history(messages=messages, model="gemini-2.5-flash")

    assert [
        (part["function_response"]["name"], part["function_response"]["response"]) for part in contents[2]["parts"]
    ] == [("get_weather", {"content": "18C"}), ("get_time", {"content": "noon"})]


def test_tool_result_cannot_answer_a_call_from_an_earlier_assistant_turn() -> None:
    messages: Final = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "content": "sunny"},
        {"role": "user", "content": "And the time in Rome?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_a", "content": "noon"},
    ]

    with pytest.raises(Exception, match="Missing corresponding tool call"):
        transformation.gemini_convert_messages_with_history(messages=messages, model="gemini-3.8-flash")


SPEECH_TTS_MODEL: Final = "gemini-speech-style-tts"
SPEECH_TEXT_MODEL: Final = "gemini-speech-style-text"
TTS_TEXT: Final = "Hello from LiteLLM"


def _convert_speech_text(
    speech_metadata: object,
    model: str = SPEECH_TTS_MODEL,
    custom_llm_provider: Literal["vertex_ai", "gemini"] = "vertex_ai",
    drop_params: bool = False,
) -> list[ContentType]:
    return transformation.gemini_convert_messages_with_history(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": TTS_TEXT, "speech_metadata": speech_metadata}]}
        ],
        model=model,
        custom_llm_provider=custom_llm_provider,
        litellm_params={"drop_params": True} if drop_params else {},
    )


def _text_part(**speech_metadata: str) -> list[ContentType]:
    part: Final = {"text": TTS_TEXT, "speechMetadata": speech_metadata} if speech_metadata else {"text": TTS_TEXT}
    return [{"role": "user", "parts": [part]}]


@pytest.mark.parametrize(
    ("speech_metadata", "expected"),
    [
        pytest.param({"style": "Whisper"}, _text_part(style="Whisper"), id="style"),
        pytest.param({"speaker": "Joe"}, _text_part(speaker="Joe"), id="speaker"),
        pytest.param({"style": "Whisper", "speaker": "Joe"}, _text_part(style="Whisper", speaker="Joe"), id="both"),
        pytest.param({}, _text_part(), id="empty"),
        pytest.param({"style": ""}, _text_part(), id="empty-style"),
    ],
)
@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "gemini"])
def test_gemini_conversion_sends_speech_metadata_to_a_model_that_takes_it(
    monkeypatch: pytest.MonkeyPatch,
    custom_llm_provider: Literal["vertex_ai", "gemini"],
    speech_metadata: Mapping[str, object],
    expected: list[ContentType],
) -> None:
    monkeypatch.setitem(
        litellm.model_cost, f"{custom_llm_provider}/{SPEECH_TTS_MODEL}", {"supports_speech_metadata": True}
    )

    assert _convert_speech_text(speech_metadata, custom_llm_provider=custom_llm_provider) == expected


def test_gemini_conversion_sends_speech_metadata_to_a_tts_model_missing_from_the_cost_map() -> None:
    assert _convert_speech_text({"style": "Whisper"}, model="gemini-speech-style-unlisted-tts") == _text_part(
        style="Whisper"
    )


def test_gemini_conversion_drops_speech_metadata_for_a_tts_model_missing_from_the_cost_map_with_drop_params() -> None:
    assert (
        _convert_speech_text({"style": "Whisper"}, model="gemini-speech-style-unlisted-tts", drop_params=True)
        == _text_part()
    )


def test_gemini_conversion_reads_the_speech_metadata_flag_of_the_calling_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{SPEECH_TTS_MODEL}", {"supports_speech_metadata": True})
    monkeypatch.setitem(litellm.model_cost, f"gemini/{SPEECH_TTS_MODEL}", {"supports_speech_metadata": False})

    assert _convert_speech_text({"style": "Whisper"}, custom_llm_provider="vertex_ai") == _text_part(style="Whisper")
    with pytest.raises(litellm.UnsupportedParamsError, match="does not support speech_metadata"):
        _convert_speech_text({"style": "Whisper"}, custom_llm_provider="gemini")


@pytest.mark.parametrize(
    ("speech_metadata", "model", "cost_map_row", "message"),
    [
        pytest.param(
            {"style": "Whisper"},
            SPEECH_TTS_MODEL,
            {"supports_speech_metadata": False},
            "does not support",
            id="flag-false",
        ),
        pytest.param(
            {"speaker": "Joe"},
            SPEECH_TTS_MODEL,
            {"supports_speech_metadata": False},
            "does not support",
            id="speaker-flag-false",
        ),
        pytest.param({"style": "Whisper"}, SPEECH_TEXT_MODEL, {"mode": "chat"}, "does not support", id="text-model"),
        pytest.param({"style": 3}, SPEECH_TTS_MODEL, {"supports_speech_metadata": True}, "only string", id="not-str"),
        pytest.param(
            {"tone": "calm"}, SPEECH_TTS_MODEL, {"supports_speech_metadata": True}, "only string", id="unknown-key"
        ),
        pytest.param("Whisper", SPEECH_TTS_MODEL, {"supports_speech_metadata": True}, "only string", id="not-a-dict"),
    ],
)
def test_gemini_conversion_rejects_speech_metadata_it_cannot_send_unless_drop_params(
    monkeypatch: pytest.MonkeyPatch,
    speech_metadata: object,
    model: str,
    cost_map_row: dict[str, object],
    message: str,
) -> None:
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{model}", cost_map_row)

    with pytest.raises(litellm.UnsupportedParamsError, match=message) as error:
        _convert_speech_text(speech_metadata, model=model)
    assert error.value.status_code == 400

    assert _convert_speech_text(speech_metadata, model=model, drop_params=True) == _text_part()


def test_gemini_conversion_rejects_speech_metadata_on_an_assistant_message_unless_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{SPEECH_TTS_MODEL}", {"supports_speech_metadata": True})
    messages: Final = [
        {"role": "user", "content": "Say it"},
        {"role": "assistant", "content": [{"type": "text", "text": TTS_TEXT, "speech_metadata": {"style": "Whisper"}}]},
        {"role": "user", "content": "Again"},
    ]

    with pytest.raises(litellm.UnsupportedParamsError, match="only on user messages") as error:
        transformation.gemini_convert_messages_with_history(
            messages=messages, model=SPEECH_TTS_MODEL, custom_llm_provider="vertex_ai"
        )
    assert error.value.status_code == 400

    dropped: Final = transformation.gemini_convert_messages_with_history(
        messages=messages, model=SPEECH_TTS_MODEL, custom_llm_provider="vertex_ai", litellm_params={"drop_params": True}
    )
    assert dropped[1] == {"role": "model", "parts": [{"text": TTS_TEXT}]}
