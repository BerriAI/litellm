from __future__ import annotations

import base64
import io
import json

import httpx
import pytest
import respx

import litellm
from litellm.images.streaming import AsyncImageStream, ImageStream
from litellm.types.utils import ImageResponse
from tests._support.sdk_blackbox import disable_aiohttp_transport

TEST_API_KEY = "test-images-key"
PNG_1X1_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _image_response_payload(
    *,
    url: str | None = "https://cdn.example.test/generated.png",
    b64_json: str | None = None,
    revised_prompt: str | None = "A sunlit mountain lake",
    count: int = 1,
) -> dict[str, object]:
    item: dict[str, object] = {}
    if url is not None:
        item["url"] = url
    if b64_json is not None:
        item["b64_json"] = b64_json
    if revised_prompt is not None:
        item["revised_prompt"] = revised_prompt
    return {
        "created": 1700000000,
        "data": [dict(item) for _ in range(count)],
    }


def _image_sse_bytes(event_prefix: str = "image_generation") -> bytes:
    partial_b64 = base64.b64encode(PNG_1X1_BYTES).decode("ascii")
    events = (
        (
            f"{event_prefix}.partial_image",
            {
                "type": f"{event_prefix}.partial_image",
                "b64_json": partial_b64,
                "partial_image_index": 0,
                "created_at": 1700000000,
                "size": "1024x1024",
                "quality": "high",
                "background": "opaque",
                "output_format": "png",
            },
        ),
        (
            f"{event_prefix}.completed",
            {
                "type": f"{event_prefix}.completed",
                "b64_json": partial_b64,
                "created_at": 1700000001,
                "size": "1024x1024",
                "quality": "high",
                "background": "opaque",
                "output_format": "png",
                "usage": {
                    "input_tokens": 12,
                    "input_tokens_details": {"text_tokens": 12, "image_tokens": 0},
                    "output_tokens": 100,
                    "total_tokens": 112,
                },
            },
        ),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode("utf-8")


def test_image_generation_sync_sends_all_parameters_and_parses_response() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/images/generations").mock(
            return_value=httpx.Response(200, json=_image_response_payload(count=2))
        )

        response = litellm.image_generation(
            prompt="A red lighthouse at dusk",
            model="openai/gpt-image-1",
            n=2,
            quality="high",
            size="1024x1024",
            user="user-42",
            api_key=TEST_API_KEY,
            extra_headers={"X-Custom-Image": "yes"},
        )

    assert isinstance(response, ImageResponse)
    assert response.created == 1700000000
    assert response.data is not None
    assert len(response.data) == 2
    assert response.data[0].url == "https://cdn.example.test/generated.png"
    assert response.data[0].revised_prompt == "A sunlit mountain lake"

    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert sent.headers["x-custom-image"] == "yes"
    body = json.loads(sent.content)
    assert body == {
        "prompt": "A red lighthouse at dusk",
        "model": "gpt-image-1",
        "n": 2,
        "quality": "high",
        "size": "1024x1024",
        "user": "user-42",
        "extra_headers": {"X-Custom-Image": "yes"},
    }


def test_image_generation_unsupported_param_raises_and_drop_params_omits_it() -> None:
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.image_generation(
            prompt="Unsupported response_format",
            model="openai/dall-e-3",
            response_format="url",
            api_key=TEST_API_KEY,
        )

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/images/generations").mock(
            return_value=httpx.Response(200, json=_image_response_payload())
        )
        response = litellm.image_generation(
            prompt="Dropped response_format",
            model="openai/dall-e-3",
            response_format="url",
            drop_params=True,
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, ImageResponse)
    body = json.loads(route.calls[0].request.content)
    assert "response_format" not in body


@pytest.mark.asyncio
async def test_aimage_generation_returns_b64_json_response(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    b64_data = base64.b64encode(PNG_1X1_BYTES).decode("ascii")

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/images/generations").mock(
            return_value=httpx.Response(
                200,
                json=_image_response_payload(url=None, b64_json=b64_data, revised_prompt=None),
            )
        )

        response = await litellm.aimage_generation(
            prompt="A pixel art cat",
            model="openai/gpt-image-1",
            size="1024x1024",
            quality="medium",
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, ImageResponse)
    assert response.data is not None
    assert response.data[0].b64_json == b64_data
    body = json.loads(route.calls[0].request.content)
    assert body["quality"] == "medium"
    assert body["size"] == "1024x1024"


def test_image_generation_streaming_sync_yields_partial_and_completed_events() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/images/generations").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_image_sse_bytes("image_generation"),
            )
        )

        stream = litellm.image_generation(
            prompt="A foggy pine forest",
            model="openai/gpt-image-1",
            stream=True,
            partial_images=1,
            api_key=TEST_API_KEY,
        )
        assert isinstance(stream, ImageStream)
        chunks = list(stream)

    assert len(chunks) == 2
    assert chunks[0].type == "image_generation.partial_image"
    assert chunks[1].type == "image_generation.completed"
    body = json.loads(route.calls[0].request.content)
    assert body["stream"] is True
    assert body["partial_images"] == 1


@pytest.mark.asyncio
async def test_aimage_generation_streaming_yields_partial_and_completed_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/images/generations").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_image_sse_bytes("image_generation"),
            )
        )

        stream = await litellm.aimage_generation(
            prompt="A foggy pine forest",
            model="openai/gpt-image-1",
            stream=True,
            partial_images=1,
            api_key=TEST_API_KEY,
        )
        assert isinstance(stream, AsyncImageStream)
        chunks = [chunk async for chunk in stream]

    assert len(chunks) == 2
    assert chunks[0].type == "image_generation.partial_image"
    assert chunks[1].type == "image_generation.completed"


def test_image_generation_azure_routes_to_deployment_url() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(
            "https://test-azure.openai.azure.com/openai/deployments/dalle3-dep/images/generations?api-version=2024-02-01"
        ).mock(return_value=httpx.Response(200, json=_image_response_payload()))

        response = litellm.image_generation(
            prompt="An isometric city",
            model="azure/dalle3-dep",
            api_key=TEST_API_KEY,
            api_base="https://test-azure.openai.azure.com",
            api_version="2024-02-01",
            size="1024x1024",
        )

    assert isinstance(response, ImageResponse)
    assert response.data is not None
    assert response.data[0].url == "https://cdn.example.test/generated.png"
    assert route.calls[0].request.headers["api-key"] == TEST_API_KEY


def test_image_generation_mock_response_bypasses_network() -> None:
    response = litellm.image_generation(
        prompt="No network call",
        model="openai/dall-e-3",
        mock_response="https://mock.example.test/image.png",
    )

    assert isinstance(response, ImageResponse)
    assert response.data is not None
    assert response.data[0].url == "https://mock.example.test/image.png"


def test_image_generation_missing_model_raises_bad_request() -> None:
    with pytest.raises(litellm.BadRequestError):
        litellm.image_generation(prompt="Missing model", api_key=TEST_API_KEY)


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
    ],
)
def test_image_generation_maps_upstream_http_errors(
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/images/generations").mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"upstream error {status_code}", "type": "api_error"}},
            )
        )

        with pytest.raises(expected_exc):
            litellm.image_generation(
                prompt="Error case",
                model="openai/dall-e-3",
                api_key=TEST_API_KEY,
                max_retries=0,
            )


def test_image_edit_sync_sends_multipart_image_mask_and_params() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/images/edits").mock(
            return_value=httpx.Response(200, json=_image_response_payload())
        )

        response = litellm.image_edit(
            image=("source.png", io.BytesIO(PNG_1X1_BYTES), "image/png"),
            mask=("mask.png", io.BytesIO(PNG_1X1_BYTES), "image/png"),
            prompt="Add a golden sunset",
            model="openai/dall-e-2",
            n=1,
            size="512x512",
            response_format="url",
            user="editor-1",
            api_key=TEST_API_KEY,
            extra_headers={"X-Edit-Trace": "trace-1"},
        )

    assert isinstance(response, ImageResponse)
    assert response.data is not None
    assert response.data[0].url == "https://cdn.example.test/generated.png"

    sent = route.calls[0].request
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert sent.headers["x-edit-trace"] == "trace-1"
    raw_body = sent.content
    assert b"Add a golden sunset" in raw_body
    assert b"512x512" in raw_body
    assert b"mask.png" in raw_body
    assert b"source.png" in raw_body


@pytest.mark.asyncio
async def test_aimage_edit_sends_multipart_request_and_parses_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/images/edits").mock(
            return_value=httpx.Response(200, json=_image_response_payload())
        )

        response = await litellm.aimage_edit(
            image=("input.png", io.BytesIO(PNG_1X1_BYTES), "image/png"),
            prompt="Replace sky with aurora",
            model="openai/gpt-image-1",
            quality="high",
            size="1024x1024",
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, ImageResponse)
    assert response.data is not None
    assert response.data[0].url == "https://cdn.example.test/generated.png"
    assert b"Replace sky with aurora" in route.calls[0].request.content


def test_image_edit_maps_upstream_auth_error() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://api.openai.com/v1/images/edits").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": "invalid api key", "type": "invalid_request_error"}},
            )
        )

        with pytest.raises(litellm.AuthenticationError):
            litellm.image_edit(
                image=("input.png", io.BytesIO(PNG_1X1_BYTES), "image/png"),
                prompt="Edit",
                model="openai/dall-e-2",
                api_key=TEST_API_KEY,
                max_retries=0,
            )


def test_image_variation_sync_posts_to_variations_endpoint() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/images/variations").mock(
            return_value=httpx.Response(200, json=_image_response_payload())
        )

        response = litellm.image_variation(
            image=io.BytesIO(PNG_1X1_BYTES),
            model="openai/dall-e-2",
            n=1,
            size="512x512",
            response_format="url",
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, ImageResponse)
    assert response.data is not None
    assert response.data[0].url == "https://cdn.example.test/generated.png"
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


@pytest.mark.asyncio
async def test_aimage_variation_posts_to_variations_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://api.openai.com/v1/images/variations").mock(
            return_value=httpx.Response(200, json=_image_response_payload())
        )

        response = await litellm.aimage_variation(
            image=io.BytesIO(PNG_1X1_BYTES),
            model="openai/dall-e-2",
            n=1,
            size="512x512",
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, ImageResponse)
    assert response.data is not None
    assert response.data[0].url == "https://cdn.example.test/generated.png"
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


def test_image_variation_unsupported_provider_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Invalid image variation provider"):
        litellm.image_variation(
            image=io.BytesIO(PNG_1X1_BYTES),
            model="anthropic/claude-3-5-sonnet",
            api_key=TEST_API_KEY,
        )
