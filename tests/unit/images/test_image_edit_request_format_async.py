import base64
import json

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
OK = {"created": 1, "data": [{"b64_json": "aGk="}]}


def mock_client(sent, failing_host=None):
    async def handler(request):
        await request.aread()
        sent.append(request)
        if request.url.host == failing_host:
            return httpx.Response(500, json={"error": {"message": "boom"}})
        return httpx.Response(200, json=OK)

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def deployment(name, request_format):
    return {
        "model_name": name,
        "litellm_params": {
            "model": "openai/gpt-image-1",
            "api_base": f"https://{request_format}.example.com/v1",
            "api_key": "sk-test",
            "image_edit_request_format": request_format,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("request_format", ["json", "multipart"])
async def test_async_format(request_format):
    sent = []
    await litellm.aimage_edit(
        model="openai/gpt-image-1",
        prompt="edit",
        image=PNG,
        api_key="sk-test",
        client=mock_client(sent),
        image_edit_request_format=request_format,
    )
    expected = "application/json" if request_format == "json" else "multipart/form-data"
    assert sent[0].headers["content-type"].startswith(expected)


@pytest.mark.asyncio
async def test_fallback_from_json_to_multipart(monkeypatch):
    sent = []
    # the Router builds its own HTTP client, so intercept at the httpx level
    transport = mock_client(sent, failing_host="json.example.com").client

    async def send(_client, request, **kwargs):
        return await original_send(transport, request, **kwargs)

    original_send = httpx.AsyncClient.send
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    router = litellm.Router(
        model_list=[deployment("primary", "json"), deployment("backup", "multipart")],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
    )
    await router.aimage_edit(model="primary", prompt="edit", image=PNG)

    assert [request.url.host for request in sent] == ["json.example.com", "multipart.example.com"]
    assert json.loads(sent[0].content)["images"][0]["image_url"].endswith(base64.b64encode(PNG).decode())
    assert sent[1].headers["content-type"].startswith("multipart/form-data")
    assert PNG in sent[1].content
