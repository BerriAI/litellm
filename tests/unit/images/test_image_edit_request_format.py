import base64
import json

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import HTTPHandler

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
DATA_URL = "data:image/png;base64," + base64.b64encode(PNG).decode()


def send(**kwargs):
    sent = []

    def handler(request):
        request.read()
        sent.append(request)
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "aGk="}]})

    client = HTTPHandler()
    client.client = httpx.Client(transport=httpx.MockTransport(handler))
    litellm.image_edit(model="openai/gpt-image-1", prompt="edit", api_key="sk-test", client=client, **kwargs)
    return sent[0]


@pytest.mark.parametrize("extra", [{"image": PNG, "mask": PNG}, {"images": [{"image_url": DATA_URL}]}])
def test_json(extra):
    request = send(image_edit_request_format="json", **extra)
    body = json.loads(request.content)
    assert request.headers["content-type"] == "application/json"
    assert body["images"] == [{"image_url": DATA_URL}]
    assert "image_edit_request_format" not in body
    if "mask" in extra:
        assert body["mask"] == {"image_url": DATA_URL}


@pytest.mark.parametrize(
    "extra",
    [{"image": PNG, "mask": PNG}, {"images": [{"image_url": DATA_URL}], "mask": {"image_url": DATA_URL}}],
)
def test_multipart(extra):
    request = send(image_edit_request_format="multipart", **extra)
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert request.content.count(PNG) == 2
    assert b'name="image[]"' in request.content and b'name="mask"' in request.content
    assert b"image_edit_request_format" not in request.content


def test_multipart_rejects_remote_url():
    with pytest.raises(litellm.BadRequestError):
        send(image_edit_request_format="multipart", images=[{"image_url": "https://example.com/a.png"}])


def test_unknown_format_rejected():
    with pytest.raises(litellm.BadRequestError):
        send(image_edit_request_format="xml", image=PNG)
