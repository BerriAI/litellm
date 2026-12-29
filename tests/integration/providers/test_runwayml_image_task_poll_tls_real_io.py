import json
from pathlib import Path
from typing import Final

import pytest
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import Reply, Request, wire_server

import litellm

IMAGE_URL: Final = "https://cdn.example/image.png"


def _runway_gateway(request: Request) -> Reply:
    if request.method == "POST":
        return Reply(body=json.dumps({"id": "task_1", "status": "PENDING"}).encode())
    return Reply(body=json.dumps({"id": "task_1", "status": "SUCCEEDED", "output": [IMAGE_URL]}).encode())


@pytest.mark.parametrize("trust_gateway_cert", [True, False])
def test_image_task_poll_uses_the_tls_verification_the_task_was_created_with(
    trust_gateway_cert: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNWAYML_API_KEY", "gateway-token")
    certificate, key = write_self_signed_cert(tmp_path)

    with wire_server(_runway_gateway, tls=server_context(certificate, key)) as gateway:
        response: Final = litellm.image_generation(
            model="runwayml/gen4_image",
            prompt="a lighthouse",
            api_base=gateway.url,
            ssl_verify=str(certificate) if trust_gateway_cert else False,
        )
        requests: Final = tuple((request.method, request.target) for request in gateway.drain())

    assert [image.url for image in response.data] == [IMAGE_URL]
    assert requests == (("POST", "/v1/text_to_image"), ("GET", "/v1/tasks/task_1"))


@pytest.mark.asyncio
@pytest.mark.parametrize("trust_gateway_cert", [True, False])
async def test_async_image_task_poll_uses_the_tls_verification_the_task_was_created_with(
    trust_gateway_cert: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNWAYML_API_KEY", "gateway-token")
    certificate, key = write_self_signed_cert(tmp_path)

    with wire_server(_runway_gateway, tls=server_context(certificate, key)) as gateway:
        response: Final = await litellm.aimage_generation(
            model="runwayml/gen4_image",
            prompt="a lighthouse",
            api_base=gateway.url,
            ssl_verify=str(certificate) if trust_gateway_cert else False,
        )
        requests: Final = tuple((request.method, request.target) for request in gateway.drain())

    assert [image.url for image in response.data] == [IMAGE_URL]
    assert requests == (("POST", "/v1/text_to_image"), ("GET", "/v1/tasks/task_1"))
