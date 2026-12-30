import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, object_value
from integration._support.process import OwnedProxy, WorkerHealthcheck, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = [
    pytest.mark.timeout(2 * graceful_stop_seconds() + 120),
    pytest.mark.xdist_group("image-generation-error-handling"),
    pytest.mark.shares_worker_state,
]

_MODEL: Final = "image-error-model"
_MODULE: Final = "image_error_hooks"
_REWRITE_TOKEN: Final = "rewrite-by-hook"
_REWRITE_MESSAGE: Final = "Rewritten by post_call_failure_hook"
_MODERATION_BODY: Final = json.dumps(
    {
        "error": {
            "message": "Your request was rejected by the safety system.",
            "type": "image_generation_user",
            "param": "prompt",
            "code": "moderation_blocked",
            "moderation_stage": "input",
            "moderation_categories": {"violence": True},
        }
    }
).encode()
_PNG_1X1: Final = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)

_MODULE_SOURCE: Final = f'''from fastapi import HTTPException

from litellm.integrations.custom_logger import CustomLogger


class ImageFailureRewriter(CustomLogger):
    async def async_post_call_failure_hook(
        self, request_data, original_exception, user_api_key_dict, traceback_str=None
    ):
        prompt = str(request_data.get("prompt") or "")
        if "{_REWRITE_TOKEN}" in prompt:
            return HTTPException(
                status_code=418,
                detail={{
                    "error": {{
                        "message": "{_REWRITE_MESSAGE}",
                        "type": "policy_error",
                        "code": "custom_blocked",
                    }}
                }},
                headers={{"x-hook-rewritten": "1"}},
            )
        return None


rewriter = ImageFailureRewriter()
'''


def _respond(request: Request) -> Reply:
    body_text: Final = request.body.decode("utf-8", errors="replace")
    if "trigger-503" in body_text:
        return Reply(
            status=503,
            headers=MappingProxyType({"retry-after": "7"}),
            body=b'{"error":{"message":"upstream overloaded","type":"server_error","code":"overloaded"}}',
        )
    if "trigger-ok" in body_text:
        return Reply(body=b'{"created":1700000000,"data":[{"b64_json":"aW1n"}]}')
    return Reply(status=400, body=_MODERATION_BODY)


def _config(upstream_url: str) -> dict[str, JsonValue]:
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    return {
        **base,
        "litellm_settings": {**object_value(base["litellm_settings"]), "callbacks": [f"{_MODULE}.rewriter"]},
        "model_list": [
            {
                "model_name": _MODEL,
                "litellm_params": {
                    "model": "openai/gpt-image-1",
                    "api_base": f"{upstream_url}/v1",
                    "api_key": "synthetic-image-key",
                },
            }
        ],
    }


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: OwnedProxy
    upstream: Wire


@pytest.fixture(scope="module")
def rig(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with wire_server(_respond) as upstream:
        directory: Final = tmp_path_factory.mktemp("image-generation-error-handling")
        (directory / f"{_MODULE}.py").write_text(_MODULE_SOURCE)
        config_path: Final = directory / "image-generation-error-handling.yaml"
        config_path.write_text(yaml.safe_dump(_config(upstream.url)))
        with owned_proxy_process(
            session_gateway,
            directory,
            {},
            config=config_path,
            workers=2,
            healthcheck=WorkerHealthcheck.LENIENT,
        ) as proxy:
            yield Rig(proxy, upstream)


def _generation_path(alias: Literal["v1", "unversioned", "azure"]) -> str:
    match alias:
        case "v1":
            return "/v1/images/generations"
        case "unversioned":
            return "/images/generations"
        case "azure":
            return f"/openai/deployments/{_MODEL}/images/generations"


def _error_object(payload: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return object_value(payload["error"])


@pytest.mark.parametrize("alias", ("v1", "unversioned", "azure"))
def test_image_generation_honours_post_call_failure_hook_replacement(
    rig: Rig, alias: Literal["v1", "unversioned", "azure"]
) -> None:
    response: Final = rig.proxy.gateway.client.post(
        _generation_path(alias),
        json={"model": _MODEL, "prompt": f"blocked {_REWRITE_TOKEN}"},
        headers={"Authorization": f"Bearer {rig.proxy.gateway.key}"},
        timeout=30,
    )
    assert response.status_code == 418, response.text
    assert response.headers.get("x-hook-rewritten") == "1", dict(response.headers)
    assert _REWRITE_MESSAGE in response.text


@pytest.mark.parametrize("alias", ("v1", "unversioned", "azure"))
def test_image_generation_relays_provider_specific_fields_on_upstream_error(
    rig: Rig, alias: Literal["v1", "unversioned", "azure"]
) -> None:
    response: Final = rig.proxy.gateway.client.post(
        _generation_path(alias),
        json={"model": _MODEL, "prompt": "blocked moderation check"},
        headers={"Authorization": f"Bearer {rig.proxy.gateway.key}"},
        timeout=30,
    )
    assert response.status_code == 400, response.text
    error: Final = _error_object(JSON_OBJECT.validate_json(response.content))
    assert error["code"] == "400", error
    assert error["type"] == "image_generation_user", error
    assert error["param"] == "prompt", error
    provider_fields: Final = object_value(error["provider_specific_fields"])
    assert provider_fields["code"] == "moderation_blocked", provider_fields
    assert provider_fields["moderation_stage"] == "input", provider_fields
    assert provider_fields["moderation_categories"] == {"violence": True}, provider_fields


def test_image_generation_matches_image_edits_on_failure_hook_and_provider_fields(rig: Rig) -> None:
    headers: Final = {"Authorization": f"Bearer {rig.proxy.gateway.key}"}
    edit_rewrite: Final = rig.proxy.gateway.client.post(
        "/v1/images/edits",
        data={"model": _MODEL, "prompt": f"blocked {_REWRITE_TOKEN}"},
        files={"image": ("pixel.png", _PNG_1X1, "image/png")},
        headers=headers,
        timeout=30,
    )
    gen_rewrite: Final = rig.proxy.gateway.client.post(
        "/v1/images/generations",
        json={"model": _MODEL, "prompt": f"blocked {_REWRITE_TOKEN}"},
        headers=headers,
        timeout=30,
    )
    assert edit_rewrite.status_code == 418, edit_rewrite.text
    assert gen_rewrite.status_code == edit_rewrite.status_code, gen_rewrite.text
    assert _REWRITE_MESSAGE in gen_rewrite.text

    edit_passthrough: Final = rig.proxy.gateway.client.post(
        "/v1/images/edits",
        data={"model": _MODEL, "prompt": "blocked moderation check"},
        files={"image": ("pixel.png", _PNG_1X1, "image/png")},
        headers=headers,
        timeout=30,
    )
    gen_passthrough: Final = rig.proxy.gateway.client.post(
        "/v1/images/generations",
        json={"model": _MODEL, "prompt": "blocked moderation check"},
        headers=headers,
        timeout=30,
    )
    assert edit_passthrough.status_code == 400, edit_passthrough.text
    assert gen_passthrough.status_code == 400, gen_passthrough.text
    edit_fields: Final = object_value(
        _error_object(JSON_OBJECT.validate_json(edit_passthrough.content))["provider_specific_fields"]
    )
    gen_fields: Final = object_value(
        _error_object(JSON_OBJECT.validate_json(gen_passthrough.content))["provider_specific_fields"]
    )
    assert gen_fields == edit_fields


def test_image_generation_happy_path_and_upstream_503_headers(rig: Rig) -> None:
    headers: Final = {"Authorization": f"Bearer {rig.proxy.gateway.key}"}
    ok_response: Final = rig.proxy.gateway.client.post(
        "/v1/images/generations",
        json={"model": _MODEL, "prompt": "trigger-ok"},
        headers=headers,
        timeout=30,
    )
    assert ok_response.status_code == 200, ok_response.text
    assert ok_response.json()["data"][0]["b64_json"] == "aW1n"

    err_response: Final = rig.proxy.gateway.client.post(
        "/v1/images/generations",
        json={"model": _MODEL, "prompt": "trigger-503"},
        headers=headers,
        timeout=30,
    )
    assert err_response.status_code == 503, err_response.text
    assert err_response.headers.get("x-litellm-call-id"), dict(err_response.headers)
