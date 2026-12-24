import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

# Body shape from a customer report (Pylon #12371) and a live OpenAI repro on 2026-11-24
_MODERATION_BLOCKED: Final[dict[str, JsonValue]] = {
    "error": {
        "message": "Your request was rejected by the safety system. If you believe this is an error, contact us "
        "at help.openai.com and include the request ID req_integration.",
        "type": "image_generation_user_error",
        "param": None,
        "code": "moderation_blocked",
    }
}
# Body shape from a live Azure OpenAI gpt-image-1-mini repro (api-version 2025-04-01-preview) on 2026-12-15
_AZURE_MODERATION_BLOCKED: Final[dict[str, JsonValue]] = {
    "error": {
        "message": "Your request was rejected by the safety system. If you believe this is an error, contact us "
        "at Azure support ticket and include the request ID 00000000-0000-4000-8000-000000000000. "
        "safety_violations=[sexual].",
        "type": "image_generation_user_error",
        "param": None,
        "code": "moderation_blocked",
        "moderation_details": {"moderation_stage": "input", "categories": ["sexual"]},
    }
}
_FALLBACK_IMAGE: Final = "ZmFsbGJhY2s="
_AZURE_API_VERSION: Final = "2025-04-01-preview"


@dataclass(frozen=True, slots=True)
class _Provider:
    model: str
    chat_model: str
    blocked_body: Mapping[str, JsonValue]
    parameters: Mapping[str, JsonValue]
    route_prefix: str
    query: str

    def target(self, base: str, model: str, path: str) -> str:
        return f"/{base}{self.route_prefix.format(deployment=model.split('/', 1)[1])}/{path}{self.query}"


_OPENAI: Final = _Provider(
    model="openai/gpt-image-1",
    chat_model="openai/gpt-6.2-sol",
    blocked_body=_MODERATION_BLOCKED,
    parameters={"api_key": "synthetic-openai-key"},
    route_prefix="",
    query="",
)
_AZURE: Final = _Provider(
    model="azure/gpt-image-2",
    chat_model="azure/gpt-6.2-sol",
    blocked_body=_AZURE_MODERATION_BLOCKED,
    parameters={"api_key": "synthetic-azure-key", "api_version": _AZURE_API_VERSION},
    route_prefix="/openai/deployments/{deployment}",
    query=f"?api-version={_AZURE_API_VERSION}",
)
_PROVIDERS: Final = pytest.mark.parametrize("vendor", [_OPENAI, _AZURE], ids=["openai", "azure"])


def _blocked_then_image_for(provider: _Provider) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.target.startswith("/blocked/"):
            return Reply(status=400, body=json.dumps(provider.blocked_body).encode())
        return Reply(body=json.dumps({"created": 1700000000, "data": [{"b64_json": _FALLBACK_IMAGE}]}).encode())

    return respond


@_PROVIDERS
def test_moderation_blocked_image_prompt_triggers_content_policy_fallback(gateway: Gateway, vendor: _Provider) -> None:
    with wire_server(_blocked_then_image_for(vendor)) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(model=vendor.model, api_base=f"{wire.url}/blocked", **vendor.parameters)
        fallback: Final = scenario.model(model=vendor.model, api_base=f"{wire.url}/fallback", **vendor.parameters)
        response: Final = gateway.request(
            "POST",
            "/v1/images/generations",
            {
                "model": blocked,
                "prompt": "a transparent lighthouse at dawn",
                "content_policy_fallbacks": [{blocked: [fallback]}],
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"][0]["b64_json"] == _FALLBACK_IMAGE
        assert [request.target for request in wire.drain()] == [
            vendor.target("blocked", vendor.model, "images/generations"),
            vendor.target("fallback", vendor.model, "images/generations"),
        ]


def _provider_error_fields(body: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    error: Final = body["error"]
    assert isinstance(error, dict)
    return {name: value for name, value in error.items() if name not in {"message", "type", "param"}}


@_PROVIDERS
def test_moderation_blocked_image_prompt_without_a_fallback_keeps_the_provider_error_fields(
    gateway: Gateway, vendor: _Provider
) -> None:
    with wire_server(_blocked_then_image_for(vendor)) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(model=vendor.model, api_base=f"{wire.url}/blocked", **vendor.parameters)
        response: Final = gateway.request(
            "POST", "/v1/images/generations", {"model": blocked, "prompt": "a transparent lighthouse at dawn"}
        )
        assert response.status_code == 400, response.text
        assert response.json()["error"]["provider_specific_fields"] == _provider_error_fields(vendor.blocked_body)
        assert [request.target for request in wire.drain()] == [
            vendor.target("blocked", vendor.model, "images/generations")
        ]


def test_moderation_blocked_chat_on_an_openai_compatible_provider_stays_a_bad_request(gateway: Gateway) -> None:
    def respond(request: Request) -> Reply:
        return Reply(status=400, body=json.dumps(_MODERATION_BLOCKED).encode())

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="hosted_vllm/served-model", api_base=f"{wire.url}/blocked", api_key="synthetic-vllm-key"
        )
        fallback: Final = scenario.model(
            model="hosted_vllm/served-model", api_base=f"{wire.url}/fallback", api_key="synthetic-vllm-key"
        )
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": blocked,
                "messages": [{"role": "user", "content": "describe a lighthouse"}],
                "content_policy_fallbacks": [{blocked: [fallback]}],
            },
        )
        assert response.status_code == 400, response.text
        assert [request.target for request in wire.drain()] == ["/blocked/chat/completions"]


_PNG: Final = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\rIDAT\x08\xd7c\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff"
    b"\x89\x99=\x1d\x00\x00\x00\x00IEND\xaeB`\x82"
)


@contextmanager
def _proxy_with_edit_content_policy_fallback(
    gateway: Gateway, tmp_path: Path, model: str, parameters: Mapping[str, JsonValue], wire_url: str
) -> Iterator[Gateway]:
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config: Final = {
        **base,
        "model_list": [
            {
                "model_name": name,
                "litellm_params": {"model": model, "api_base": f"{wire_url}/{name}", **parameters},
            }
            for name in ("blocked", "fallback")
        ],
        "router_settings": {
            **base["router_settings"],
            "num_retries": 0,
            "content_policy_fallbacks": [{"blocked": ["fallback"]}],
        },
    }
    path: Final = tmp_path / "image-edit-content-policy-fallback.yaml"
    path.write_text(yaml.safe_dump(config))
    with owned_proxy(gateway, tmp_path, {}, config=path) as proxy:
        yield proxy


def _edit(proxy: Gateway) -> httpx.Response:
    return proxy.request_multipart(
        "/v1/images/edits",
        {"model": "blocked", "prompt": "turn the lighthouse green"},
        {"image": ("lighthouse.png", _PNG, "image/png")},
    )


@_PROVIDERS
def test_moderation_blocked_image_edit_triggers_content_policy_fallback(
    gateway: Gateway, tmp_path: Path, vendor: _Provider
) -> None:
    with (
        wire_server(_blocked_then_image_for(vendor)) as wire,
        _proxy_with_edit_content_policy_fallback(gateway, tmp_path, vendor.model, vendor.parameters, wire.url) as proxy,
    ):
        response: Final = _edit(proxy)
        assert response.status_code == 200, response.text
        assert response.json()["data"][0]["b64_json"] == _FALLBACK_IMAGE
        assert [request.target for request in wire.drain()] == [
            vendor.target("blocked", vendor.model, "images/edits"),
            vendor.target("fallback", vendor.model, "images/edits"),
        ]


@_PROVIDERS
def test_moderation_blocked_chat_stays_a_bad_request(gateway: Gateway, vendor: _Provider) -> None:
    def respond(request: Request) -> Reply:
        return Reply(status=400, body=json.dumps(vendor.blocked_body).encode())

    with wire_server(respond) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(model=vendor.chat_model, api_base=f"{wire.url}/blocked", **vendor.parameters)
        fallback: Final = scenario.model(model=vendor.chat_model, api_base=f"{wire.url}/fallback", **vendor.parameters)
        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": blocked,
                "messages": [{"role": "user", "content": "describe a lighthouse"}],
                "content_policy_fallbacks": [{blocked: [fallback]}],
            },
        )
        assert response.status_code == 400, response.text
        assert [request.target for request in wire.drain()] == [
            vendor.target("blocked", vendor.chat_model, "chat/completions")
        ]


def test_moderation_blocked_image_edit_on_hosted_vllm_stays_a_bad_request(gateway: Gateway, tmp_path: Path) -> None:
    with (
        wire_server(_blocked_then_image_for(_OPENAI)) as wire,
        _proxy_with_edit_content_policy_fallback(
            gateway, tmp_path, "hosted_vllm/served-image-model", {"api_key": "synthetic-vllm-key"}, wire.url
        ) as proxy,
    ):
        response: Final = _edit(proxy)
        assert response.status_code == 400, response.text
        assert [request.target for request in wire.drain()] == ["/blocked/v1/images/edits"]
