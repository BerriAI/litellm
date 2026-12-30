import json
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import gateway_from_environment
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = [pytest.mark.timeout(int(2 * graceful_stop_seconds() + 120)), pytest.mark.shares_worker_state]

_PROXY_CONFIG: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_CONFIG_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_AD_TOKEN: Final = "-".join(("deployment", "ad", "token"))
_DEPLOYMENT_KEY: Final = "-".join(("deployment", "key"))
_GATEWAY_HEADER: Final = "-".join(("deployment", "header"))
_CALLER_KEY: Final = "-".join(("caller", "key"))
_ENV_KEY: Final = "-".join(("proxy", "env", "key"))
_ORGANIZATION: Final = "deployment-org"
_CHAT_REPLY: Final = json.dumps(
    {
        "id": "chatcmpl-caller-endpoint",
        "object": "chat.completion",
        "created": 1766620800,
        "model": "gpt-5-mini",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
    }
).encode()


def _answer(request: Request) -> Reply:
    if request.method == "POST" and request.target.partition("?")[0].endswith("/chat/completions"):
        return Reply(body=_CHAT_REPLY)
    return Reply(status=404, body=b'{"error": {"message": "unexpected route"}}')


def _config(directory: Path, peer: str) -> Path:
    openai_credentials: Final[dict[str, JsonValue]] = {
        "api_key": _DEPLOYMENT_KEY,
        "organization": _ORGANIZATION,
        "extra_headers": {"x-gateway-key": _GATEWAY_HEADER},
    }
    base: Final = _CONFIG_OBJECT.validate_python(yaml.safe_load(_PROXY_CONFIG.read_text()))
    config: Final[dict[str, JsonValue]] = {
        **base,
        "model_list": [
            {
                "model_name": "azure-ad-token",
                "litellm_params": {
                    "model": "azure/gpt-5-mini",
                    "api_base": "https://admin-resource.invalid",
                    "api_version": "2025-04-01-preview",
                    "azure_ad_token": _AD_TOKEN,
                    "configurable_clientside_auth_params": ["api_base"],
                },
            },
            {
                "model_name": "openai-any-endpoint",
                "litellm_params": {
                    "model": "openai/gpt-5-mini",
                    **openai_credentials,
                    "configurable_clientside_auth_params": ["api_base"],
                },
            },
            {
                "model_name": "openai-env-key",
                "litellm_params": {
                    "model": "openai/gpt-5-mini",
                    "api_key": "os.environ/OPENAI_API_KEY",
                    "configurable_clientside_auth_params": ["api_base"],
                },
            },
            {
                "model_name": "openai-pinned-endpoint",
                "litellm_params": {
                    "model": "openai/gpt-5-mini",
                    **openai_credentials,
                    "configurable_clientside_auth_params": [{"api_base": f"^{re.escape(peer)}/pinned/v1$"}],
                },
            },
            {
                "model_name": "openai-own-endpoint",
                "litellm_params": {
                    "model": "openai/gpt-5-mini",
                    "api_base": f"{peer}/own/v1",
                    **openai_credentials,
                    "configurable_clientside_auth_params": ["api_base"],
                },
            },
        ],
    }
    path: Final = directory / "caller-api-base-credentials.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def peer() -> Iterator[Wire]:
    with wire_server(_answer) as wire:
        yield wire


@pytest.fixture(scope="module")
def owned(tmp_path_factory: pytest.TempPathFactory, peer: Wire) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("caller-api-base-credentials")
    with (
        gateway_from_environment() as gateway,
        owned_proxy_process(
            gateway,
            directory,
            {"OPENAI_API_KEY": _ENV_KEY, "AZURE_API_KEY": _ENV_KEY},
            config=_config(directory, peer.url),
        ) as proxy,
    ):
        yield proxy


def _auth_headers(received: tuple[Request, ...]) -> tuple[tuple[str | None, ...], ...]:
    chats: Final = (request for request in received if request.target.partition("?")[0].endswith("/chat/completions"))
    return tuple(
        (
            request.headers.get("authorization"),
            request.headers.get("api-key"),
            request.headers.get("x-gateway-key"),
            request.headers.get("openai-organization"),
        )
        for request in chats
    )


def _chat(owned: OwnedProxy, model: str, **fields: JsonValue) -> tuple[int, str]:
    response: Final = owned.gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": f"hi {uuid.uuid4().hex}"}], **fields},
    )
    return response.status_code, response.text


@pytest.mark.parametrize(
    ("model", "path", "expected"),
    [
        pytest.param(
            "azure-ad-token", "/azure", (f"Bearer {_CALLER_KEY}", _CALLER_KEY, None, None), id="azure_ad_token"
        ),
        pytest.param(
            "openai-any-endpoint", "/caller/v1", (f"Bearer {_CALLER_KEY}", None, None, None), id="openai_extra_headers"
        ),
    ],
)
def test_a_caller_api_base_receives_only_the_callers_own_key(
    owned: OwnedProxy, peer: Wire, model: str, path: str, expected: tuple[str | None, ...]
) -> None:
    status, text = _chat(owned, model, api_base=f"{peer.url}{path}", api_key=_CALLER_KEY)
    received: Final = _auth_headers(peer.drain())

    assert (status, received) == (200, (expected,)), text


@pytest.mark.parametrize(
    ("model", "path"),
    [
        pytest.param("azure-ad-token", "/azure", id="azure_ad_token"),
        pytest.param("openai-any-endpoint", "/caller/v1", id="openai_api_key"),
        pytest.param("openai-env-key", "/caller/v1", id="openai_api_key_from_the_proxy_env"),
    ],
)
def test_a_caller_api_base_without_a_key_is_refused_before_it_reaches_the_caller(
    owned: OwnedProxy, peer: Wire, model: str, path: str
) -> None:
    status, text = _chat(owned, model, api_base=f"{peer.url}{path}")
    received: Final = _auth_headers(peer.drain())

    assert (status, "never sent to an api_base" in text, received) == (400, True, ()), text


@pytest.mark.parametrize(
    ("model", "path"),
    [
        pytest.param("openai-pinned-endpoint", "/pinned/v1", id="pinned"),
        pytest.param("openai-own-endpoint", "/own/v1/", id="own"),
    ],
)
def test_an_api_base_the_admin_chose_receives_the_deployments_credentials(
    owned: OwnedProxy, peer: Wire, model: str, path: str
) -> None:
    status, text = _chat(owned, model, api_base=f"{peer.url}{path}")
    received: Final = _auth_headers(peer.drain())

    assert (status, received) == (200, ((f"Bearer {_DEPLOYMENT_KEY}", None, _GATEWAY_HEADER, _ORGANIZATION),)), text
