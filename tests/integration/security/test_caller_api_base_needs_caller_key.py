import json
import secrets
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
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
_ENV_KEY: Final = "-".join(("env", "openai", secrets.token_hex(12)))
_DEPLOYMENT_KEY: Final = "-".join(("deployment", "openai", secrets.token_hex(12)))
_CALLER_KEY: Final = "-".join(("caller", "openai", secrets.token_hex(12)))
_MODERATION_MODEL: Final = "caller-endpoint-moderation"
_CHAT_MODEL: Final = "caller-endpoint-chat"
_MODERATIONS: Final = "/v1/moderations"
_CHAT: Final = "/v1/chat/completions"
_REPLIES: Final[Mapping[str, Mapping[str, JsonValue]]] = MappingProxyType(
    {
        _MODERATIONS: {
            "id": "modr-caller-endpoint",
            "model": "omni-moderation-latest",
            "results": [{"flagged": False, "categories": {"violence": False}, "category_scores": {"violence": 0.01}}],
        },
        _CHAT: {
            "id": "chatcmpl-caller-endpoint",
            "object": "chat.completion",
            "created": 1766620800,
            "model": "gpt-6.3-astra",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
        },
    }
)


def _openai(request: Request) -> Reply:
    reply: Final = _REPLIES.get(request.target)
    if request.method != "POST" or reply is None:
        return Reply(status=404, body=b'{"error": {"message": "unexpected route"}}')
    return Reply(body=json.dumps(reply).encode())


def _body(route: str, **fields: JsonValue) -> dict[str, JsonValue]:
    text: Final = f"is this message fine {uuid.uuid4().hex}"
    if route == _MODERATIONS:
        return {"model": _MODERATION_MODEL, "input": text, **fields}
    return {"model": _CHAT_MODEL, "messages": [{"role": "user", "content": text}], **fields}


def _config(directory: Path) -> Path:
    base: Final = _CONFIG_OBJECT.validate_python(yaml.safe_load(_PROXY_CONFIG.read_text()))
    config: Final[dict[str, JsonValue]] = {
        **base,
        "model_list": [
            {
                "model_name": _MODERATION_MODEL,
                "litellm_params": {
                    "model": "openai/omni-moderation-latest",
                    "configurable_clientside_auth_params": ["api_base"],
                },
            },
            {
                "model_name": _CHAT_MODEL,
                "litellm_params": {
                    "model": "openai/gpt-6.3-astra",
                    "api_key": _DEPLOYMENT_KEY,
                    "configurable_clientside_auth_params": ["api_base"],
                },
            },
        ],
    }
    path: Final = directory / "caller-api-base.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def openai_peer() -> Iterator[Wire]:
    with wire_server(_openai) as wire:
        yield wire


@pytest.fixture(scope="module")
def owned(tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("caller-api-base")
    with (
        gateway_from_environment() as gateway,
        owned_proxy_process(gateway, directory, {"OPENAI_API_KEY": _ENV_KEY}, config=_config(directory)) as proxy,
    ):
        yield proxy


@pytest.mark.parametrize("route", [_MODERATIONS, _CHAT], ids=["moderations_env_key", "chat_deployment_key"])
@pytest.mark.parametrize(
    "missing_key",
    [
        pytest.param({}, id="no_api_key"),
        pytest.param({"api_key": ""}, id="empty_api_key"),
        pytest.param({"api_key": False}, id="false_api_key"),
    ],
)
def test_a_caller_api_base_without_a_caller_key_is_refused_before_reaching_it(
    owned: OwnedProxy, openai_peer: Wire, route: str, missing_key: dict[str, JsonValue]
) -> None:
    refused: Final = owned.gateway.request("POST", route, _body(route, api_base=f"{openai_peer.url}/v1", **missing_key))
    received: Final = openai_peer.drain()
    assert refused.status_code == 401, (refused.text, received)
    assert "must also send its own api_key" in refused.text
    assert received == ()


@pytest.mark.parametrize("route", [_MODERATIONS, _CHAT], ids=["moderations_env_key", "chat_deployment_key"])
def test_a_caller_api_base_with_a_caller_key_receives_only_that_key(
    owned: OwnedProxy, openai_peer: Wire, route: str
) -> None:
    served: Final = owned.gateway.request(
        "POST", route, _body(route, api_base=f"{openai_peer.url}/v1", api_key=_CALLER_KEY)
    )
    assert served.status_code == 200, served.text
    received: Final = openai_peer.drain()
    assert [(request.target, request.headers.get("authorization")) for request in received] == [
        (route, f"Bearer {_CALLER_KEY}")
    ]
