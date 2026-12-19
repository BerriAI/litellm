import json
from collections.abc import Iterator
from typing import Final

import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import Gateway
from tests.integration._support.openai_wire import chat_reply
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration._support.wire import Reply, Request, Wire, wire_server

_REFUSAL: Final = json.dumps(
    {
        "error": {
            "message": "order one refuses this content",
            "type": "invalid_request_error",
            "code": "content_policy_violation",
        }
    }
).encode()


def _upstream(request: Request) -> Reply:
    if request.target.startswith("/order-1/"):
        return Reply(status=400, body=_REFUSAL)
    return chat_reply("chatcmpl-order-2", "gpt-4o-mini", "served by order two", stream=False)


def _deployment(upstream: str, order: int) -> dict[str, JsonValue]:
    return {
        "model_name": "ordered",
        "model_info": {"id": f"ordered-order-{order}"},
        "litellm_params": {
            "model": "openai/gpt-4o-mini",
            "api_base": f"{upstream}/order-{order}",
            "api_key": "<API_KEY>",
            "order": order,
        },
    }


@pytest.fixture(scope="module")
def pinned_fallback_proxy(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, Wire]]:
    directory: Final = tmp_path_factory.mktemp("fallback-target-order")
    config: Final = directory / "fallback-target-order.yaml"
    with wire_server(_upstream) as wire:
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [_deployment(wire.url, 1), _deployment(wire.url, 2)],
                    "general_settings": {
                        "coordination_redis": {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"}
                    },
                    "router_settings": {
                        "redis_host": "os.environ/REDIS_HOST",
                        "redis_port": "os.environ/REDIS_PORT",
                        "num_retries": 0,
                        "disable_cooldowns": True,
                        "content_policy_fallbacks": [{"ordered": [{"model": "ordered", "_target_order": 2}]}],
                    },
                }
            )
        )
        with owned_proxy(session_gateway, directory, {}, config=config, workers=2, state=OwnedState.PRIVATE) as proxy:
            yield proxy, wire


def test_content_policy_fallback_target_order_serves_that_order_level(
    pinned_fallback_proxy: tuple[Gateway, Wire],
) -> None:
    proxy, wire = pinned_fallback_proxy
    messages: Final[list[JsonValue]] = [{"role": "user", "content": "hi"}]
    response: Final = proxy.request("POST", "/v1/chat/completions", {"model": "ordered", "messages": messages})

    attempts: Final = tuple(
        (request.target, json.loads(request.body))
        for request in wire.drain()
        if request.method == "POST" and request.target.endswith("/chat/completions")
    )
    upstream_body: Final = {"model": "gpt-4o-mini", "messages": messages}
    assert attempts == (
        ("/order-1/chat/completions", upstream_body),
        ("/order-2/chat/completions", upstream_body),
    ), response.text
    assert response.status_code == 200, response.text
    assert response.headers["x-litellm-model-id"] == "ordered-order-2"
    assert response.headers["x-litellm-model-group"] == "ordered"
    assert response.headers["x-litellm-attempted-fallbacks"] == "1"
