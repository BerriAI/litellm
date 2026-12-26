import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import eventually
from integration._support.openai_wire import chat_reply
from integration._support.redis_process import OwnedRedis, owned_redis
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter
from redis import Redis

from litellm import Router
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.utils import Choices, ModelResponse, ModelResponseStream

_MODEL: Final = "gpt-4o-mini"
_GROUP: Final = "sync-redis-group"
_TEXT: Final = "counted"
_CALLS: Final = 20
_ADMIN: Final = "sync-redis-admin"
_REQUEST: Final = TypeAdapter(dict[str, JsonValue])


def _respond(request: Request) -> Reply:
    body: Final = _REQUEST.validate_json(request.body)
    return chat_reply(f"chatcmpl-{uuid.uuid4().hex}", _MODEL, _TEXT, stream=body.get("stream") is True)


def _router(cache: OwnedRedis, api_base: str, deployment_id: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": _GROUP,
                "litellm_params": {
                    "model": f"openai/{_MODEL}",
                    "api_base": f"{api_base}/v1",
                    "api_key": "synthetic-sync-redis-key",
                    "rpm": 100_000,
                    "tpm": 10_000_000,
                },
                "model_info": {"id": deployment_id},
            }
        ],
        redis_host=cache.host,
        redis_port=cache.port,
    )


def _delta_texts(stream: Iterable[ModelResponseStream]) -> Iterator[str]:
    for chunk in stream:
        for choice in chunk.choices:
            yield choice.delta.content or ""


def _reply_text(router: Router, stream: bool) -> str:
    messages: Final = [{"role": "user", "content": f"sync redis {uuid.uuid4().hex}"}]
    if stream:
        streamed: Final = router.completion(model=_GROUP, messages=messages, stream=True)
        assert isinstance(streamed, CustomStreamWrapper), type(streamed)
        return "".join(_delta_texts(streamed))
    response: Final = router.completion(model=_GROUP, messages=messages)
    assert isinstance(response, ModelResponse), type(response)
    choice: Final = response.choices[0]
    assert isinstance(choice, Choices), type(choice)
    return choice.message.content or ""


def _open_connections(cache: OwnedRedis) -> int:
    with Redis(host=cache.host, port=cache.port, client_name=_ADMIN, decode_responses=True) as admin:
        return sum(1 for client in admin.client_list() if client.get("name") != _ADMIN)


def _counted_requests(cache: OwnedRedis, deployment_id: str) -> int:
    with Redis(host=cache.host, port=cache.port, decode_responses=True) as admin:
        keys: Final = tuple(admin.scan_iter(match=f"*{deployment_id}*:rpm:*"))
        return sum(int(value) for value in admin.mget(keys) if value is not None) if keys else 0


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])
def test_sync_router_counts_usage_in_redis_without_a_connection_per_call(tmp_path: Path, stream: bool) -> None:
    mode: Final = "streamed" if stream else "plain"
    deployment_id: Final = f"sync-redis-{uuid.uuid4().hex[:8]}"
    with owned_redis(tmp_path) as cache, wire_server(_respond) as wire:
        router: Final = _router(cache, wire.url, deployment_id)
        try:
            assert _reply_text(router, stream) == _TEXT
            eventually(lambda: _counted_requests(cache, deployment_id), lambda counted: counted == 1)
            baseline: Final = _open_connections(cache)

            replies: Final = tuple(_reply_text(router, stream) for _ in range(_CALLS))

            assert replies == (_TEXT,) * _CALLS
            assert len(wire.drain()) == _CALLS + 1
            eventually(lambda: _counted_requests(cache, deployment_id), lambda counted: counted == _CALLS + 1)
            opened: Final = eventually(
                lambda: _open_connections(cache),
                lambda count: count <= baseline,
                seconds=3,
                return_last_on_timeout=True,
            )
            assert opened <= baseline, (
                f"{_CALLS} sync {mode} Router.completion calls left {opened - baseline} more Redis connections open "
                f"(baseline {baseline}, now {opened}); see https://github.com/BerriAI/litellm/issues/48589"
            )
        finally:
            router.reset()
