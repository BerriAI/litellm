import gc
import uuid
import weakref
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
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
_GROUP: Final = "sync-caller-frames-group"
_TEXT: Final = "answered"
_REQUEST: Final = TypeAdapter(dict[str, JsonValue])


@dataclass(frozen=True)
class _CallerPayload:
    prompt: str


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
                    "api_key": "synthetic-caller-frames-key",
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


def _reply_text(router: Router, prompt: str, stream: bool) -> str:
    messages: Final = [{"role": "user", "content": prompt}]
    if stream:
        streamed: Final = router.completion(model=_GROUP, messages=messages, stream=True)
        assert isinstance(streamed, CustomStreamWrapper), type(streamed)
        return "".join(_delta_texts(streamed))
    response: Final = router.completion(model=_GROUP, messages=messages)
    assert isinstance(response, ModelResponse), type(response)
    choice: Final = response.choices[0]
    assert isinstance(choice, Choices), type(choice)
    return choice.message.content or ""


def _reply_and_released_payload(router: Router, stream: bool) -> tuple[str, weakref.ref[_CallerPayload]]:
    payload: Final = _CallerPayload(f"caller frames {uuid.uuid4().hex}")
    return _reply_text(router, payload.prompt, stream), weakref.ref(payload)


def _counted_requests(cache: OwnedRedis, deployment_id: str) -> int:
    with Redis(host=cache.host, port=cache.port, decode_responses=True) as admin:
        keys: Final = tuple(admin.scan_iter(match=f"*{deployment_id}*:rpm:*"))
        return sum(int(value) for value in admin.mget(keys) if value is not None) if keys else 0


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])
def test_sync_router_call_frees_the_callers_payload_without_a_gc_pass(tmp_path: Path, stream: bool) -> None:
    mode: Final = "streamed" if stream else "plain"
    deployment_id: Final = f"caller-frames-{uuid.uuid4().hex[:8]}"
    with owned_redis(tmp_path) as cache, wire_server(_respond) as wire:
        router: Final = _router(cache, wire.url, deployment_id)
        gc.disable()
        try:
            reply, payload = _reply_and_released_payload(router, stream)
            assert reply == _TEXT
            assert len(wire.drain()) == 1
            eventually(lambda: _counted_requests(cache, deployment_id), lambda counted: counted == 1)
            assert payload() is None, (
                f"with cyclic GC off, the payload that the caller of a sync {mode} Router.completion held is still "
                "alive after the call returned; see https://github.com/BerriAI/litellm/pull/54105"
            )
        finally:
            gc.enable()
            router.reset()
