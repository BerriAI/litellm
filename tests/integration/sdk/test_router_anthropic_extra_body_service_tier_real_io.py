from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Final

import pytest
from integration._support.anthropic_sse import message_json, message_stream, stream_reply
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

from litellm import Router
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

_MODEL: Final = "claude-scripted-9"
_GROUP: Final = "claude"
_API_KEY: Final = "synthetic-anthropic-tier-key"
_PROMPT: Final = "summarize the intake notes"
_TIER: Final = "scripted_tier"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])

pytestmark: Final = pytest.mark.timeout(60)


def _answer(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body)
    if body.get("stream") is True:
        return stream_reply(message_stream("msg_tier", _MODEL, "done"))
    return Reply(body=message_json("msg_tier", _MODEL, "done"))


def _router(wire: Wire, drop_params: bool) -> Router:
    return Router(
        model_list=[
            {
                "model_name": _GROUP,
                "litellm_params": {
                    "model": f"anthropic/{_MODEL}",
                    "api_base": wire.url,
                    "api_key": _API_KEY,
                    "extra_body": {"service_tier": _TIER},
                    "drop_params": drop_params,
                },
            }
        ]
    )


def _sync_call(router: Router, stream: bool) -> None:
    response: Final = router.completion(
        model=_GROUP, messages=[{"role": "user", "content": _PROMPT}], max_tokens=16, stream=stream
    )
    assert isinstance(response, CustomStreamWrapper) == stream
    if isinstance(response, CustomStreamWrapper):
        tuple(response)


async def _acompletion(router: Router, stream: bool) -> None:
    response: Final = await router.acompletion(
        model=_GROUP, messages=[{"role": "user", "content": _PROMPT}], max_tokens=16, stream=stream
    )
    assert isinstance(response, CustomStreamWrapper) == stream
    if isinstance(response, CustomStreamWrapper):
        _ = [chunk async for chunk in response]


def _async_call(router: Router, stream: bool) -> None:
    asyncio.run(_acompletion(router, stream))


def _sent_service_tiers(wire: Wire) -> tuple[JsonValue, ...]:
    return tuple(_JSON_OBJECT.validate_json(request.body).get("service_tier") for request in wire.drain())


@pytest.mark.parametrize("drop_params", (False, True), ids=("strict", "drop_params"))
@pytest.mark.parametrize("stream", (False, True), ids=("plain", "streamed"))
@pytest.mark.parametrize("call", (_sync_call, _async_call), ids=("sync", "async"))
def test_router_sends_a_deployment_extra_body_service_tier_to_anthropic_unchanged(
    call: Callable[[Router, bool], None], stream: bool, drop_params: bool
) -> None:
    with wire_server(_answer) as wire:
        call(_router(wire, drop_params), stream)
        sent: Final = _sent_service_tiers(wire)
    assert sent == (_TIER,), (
        f"A deployment's extra_body service_tier {_TIER!r} must reach Anthropic as is, one request per call. "
        f"Anthropic got {sent}"
    )
