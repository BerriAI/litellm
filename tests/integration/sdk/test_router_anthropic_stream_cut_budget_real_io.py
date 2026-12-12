from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.anthropic_sse import (
    CONTENT_BLOCK_START,
    PING,
    dropping_reply,
    message_start,
    text_delta,
)
from integration._support.wire import Reply, Request, Wire, wire_server

import litellm
from litellm import Router

_MODEL: Final = "claude-scripted-9"
_API_KEY: Final = "synthetic-anthropic-stream-cut-key"
_PROMPT: Final = "keep writing the summary that every deployment cuts off"
_PREAMBLE: Final = "The summary so far"
_NEVER_SENT: Final = b"never sent"
_NUM_RETRIES: Final = 2
_BOTH_WAYS: Final = [{"primary": ["backup"]}, {"backup": ["primary"]}]
_BUDGET: Final = ("primary",) * (_NUM_RETRIES + 1) + ("backup",) * (_NUM_RETRIES + 1)
_CLIENTS: Final = ("sync", "async")

_CUT_AFTER_TEXT: Final = dropping_reply(
    (message_start("msg_cut", _MODEL), PING, CONTENT_BLOCK_START, text_delta(_PREAMBLE), _NEVER_SENT), abort_after=4
)
_CUT_AFTER_MESSAGE_START: Final = dropping_reply(
    (message_start("msg_cut", _MODEL), PING, CONTENT_BLOCK_START, _NEVER_SENT), abort_after=3
)
_CUT_AT_ONCE: Final = dropping_reply((_NEVER_SENT,), abort_after=0)

pytestmark: Final = pytest.mark.timeout(120)


def _deployment_of(request: Request) -> str:
    deployment, _, route = request.target.lstrip("/").partition("/")
    assert request.method == "POST", request.method
    assert route == "v1/messages", request.target
    return deployment


def _every_stream(reply: Reply) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        _deployment_of(request)
        body: Final = json.loads(request.body)
        assert body.get("stream") is True, body
        assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": _PROMPT}]}], body
        return reply

    return respond


def _deployments_hit(wire: Wire) -> tuple[str, ...]:
    return tuple(_deployment_of(request) for request in wire.drain())


def _router(wire: Wire) -> Router:
    return Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": f"anthropic/{_MODEL}",
                    "api_base": f"{wire.url}/{name}",
                    "api_key": _API_KEY,
                },
            }
            for name in ("primary", "backup")
        ],
        num_retries=_NUM_RETRIES,
        fallbacks=_BOTH_WAYS,
        retry_after=0,
        disable_cooldowns=True,
    )


def _sync_events(router: Router) -> Iterator[object]:
    try:
        yield from router.completion(
            model="primary", messages=[{"role": "user", "content": _PROMPT}], stream=True, max_tokens=64
        )
    except Exception as error:  # noqa: BLE001  # the error ends the events, so each test checks the requests first
        yield error


async def _async_events(router: Router) -> AsyncIterator[object]:
    try:
        stream: Final = await router.acompletion(
            model="primary", messages=[{"role": "user", "content": _PROMPT}], stream=True, max_tokens=64
        )
        async for chunk in stream:
            yield chunk
    except Exception as error:  # noqa: BLE001  # the error ends the events, so each test checks the requests first
        yield error


async def _collect_async(router: Router) -> tuple[object, ...]:
    return tuple([event async for event in _async_events(router)])


def _text_of(event: object) -> str:
    choices: Final = getattr(event, "choices", None) or ()
    return "".join(str(choice.delta.content or "") for choice in choices)


@dataclass(frozen=True, slots=True)
class _Outcome:
    text: str
    error: Exception | None


def _outcome(events: tuple[object, ...]) -> _Outcome:
    return _Outcome(
        text="".join(_text_of(event) for event in events),
        error=next((event for event in events if isinstance(event, Exception)), None),
    )


def _stream(client: str, router: Router) -> _Outcome:
    if client == "async":
        return _outcome(asyncio.run(_collect_async(router)))
    return _outcome(tuple(_sync_events(router)))


@pytest.mark.parametrize("client", _CLIENTS)
def test_every_stream_cut_after_text_raises_without_a_retry_or_a_fallback(client: str) -> None:
    with wire_server(_every_stream(_CUT_AFTER_TEXT)) as wire:
        outcome: Final = _stream(client, _router(wire))
        hit: Final = _deployments_hit(wire)
    assert hit == ("primary",), f"a stream cut after text was restarted: {hit}"
    assert outcome.text == _PREAMBLE, f"the caller got the text {outcome.text!r}"
    assert isinstance(outcome.error, litellm.APIConnectionError), outcome.error


@pytest.mark.parametrize("client", _CLIENTS)
@pytest.mark.parametrize("cut", (_CUT_AFTER_MESSAGE_START, _CUT_AT_ONCE), ids=("after-message-start", "at-once"))
def test_every_stream_cut_before_text_spends_exactly_the_budget(client: str, cut: Reply) -> None:
    with wire_server(_every_stream(cut)) as wire:
        outcome: Final = _stream(client, _router(wire))
        hit: Final = _deployments_hit(wire)
    assert hit == _BUDGET, f"expected {len(_BUDGET)} requests, got {len(hit)}: {hit}"
    assert outcome.text == "", f"the caller got the text {outcome.text!r}"
    assert isinstance(outcome.error, litellm.APIConnectionError), outcome.error
