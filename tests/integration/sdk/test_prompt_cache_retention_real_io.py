from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest
from integration._support.openai_wire import chat_reply, responses_reply
from integration._support.wire import Reply, Request, wire_server
from pydantic import BaseModel, ConfigDict

import litellm

_API_KEY: Final = "synthetic-openai-key"
_CHAT_MODEL: Final = "openai/gpt-5.5"
_BRIDGE_MODEL: Final = "openai/responses/gpt-5.5"
_CHAT_PATH: Final = "/v1/chat/completions"
_RESPONSES_PATH: Final = "/v1/responses"
_RETENTION: Final = "24h"
_PROMPT: Final = "reply with one word"

pytestmark: Final = pytest.mark.timeout(60)


class _SentBody(BaseModel):
    model_config = ConfigDict(frozen=True)
    prompt_cache_retention: str | None = None


def _answer(request: Request) -> Reply:
    reply: Final = responses_reply if request.target == _RESPONSES_PATH else chat_reply
    return reply("cache-retention", "gpt-5.5", "ok", stream=False)


def _sdk_call(model: str, api_base: str) -> None:
    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": _PROMPT}],
        api_base=api_base,
        api_key=_API_KEY,
        prompt_cache_retention=_RETENTION,
    )


def _router_call(model: str, api_base: str) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "cache-retention",
                "litellm_params": {"model": model, "api_base": api_base, "api_key": _API_KEY},
            }
        ]
    )
    router.completion(  # pyright: ignore[reportUnknownMemberType]  # Router.completion forwards an untyped **kwargs to litellm.completion
        model="cache-retention",
        messages=[{"role": "user", "content": _PROMPT}],
        prompt_cache_retention=_RETENTION,
    )


@pytest.mark.parametrize(
    ("call", "model", "path"),
    (
        pytest.param(_sdk_call, _BRIDGE_MODEL, _RESPONSES_PATH, id="sdk-responses_bridge"),
        pytest.param(_router_call, _CHAT_MODEL, _CHAT_PATH, id="router-chat_completions"),
        pytest.param(_router_call, _BRIDGE_MODEL, _RESPONSES_PATH, id="router-responses_bridge"),
    ),
)
def test_prompt_cache_retention_reaches_openai(call: Callable[[str, str], None], model: str, path: str) -> None:
    with wire_server(_answer) as wire:
        call(model, f"{wire.url}/v1")
        sent: Final = tuple(
            (request.target, _SentBody.model_validate_json(request.body).prompt_cache_retention)
            for request in wire.drain()
        )
    assert sent == ((path, _RETENTION),), (
        f"one call must reach OpenAI on {path} carrying prompt_cache_retention={_RETENTION!r}, got {sent}"
    )
