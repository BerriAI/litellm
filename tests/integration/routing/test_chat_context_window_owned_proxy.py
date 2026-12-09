import json
import random
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import pytest
import tiktoken
from integration._support.client import gateway_from_environment
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from integration.providers._cache_control_marks_support import owned_config
from pydantic import JsonValue, TypeAdapter

_MODEL: Final = "chat-latest"
_WINDOW: Final = 20000
_TARGET: Final = "/v1/chat/completions"
_ENCODING: Final = tiktoken.get_encoding("o200k_base")
_MESSAGE_FRAMING_ALLOWANCE: Final = 20
_WORDS: Final = (
    "quarterly revenue guidance margin inventory semiconductor channel demand pricing "
    "the board approved a revised plan after analysts questioned whether supply would recover"
).split()
_BODY: Final = TypeAdapter(dict[str, JsonValue])
_TIMEOUT: Final = 2 * graceful_stop_seconds() + 120
_REPLY: Final = json.dumps(
    {
        "id": "chatcmpl-context-window",
        "object": "chat.completion",
        "created": 1,
        "model": _MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
).encode()


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    wire: Wire


def _chat_peer(_request: Request) -> Reply:
    return Reply(body=_REPLY)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("chat-window")
    with gateway_from_environment() as gateway, wire_server(_chat_peer) as wire:
        config: Final = owned_config(
            directory,
            [
                {
                    "model_name": _MODEL,
                    "litellm_params": {
                        "model": f"openai/{_MODEL}",
                        "api_base": f"{wire.url}/v1",
                        "api_key": "synthetic-openai-key",
                    },
                    "model_info": {"id": f"chat-window-{uuid.uuid4().hex}", "max_input_tokens": _WINDOW},
                }
            ],
            litellm_settings={"cache": False},
            router_settings={"enable_pre_call_checks": True},
        )
        with owned_proxy_process(gateway, directory, {}, config=config, client_timeout=120) as owned:
            yield _Rig(owned, wire)


def _prose_with_tokens(count: int) -> str:
    rng: Final = random.Random(0)
    tokens: Final = _ENCODING.encode_ordinary(" ".join(rng.choice(_WORDS) for _ in range(3 * count)))
    prefixes: Final = (_ENCODING.decode(tokens[:end]) for end in range(count - 4, count + 5))
    text: Final = next((prefix for prefix in prefixes if len(_ENCODING.encode_ordinary(prefix)) == count), None)
    if text is None:
        pytest.fail(f"no prefix of the sample text is exactly {count} tokens")
    return text


def _chat(rig: _Rig, text: str) -> tuple[int, str, tuple[Request, ...]]:
    body: Final[dict[str, JsonValue]] = {"model": _MODEL, "messages": [{"role": "user", "content": text}]}
    response: Final = rig.owned.gateway.request("POST", _TARGET, body)
    return response.status_code, response.text, rig.wire.drain()


@pytest.mark.timeout(_TIMEOUT)
def test_long_prose_that_fits_the_window_reaches_the_provider(rig: _Rig) -> None:
    text: Final = _prose_with_tokens(_WINDOW - _MESSAGE_FRAMING_ALLOWANCE)
    status, body, requests = _chat(rig, text)
    assert status == 200, body
    assert tuple(request.target for request in requests) == (_TARGET,)
    assert _BODY.validate_json(requests[0].body)["messages"] == [{"role": "user", "content": text}]


@pytest.mark.timeout(_TIMEOUT)
def test_long_prose_one_token_over_the_window_is_rejected_before_the_provider(rig: _Rig) -> None:
    status, body, requests = _chat(rig, _prose_with_tokens(_WINDOW + 1))
    assert status == 400, body
    assert "ContextWindowExceededError" in body, body
    assert requests == ()
