import base64
import json
import random
import struct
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

_MODEL: Final = "text-embedding-3-small"
_WINDOW: Final = 8192
_SHORT_MODEL: Final = "short-window-embedding"
_SHORT_WINDOW: Final = 16
_TARGET: Final = "/v1/embeddings"
# OpenAI counts text-embedding-3 input with the model's tiktoken encoding, cl100k_base, and bills it as
# usage.prompt_tokens (https://platform.openai.com/docs/guides/embeddings, checked 2026-12-01)
_ENCODING: Final = tiktoken.encoding_for_model(_MODEL)
_WORDS: Final = (
    "quarterly revenue guidance margin inventory semiconductor channel demand pricing "
    "the board approved a revised plan after analysts questioned whether supply would recover"
).split()
_BODY: Final = TypeAdapter(dict[str, JsonValue])
_VECTOR: Final = (0.25, 0.5, 0.75)
_TIMEOUT: Final = 2 * graceful_stop_seconds() + 120


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    wire: Wire


def _embeddings_peer(request: Request) -> Reply:
    body: Final = _BODY.validate_json(request.body)
    inputs: Final = body["input"] if isinstance(body["input"], list) else [body["input"]]
    embedding: Final = (
        base64.b64encode(struct.pack("<3f", *_VECTOR)).decode()
        if body.get("encoding_format") == "base64"
        else list(_VECTOR)
    )
    return Reply(
        body=json.dumps(
            {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": index, "embedding": embedding} for index in range(len(inputs))
                ],
                "model": _MODEL,
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        ).encode()
    )


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("embedding-window")
    with gateway_from_environment() as gateway, wire_server(_embeddings_peer) as wire:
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
                    "model_info": {
                        "id": f"embedding-window-{uuid.uuid4().hex}",
                        "mode": "embedding",
                        "max_input_tokens": _WINDOW,
                    },
                },
                {
                    "model_name": _SHORT_MODEL,
                    "litellm_params": {
                        "model": f"openai/{_MODEL}",
                        "api_base": f"{wire.url}/v1",
                        "api_key": "synthetic-openai-key",
                    },
                    "model_info": {
                        "id": f"embedding-short-window-{uuid.uuid4().hex}",
                        "mode": "embedding",
                        "max_input_tokens": _SHORT_WINDOW,
                    },
                },
            ],
            litellm_settings={"cache": False},
            router_settings={"enable_pre_call_checks": True},
        )
        with owned_proxy_process(gateway, directory, {}, config=config, client_timeout=120) as owned:
            yield _Rig(owned, wire)


def _text_with_tokens(count: int) -> str:
    rng: Final = random.Random(0)
    tokens: Final = _ENCODING.encode_ordinary(" ".join(rng.choice(_WORDS) for _ in range(3 * count)))
    prefixes: Final = (_ENCODING.decode(tokens[:end]) for end in range(count - 4, count + 5))
    text: Final = next((prefix for prefix in prefixes if len(_ENCODING.encode_ordinary(prefix)) == count), None)
    if text is None:
        pytest.fail(f"no prefix of the sample text is exactly {count} tokens")
    return text


def _embed(rig: _Rig, value: JsonValue, model: str = _MODEL) -> tuple[int, str, tuple[str, ...]]:
    response: Final = rig.owned.gateway.request("POST", "/v1/embeddings", {"model": model, "input": value})
    return response.status_code, response.text, tuple(request.target for request in rig.wire.drain())


def _shaped(text: str, shape: str) -> JsonValue:
    return [text] if shape == "list" else text


@pytest.mark.timeout(_TIMEOUT)
def test_a_short_embedding_input_reaches_the_provider(rig: _Rig) -> None:
    status, text, targets = _embed(rig, ["a short embedding input"])
    assert status == 200, text
    assert targets == (_TARGET,)


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.parametrize("shape", ["list", "string"])
def test_an_input_one_token_over_the_window_is_rejected_before_the_provider(rig: _Rig, shape: str) -> None:
    status, text, targets = _embed(rig, _shaped(_text_with_tokens(_WINDOW + 1), shape))
    assert status == 400, text
    assert "ContextWindowExceededError" in text, text
    assert targets == ()


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="BUG: the embedding pre-call check overcounts long text and rejects inputs within max_input_tokens "
    "https://github.com/BerriAI/litellm/issues/55572",
)
@pytest.mark.parametrize("shape", ["list", "string"])
def test_an_input_exactly_at_the_window_reaches_the_provider(rig: _Rig, shape: str) -> None:
    control_status, control_text, _ = _embed(rig, ["a short embedding input"])
    if control_status != 200:
        pytest.fail(f"the control embedding request failed with {control_status}: {control_text}")
    status, text, targets = _embed(rig, _shaped(_text_with_tokens(_WINDOW), shape))
    assert status == 200, text
    assert targets == (_TARGET,)


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.parametrize("shape", ["list", "string"])
def test_a_short_input_exactly_at_the_window_reaches_the_provider(rig: _Rig, shape: str) -> None:
    status, text, targets = _embed(rig, _shaped(_text_with_tokens(_SHORT_WINDOW), shape), _SHORT_MODEL)
    assert status == 200, text
    assert targets == (_TARGET,)


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.parametrize("shape", ["list", "string"])
def test_a_short_input_one_token_over_the_window_is_rejected_before_the_provider(rig: _Rig, shape: str) -> None:
    status, text, targets = _embed(rig, _shaped(_text_with_tokens(_SHORT_WINDOW + 1), shape), _SHORT_MODEL)
    assert status == 400, text
    assert "ContextWindowExceededError" in text, text
    assert targets == ()
