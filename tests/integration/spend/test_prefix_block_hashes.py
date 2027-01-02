import hmac
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Event
from typing import Final
from uuid import uuid4

import httpx2 as httpx
import pytest
from integration._support.client import Gateway, eventually, object_value, string_value
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

from litellm.integrations.prefix_block_hashes import PrefixBlockHashes

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_JSON_ROWS: Final = TypeAdapter(list[dict[str, JsonValue]])
_BLOCK_SIZE: Final = 512
_MODEL: Final = "gpt-4o-mini"
_MODEL_ALIAS: Final = "prefix-hash-alias"
_HASH_SECRET: Final = "integration-prefix-hash-secret"


def _held_tokenizer(model: str, prompt: str) -> tuple[int, ...]:
    httpx.get(os.environ["PREFIX_HASH_TEST_TOKENIZER_URL"], timeout=15, trust_env=False).raise_for_status()
    return (42,) if model == _MODEL_ALIAS else (43,)


def _held_chat_tokenizer(model: str, messages: Sequence[Mapping[str, object]], tools: object) -> tuple[int, ...]:
    httpx.get(os.environ["PREFIX_HASH_TEST_TOKENIZER_URL"], timeout=15, trust_env=False).raise_for_status()
    return (42,)


held_prefix_hashes: Final = PrefixBlockHashes(tokenizer=_held_tokenizer)
held_model_prefix_hashes: Final = PrefixBlockHashes(tokenizer=_held_tokenizer, chat_tokenizer=_held_chat_tokenizer)
_FIRST_BLOCK_ID: Final = hmac.digest(_HASH_SECRET.encode(), b"[42]", "sha256").hex()[:16]


def _config(directory: Path, upstream_url: str, use_spend_logs_ledger: bool, callback: str) -> Path:
    config: Final = directory / "prefix-hashes.json"
    config.write_text(
        json.dumps(
            {
                "model_list": [
                    {
                        "model_name": _MODEL_ALIAS,
                        "litellm_params": {
                            "model": f"openai/{_MODEL}",
                            "api_base": f"{upstream_url}/v1",
                            "api_key": "synthetic-upstream-key",
                        },
                    },
                ],
                "litellm_settings": {
                    "callbacks": [f"integration.spend.test_prefix_block_hashes.{callback}"],
                },
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "use_spend_logs_ledger": use_spend_logs_ledger,
                    "proxy_batch_write_at": 1,
                    "proxy_batch_polling_interval": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    return config


def _answer(request_id: str, prompt_tokens: int) -> Reply:
    return Reply(
        body=json.dumps(
            {
                "id": request_id,
                "object": "chat.completion",
                "created": 1,
                "model": _MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 1,
                    "total_tokens": prompt_tokens + 1,
                },
            }
        ).encode(),
    )


def _spend_row(proxy: Gateway, request_id: str) -> dict[str, JsonValue]:
    def fetch_spend_rows() -> list[dict[str, JsonValue]]:
        response: Final = proxy.request("GET", "/spend/logs", params={"request_id": request_id})
        assert response.status_code == 200, response.text
        return _JSON_ROWS.validate_json(response.content)

    (row,) = eventually(fetch_spend_rows, bool, seconds=70)
    assert row["request_id"] == request_id
    return row


@pytest.mark.parametrize("use_spend_logs_ledger", [True, False], ids=["rust-ledger", "legacy-ledger"])
@pytest.mark.parametrize(
    ("callback", "prompt_tokens", "expected_trace"),
    [
        pytest.param(
            "held_prefix_hashes",
            1,
            {"prefix_block_hashes": {"block_size": _BLOCK_SIZE, "hash_ids": [_FIRST_BLOCK_ID]}},
            id="proxy-tokenizer-matching-block-count",
        ),
        pytest.param(
            "held_prefix_hashes",
            _BLOCK_SIZE + 1,
            {"prefix_block_hashes": {"block_size": _BLOCK_SIZE, "hash_ids": [_FIRST_BLOCK_ID]}},
            id="proxy-tokenizer-other-provider-block-count",
        ),
        pytest.param(
            "held_model_prefix_hashes",
            1,
            {
                "prefix_block_hashes": {
                    "block_size": _BLOCK_SIZE,
                    "hash_ids": [_FIRST_BLOCK_ID],
                    "tokenizer_source": "model",
                },
            },
            id="model-tokenizer-matching-block-count",
        ),
        pytest.param(
            "held_model_prefix_hashes",
            _BLOCK_SIZE + 1,
            {"prefix_block_hashes_status": "token_count_mismatch"},
            id="model-tokenizer-mismatched-block-count",
        ),
    ],
)
def test_chat_finishes_while_tokenizer_is_held_and_spend_row_drops_only_mismatched_model_hashes(
    gateway: Gateway,
    tmp_path: Path,
    use_spend_logs_ledger: bool,
    callback: str,
    prompt_tokens: int,
    expected_trace: dict[str, JsonValue],
) -> None:
    release: Final = Event()
    request_id: Final = f"chatcmpl-prefix-{uuid4()}"

    def tokenizer_reply(request: Request) -> Reply:
        return Reply(status=200 if release.wait(timeout=15) else 504)

    def provider_reply(request: Request) -> Reply:
        return _answer(request_id, prompt_tokens)

    with (
        wire_server(provider_reply) as upstream,
        wire_server(tokenizer_reply) as tokenizer,
    ):
        config: Final = _config(tmp_path, upstream.url, use_spend_logs_ledger, callback)
        with owned_proxy(
            gateway,
            tmp_path,
            {
                "LITELLM_PREFIX_BLOCK_HASHES_SECRET": _HASH_SECRET,
                "LITELLM_PREFIX_BLOCK_HASHES_BLOCK_SIZE": str(_BLOCK_SIZE),
                "PREFIX_HASH_TEST_TOKENIZER_URL": tokenizer.url,
            },
            config=config,
        ) as proxy:
            try:
                response: Final = proxy.post(
                    "/v1/chat/completions",
                    {
                        "model": _MODEL_ALIAS,
                        "messages": [{"role": "user", "content": "prefix trace"}],
                    },
                )
            finally:
                release.set()
            assert string_value(response["id"]) == request_id
            row: Final = _spend_row(proxy, request_id)
            assert row["prompt_tokens"] == prompt_tokens
            raw_metadata: Final = row["metadata"]
            metadata: Final = (
                _JSON_OBJECT.validate_json(raw_metadata)
                if isinstance(raw_metadata, str)
                else object_value(raw_metadata)
            )
            spend_metadata: Final = object_value(metadata["spend_logs_metadata"])
            trace: Final = {
                key: value
                for key, value in spend_metadata.items()
                if key in ("prefix_block_hashes", "prefix_block_hashes_status")
            }
            assert trace == expected_trace
