from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
import pytest


def openai_chat_response(
    *,
    content: str = "hello from fake upstream",
    model: str = "gpt-4o-mini",
    response_id: str = "chatcmpl-sdk-test-1",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    tool_calls: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    message: dict[str, object] = (
        {"role": "assistant", "content": content, "tool_calls": list(tool_calls)}
        if tool_calls is not None
        else {"role": "assistant", "content": content}
    )
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def openai_sse_bytes(
    *,
    tokens: Sequence[str] = ("hello", " world"),
    model: str = "gpt-4o-mini",
    response_id: str = "chatcmpl-sdk-stream-1",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 4,
    include_usage: bool = True,
) -> bytes:
    role_chunk = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    }
    token_chunks = tuple(
        {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
        }
        for token in tokens
    )
    end_chunk: dict[str, object] = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if include_usage:
        end_chunk["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    frames = tuple(
        f"data: {json.dumps(chunk)}\n\n" for chunk in (role_chunk, *token_chunks, end_chunk)
    ) + ("data: [DONE]\n\n",)
    return "".join(frames).encode("utf-8")


def openai_sse_response(
    *,
    tokens: Sequence[str] = ("hello", " world"),
    model: str = "gpt-4o-mini",
    response_id: str = "chatcmpl-sdk-stream-1",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 4,
    include_usage: bool = True,
) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=openai_sse_bytes(
            tokens=tokens,
            model=model,
            response_id=response_id,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            include_usage=include_usage,
        ),
    )


def openai_text_completion_response(
    *,
    text: str = "completed text",
    model: str = "gpt-3.5-turbo-instruct",
    response_id: str = "cmpl-sdk-test-1",
    finish_reason: str = "stop",
    prompt_tokens: int = 6,
    completion_tokens: int = 3,
) -> dict[str, object]:
    return {
        "id": response_id,
        "object": "text_completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def openai_embedding_response(
    *,
    embedding: Sequence[float] = (0.1, 0.2, 0.3),
    model: str = "text-embedding-3-small",
    prompt_tokens: int = 4,
) -> dict[str, object]:
    return {
        "object": "list",
        "data": [{"object": "embedding", "embedding": list(embedding), "index": 0}],
        "model": model,
        "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
    }


def openai_responses_api_response(
    *,
    text: str = "responses output",
    model: str = "gpt-4o-mini",
    response_id: str = "resp_sdk_test_1",
    input_tokens: int = 8,
    output_tokens: int = 4,
) -> dict[str, object]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": model,
        "output": [
            {
                "id": "msg_sdk_test_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


def anthropic_message_response(
    *,
    text: str = "hello from anthropic",
    model: str = "claude-sonnet-4-20250514",
    message_id: str = "msg_sdk_test_1",
    stop_reason: str = "end_turn",
    input_tokens: int = 12,
    output_tokens: int = 6,
    content_blocks: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    blocks = list(content_blocks) if content_blocks is not None else [{"type": "text", "text": text}]
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def anthropic_sse_bytes(
    *,
    tokens: Sequence[str] = ("hello", " claude"),
    model: str = "claude-sonnet-4-20250514",
    message_id: str = "msg_sdk_stream_1",
    input_tokens: int = 12,
    output_tokens: int = 5,
) -> bytes:
    start = {
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    }
    block_start = {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    deltas = tuple(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": token}}
        for token in tokens
    )
    block_stop = {"type": "content_block_stop", "index": 0}
    msg_delta = {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": output_tokens},
    }
    msg_stop = {"type": "message_stop"}
    events = (
        ("message_start", start),
        ("content_block_start", block_start),
        *(("content_block_delta", delta) for delta in deltas),
        ("content_block_stop", block_stop),
        ("message_delta", msg_delta),
        ("message_stop", msg_stop),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode("utf-8")


def disable_aiohttp_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


def write_ephemeral_service_account_json(tmp_path: Path) -> Path:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    payload = {
        "type": "service_account",
        "project_id": "test-vertex-project",
        "private_key_id": "test-key-id-1",
        "private_key": pem,
        "client_email": "test-sa@test-vertex-project.iam.gserviceaccount.com",
        "client_id": "123456789012345678901",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    path = tmp_path / "service-account.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path
