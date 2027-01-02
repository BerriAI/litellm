import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm

REPO_ROOT: Final = Path(__file__).resolve().parents[4]
PRICES_PATH: Final = REPO_ROOT / "model_prices_and_context_window.json"
BACKUP_PRICES_PATH: Final = REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json"
ENDPOINTS_PATH: Final = REPO_ROOT / "provider_endpoints_support.json"
BACKUP_ENDPOINTS_PATH: Final = REPO_ROOT / "litellm" / "provider_endpoints_support_backup.json"


def _load(path: Path) -> Mapping[str, object]:
    return json.loads(path.read_text())


def test_opencode_price_catalog_matches_backup_and_tracks_live_models() -> None:
    """Active model ids come from https://opencode.ai/inference/v1/models and
    https://opencode.ai/inference/go/v1/models, read 2026-12-22."""
    prices: Final = _load(PRICES_PATH)
    assert prices == _load(BACKUP_PRICES_PATH)

    for provider in ("opencode", "opencode_go"):
        rows: Final = {
            name: row
            for name, row in prices.items()
            if isinstance(row, dict) and row.get("litellm_provider") == provider
        }
        assert rows
        for name, row in rows.items():
            assert name.startswith(f"{provider}/")
            assert row["mode"] in {
                "chat",
                "responses",
                "decisions",
                "embedding",
                "audio_transcription",
                "audio_speech",
            }
            assert row["supported_endpoints"]

    assert "opencode_go/kimi-k3.2-flash" in prices
    assert prices["opencode_go/kimi-k3.2-flash"]["litellm_provider"] == "opencode_go"
    assert "opencode_go/deepseek-v4.1-flash-fast" in prices
    fast: Final = prices["opencode_go/deepseek-v4.1-flash-fast"]
    assert fast["off_peak_pricing"]["input_cost_per_token"] == pytest.approx(fast["input_cost_per_token"] / 2)
    assert "opencode_go/muse-spark-1.2-contributor" not in prices
    assert "opencode_go/muse-spark-1.3-contributor" not in prices
    assert prices["opencode_go/jev-1.16"]["mode"] == "decisions"
    assert prices["opencode_go/gemini-decision-2"]["mode"] == "decisions"
    embedding: Final = prices["opencode_go/text-embedding-3-small"]
    assert embedding["mode"] == "embedding"
    assert embedding["supported_endpoints"] == ["/v1/embeddings"]

    assert prices["opencode/glm-5.3"]["supported_endpoints"] == ["/v1/chat/completions"]
    assert prices["opencode/claude-sonnet-5-5"]["supported_endpoints"] == ["/v1/messages"]
    assert prices["opencode/gpt-6-luna"]["supported_endpoints"] == ["/v1/responses"]
    assert prices["opencode/gemini-4-argon"]["supported_endpoints"] == ["/v1beta/models"]
    transcription: Final = prices["opencode/gpt-transcribe"]
    assert transcription["mode"] == "audio_transcription"
    assert transcription["input_cost_per_second"] > 0
    speech: Final = prices["opencode/gemini-3.8-flash-tts"]
    assert speech["mode"] == "audio_speech"
    assert speech["input_cost_per_token"] > 0
    assert speech["output_cost_per_audio_token"] > 0


def test_opencode_provider_endpoint_support_matches_backup() -> None:
    endpoints: Final = _load(ENDPOINTS_PATH)
    assert endpoints == _load(BACKUP_ENDPOINTS_PATH)
    opencode: Final = endpoints["providers"]["opencode"]
    for flag in (
        "chat_completions",
        "responses",
        "messages",
        "embeddings",
        "audio_transcriptions",
        "audio_speech",
        "systemone",
        "generateContent",
    ):
        assert opencode["endpoints"][flag] is True, flag
    opencode_go: Final = endpoints["providers"]["opencode_go"]
    assert opencode_go["endpoints"]["embeddings"] is True
    assert opencode_go["endpoints"]["systemone"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "expected_path", "reply"),
    [
        (
            "opencode_go/kimi-k3.2-flash",
            "/inference/go/openai/v1/chat/completions",
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "kimi-k3.2-flash",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ),
        (
            "opencode/glm-5.3",
            "/inference/openai/v1/chat/completions",
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "glm-5.3",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ),
        (
            "opencode/claude-haiku-5-5",
            "/inference/anthropic/v1/messages",
            {
                "id": "msg-test",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ),
        (
            "opencode/gemini-3.5-flash-lite",
            "/inference/google/v1beta/models/gemini-3.5-flash-lite:generateContent",
            {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        ),
        (
            "opencode/gpt-6-luna",
            "/inference/openai/v1/responses",
            {
                "id": "resp-test",
                "object": "response",
                "created_at": 1,
                "model": "gpt-6-luna",
                "status": "completed",
                "output": [
                    {
                        "id": "msg-test",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        ),
    ],
)
async def test_real_catalog_rows_route_to_their_live_protocol(
    monkeypatch: pytest.MonkeyPatch, model: str, expected_path: str, reply: Mapping[str, object]
) -> None:
    for name in (
        "OPENCODE_API_KEY",
        "OPENCODE_GO_API_KEY",
        "OPENCODE_API_BASE",
        "OPENCODE_GO_API_BASE",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    with respx.mock(using="httpx") as transport:
        route: Final = transport.post(f"https://opencode.ai{expected_path}").mock(
            return_value=httpx.Response(200, json=reply)
        )
        response: Final = await litellm.acompletion(
            model=model,
            api_key="test-key",
            messages=[{"role": "user", "content": "hello"}],
        )
    assert route.called
    assert response.choices[0].message.content == "hello"
