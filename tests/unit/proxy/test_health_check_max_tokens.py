import asyncio
import copy
import io
import json
import logging
from datetime import datetime
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.health_check_helpers import HealthCheckHelpers
from litellm.litellm_core_utils.llm_request_utils import RankedChatModel
from litellm.proxy import health_check as hc_module
from litellm.proxy.health_check import (
    _is_strategy_router_deployment,
    _resolve_health_check_max_tokens,
    resolve_health_check_mode,
    update_litellm_params_for_health_check,
)
from litellm.types.utils import StandardLoggingPayload
from tests.test_litellm_rust.support.recording_server import ResponseSpec, recording_service


@pytest.mark.asyncio
async def test_update_litellm_params_max_tokens_default(monkeypatch):
    """
    Test that max_tokens defaults to 16 for non-wildcard models.
    """
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", None)
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS_REASONING", None)
    model_info = {}
    litellm_params = {"model": "gpt-4"}

    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated_params["max_tokens"] == 16


def test_update_litellm_params_for_health_check_drops_model_capability_flags():
    probe_params: Final = update_litellm_params_for_health_check(
        model_info={},
        litellm_params={
            "model": "bedrock/invoke/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "aws_region_name": "us-west-2",
            "supports_max_reasoning_effort": False,
            "supports_system_message": False,
        },
    )

    assert "supports_max_reasoning_effort" not in probe_params
    assert probe_params["aws_region_name"] == "us-west-2"
    assert probe_params["supports_system_message"] is False


@pytest.mark.asyncio
async def test_update_litellm_params_max_tokens_custom():
    """
    Test that max_tokens respects health_check_max_tokens from model_info.
    """
    model_info = {"health_check_max_tokens": 5}
    litellm_params = {"model": "gpt-4"}

    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated_params["max_tokens"] == 5


@pytest.mark.asyncio
async def test_update_litellm_params_max_tokens_wildcard():
    """
    Test that max_tokens does NOT default to 1 for wildcard models.
    """
    model_info = {}
    litellm_params = {"model": "openai/*"}

    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)

    assert "max_tokens" not in updated_params


@pytest.mark.asyncio
async def test_ahealth_check_wildcard_models_respects_max_tokens():
    """
    Test that ahealth_check_wildcard_models respects max_tokens if passed,
    otherwise defaults to 16.
    """
    with (
        patch(
            "litellm.litellm_core_utils.llm_request_utils.rank_chat_models_from_llm_provider",
            return_value=(
                RankedChatModel(model="gpt-4o-mini", route_rank=0, cost=0.0, is_past_deprecation_date=False),
            ),
        ),
        patch("litellm.acompletion", new_callable=AsyncMock),
    ):
        # Test Case 1: No max_tokens passed, should default to 16
        model_params = {}
        await HealthCheckHelpers.ahealth_check_wildcard_models(
            model="openai/*",
            custom_llm_provider="openai",
            model_params=model_params,
            litellm_logging_obj=MagicMock(),
        )
        assert model_params["max_tokens"] == 16

        # Test Case 2: Custom health_check_max_tokens passed via model_params, should be respected
        model_params = {"max_tokens": 3}
        await HealthCheckHelpers.ahealth_check_wildcard_models(
            model="openai/*",
            custom_llm_provider="openai",
            model_params=model_params,
            litellm_logging_obj=MagicMock(),
        )
        assert model_params["max_tokens"] == 3


@pytest.mark.asyncio
async def test_background_health_check_max_tokens_env_var(monkeypatch):
    """
    Test that BACKGROUND_HEALTH_CHECK_MAX_TOKENS env var is used as global default
    for explicit (non-wildcard) models.
    """
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", 10)

    model_info = {}
    litellm_params = {"model": "azure/gpt-4"}

    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated_params["max_tokens"] == 10


@pytest.mark.asyncio
async def test_per_model_overrides_global_env_var(monkeypatch):
    """
    Test that per-model health_check_max_tokens takes priority over
    BACKGROUND_HEALTH_CHECK_MAX_TOKENS env var.
    """
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", 10)

    model_info = {"health_check_max_tokens": 5}
    litellm_params = {"model": "azure/gpt-4"}

    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated_params["max_tokens"] == 5


@pytest.mark.asyncio
async def test_global_env_var_applies_to_wildcard_models(monkeypatch):
    """
    Test that BACKGROUND_HEALTH_CHECK_MAX_TOKENS env var also applies to wildcard models.
    """
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", 15)

    model_info = {}
    litellm_params = {"model": "openai/*"}

    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated_params["max_tokens"] == 15


def test_resolve_health_check_max_tokens_reasoning_specific_model_info():
    model_info = {
        "health_check_max_tokens_reasoning": 64,
        "health_check_max_tokens_non_reasoning": 2,
    }
    litellm_params = {"model": "openai/gpt-4o"}

    with patch.object(hc_module.litellm, "supports_reasoning", return_value=False):
        assert _resolve_health_check_max_tokens(model_info, litellm_params) == 2

    with patch.object(hc_module.litellm, "supports_reasoning", return_value=True):
        assert _resolve_health_check_max_tokens(model_info, litellm_params) == 64


def test_explicit_health_check_max_tokens_beats_reasoning_specific():
    model_info = {
        "health_check_max_tokens": 9,
        "health_check_max_tokens_reasoning": 64,
        "health_check_max_tokens_non_reasoning": 2,
    }
    litellm_params = {"model": "openai/gpt-4o"}

    with patch.object(hc_module.litellm, "supports_reasoning", return_value=True):
        assert _resolve_health_check_max_tokens(model_info, litellm_params) == 9


def test_reasoning_specific_falls_through_when_wrong_branch_only(monkeypatch):
    """Only non-reasoning key set but model is reasoning → fall back to default 16."""
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", None)
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS_REASONING", None)
    model_info = {"health_check_max_tokens_non_reasoning": 3}
    litellm_params = {"model": "openai/o1"}

    with patch.object(hc_module.litellm, "supports_reasoning", return_value=True):
        assert _resolve_health_check_max_tokens(model_info, litellm_params) == 16


@pytest.mark.asyncio
async def test_background_split_env_reasoning_vs_non_reasoning(monkeypatch):
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", None)
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS_REASONING", 50)

    model_info = {}
    litellm_params = {"model": "azure/gpt-4"}

    with patch.object(hc_module.litellm, "supports_reasoning", return_value=False):
        updated = update_litellm_params_for_health_check(model_info, litellm_params)
        assert updated["max_tokens"] == 16

    litellm_params2 = {"model": "openai/o1"}
    with patch.object(hc_module.litellm, "supports_reasoning", return_value=True):
        updated2 = update_litellm_params_for_health_check(model_info, litellm_params2)
        assert updated2["max_tokens"] == 50


@pytest.mark.asyncio
async def test_reasoning_env_precedence_over_global(monkeypatch):
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", 10)
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS_REASONING", 20)

    model_info = {}
    litellm_params = {"model": "openai/gpt-5.4"}

    with patch.object(hc_module.litellm, "supports_reasoning", return_value=True):
        updated = update_litellm_params_for_health_check(model_info, litellm_params)
        assert updated["max_tokens"] == 20


@pytest.mark.asyncio
async def test_non_reasoning_uses_global_when_reasoning_env_set(monkeypatch):
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", 10)
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS_REASONING", 20)

    model_info = {}
    litellm_params = {"model": "azure/gpt-4"}

    with patch.object(hc_module.litellm, "supports_reasoning", return_value=False):
        updated = update_litellm_params_for_health_check(model_info, litellm_params)
        assert updated["max_tokens"] == 10


def test_wildcard_ignores_reasoning_split_model_info(monkeypatch):
    """Wildcard routes do not use reasoning/non-reasoning model_info split."""
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS", None)
    monkeypatch.setattr(hc_module, "BACKGROUND_HEALTH_CHECK_MAX_TOKENS_REASONING", None)
    model_info = {
        "health_check_max_tokens_reasoning": 99,
        "health_check_max_tokens_non_reasoning": 7,
    }
    litellm_params = {"model": "openai/*"}

    assert _resolve_health_check_max_tokens(model_info, litellm_params) is None


# ---------------------------------------------------------------------------
# image_generation must not receive max_tokens.
#
# _update_litellm_params_for_health_check injected `max_tokens` for every
# deployment. For `mode: image_generation` that leaked into OpenAI
# `/v1/images/generations`, which strictly rejects unknown fields with
# `400 "Unknown parameter: 'max_tokens'"`, marking dall-e-* and
# gpt-image-1 as permanently unhealthy even though their actual image
# calls succeed. `messages` still gets injected (downstream
# `_filter_model_params` already strips it for non-chat handlers).
# ---------------------------------------------------------------------------


def test_image_generation_mode_skips_max_tokens():
    """image_generation must not receive max_tokens."""
    model_info = {"mode": "image_generation"}
    litellm_params = {"model": "openai/dall-e-3", "api_key": "sk-test"}

    updated = update_litellm_params_for_health_check(model_info, litellm_params)

    assert "max_tokens" not in updated
    # connection-level params must still pass through unchanged
    assert updated["api_key"] == "sk-test"


def test_health_check_max_tokens_value_is_ignored_for_non_chat_modes():
    """A configured `health_check_max_tokens` *value* (the int that controls
    how many tokens to inject) is still skipped when the mode is outside the
    allow-list — the inject decision runs before value resolution, so the
    value never reaches `_resolve_health_check_max_tokens`. Note this is
    distinct from `health_check_supports_max_tokens` (the bool that toggles
    injection on/off per deployment)."""
    model_info = {"mode": "image_generation", "health_check_max_tokens": 50}
    litellm_params = {"model": "openai/dall-e-3"}

    updated = update_litellm_params_for_health_check(model_info, litellm_params)

    assert "max_tokens" not in updated


def test_chat_mode_still_injects_max_tokens():
    """Regression guard: the chat-style probe payload is unchanged."""
    model_info = {"mode": "chat"}
    litellm_params = {"model": "gpt-4"}

    updated = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated["max_tokens"] == 16


def test_no_mode_still_injects_max_tokens():
    """Regression guard: model_info without `mode` keeps the legacy path."""
    model_info: dict = {}
    litellm_params = {"model": "gpt-4"}

    updated = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated["max_tokens"] == 16


# ---------------------------------------------------------------------------
# Allow-list behavior: only chat-style modes (chat / completion / responses)
# receive max_tokens. Every other mode is skipped by default.
#
# Per-deployment override via `health_check_supports_max_tokens` lets the
# operator force injection on (e.g. a non-listed but max_tokens-capable
# endpoint where they want to bound probe token usage) or off (e.g. a
# chat-style provider with a strict schema that rejects unknown fields).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["chat", "completion", "responses"])
def test_chat_style_modes_inject_max_tokens(mode):
    updated = update_litellm_params_for_health_check({"mode": mode}, {"model": f"openai/dummy-{mode}"})

    assert updated["max_tokens"] == 16


@pytest.mark.parametrize(
    "mode",
    [
        "embedding",
        "image_generation",
        "image_edit",
        "audio_speech",
        "audio_transcription",
        "rerank",
        "video_generation",
        "ocr",
        "search",
        "moderation",
    ],
)
def test_non_chat_modes_skip_max_tokens(mode):
    updated = update_litellm_params_for_health_check({"mode": mode}, {"model": f"openai/dummy-{mode}"})

    assert "max_tokens" not in updated


def test_explicit_override_true_forces_injection_outside_allowlist():
    """Operator opts a non-listed deployment in to bound probe token usage."""
    model_info = {
        "mode": "image_generation",
        "health_check_supports_max_tokens": True,
    }
    litellm_params = {"model": "openai/some-future-image-model"}

    updated = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated["max_tokens"] == 16


def test_explicit_override_false_suppresses_injection_inside_allowlist():
    """Operator opts a chat-style deployment out (strict-schema provider)."""
    model_info = {"mode": "chat", "health_check_supports_max_tokens": False}
    litellm_params = {"model": "openai/strict-schema-chat"}

    updated = update_litellm_params_for_health_check(model_info, litellm_params)

    assert "max_tokens" not in updated


def test_update_litellm_params_health_check_reasoning_effort():
    """model_info.health_check_reasoning_effort sets reasoning_effort for chat-style health checks."""
    model_info = {"health_check_reasoning_effort": "low"}
    litellm_params = {"model": "openai/gpt-5", "api_key": "x"}
    out = update_litellm_params_for_health_check(model_info, dict(litellm_params))
    assert out.get("reasoning_effort") == "low"

    model_info = {"mode": "chat", "health_check_reasoning_effort": "none"}
    out = update_litellm_params_for_health_check(model_info, {"model": "openai/gpt-5", "api_key": "x"})
    assert out.get("reasoning_effort") == "none"

    model_info = {"mode": "completion", "health_check_reasoning_effort": "low"}
    out = update_litellm_params_for_health_check(model_info, {"model": "openai/gpt-5", "api_key": "x"})
    assert out.get("reasoning_effort") == "low"

    model_info = {
        "health_check_reasoning_effort": {"effort": "none", "summary": "auto"},
    }
    out = update_litellm_params_for_health_check(model_info, {"model": "openai/gpt-5.1", "api_key": "x"})
    assert out.get("reasoning_effort") == {"effort": "none", "summary": "auto"}

    model_info = {"mode": "embedding", "health_check_reasoning_effort": "low"}
    out = update_litellm_params_for_health_check(model_info, {"model": "text-embedding-3-small", "api_key": "x"})
    assert "reasoning_effort" not in out

    model_info = {}
    out = update_litellm_params_for_health_check(model_info, {"model": "openai/gpt-4o", "api_key": "x"})
    assert "reasoning_effort" not in out


# ---------------------------------------------------------------------------
# Bedrock embedding deployments declared without an explicit `model_info.mode`.
#
# The health-check builder used to treat a missing mode as `chat`, so it
# injected `max_tokens` into the embedding probe. Bedrock embeddings reject it
# with 400 "extraneous key [max_tokens]". It also stripped the `bedrock/`
# routing prefix without pinning the provider, so a cross-region id like
# `us.cohere.embed-v4:0` failed downstream with "LLM Provider NOT provided".
# Mode is now resolved from the model cost map (which understands `bedrock/`
# and `us.`/`eu.`/`apac.` prefixes) and the provider is pinned to `bedrock`.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "deployment_model, expected_request_model",
    [
        ("bedrock/amazon.titan-embed-text-v2:0", "amazon.titan-embed-text-v2:0"),
        ("bedrock/us.cohere.embed-v4:0", "us.cohere.embed-v4:0"),
    ],
)
def test_bedrock_embedding_without_explicit_mode_skips_max_tokens(deployment_model, expected_request_model):
    """Embedding mode auto-detected from model cost map -> no max_tokens, provider pinned."""
    assert resolve_health_check_mode({}, {"model": deployment_model}) == "embedding"

    updated = update_litellm_params_for_health_check({}, {"model": deployment_model})

    assert "max_tokens" not in updated
    assert updated["custom_llm_provider"] == "bedrock"
    assert updated["model"] == expected_request_model


def test_resolve_health_check_mode_prefers_explicit_model_info_mode():
    """An operator-set mode wins over model-cost lookup."""
    assert resolve_health_check_mode({"mode": "chat"}, {"model": "bedrock/amazon.titan-embed-text-v2:0"}) == "chat"


def test_resolve_health_check_mode_unknown_model_returns_none():
    assert resolve_health_check_mode({}, {"model": "bedrock/not-a-real-model-xyz"}) is None
    assert resolve_health_check_mode({}, {}) is None


@pytest.mark.parametrize(
    ("supported_endpoints", "expected"),
    (
        (["/v1/realtime"], "realtime"),
        (["/vertex_ai/live", "/v1/realtime"], "realtime"),
        (["/v1/realtime", "/v1/audio/transcriptions"], "audio_transcription"),
        ([], "audio_transcription"),
    ),
)
def test_vertex_model_listed_only_on_live_endpoints_gets_the_realtime_probe_by_default(
    supported_endpoints: list[str], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "vertex_ai/health-live-asr",
        {"litellm_provider": "vertex_ai", "mode": "audio_transcription", "supported_endpoints": supported_endpoints},
    )

    assert resolve_health_check_mode({}, {"model": "vertex_ai/health-live-asr"}) == expected
    assert resolve_health_check_mode({"mode": "audio_transcription"}, {"model": "vertex_ai/health-live-asr"}) == (
        "audio_transcription"
    )


def test_bedrock_chat_without_mode_still_injects_max_tokens_and_pins_provider():
    """Regression guard: chat-style Bedrock deployments keep max_tokens and get the provider pin."""
    updated = update_litellm_params_for_health_check(
        {}, {"model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"}
    )

    assert updated["max_tokens"] == 16
    assert updated["custom_llm_provider"] == "bedrock"
    assert updated["model"] == "us.anthropic.claude-haiku-4-5-20251001-v1:0"


def test_bedrock_prefix_strip_preserves_explicit_custom_llm_provider():
    """An operator-set provider (e.g. bedrock_converse) must survive the prefix strip.

    The pin only fills in a provider when the deployment left it blank; it must
    not clobber a more specific one, otherwise a converse deployment would be
    probed against the Invoke endpoint and report a spurious failure.
    """
    updated = update_litellm_params_for_health_check(
        {},
        {
            "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            "custom_llm_provider": "bedrock_converse",
        },
    )

    assert updated["custom_llm_provider"] == "bedrock_converse"
    assert updated["model"] == "us.anthropic.claude-haiku-4-5-20251001-v1:0"


@pytest.mark.asyncio
async def test_run_model_health_check_threads_resolved_mode_to_ahealth_check():
    """The resolved mode must reach `ahealth_check`, not just the params builder.

    A Bedrock embedding deployment declared without an explicit `model_info.mode`
    has to be probed with `mode="embedding"` so the call routes to the embedding
    handler; if the resolution were dropped it would fall back to `chat`. This
    also guards that the embedding params (no `max_tokens`, provider pinned) are
    the ones actually handed to the probe.
    """
    fake_ahealth_check = AsyncMock(return_value={})
    model = {
        "litellm_params": {"model": "bedrock/amazon.titan-embed-text-v2:0"},
        "model_info": {},
    }

    with patch.object(hc_module.litellm, "ahealth_check", fake_ahealth_check):
        await hc_module._run_model_health_check(model)

    assert fake_ahealth_check.call_args.kwargs["mode"] == "embedding"
    probed_params = fake_ahealth_check.call_args.args[0]
    assert "max_tokens" not in probed_params
    assert probed_params["custom_llm_provider"] == "bedrock"
    assert probed_params["model"] == "amazon.titan-embed-text-v2:0"


_MANTLE_CLAUDE_DEPLOYMENT_PARAMS = {
    "model": "bedrock_mantle/anthropic.claude-haiku-4-5",
    "api_key": "test-bearer",
    "aws_region_name": "us-east-2",
}


def _mantle_anthropic_response() -> dict[str, object]:
    return {
        "id": "msg_health",
        "type": "message",
        "role": "assistant",
        "model": "anthropic.claude-haiku-4-5",
        "content": [{"type": "text", "text": "pong"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }


@pytest.mark.parametrize(
    "deployment_model",
    ["bedrock_mantle/anthropic.claude-haiku-4-5", "bedrock_mantle/anthropic.claude-opus-5-5"],
)
def test_mantle_claude_without_mode_resolves_to_anthropic_messages(deployment_model):
    """Mantle only serves Claude over /anthropic/v1/messages, so that is the probe surface by default."""
    assert resolve_health_check_mode({}, {"model": deployment_model}) == "anthropic_messages"

    updated = update_litellm_params_for_health_check({}, {"model": deployment_model})

    assert updated["max_tokens"] == 16
    assert [message["role"] for message in updated["messages"]] == ["user"]


def test_mantle_claude_with_explicit_provider_param_resolves_to_anthropic_messages():
    assert (
        resolve_health_check_mode({}, {"model": "anthropic.claude-haiku-4-5", "custom_llm_provider": "bedrock_mantle"})
        == "anthropic_messages"
    )


def test_mantle_claude_explicit_chat_mode_wins_over_the_native_default():
    assert resolve_health_check_mode({"mode": "chat"}, {"model": "bedrock_mantle/anthropic.claude-haiku-4-5"}) == "chat"


@pytest.mark.parametrize(
    "deployment_model",
    [
        "bedrock_mantle/openai.gpt-oss-120b",
        "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "anthropic/claude-haiku-4-5",
    ],
)
def test_native_messages_default_is_scoped_to_mantle_claude(deployment_model):
    """Non-Claude Mantle ids and Claude on other providers keep their chat-completions probe."""
    assert resolve_health_check_mode({}, {"model": deployment_model}) == "chat"


@pytest.mark.asyncio
async def test_run_model_health_check_probes_mantle_claude_over_messages():
    """The deployment the ticket describes, probed end to end through the proxy's health runner.

    Before the fix the probe went to /v1/chat/completions, which Mantle answers with a
    validation_error for Claude ids, so every such deployment showed unhealthy.
    """
    with recording_service() as server:
        server.default_response = ResponseSpec(body=_mantle_anthropic_response())
        result = await hc_module._run_model_health_check(
            {
                "litellm_params": {**_MANTLE_CLAUDE_DEPLOYMENT_PARAMS, "api_base": server.base_url},
                "model_info": {},
            }
        )

    assert "error" not in result, result
    assert [request.path for request in server.requests] == ["/anthropic/v1/messages"]
    sent = server.requests[0]
    assert sent.headers["authorization"] == "Bearer test-bearer"
    body = sent.body
    assert isinstance(body, dict)
    assert body["model"] == "anthropic.claude-haiku-4-5"
    assert body["max_tokens"] == 16
    assert [message["role"] for message in body["messages"]] == ["user"]


@pytest.mark.asyncio
async def test_run_model_health_check_honors_an_explicit_chat_mode_on_mantle_claude(monkeypatch):
    """Negative control: an operator who pins mode=chat still gets the chat completions probe.

    Since #43646 Mantle serves Claude chat completions over its Messages endpoint as well, so
    the wire no longer tells the two probes apart and the probe mode is read off the health call.
    """
    fake_ahealth_check = AsyncMock(return_value={})
    monkeypatch.setattr(litellm, "ahealth_check", fake_ahealth_check)

    await hc_module._run_model_health_check(
        {"litellm_params": dict(_MANTLE_CLAUDE_DEPLOYMENT_PARAMS), "model_info": {"mode": "chat"}}
    )

    assert fake_ahealth_check.call_args.kwargs["mode"] == "chat"


_MANTLE_GPT_CHAT_REPLY: Final = {
    "id": "chatcmpl-health",
    "object": "chat.completion",
    "created": 1,
    "model": "openai.gpt-5.6-terra",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

_MANTLE_GPT_RESPONSES_REPLY: Final = {
    "id": "resp_health",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "openai.gpt-5.6-terra",
    "output": [
        {
            "type": "message",
            "id": "msg_health",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "probed_api"),
    (({"mode": "chat"}, "chat"), ({}, "responses")),
    ids=("chat-pin", "unpinned"),
)
async def test_run_model_health_check_probes_the_api_a_mantle_gpt_deployment_sends_chat_to(
    monkeypatch, model_info, probed_api
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    with respx.mock(assert_all_called=False) as respx_mock:
        chat_route: Final = respx_mock.post(
            url__regex=r"^https://bedrock-mantle\.us-east-2\.api\.aws/.*/chat/completions$"
        ).respond(json=_MANTLE_GPT_CHAT_REPLY)
        responses_route: Final = respx_mock.post(
            url__regex=r"^https://bedrock-mantle\.us-east-2\.api\.aws/.*/responses$"
        ).respond(json=_MANTLE_GPT_RESPONSES_REPLY)
        result: Final = await hc_module._run_model_health_check(
            {
                "litellm_params": {
                    "model": "bedrock_mantle/openai.gpt-5.6-terra",
                    "api_key": "test-bearer",
                    "aws_region_name": "us-east-2",
                },
                "model_info": model_info,
            }
        )

    assert "error" not in result, result
    assert {"chat": chat_route.call_count, "responses": responses_route.call_count} == {
        "chat": int(probed_api == "chat"),
        "responses": int(probed_api == "responses"),
    }


@pytest.mark.asyncio
async def test_a_health_probe_of_a_custom_priced_chat_pin_leaves_plain_calls_on_responses(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    litellm.in_memory_llm_clients_cache.flush_cache()
    params: Final = {
        "model": "bedrock_mantle/openai.gpt-5.6-terra",
        "api_key": "test-bearer",
        "aws_region_name": "us-east-2",
    }

    with respx.mock(assert_all_called=False) as respx_mock:
        chat_route: Final = respx_mock.post(
            url__regex=r"^https://bedrock-mantle\.us-east-2\.api\.aws/.*/chat/completions$"
        ).respond(json=_MANTLE_GPT_CHAT_REPLY)
        responses_route: Final = respx_mock.post(
            url__regex=r"^https://bedrock-mantle\.us-east-2\.api\.aws/.*/responses$"
        ).respond(json=_MANTLE_GPT_RESPONSES_REPLY)
        result: Final = await hc_module._run_model_health_check(
            {
                "litellm_params": {**params, "input_cost_per_token": 2e-05, "output_cost_per_token": 8e-05},
                "model_info": {"mode": "chat"},
            }
        )
        await litellm.acompletion(messages=[{"role": "user", "content": "Say ok"}], **params)

    assert "error" not in result, result
    assert (chat_route.call_count, responses_route.call_count) == (1, 1)


_AZURE_CHAT_REPLY: Final = {
    "id": "chatcmpl-health",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-6.2-sol",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

_AZURE_RESPONSES_REPLY: Final = {**_MANTLE_GPT_RESPONSES_REPLY, "model": "gpt-6.2-sol"}


def _azure_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, json=_AZURE_RESPONSES_REPLY if request.url.path.endswith("/responses") else _AZURE_CHAT_REPLY
    )


def _token_cap_fields(request: httpx.Request) -> frozenset[str]:
    return frozenset(key for key in json.loads(request.content) if "token" in key)


_AZURE_ALIAS_DEPLOYMENTS: Final = (
    (
        {
            "model": "azure/litellm-qa-sol-alias",
            "api_base": "https://health-test.openai.azure.com",
            "api_version": "2025-04-01-preview",
            "api_key": "test-key",
        },
        "azure/gpt-6.2-sol",
    ),
    (
        {
            "model": "azure_ai/litellm-qa-sol-alias",
            "api_base": "https://health-test.services.ai.azure.com/openai/v1",
            "api_key": "test-key",
        },
        "azure_ai/gpt-6.2-sol",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("deployment_params", "base_model"), _AZURE_ALIAS_DEPLOYMENTS, ids=("azure", "azure_ai"))
async def test_run_model_health_check_maps_params_by_the_model_info_base_model_like_chat(
    monkeypatch, deployment_params, base_model
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    with respx.mock(assert_all_called=False) as respx_mock:
        route: Final = respx_mock.post(url__startswith="https://health-test.").mock(side_effect=_azure_reply)
        result: Final = await hc_module._run_model_health_check(
            {"litellm_params": dict(deployment_params), "model_info": {"base_model": base_model}}
        )
        await litellm.acompletion(
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=16,
            model_info={"base_model": base_model},
            **deployment_params,
        )

    assert "error" not in result, result
    probe_request, chat_request = (call.request for call in route.calls)
    assert probe_request.url == chat_request.url
    assert _token_cap_fields(chat_request)
    assert _token_cap_fields(probe_request) == _token_cap_fields(chat_request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retarget",
    ({"health_check_model": "azure/gpt-4.1-mini"}, {"health_check_params": {"model": "azure/gpt-4.1-mini"}}),
    ids=("health_check_model", "health_check_params"),
)
async def test_run_model_health_check_leaves_the_deployment_base_model_off_a_retargeted_probe(monkeypatch, retarget):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    deployment_params, base_model = _AZURE_ALIAS_DEPLOYMENTS[0]

    with respx.mock(assert_all_called=False) as respx_mock:
        route: Final = respx_mock.post(url__startswith="https://health-test.").mock(side_effect=_azure_reply)
        result: Final = await hc_module._run_model_health_check(
            {"litellm_params": dict(deployment_params), "model_info": {"base_model": base_model, **retarget}}
        )
        await litellm.acompletion(
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=16,
            **{**deployment_params, "model": "azure/gpt-4.1-mini"},
        )

    assert "error" not in result, result
    probe_request, chat_request = (call.request for call in route.calls)
    assert probe_request.url == chat_request.url
    assert _token_cap_fields(chat_request)
    assert _token_cap_fields(probe_request) == _token_cap_fields(chat_request)


@pytest.mark.asyncio
async def test_run_model_health_check_prices_a_region_routed_bedrock_probe_at_its_model_info_base_model(monkeypatch):
    events: Final[asyncio.Queue[StandardLoggingPayload]] = asyncio.Queue()

    class SpendCapture(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            events.put_nowait(TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"]))

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "_async_success_callback", [SpendCapture()])
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setitem(
        litellm.model_cost,
        "health-probe-deployment",
        {
            "input_cost_per_token": 0.00001,
            "output_cost_per_token": 0.00002,
            "litellm_provider": "bedrock",
            "mode": "chat",
        },
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "health-probe-base",
        {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002, "litellm_provider": "bedrock", "mode": "chat"},
    )
    deployment_params: Final = {
        "model": "bedrock/us-west-2/health-probe-deployment",
        "aws_region_name": "us-west-2",
        "aws_access_key_id": "test-key",
        "aws_secret_access_key": "test-secret",
    }
    model_info: Final = {"base_model": "health-probe-base"}
    converse_reply: Final = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        "metrics": {"latencyMs": 1},
    }

    with respx.mock(assert_all_called=False) as respx_mock:
        respx_mock.post(url__startswith="https://bedrock-runtime.us-west-2.amazonaws.com/").respond(json=converse_reply)
        result: Final = await hc_module._run_model_health_check(
            {"litellm_params": dict(deployment_params), "model_info": model_info}
        )
        health: Final = await asyncio.wait_for(events.get(), timeout=10)
        await litellm.acompletion(
            messages=[{"role": "user", "content": "ping"}], max_tokens=16, model_info=model_info, **deployment_params
        )
        chat: Final = await asyncio.wait_for(events.get(), timeout=10)

    assert "error" not in result, result
    assert chat["response_cost"] > 0
    assert health["response_cost"] == chat["response_cost"]


@pytest.mark.asyncio
async def test_run_model_health_check_leaves_a_wildcard_base_model_off_the_model_it_probes(monkeypatch):
    events: Final[asyncio.Queue[StandardLoggingPayload]] = asyncio.Queue()

    class SpendCapture(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            events.put_nowait(TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"]))

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "_async_success_callback", [SpendCapture()])
    litellm.in_memory_llm_clients_cache.flush_cache()
    base_row: Final = {"input_cost_per_token": 1.0, "output_cost_per_token": 2.0}
    monkeypatch.setitem(
        litellm.model_cost, "health-probe-wildcard-base", {**base_row, "litellm_provider": "openai", "mode": "chat"}
    )
    usage: Final = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    with respx.mock(assert_all_called=False) as respx_mock:
        respx_mock.post("https://wildcard-health.example/v1/chat/completions").respond(
            json={**_AZURE_CHAT_REPLY, "usage": usage}
        )
        result: Final = await hc_module._run_model_health_check(
            {
                "litellm_params": {
                    "model": "openai/*",
                    "api_base": "https://wildcard-health.example/v1",
                    "api_key": "test-key",
                },
                "model_info": {"base_model": "health-probe-wildcard-base"},
            }
        )
        health: Final = await asyncio.wait_for(events.get(), timeout=10)
        await litellm.acompletion(
            model=f"openai/{health['model']}",
            messages=[{"role": "user", "content": "ping"}],
            api_base="https://wildcard-health.example/v1",
            api_key="test-key",
        )
        chat: Final = await asyncio.wait_for(events.get(), timeout=10)

    assert "error" not in result, result
    assert health["response_cost"] == chat["response_cost"]
    assert health["response_cost"] != (
        usage["prompt_tokens"] * base_row["input_cost_per_token"]
        + usage["completion_tokens"] * base_row["output_cost_per_token"]
    )


_AZURE_EMBEDDING_REPLY: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "model": "health-probe-embedder",
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}


def _azure_chat_or_embedding_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, json=_AZURE_EMBEDDING_REPLY if request.url.path.endswith("/embeddings") else _AZURE_CHAT_REPLY
    )


def _token_cap_values(request: httpx.Request) -> dict[str, object]:
    return {key: value for key, value in json.loads(request.content).items() if "token" in key}


_AZURE_HEALTH_PARAMS: Final = {
    "api_base": "https://health-test.openai.azure.com",
    "api_version": "2025-04-01-preview",
    "api_key": "test-key",
}


def _own_cost_map_row(monkeypatch: pytest.MonkeyPatch, name: str, row: dict[str, object]) -> None:
    for key in (name, f"azure/{name}"):
        monkeypatch.setitem(litellm.model_cost, key, {**row, "litellm_provider": "azure"})


@pytest.mark.asyncio
async def test_run_model_health_check_picks_the_reasoning_cap_by_the_model_info_base_model(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    _own_cost_map_row(monkeypatch, "health-probe-reasoner", {"mode": "chat", "supports_reasoning": True})
    caps: Final = {"health_check_max_tokens_reasoning": 64, "health_check_max_tokens_non_reasoning": 8}

    with respx.mock(assert_all_called=False) as respx_mock:
        route: Final = respx_mock.post(url__startswith="https://health-test.").mock(side_effect=_azure_reply)
        alias_result: Final = await hc_module._run_model_health_check(
            {
                "litellm_params": {"model": "azure/litellm-qa-reasoner-alias", **_AZURE_HEALTH_PARAMS},
                "model_info": {"base_model": "azure/health-probe-reasoner", **caps},
            }
        )
        named_result: Final = await hc_module._run_model_health_check(
            {"litellm_params": {"model": "azure/health-probe-reasoner", **_AZURE_HEALTH_PARAMS}, "model_info": caps}
        )

    assert "error" not in alias_result, alias_result
    assert "error" not in named_result, named_result
    alias_request, named_request = (call.request for call in route.calls)
    assert _token_cap_values(named_request)
    assert _token_cap_values(alias_request) == _token_cap_values(named_request)


@pytest.mark.asyncio
async def test_run_model_health_check_probes_an_embedding_base_model_as_an_embedding(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    _own_cost_map_row(monkeypatch, "health-probe-embedder", {"mode": "embedding", "input_cost_per_token": 1e-08})

    with respx.mock(assert_all_called=False) as respx_mock:
        route: Final = respx_mock.post(url__startswith="https://health-test.").mock(
            side_effect=_azure_chat_or_embedding_reply
        )
        alias_result: Final = await hc_module._run_model_health_check(
            {
                "litellm_params": {"model": "azure/litellm-qa-embed-alias", **_AZURE_HEALTH_PARAMS},
                "model_info": {"base_model": "azure/health-probe-embedder"},
            }
        )
        named_result: Final = await hc_module._run_model_health_check(
            {"litellm_params": {"model": "azure/health-probe-embedder", **_AZURE_HEALTH_PARAMS}, "model_info": {}}
        )

    assert "error" not in alias_result, alias_result
    assert "error" not in named_result, named_result
    alias_request, named_request = (call.request for call in route.calls)
    assert named_request.url.path.endswith("/embeddings")
    assert alias_request.url.path.endswith("/embeddings")


def test_health_check_caps_a_probe_of_another_model_by_that_model_not_the_deployment_base_model(monkeypatch):
    _own_cost_map_row(monkeypatch, "health-probe-reasoner", {"mode": "chat", "supports_reasoning": True})

    probe_params: Final = update_litellm_params_for_health_check(
        model_info={
            "base_model": "azure/health-probe-reasoner",
            "health_check_max_tokens_reasoning": 64,
            "health_check_max_tokens_non_reasoning": 8,
        },
        litellm_params={"model": "azure/litellm-qa-other-deployment"},
        deployment_model="azure/litellm-qa-reasoner-alias",
    )

    assert probe_params["max_tokens"] == 8


def test_autodetected_embedding_skips_reasoning_effort():
    """reasoning_effort must not leak into an embedding probe whose mode is auto-detected.

    Same bug class as the max_tokens fix: with no explicit `model_info.mode`, the
    reasoning-effort gate used to read the raw (missing) mode and treat it as
    chat-like, so a configured `health_check_reasoning_effort` was injected into a
    Bedrock embedding probe, which embeddings reject as an unknown field. The mode
    is now resolved from the cost map, so embeddings are excluded.
    """
    updated = update_litellm_params_for_health_check(
        {"health_check_reasoning_effort": "low"},
        {"model": "bedrock/amazon.titan-embed-text-v2:0"},
    )

    assert "reasoning_effort" not in updated
    assert "max_tokens" not in updated


@pytest.mark.parametrize(
    "model, expected",
    [
        ("auto_router/router_1", True),
        ("auto_router/my_router", True),
        ("auto_router/complexity_router", True),
        ("auto_router/adaptive_router", True),
        ("auto_router/quality_router", True),
        ("auto_router/adaptive_router/subpath", True),
        ("gpt-4", False),
        ("openai/gpt-4", False),
        ("bedrock/claude", False),
    ],
)
def test_is_strategy_router_deployment(model, expected):
    assert _is_strategy_router_deployment({"model": model}) == expected


@pytest.mark.asyncio
async def test_run_model_health_check_skips_auto_router_deployment():
    """auto_router deployments return {} (healthy) without calling ahealth_check."""
    fake_ahealth_check = AsyncMock(return_value={})
    model = {
        "litellm_params": {
            "model": "auto_router/router_1",
            "auto_router_config": '{"routes": []}',
            "auto_router_default_model": "gpt-4o-mini",
            "auto_router_embedding_model": "text-embedding-3-small",
        },
        "model_info": {},
    }

    with patch.object(hc_module.litellm, "ahealth_check", fake_ahealth_check):
        result = await hc_module._run_model_health_check(model)

    fake_ahealth_check.assert_not_called()
    assert result == {}


def test_health_check_params_merge_into_probe_params():
    """health_check_params reach the probe request for the deployment that declares them."""
    media_source = {"s3Location": {"uri": "s3://my-bucket/clip.mp4"}}

    updated = update_litellm_params_for_health_check(
        {"mode": "chat", "health_check_params": {"mediaSource": media_source}},
        {"model": "bedrock/us.twelvelabs.pegasus-1-2-v1:0"},
    )

    assert updated["mediaSource"] == media_source
    assert updated["model"] == "us.twelvelabs.pegasus-1-2-v1:0"
    assert updated["custom_llm_provider"] == "bedrock"


def test_health_check_params_lose_to_dedicated_health_check_knobs():
    """The dedicated knobs are applied after the merge, so they win on conflict."""
    model_info = {
        "mode": "chat",
        "health_check_params": {
            "max_tokens": 4096,
            "model": "openai/expensive-model",
            "messages": [{"role": "user", "content": "from health_check_params"}],
            "reasoning_effort": "high",
        },
        "health_check_max_tokens": 5,
        "health_check_model": "openai/cheap-model",
        "health_check_reasoning_effort": "none",
    }

    updated = update_litellm_params_for_health_check(model_info, {"model": "openai/dummy"})

    assert updated["max_tokens"] == 5
    assert updated["model"] == "openai/cheap-model"
    assert updated["reasoning_effort"] == "none"
    assert updated["messages"] != model_info["health_check_params"]["messages"]


def test_health_check_params_lose_to_the_audio_speech_voice_knob():
    """health_check_voice still wins for audio_speech deployments."""
    updated = update_litellm_params_for_health_check(
        {
            "mode": "audio_speech",
            "health_check_params": {"voice": "sage", "response_format": "wav"},
            "health_check_voice": "shimmer",
        },
        {"model": "openai/tts-1"},
    )

    assert updated["voice"] == "shimmer"
    assert updated["response_format"] == "wav"


@pytest.mark.parametrize(
    "bad_value",
    ["mediaSource", ["mediaSource"], 5, True],
)
def test_health_check_params_ignored_when_not_a_dict(bad_value, caplog):
    """A misconfigured health_check_params is skipped with a warning instead of breaking the probe."""
    with caplog.at_level(logging.WARNING, logger="litellm.proxy.health_check"):
        updated = update_litellm_params_for_health_check(
            {"mode": "chat", "health_check_params": bad_value},
            {"model": "openai/dummy"},
        )

    assert updated["model"] == "openai/dummy"
    assert updated["max_tokens"] == 16
    assert "health_check_params" in caplog.text


def test_health_check_params_apply_to_non_chat_modes():
    """Non-chat probes get health_check_params too, and still no max_tokens."""
    updated = update_litellm_params_for_health_check(
        {"mode": "embedding", "health_check_params": {"dimensions": 8}},
        {"model": "bedrock/amazon.titan-embed-text-v2:0"},
    )

    assert updated["dimensions"] == 8
    assert "max_tokens" not in updated


@pytest.mark.parametrize(
    ("model_info", "litellm_params"),
    [
        ({}, {"model": "azure/gpt-audio-mini"}),
        ({}, {"model": "openai/gpt-audio-mini"}),
        ({"base_model": "azure/gpt-audio-mini"}, {"model": "azure/my-audio-deployment"}),
        ({}, {"model": "azure/my-audio-deployment", "base_model": "azure/gpt-audio-1.5"}),
        (
            {"base_model": "azure/gpt-4o-mini", "health_check_model": "azure/gpt-audio-mini"},
            {"model": "azure/my-text-deployment"},
        ),
        (
            {"base_model": "gpt-4o-mini", "health_check_params": {"model": "openai/gpt-audio-mini"}},
            {"model": "openai/my-text-model"},
        ),
        ({"base_model": "openai/gpt-audio-1.5"}, {"model": "azure/my-audio-deployment"}),
    ],
)
def test_openai_and_azure_audio_chat_probe_asks_for_audio_output(
    model_info: dict[str, str], litellm_params: dict[str, str]
):
    updated: Final = update_litellm_params_for_health_check(model_info, litellm_params)

    assert updated["modalities"] == ["text", "audio"]
    assert updated["audio"] == {"voice": "alloy", "format": "wav"}
    assert updated["max_tokens"] == 16


@pytest.mark.parametrize(
    ("model_info", "litellm_params"),
    [
        ({}, {"model": "azure/gpt-4o-mini"}),
        ({}, {"model": "gemini/lyria-3-clip-preview"}),
        ({}, {"model": "azure/my-audio-deployment"}),
        ({}, {"model": "unmapped-model-name"}),
        ({"mode": "responses"}, {"model": "openai/gpt-audio-mini"}),
        ({"mode": "completion"}, {"model": "openai/gpt-audio-mini"}),
        ({"base_model": "gemini/lyria-3-clip-preview"}, {"model": "azure/my-audio-deployment"}),
        (
            {"base_model": "azure/gpt-audio-mini", "health_check_model": "azure/gpt-4o-mini"},
            {"model": "azure/my-audio-deployment"},
        ),
        (
            {"health_check_model": "azure/gpt-4o-mini"},
            {"model": "azure/my-audio-deployment", "base_model": "azure/gpt-audio-mini"},
        ),
        (
            {"base_model": "gpt-audio-mini", "health_check_params": {"model": "openai/gpt-5.4-mini"}},
            {"model": "openai/gpt-audio-mini"},
        ),
        (
            {"health_check_params": {"model": "openai/gpt-5.4-mini"}},
            {"model": "openai/gpt-audio-mini", "base_model": "gpt-audio-mini"},
        ),
    ],
)
def test_probe_without_openai_audio_chat_model_asks_for_no_audio_output(
    model_info: dict[str, str], litellm_params: dict[str, str]
):
    updated: Final = update_litellm_params_for_health_check(model_info, litellm_params)

    assert "modalities" not in updated
    assert "audio" not in updated


@pytest.mark.parametrize(
    "operator_params",
    [
        {"modalities": ["audio", "text"], "audio": {"voice": "verse", "format": "mp3"}},
        {"audio": {"voice": "verse", "format": "mp3"}},
    ],
)
def test_audio_chat_probe_keeps_audio_params_set_in_health_check_params(operator_params: dict[str, object]):
    updated: Final = update_litellm_params_for_health_check(
        {"health_check_params": operator_params}, {"model": "azure/gpt-audio-mini"}
    )

    assert {key: updated[key] for key in operator_params} == operator_params
    assert updated["modalities"] == operator_params.get("modalities", ["text", "audio"])


_AUDIO_OUTPUT_CHAT_MODELS: Final = tuple(
    sorted(
        name
        for name, info in litellm.model_cost.items()
        if info.get("litellm_provider") in ("openai", "azure")
        and info.get("mode") == "chat"
        and "audio" in (info.get("supported_output_modalities") or [])
    )
)


@pytest.mark.parametrize("cost_map_model", _AUDIO_OUTPUT_CHAT_MODELS)
def test_every_audio_output_chat_model_in_the_cost_map_gets_the_audio_probe(cost_map_model: str):
    provider: Final = litellm.model_cost[cost_map_model]["litellm_provider"]
    updated: Final = update_litellm_params_for_health_check(
        {"base_model": cost_map_model}, {"model": f"{provider}/my-audio-deployment"}
    )

    assert updated["modalities"] == ["text", "audio"]


def test_text_only_modalities_in_health_check_params_get_no_default_audio():
    updated: Final = update_litellm_params_for_health_check(
        {"health_check_params": {"modalities": ["text"]}}, {"model": "openai/gpt-audio-mini"}
    )

    assert updated["modalities"] == ["text"]
    assert "audio" not in updated


def test_audio_chat_probe_uses_health_check_voice():
    updated: Final = update_litellm_params_for_health_check(
        {"health_check_voice": "verse"}, {"model": "openai/gpt-audio-mini"}
    )

    assert updated["audio"] == {"voice": "verse", "format": "wav"}


async def _pegasus_health_check_request_body(
    model_info: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> dict[str, object]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()

    litellm_params = update_litellm_params_for_health_check(
        model_info,
        {
            "model": "bedrock/us.twelvelabs.pegasus-1-2-v1:0",
            "aws_access_key_id": "fake-access-key",
            "aws_secret_access_key": "fake-secret-key",
            "aws_region_name": "us-east-1",
        },
    )

    with respx.mock(assert_all_called=True) as respx_mock:
        invoke_route = respx_mock.post(
            host="bedrock-runtime.us-east-1.amazonaws.com",
            path__regex=r"/model/.+/invoke",
        ).respond(json={"message": "a person walks a dog", "finishReason": "stop"})
        result = await litellm.ahealth_check(litellm_params, mode="chat")

    assert "error" not in result, result
    return json.loads(invoke_route.calls.last.request.content)


@pytest.mark.asyncio
async def test_health_check_params_reach_the_bedrock_invoke_body(monkeypatch):
    """The probe Bedrock actually receives carries mediaSource, which is what unblocks Pegasus."""
    media_source = {"s3Location": {"uri": "s3://my-bucket/clip.mp4"}}

    body = await _pegasus_health_check_request_body(
        {"mode": "chat", "health_check_params": {"mediaSource": media_source}}, monkeypatch
    )

    assert body["mediaSource"] == media_source
    assert body["maxOutputTokens"] == 16
    assert body["inputPrompt"]


@pytest.mark.asyncio
async def test_bedrock_invoke_body_has_no_media_source_without_health_check_params(monkeypatch):
    """Negative control: the field only appears because the deployment asked for it."""
    body = await _pegasus_health_check_request_body({"mode": "chat"}, monkeypatch)

    assert "mediaSource" not in body


@pytest.mark.asyncio
async def test_run_model_health_check_skips_complexity_router_deployment():
    fake_ahealth_check = AsyncMock(return_value={})
    model = {
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"tiers": {"simple": "gpt-4o-mini"}},
            "complexity_router_default_model": "gpt-4o-mini",
        },
        "model_info": {},
    }

    with patch.object(hc_module.litellm, "ahealth_check", fake_ahealth_check):
        result = await hc_module._run_model_health_check(model)

    fake_ahealth_check.assert_not_called()
    assert result == {}


def _router_health_fixture():
    """A real Router whose SIMPLE tier, default and classifier can each be pointed at a dead
    group. That group has two replicas, so a verdict reached on only one of them is visible."""
    return litellm.Router(
        model_list=[
            {
                "model_name": "live-group",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-x"},
                "model_info": {"id": "live-1"},
            },
            {
                "model_name": "dead-group",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-x"},
                "model_info": {"id": "dead-1"},
            },
            {
                "model_name": "dead-group",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-x"},
                "model_info": {"id": "dead-2"},
            },
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"tiers": {"SIMPLE": "dead-group", "MEDIUM": "live-group"}},
                    "complexity_router_default_model": "live-group",
                },
                "model_info": {"id": "router-1"},
            },
        ],
        ignore_invalid_deployments=True,
    )


def _marker_deployment(router):
    return next(d for d in router.model_list if d["model_info"]["id"] == "router-1")


def test_strategy_router_reds_when_a_tier_group_has_no_healthy_deployment():
    """LIT-6073: the marker is filed healthy by the {} placeholder; the verdict must override it."""
    router = _router_health_fixture()
    healthy = [{"model_id": "router-1"}, {"model_id": "live-1"}]
    unhealthy = [{"model_id": "dead-1", "error": "boom"}, {"model_id": "dead-2", "error": "boom"}]

    new_healthy, new_unhealthy = hc_module._finalize_strategy_router_endpoints(
        healthy, unhealthy, router.model_list, router, ()
    )

    assert [e["model_id"] for e in new_healthy] == ["live-1"]
    moved = next(e for e in new_unhealthy if e["model_id"] == "router-1")
    assert moved["error"] == "tier model 'dead-group' has no healthy deployment"


def test_strategy_router_stays_green_when_every_dependency_has_a_healthy_deployment():
    """The negative class: same router, same code path, nothing unhealthy behind it."""
    router = _router_health_fixture()
    healthy = [{"model_id": "router-1"}, {"model_id": "live-1"}, {"model_id": "dead-1"}, {"model_id": "dead-2"}]

    new_healthy, new_unhealthy = hc_module._finalize_strategy_router_endpoints(
        healthy, [], router.model_list, router, ()
    )

    assert {e["model_id"] for e in new_healthy} == {"router-1", "live-1", "dead-1", "dead-2"}
    assert new_unhealthy == ()


def test_strategy_router_reds_when_a_dependency_name_matches_no_deployment():
    """An unresolvable tier name is a different fault from an unhealthy one, and says so."""
    router = _router_health_fixture()
    marker = _marker_deployment(router)
    marker["litellm_params"]["complexity_router_config"]["tiers"]["SIMPLE"] = "typo-group"

    _, new_unhealthy = hc_module._finalize_strategy_router_endpoints(
        [{"model_id": "router-1"}], [], router.model_list, router, ()
    )

    assert new_unhealthy[0]["error"] == "tier model 'typo-group' matches no deployment on this proxy"


@pytest.mark.parametrize("judged", [("router-1", "live-1"), ("router-1", "live-1", "dead-1")])
def test_strategy_router_verdict_is_silent_when_part_of_a_group_went_unjudged(judged):
    """Absent information never reds a router, whether the whole group went unjudged (hidden
    from the caller) or only a replica did (opted out of health checks). The replica this run
    never contacted can still serve every request the dead one drops."""
    router = _router_health_fixture()
    scope = [d for d in router.model_list if d["model_info"]["id"] in judged]

    new_healthy, new_unhealthy = hc_module._finalize_strategy_router_endpoints(
        [{"model_id": "router-1"}], [{"model_id": "dead-1", "error": "boom"}], scope, router, ()
    )

    assert [e["model_id"] for e in new_healthy] == ["router-1"]
    assert new_unhealthy == ({"model_id": "dead-1", "error": "boom"},)


def test_dependency_probe_expansion_is_a_no_op_when_every_dependency_is_already_checked():
    """The full-list run must gain no extra probe, or /health doubles its provider spend."""
    router = _router_health_fixture()

    assert hc_module._dependency_deployments_to_probe(router.model_list, router.model_list, router) == ()


def test_dependency_probe_expansion_adds_dependencies_for_a_targeted_router_check():
    """GET /health?model_id=<router> narrows to the marker, so the deps must be pulled back in."""
    router = _router_health_fixture()
    marker_only = [_marker_deployment(router)]

    probes = hc_module._dependency_deployments_to_probe(marker_only, router.model_list, router)

    assert {d["model_info"]["id"] for d in probes} == {"dead-1", "dead-2", "live-1"}


def test_jev_evaluation_is_excluded_from_completion_health_probes_and_status():
    router = _router_health_fixture()
    marker = _marker_deployment(router)
    marker["litellm_params"]["complexity_router_config"].update(
        classifier_type="jev", jev_classifier_config={"model": "jev-latest"}
    )

    probes = hc_module._dependency_deployments_to_probe([marker], router.model_list, router)
    assert {d["model_info"]["id"] for d in probes} == {"dead-1", "dead-2", "live-1"}

    healthy, unhealthy = hc_module._finalize_strategy_router_endpoints(
        [{"model_id": d["model_info"]["id"]} for d in router.model_list], [], router.model_list, router, ()
    )
    assert {endpoint["model_id"] for endpoint in healthy} == {"router-1", "live-1", "dead-1", "dead-2"}
    assert unhealthy == ()


def test_dependency_probes_carry_one_row_per_id():
    """An alias can put the same deployment in the list twice, which is what
    filter_deployments_by_id exists for. Probing it twice doubles the provider spend, and two
    results for one id can disagree, reding the router on whichever landed in the loser."""
    router = _router_health_fixture()
    duplicated = tuple(router.model_list) + tuple(d for d in router.model_list if d["model_info"]["id"] == "dead-1")

    probes = hc_module._dependency_deployments_to_probe([_marker_deployment(router)], duplicated, router)

    assert [d["model_info"]["id"] for d in probes].count("dead-1") == 1


def test_a_dependency_alias_whose_target_is_gone_reds_the_router():
    """An alias resolving to nothing fails a request exactly like an unknown name, so the
    health check must not read the empty resolution as "no information" and stay green."""
    router = litellm.Router(
        model_list=[
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"tiers": {"SIMPLE": "broken-alias"}},
                    "complexity_router_default_model": "broken-alias",
                },
                "model_info": {"id": "router-1"},
            },
        ],
        model_group_alias={"broken-alias": "target-that-no-longer-exists"},
        ignore_invalid_deployments=True,
    )

    _, new_unhealthy = hc_module._finalize_strategy_router_endpoints(
        [{"model_id": "router-1"}], [], router.model_list, router, ()
    )

    assert new_unhealthy[0]["error"] == "tier model 'broken-alias' matches no deployment on this proxy"


def test_a_dependency_that_opted_out_of_health_checks_is_never_probed():
    """skip-disabled is an operator opt-out. A router depending on that deployment must not
    pull it back in and spend the proxy's provider credentials probing it."""
    disabled_dep = {
        "model_name": "dead-group",
        "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-x"},
        "model_info": {"id": "dead-1", "disable_background_health_check": True},
    }
    router = litellm.Router(
        model_list=[
            disabled_dep,
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"tiers": {"SIMPLE": "dead-group"}},
                    "complexity_router_default_model": "dead-group",
                },
                "model_info": {"id": "router-1"},
            },
        ],
        ignore_invalid_deployments=True,
    )
    marker = [d for d in router.model_list if d["model_info"]["id"] == "router-1"]

    eligible = hc_module._health_check_eligible(router.model_list, skip_disabled=True)
    probes = hc_module._dependency_deployments_to_probe(marker, eligible, router)

    assert probes == ()
    assert [d["model_info"]["id"] for d in eligible] == ["router-1"]


def test_narrowing_by_an_id_that_matches_nothing_keeps_the_whole_list():
    """Pinned because the disabled-dependency fix moved this filter into its own helper."""
    deployments = [{"model_name": "a", "litellm_params": {"model": "openai/a"}, "model_info": {"id": "a-1"}}]

    assert hc_module._narrow_to_target(deployments, None, "no-such-id", None) == tuple(deployments)
    assert hc_module._narrow_to_target(deployments, None, "a-1", None) == tuple(deployments)
    assert hc_module._narrow_to_target(deployments, "a", None, None) == tuple(deployments)


def _nested_router_fixture(parent_tier: str):
    return litellm.Router(
        model_list=[
            {
                "model_name": "dead-group",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-x"},
                "model_info": {"id": "dead-1"},
            },
            {
                "model_name": "child",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"tiers": {"SIMPLE": "dead-group"}},
                    "complexity_router_default_model": "dead-group",
                },
                "model_info": {"id": "child-1"},
            },
            {
                "model_name": "parent",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"tiers": {"SIMPLE": parent_tier}},
                    "complexity_router_default_model": parent_tier,
                },
                "model_info": {"id": "parent-1"},
            },
        ],
        ignore_invalid_deployments=True,
    )


def test_a_router_routing_to_a_red_router_is_itself_red():
    """A marker never fails a probe of its own, so a single pass sees only probe failures and
    leaves the parent of a dead child green while every request through it fails."""
    router = _nested_router_fixture("child")

    new_healthy, new_unhealthy = hc_module._finalize_strategy_router_endpoints(
        [{"model_id": "parent-1"}, {"model_id": "child-1"}],
        [{"model_id": "dead-1", "error": "boom"}],
        router.model_list,
        router,
        (),
    )

    errors = {e["model_id"]: e["error"] for e in new_unhealthy if e["model_id"] != "dead-1"}
    assert errors["child-1"] == "tier model 'dead-group' has no healthy deployment"
    assert errors["parent-1"] == "tier model 'child' has no healthy deployment"
    assert new_healthy == ()


def test_a_router_routing_to_a_healthy_router_stays_green():
    """The negative class for nested propagation: the child serves, so the parent must not
    inherit a red merely for depending on another router."""
    router = _nested_router_fixture("child")
    child = next(d for d in router.model_list if d["model_info"]["id"] == "child-1")
    child["litellm_params"]["complexity_router_config"]["tiers"]["SIMPLE"] = "dead-group"

    new_healthy, new_unhealthy = hc_module._finalize_strategy_router_endpoints(
        [{"model_id": "parent-1"}, {"model_id": "child-1"}, {"model_id": "dead-1"}],
        [],
        router.model_list,
        router,
        (),
    )

    assert {e["model_id"] for e in new_healthy} == {"parent-1", "child-1", "dead-1"}
    assert new_unhealthy == ()


def test_two_routers_pointing_at_each_other_terminate_instead_of_recursing():
    """The round bound is what makes a cycle finish. Neither has a failing dependency, so
    neither reds, and the walk must not recurse forever proving it."""
    router = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"tiers": {"SIMPLE": other}},
                    "complexity_router_default_model": other,
                },
                "model_info": {"id": f"{name}-1"},
            }
            for name, other in (("a", "b"), ("b", "a"))
        ],
        ignore_invalid_deployments=True,
    )

    new_healthy, new_unhealthy = hc_module._finalize_strategy_router_endpoints(
        [{"model_id": "a-1"}, {"model_id": "b-1"}], [], router.model_list, router, ()
    )

    assert {e["model_id"] for e in new_healthy} == {"a-1", "b-1"}
    assert new_unhealthy == ()


def test_a_targeted_check_on_a_nested_router_probes_the_grandchild_models():
    """One hop is not enough. GET /health?model_id=<parent> narrows to the parent, and pulling
    in only the child marker leaves the child's own models unprobed, so nothing ever fails and
    both settle green on the exact path the Admin UI uses."""
    router = _nested_router_fixture("child")
    parent_only = [d for d in router.model_list if d["model_info"]["id"] == "parent-1"]

    probes = hc_module._dependency_deployments_to_probe(parent_only, router.model_list, router)

    assert {d["model_info"]["id"] for d in probes} == {"child-1", "dead-1"}


def test_transitive_probe_expansion_terminates_on_a_router_cycle():
    """Expansion follows routers through routers, so a cycle must stop rather than recurse."""
    router = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {"tiers": {"SIMPLE": other}},
                    "complexity_router_default_model": other,
                },
                "model_info": {"id": f"{name}-1"},
            }
            for name, other in (("a", "b"), ("b", "a"))
        ],
        ignore_invalid_deployments=True,
    )
    a_only = [d for d in router.model_list if d["model_info"]["id"] == "a-1"]

    probes = hc_module._dependency_deployments_to_probe(a_only, router.model_list, router)

    assert {d["model_info"]["id"] for d in probes} == {"b-1"}


@pytest.mark.asyncio
async def test_background_audio_speech_health_check_uses_model_info_voice(
    httpx_transport: None, respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post("https://speech.example/v1/audio/speech").respond(
        content=b"audio",
        headers={"content-type": "audio/mpeg"},
    )

    healthy, unhealthy, _ = await hc_module.perform_health_check(
        [
            {
                "litellm_params": {
                    "model": "openai/tts-1",
                    "api_key": "fake-key",
                    "api_base": "https://speech.example/v1",
                },
                "model_info": {"id": "speech", "mode": "audio_speech", "health_check_voice": "nova"},
            }
        ],
        max_concurrency=1,
    )

    assert len(healthy) == 1
    assert unhealthy == []
    assert upstream.called
    assert json.loads(upstream.calls.last.request.content)["voice"] == "nova"


@pytest.mark.asyncio
async def test_background_health_check_observes_the_concurrency_limit_and_queue(
    httpx_transport: None, respx_mock: respx.MockRouter
) -> None:
    request_started: Final = asyncio.Queue[None]()
    release: Final = asyncio.Event()

    async def complete_request(_: httpx.Request) -> httpx.Response:
        request_started.put_nowait(None)
        await release.wait()
        return httpx.Response(
            200,
            content=b"audio",
            headers={"content-type": "audio/mpeg"},
        )

    upstream: Final = respx_mock.post("https://health.example/v1/audio/speech").mock(side_effect=complete_request)
    model_list: Final = [
        {
            "litellm_params": {
                "model": "openai/tts-1",
                "api_key": "fake-key",
                "api_base": "https://health.example/v1",
            },
            "model_info": {"id": f"audio-{index}", "mode": "audio_speech"},
        }
        for index in range(10)
    ]
    tasks_before: Final = len(asyncio.all_tasks())
    perform_task: Final = asyncio.create_task(hc_module.perform_health_check(model_list, max_concurrency=2))

    try:
        await asyncio.wait_for(request_started.get(), timeout=1)
        await asyncio.wait_for(request_started.get(), timeout=1)
        for _ in range(20):
            await asyncio.sleep(0)
        extra_requests_started: Final = request_started.qsize()
        tasks_while_blocked: Final = len(asyncio.all_tasks()) - tasks_before
    finally:
        release.set()
    healthy, unhealthy, _ = await perform_task

    assert extra_requests_started == 0
    assert tasks_while_blocked <= 5
    assert upstream.call_count == 10
    assert len(healthy) == 10
    assert unhealthy == []


@pytest.mark.asyncio
async def test_background_health_check_timeout_marks_a_blocked_provider_unhealthy(
    httpx_transport: None, respx_mock: respx.MockRouter
) -> None:
    never_release: Final = asyncio.Event()
    request_started: Final = asyncio.Event()

    async def blocked_response(_: httpx.Request) -> httpx.Response:
        request_started.set()
        await never_release.wait()
        return httpx.Response(200, content=b"audio", headers={"content-type": "audio/mpeg"})

    respx_mock.post("https://health.example/v1/audio/speech").mock(side_effect=blocked_response)
    model_list: Final = [
        {
            "litellm_params": {
                "model": "openai/tts-1",
                "api_key": "fake-key",
                "api_base": "https://health.example/v1",
            },
            "model_info": {"id": "blocked", "mode": "audio_speech", "health_check_timeout": 2},
        }
    ]

    healthy, unhealthy, _ = await asyncio.wait_for(
        hc_module.perform_health_check(model_list),
        timeout=4,
    )

    assert request_started.is_set()
    assert unhealthy[0]["error"] == "Timeout exceeded"
    assert healthy == []
    assert len(unhealthy) == 1
    assert unhealthy[0]["model"] == "openai/tts-1"


@pytest.mark.asyncio
async def test_background_health_check_timeout_does_not_cancel_a_sibling(
    httpx_transport: None, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    never_release: Final = asyncio.Event()
    slow_request_started: Final = asyncio.Event()
    slow_timeout: Final = 60
    loop: Final = asyncio.get_running_loop()
    loop_time: Final = loop.time

    async def blocked_response(_: httpx.Request) -> httpx.Response:
        slow_request_started.set()
        # The slow probe's timeout can only expire once its request is on the wire.
        monkeypatch.setattr(loop, "time", lambda: loop_time() + slow_timeout)
        await never_release.wait()
        return httpx.Response(200, content=b"audio", headers={"content-type": "audio/mpeg"})

    respx_mock.post("https://slow.example/v1/audio/speech").mock(side_effect=blocked_response)
    fast_upstream: Final = respx_mock.post("https://fast.example/v1/audio/speech").respond(
        content=b"audio",
        headers={"content-type": "audio/mpeg"},
    )
    model_list: Final = [
        {
            "litellm_params": {
                "model": "openai/tts-1",
                "api_key": "fake-key",
                "api_base": "https://slow.example/v1",
            },
            "model_info": {"id": "slow", "mode": "audio_speech", "health_check_timeout": slow_timeout},
        },
        {
            "litellm_params": {
                "model": "openai/tts-1",
                "api_key": "fake-key",
                "api_base": "https://fast.example/v1",
            },
            "model_info": {"id": "fast", "mode": "audio_speech", "health_check_timeout": slow_timeout},
        },
    ]

    healthy, unhealthy, _ = await asyncio.wait_for(
        hc_module.perform_health_check(model_list, max_concurrency=1),
        timeout=slow_timeout + 30,
    )
    healthy_model_ids: Final = {endpoint["model_id"] for endpoint in healthy}
    unhealthy_model_ids: Final = {endpoint["model_id"] for endpoint in unhealthy}

    assert slow_request_started.is_set()
    assert fast_upstream.called
    assert healthy_model_ids == {"fast"}
    assert unhealthy_model_ids == {"slow"}


@pytest.mark.asyncio
async def test_a_failing_health_probe_leaves_the_deployment_serving_requests(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    litellm.in_memory_llm_clients_cache.flush_cache()
    deployment: Final = {
        "model_name": "probe-group",
        "litellm_params": {
            "model": "openai/gpt-4o-mini",
            "api_key": "test-key",
            "api_base": "https://probe.example/v1",
        },
        "model_info": {"id": "probe-deployment", "mode": "chat"},
    }
    router: Final = litellm.Router(model_list=[deployment])

    with respx.mock(assert_all_called=False) as respx_mock:
        respx_mock.post("https://probe.example/v1/chat/completions").mock(
            side_effect=(
                httpx.Response(404, json={"error": {"message": "model not found", "type": "invalid_request_error"}}),
                httpx.Response(200, json={**_MANTLE_GPT_CHAT_REPLY, "model": "gpt-4o-mini"}),
            )
        )
        probe: Final = await hc_module._run_model_health_check(copy.deepcopy(deployment))
        reply: Final = await router.acompletion(model="probe-group", messages=[{"role": "user", "content": "Say ok"}])

    assert "error" in probe
    assert reply.choices[0].message.content == "ok"


@pytest.mark.parametrize(
    ("component_params", "probed_component"),
    [
        ({"extra_headers": {"X-Amzn-SageMaker-Inference-Component": "header-component"}}, "header-component"),
        (
            {"model_id": "own-component", "extra_headers": {"X-Amzn-SageMaker-Inference-Component": "header-component"}},
            "own-component",
        ),
        (
            {"model_id": "own-component", "extra_headers": {1: "other", "X-Amzn-SageMaker-Inference-Component": "x"}},
            "own-component",
        ),
        (
            {"extra_headers": {1: "other", "X-Amzn-SageMaker-Inference-Component": "header-component"}},
            "header-component",
        ),
        (
            {
                "configurable_clientside_auth_params": ["model_id"],
                "extra_headers": {"X-Amzn-SageMaker-Inference-Component": "header-component"},
            },
            None,
        ),
    ],
    ids=[
        "header_pinned",
        "own_model_id_beats_the_header",
        "own_model_id_beside_a_non_string_header_key",
        "header_pinned_beside_a_non_string_header_key",
        "client_configurable_model_id_takes_no_header_pin",
    ],
)
@pytest.mark.asyncio
async def test_run_model_health_check_probes_a_legacy_sagemaker_embedding_at_the_deployments_component(
    component_params: dict[str, object], probed_component: str | None
) -> None:
    embedding_reply: Final = {"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}]}
    invoke_endpoint: Final = MagicMock(return_value={"Body": io.BytesIO(json.dumps(embedding_reply).encode())})
    client: Final = MagicMock(invoke_endpoint=invoke_endpoint)
    deployment: Final = {
        "litellm_params": {
            "model": "sagemaker/openai/embed-endpoint",
            "aws_region_name": "us-east-1",
            "aws_access_key_id": "test-key",
            "aws_secret_access_key": "test-secret",
            **component_params,
        },
        "model_info": {"mode": "embedding"},
    }

    with patch("boto3.Session", return_value=MagicMock(client=MagicMock(return_value=client))):
        result: Final = await hc_module._run_model_health_check(deployment)

    assert "error" not in result, result
    assert invoke_endpoint.call_count == 1
    assert invoke_endpoint.call_args.kwargs.get("InferenceComponentName") == probed_component


@pytest.mark.asyncio
async def test_run_model_health_check_reports_why_a_string_configurable_clientside_auth_params_fails() -> None:
    invoke_endpoint: Final = MagicMock()
    deployment: Final = {
        "litellm_params": {
            "model": "sagemaker/openai/embed-endpoint",
            "model_id": "own-component",
            "aws_region_name": "us-east-1",
            "aws_access_key_id": "test-key",
            "aws_secret_access_key": "test-secret",
        },
        "model_info": {"mode": "embedding", "health_check_params": {"configurable_clientside_auth_params": "model_id"}},
    }

    client: Final = MagicMock(invoke_endpoint=invoke_endpoint)

    with patch("boto3.Session", return_value=MagicMock(client=MagicMock(return_value=client))):
        result: Final = await hc_module._run_model_health_check(deployment)

    assert "configurable_clientside_auth_params" in result["error"]
    invoke_endpoint.assert_not_called()
