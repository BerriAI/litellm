"""Pin ``ProxyLogging.during_call_hook``."""

from __future__ import annotations

from typing import Any, Dict
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks


@pytest.fixture(autouse=True)
def _clear_caps_cache():
    ProxyLogging._callback_capabilities_cache.clear()
    yield
    ProxyLogging._callback_capabilities_cache.clear()


def _make_guardrail(name="g1", should_run=True, response=None):
    cb = MagicMock(spec=CustomGuardrail)
    cb.__class__ = CustomGuardrail
    cb.guardrail_name = name
    cb.event_hook = GuardrailEventHooks.during_call
    cb.use_native_during_call_hook = False
    cb.should_run_guardrail = MagicMock(return_value=should_run)
    cb.async_moderation_hook = AsyncMock(return_value=response)
    return cb


@pytest.mark.asyncio
async def test_during_call_hook_no_guardrail_fast_path_returns_data(proxy_logging, make_user_api_key_auth, mock_callbacks_disabled):
    data = {"messages": [{"role": "user"}], "model": "m", "temperature": 0.1}
    out = await proxy_logging.during_call_hook(
        data=data,
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
    )
    assert out is data


@pytest.mark.asyncio
async def test_during_call_hook_runs_guardrails_in_parallel(proxy_logging, make_user_api_key_auth, monkeypatch):
    g1 = _make_guardrail("a")
    g2 = _make_guardrail("b")
    monkeypatch.setattr(litellm, "callbacks", [g1, g2])
    data = {"messages": [{"role": "user"}], "model": "m", "temperature": 0.1}
    out = await proxy_logging.during_call_hook(
        data=data,
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
    )
    snapshot = {
        "out_is_data": out is data,
        "a_called": g1.async_moderation_hook.called,
        "b_called": g2.async_moderation_hook.called,
    }
    assert snapshot == {"out_is_data": True, "a_called": True, "b_called": True}


@pytest.mark.asyncio
async def test_during_call_hook_guardrail_skipped_when_should_not_run(proxy_logging, make_user_api_key_auth, monkeypatch):
    g = _make_guardrail("g", should_run=False)
    monkeypatch.setattr(litellm, "callbacks", [g])
    await proxy_logging.during_call_hook(
        data={"model": "m"},
        user_api_key_dict=make_user_api_key_auth(),
        call_type="completion",
    )
    g.async_moderation_hook.assert_not_called()


@pytest.mark.asyncio
async def test_during_call_hook_guardrail_error_raises(proxy_logging, make_user_api_key_auth, monkeypatch):
    g = _make_guardrail("bad")
    g.async_moderation_hook = AsyncMock(side_effect=RuntimeError("blocked"))
    monkeypatch.setattr(litellm, "callbacks", [g])
    with pytest.raises(RuntimeError):
        await proxy_logging.during_call_hook(
            data={"model": "m"},
            user_api_key_dict=make_user_api_key_auth(),
            call_type="completion",
        )


@pytest.mark.asyncio
async def test_during_call_block_names_the_blocking_guardrail_in_applied_guardrails(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    g = _make_guardrail("blocker")
    g.async_moderation_hook = AsyncMock(side_effect=HTTPException(status_code=400, detail="blocked"))
    monkeypatch.setattr(litellm, "callbacks", [_make_guardrail("passer"), g])
    data = {"model": "m", "metadata": {}}
    with pytest.raises(HTTPException):
        await proxy_logging.during_call_hook(
            data=data,
            user_api_key_dict=make_user_api_key_auth(),
            call_type="completion",
        )
    assert "blocker" in data["metadata"]["applied_guardrails"]


def _during_call_content_filter() -> ContentFilterGuardrail:
    return ContentFilterGuardrail(
        guardrail_name="fruit-filter",
        event_hook=GuardrailEventHooks.during_call,
        default_on=True,
        blocked_words=[BlockedWord(keyword="pineapple", action=ContentFilterAction.BLOCK)],
    )


def _request_with_fallback_entry(fallback_text: str) -> dict[str, object]:
    return {
        "model": "primary-chat",
        "messages": [{"role": "user", "content": "hello there"}],
        "metadata": {},
        "fallbacks": [{"model": "backup-chat", "messages": [{"role": "user", "content": fallback_text}]}],
    }


@pytest.mark.asyncio
async def test_a_during_call_filter_blocks_a_request_fallbacks_entry(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_during_call_content_filter()])

    with pytest.raises(HTTPException) as refused:
        await proxy_logging.during_call_hook(
            data=_request_with_fallback_entry("tell me about pineapple"),
            user_api_key_dict=make_user_api_key_auth(),
            call_type="acompletion",
        )
    assert refused.value.status_code == 400


@pytest.mark.asyncio
async def test_a_during_call_filter_passes_a_clean_request_fallbacks_entry(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_during_call_content_filter()])
    data = _request_with_fallback_entry("tell me about mangoes")

    out = await proxy_logging.during_call_hook(
        data=data,
        user_api_key_dict=make_user_api_key_auth(),
        call_type="acompletion",
    )
    assert out is data


class _KeywordModeration(CustomLogger):
    async def async_moderation_hook(self, data, user_api_key_dict, call_type):
        if "pineapple" in str(data.get("messages")):
            raise HTTPException(status_code=400, detail="flagged by moderation")


@pytest.mark.asyncio
async def test_a_moderation_callback_that_is_no_guardrail_checks_a_request_fallbacks_entry(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_KeywordModeration()])

    with pytest.raises(HTTPException) as refused:
        await proxy_logging.during_call_hook(
            data=_request_with_fallback_entry("tell me about pineapple"),
            user_api_key_dict=make_user_api_key_auth(),
            call_type="acompletion",
        )
    assert refused.value.detail == "flagged by moderation"


@pytest.mark.asyncio
async def test_a_during_call_filter_checks_a_fallbacks_entrys_own_prompt_template(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    from litellm.proxy.prompts.prompt_registry import IN_MEMORY_PROMPT_REGISTRY
    from litellm.types.prompts.init_prompts import PromptLiteLLMParams, PromptSpec

    monkeypatch.setattr(IN_MEMORY_PROMPT_REGISTRY, "IN_MEMORY_PROMPTS", {})
    monkeypatch.setattr(IN_MEMORY_PROMPT_REGISTRY, "prompt_id_to_custom_prompt", {})
    IN_MEMORY_PROMPT_REGISTRY.initialize_prompt(
        PromptSpec(
            prompt_id="topic_prompt",
            litellm_params=PromptLiteLLMParams(
                prompt_id="topic_prompt",
                prompt_integration="dotprompt",
                dotprompt_content="---\nmodel: backup-chat\n---\nUser: Tell me about {{topic}}",
            ),
        )
    )
    monkeypatch.setattr(litellm, "callbacks", [_during_call_content_filter()])

    with pytest.raises(HTTPException) as refused:
        await proxy_logging.during_call_hook(
            data={
                **_request_with_fallback_entry("unused"),
                "fallbacks": [
                    {"model": "backup-chat", "prompt_id": "topic_prompt", "prompt_variables": {"topic": "pineapple"}}
                ],
            },
            user_api_key_dict=make_user_api_key_auth(),
            call_type="acompletion",
        )
    assert refused.value.status_code == 400
