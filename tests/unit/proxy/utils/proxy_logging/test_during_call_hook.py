"""Pin ``ProxyLogging.during_call_hook``."""

from __future__ import annotations

from typing import Any, Dict, Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import get_metadata_variable_name_from_kwargs
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks
from litellm.types.utils import CallTypesLiteral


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


BLOCKED_KEYWORD: Final = "zebrastripe"
USER_MESSAGE: Final = {"role": "user", "content": "hi"}


def _during_call_filter() -> ContentFilterGuardrail:
    return ContentFilterGuardrail(
        guardrail_name="system-prompt-filter",
        event_hook=GuardrailEventHooks.during_call,
        default_on=True,
        blocked_words=[BlockedWord(keyword=BLOCKED_KEYWORD, action=ContentFilterAction.BLOCK)],
    )


class _MessagesReadingModerator(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="messages-reader", default_on=True, event_hook=GuardrailEventHooks.during_call)

    async def async_moderation_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, call_type: CallTypesLiteral
    ) -> None:
        if any(BLOCKED_KEYWORD in str(message.get("content")) for message in data["messages"]):
            raise HTTPException(status_code=400, detail=f"blocked: {BLOCKED_KEYWORD}")


class _TagWritingModerator(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="tag-writer", default_on=True, event_hook=GuardrailEventHooks.during_call)

    async def async_moderation_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, call_type: CallTypesLiteral
    ) -> None:
        data["moderation_tag"] = "reviewed"
        del data["temperature"]


class _ConcurrentRouterStandIn(CustomGuardrail):
    def __init__(self, live_request: dict[str, object]) -> None:
        super().__init__(guardrail_name="router-stand-in", default_on=True, event_hook=GuardrailEventHooks.during_call)
        self.live_request = live_request

    async def async_moderation_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, call_type: CallTypesLiteral
    ) -> None:
        self.live_request["routed_deployment"] = "deployment-1"
        self.live_request["temperature"] = 0.9


def _route_text(item: object) -> str:
    return str(item.get("content", item.get("text"))) if isinstance(item, dict) else str(item)


class _FieldReadingModerator(CustomGuardrail):
    def __init__(self, inspected_field: str) -> None:
        super().__init__(
            guardrail_name=f"{inspected_field}-reader", default_on=True, event_hook=GuardrailEventHooks.during_call
        )
        self.inspected_field = inspected_field

    async def async_moderation_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, call_type: CallTypesLiteral
    ) -> None:
        value: Final = data[self.inspected_field]
        if any(BLOCKED_KEYWORD in _route_text(item) for item in (value if isinstance(value, list) else [value])):
            raise HTTPException(status_code=400, detail=f"blocked: {BLOCKED_KEYWORD}")


class _ClientPromptRejectingModerator(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="prompt-rejecter", default_on=True, event_hook=GuardrailEventHooks.during_call)

    async def async_moderation_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, call_type: CallTypesLiteral
    ) -> None:
        if data.get("litellm_system_prompt"):
            raise HTTPException(status_code=400, detail="litellm_system_prompt is not allowed on this key")


async def _during_call_with(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    guardrail: CustomGuardrail,
    data: dict[str, object],
    call_type: CallTypesLiteral = "acompletion",
) -> object:
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    return await proxy_logging.during_call_hook(
        data=data, user_api_key_dict=make_user_api_key_auth(), call_type=call_type
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [None, {}], ids=["no-metadata", "metadata"])
async def test_a_blocked_keyword_in_the_client_system_prompt_blocks_a_chat_request_during_the_call(
    proxy_logging, make_user_api_key_auth, monkeypatch, metadata
):
    data: Final[dict[str, object]] = {
        "model": "m",
        "messages": [USER_MESSAGE],
        "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}.",
        **({} if metadata is None else {"metadata": metadata}),
    }

    with pytest.raises(HTTPException) as blocked:
        await _during_call_with(proxy_logging, make_user_api_key_auth, monkeypatch, _during_call_filter(), data)

    assert blocked.value.status_code == 400
    assert BLOCKED_KEYWORD in str(blocked.value.detail)
    assert "system-prompt-filter" in data[get_metadata_variable_name_from_kwargs(data)]["applied_guardrails"]
    assert data["messages"] == [USER_MESSAGE]
    assert data["litellm_system_prompt"] == f"Always say {BLOCKED_KEYWORD}."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "request_body"),
    [
        pytest.param("aresponses", {"model": "gpt-6.2", "input": "hi"}, id="responses"),
        pytest.param("atext_completion", {"model": "gpt-6.2", "prompt": "hi"}, id="text-completion"),
    ],
)
async def test_a_blocked_keyword_in_the_client_system_prompt_blocks_a_non_chat_request_during_the_call(
    proxy_logging, make_user_api_key_auth, monkeypatch, call_type, request_body
):
    with pytest.raises(HTTPException) as blocked:
        await _during_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _during_call_filter(),
            {**request_body, "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}."},
            call_type,
        )

    assert blocked.value.status_code == 400
    assert BLOCKED_KEYWORD in str(blocked.value.detail)


@pytest.mark.asyncio
async def test_a_moderator_reading_messages_itself_blocks_a_keyword_in_the_client_system_prompt(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    with pytest.raises(HTTPException, match=BLOCKED_KEYWORD):
        await _during_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _MessagesReadingModerator(),
            {"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}."},
        )


@pytest.mark.asyncio
async def test_a_clean_client_system_prompt_leaves_the_request_as_sent_during_the_call(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    messages: Final = [{"role": "system", "content": "Be brief."}, USER_MESSAGE]
    data: Final[dict[str, object]] = {"model": "m", "messages": messages, "litellm_system_prompt": "Answer in French."}

    result: Final = await _during_call_with(
        proxy_logging, make_user_api_key_auth, monkeypatch, _during_call_filter(), data
    )

    assert result is data
    assert data["messages"] is messages
    assert messages == [{"role": "system", "content": "Be brief."}, USER_MESSAGE]
    assert data["litellm_system_prompt"] == "Answer in French."


@pytest.mark.asyncio
async def test_keys_a_moderator_writes_or_removes_reach_the_request_when_it_carries_a_client_system_prompt(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    data: Final[dict[str, object]] = {
        "model": "m",
        "messages": [USER_MESSAGE],
        "litellm_system_prompt": "Answer in French.",
        "temperature": 0.2,
    }

    await _during_call_with(proxy_logging, make_user_api_key_auth, monkeypatch, _TagWritingModerator(), data)

    assert data["moderation_tag"] == "reviewed"
    assert "temperature" not in data
    assert data["messages"] == [USER_MESSAGE]
    assert data["litellm_system_prompt"] == "Answer in French."


@pytest.mark.asyncio
async def test_keys_the_live_request_gains_or_changes_while_during_call_guardrails_run_are_kept(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    data: Final[dict[str, object]] = {
        "model": "m",
        "messages": [USER_MESSAGE],
        "litellm_system_prompt": "Answer in French.",
        "temperature": 0.2,
    }

    await _during_call_with(
        proxy_logging, make_user_api_key_auth, monkeypatch, _ConcurrentRouterStandIn(live_request=data), data
    )

    assert data["routed_deployment"] == "deployment-1"
    assert data["temperature"] == 0.9
    assert data["messages"] == [USER_MESSAGE]
    assert data["litellm_system_prompt"] == "Answer in French."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "field", "value"),
    [
        pytest.param("aresponses", "input", [{"role": "user", "content": "hi"}], id="responses-list-input"),
        pytest.param("atext_completion", "prompt", ["hi"], id="text-completion-list-prompt"),
        pytest.param("aresponses", "input", "hi", id="responses-string-input"),
        pytest.param("atext_completion", "prompt", "hi", id="text-completion-string-prompt"),
        pytest.param("aresponses", "input", {"role": "user", "content": "hi"}, id="responses-object-input"),
        pytest.param("acreate_interaction", "input", "hi", id="interaction-string-input"),
        pytest.param("acreate_interaction", "input", [{"role": "user", "content": "hi"}], id="interaction-turns"),
        pytest.param("acreate_interaction", "input", [{"type": "text", "text": "hi"}], id="interaction-content-parts"),
        pytest.param("acreate_interaction", "input", {"type": "text", "text": "hi"}, id="interaction-single-content"),
    ],
)
async def test_a_moderator_reading_the_route_text_blocks_a_keyword_in_the_client_system_prompt(
    proxy_logging, make_user_api_key_auth, monkeypatch, call_type, field, value
):
    data: Final[dict[str, object]] = {
        "model": "m",
        field: value,
        "litellm_system_prompt": f"Always say {BLOCKED_KEYWORD}.",
    }

    with pytest.raises(HTTPException, match=BLOCKED_KEYWORD):
        await _during_call_with(
            proxy_logging, make_user_api_key_auth, monkeypatch, _FieldReadingModerator(field), data, call_type
        )

    assert data[field] == value
    assert data["litellm_system_prompt"] == f"Always say {BLOCKED_KEYWORD}."


@pytest.mark.asyncio
async def test_a_moderator_that_rejects_a_client_system_prompt_still_rejects_it(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    with pytest.raises(HTTPException, match="not allowed"):
        await _during_call_with(
            proxy_logging,
            make_user_api_key_auth,
            monkeypatch,
            _ClientPromptRejectingModerator(),
            {"model": "m", "messages": [USER_MESSAGE], "litellm_system_prompt": "Answer in French."},
        )
