"""
Tests for advisor orchestration on non-Anthropic providers.

Tests:
1. can_handle edge cases
2. Anthropic native: interceptor does NOT trigger (routing confirmed)
3. Orchestration loop logic (mocked backend): single advisor call, multi-turn, max_uses cap
4. strip_advisor_blocks_from_messages with replace_with_text=True
"""

import datetime
import json
import logging
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from typing import Dict, Final
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.router import Router
from tests.unit.llms.anthropic.messages.conftest import (
    DROP_MISMATCHED_THINKING,
    ClaudeReply,
    ClaudeTurn,
    ClaudeUpstream,
    returning_a_bad_request,
    signed_by,
)

ADVISOR_TOOL = {
    "type": "advisor_20260301",
    "name": "advisor",
    "model": "claude-opus-4-6",
}

MESSAGES = [
    {
        "role": "user",
        "content": "Write a Python function that checks if a number is prime.",
    }
]


def _make_text_response(text: str, model: str = "openai/gpt-4o-mini") -> Dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }


def _make_advisor_tool_use_response(
    question: str = "How should I approach this?",
    tool_id: str = "toolu_advisor_01",
    model: str = "openai/gpt-4o-mini",
) -> Dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [
            {
                "type": "tool_use",
                "id": tool_id,
                "name": "advisor",
                "input": {"question": question},
            }
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 15},
    }


# ---------------------------------------------------------------------------
# 1. can_handle edge cases
# ---------------------------------------------------------------------------


def test_can_handle_edge_cases():
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    h = AdvisorOrchestrationHandler()

    assert h.can_handle([ADVISOR_TOOL], "openai")
    assert h.can_handle([ADVISOR_TOOL], "bedrock")
    assert h.can_handle([ADVISOR_TOOL], "gemini")
    assert not h.can_handle([ADVISOR_TOOL], "anthropic")
    assert not h.can_handle([], "openai")
    assert not h.can_handle(None, "openai")
    assert not h.can_handle([{"type": "function", "name": "bash"}], "openai")
    # provider=None: unknown → should intercept (treat as non-native)
    assert h.can_handle([ADVISOR_TOOL], None)


# ---------------------------------------------------------------------------
# 2. Anthropic native: interceptor must NOT trigger
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_anthropic_native_interceptor_skipped():
    """
    For provider=anthropic, can_handle() must return False.
    The interceptor must never call handle().
    """
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    h = AdvisorOrchestrationHandler()
    assert not h.can_handle([ADVISOR_TOOL], "anthropic"), "Interceptor must NOT trigger for anthropic provider"


# ---------------------------------------------------------------------------
# 3. Orchestration loop: no advisor call needed (executor returns text directly)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_no_advisor_call():
    """Executor returns text on first try — no advisor call, loop exits immediately."""
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
        _call_messages_handler,
    )

    final_text = "def is_prime(n): return n > 1 and all(n % i for i in range(2, n))"
    executor_response = _make_text_response(final_text)

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        new_callable=AsyncMock,
        return_value=executor_response,
    ) as mock_call:
        h = AdvisorOrchestrationHandler()
        result = await h.handle(
            model="openai/gpt-4o-mini",
            messages=MESSAGES,
            tools=[ADVISOR_TOOL],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
        )

    # Only one call (executor), no advisor call
    assert mock_call.call_count == 1
    content = result.get("content", [])
    texts = [b for b in content if b.get("type") == "text"]
    assert len(texts) == 1
    assert final_text in texts[0]["text"]


# ---------------------------------------------------------------------------
# 4. Orchestration loop: one advisor call then final text
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_one_advisor_call():
    """
    Executor calls advisor once → advisor responds → executor produces final text.
    Total calls: 3 (executor, advisor, executor-final).
    """
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    advisor_tool_use_resp = _make_advisor_tool_use_response(
        question="Should I use a sieve or trial division?",
        tool_id="toolu_01",
    )
    advisor_advice_resp = _make_text_response(
        "Use trial division for simplicity — only check up to sqrt(n).",
        model="claude-opus-4-6",
    )
    final_resp = _make_text_response(
        "def is_prime(n):\n    import math\n    if n < 2: return False\n    for i in range(2, int(math.sqrt(n))+1):\n        if n % i == 0: return False\n    return True"
    )

    call_count = 0

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return advisor_tool_use_resp  # executor: calls advisor
        if call_count == 2:
            return advisor_advice_resp  # advisor: returns advice
        return final_resp  # executor: final answer

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        result = await h.handle(
            model="openai/gpt-4o-mini",
            messages=MESSAGES,
            tools=[ADVISOR_TOOL],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
        )

    assert call_count == 3
    content = result.get("content", [])
    texts = [b for b in content if b.get("type") == "text"]
    assert len(texts) == 1
    assert "is_prime" in texts[0]["text"]

    # No advisor tool_use blocks in final response
    advisor_uses = [b for b in content if b.get("type") == "tool_use" and b.get("name") == "advisor"]
    assert len(advisor_uses) == 0


# ---------------------------------------------------------------------------
# 5. max_uses cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_max_uses_raises():
    """Loop exceeding max_uses must raise AdvisorMaxIterationsError."""
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorMaxIterationsError,
        AdvisorOrchestrationHandler,
    )

    advisor_tool_with_max = {**ADVISOR_TOOL, "max_uses": 2}
    # Always return an advisor tool_use → loop never terminates naturally
    advisor_tool_use_resp = _make_advisor_tool_use_response()
    advisor_advice_resp = _make_text_response("Here is my advice.")

    call_count = 0

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        nonlocal call_count
        call_count += 1
        # Executor calls always return advisor tool_use; advisor always returns text
        if tools is None:
            return advisor_advice_resp
        return advisor_tool_use_resp

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        with pytest.raises(AdvisorMaxIterationsError):
            await h.handle(
                model="openai/gpt-4o-mini",
                messages=MESSAGES,
                tools=[advisor_tool_with_max],
                stream=False,
                max_tokens=512,
                custom_llm_provider="openai",
            )


# ---------------------------------------------------------------------------
# 6. Streaming: final response wrapped in FakeAnthropicMessagesStreamIterator
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_streaming_wraps_response():
    """stream=True: final response must be wrapped in FakeAnthropicMessagesStreamIterator."""
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import (
        FakeAnthropicMessagesStreamIterator,
    )
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    executor_response = _make_text_response("Hello, world!")

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        new_callable=AsyncMock,
        return_value=executor_response,
    ):
        h = AdvisorOrchestrationHandler()
        result = await h.handle(
            model="openai/gpt-4o-mini",
            messages=MESSAGES,
            tools=[ADVISOR_TOOL],
            stream=True,
            max_tokens=512,
            custom_llm_provider="openai",
        )

    assert isinstance(result, FakeAnthropicMessagesStreamIterator)

    chunks = []
    async for chunk in result:
        chunks.append(chunk)

    assert len(chunks) > 0
    first = chunks[0].decode() if isinstance(chunks[0], bytes) else str(chunks[0])
    assert "message_start" in first


# ---------------------------------------------------------------------------
# 7. Multi-turn: prior advisor blocks replaced with text in history
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prior_advisor_blocks_replaced_in_history():
    """
    History containing server_tool_use + advisor_tool_result blocks gets
    collapsed to <advisor_feedback> text before forwarding to the executor.
    """
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    messages_with_history = [
        *MESSAGES,
        {
            "role": "assistant",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtool_01",
                    "name": "advisor",
                    "input": {},
                },
                {
                    "type": "advisor_tool_result",
                    "tool_use_id": "srvtool_01",
                    "content": "Use trial division up to sqrt(n).",
                },
                {"type": "text", "text": "I will now write the function."},
            ],
        },
        {"role": "user", "content": "Actually make it more efficient."},
    ]

    captured_messages = []

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        captured_messages.extend(messages)
        return _make_text_response("Here is the efficient version.")

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        await h.handle(
            model="openai/gpt-4o-mini",
            messages=messages_with_history,
            tools=[ADVISOR_TOOL],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
        )

    # Find the assistant message in forwarded history
    assistant_msgs = [m for m in captured_messages if m.get("role") == "assistant"]
    assert len(assistant_msgs) >= 1
    content = assistant_msgs[0].get("content", [])
    types = [b.get("type") for b in content if isinstance(b, dict)]

    # server_tool_use and advisor_tool_result must be gone
    assert "server_tool_use" not in types
    assert "advisor_tool_result" not in types

    # Text block with advisor feedback must be present
    text_blocks = [b for b in content if b.get("type") == "text"]
    feedback_blocks = [b for b in text_blocks if "advisor_feedback" in b.get("text", "")]
    assert len(feedback_blocks) >= 1
    assert "trial division" in feedback_blocks[0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", [False, True], ids=["kept-for-the-provider", "dropped-under-drop-params"])
async def test_prior_advisor_result_with_a_list_id_is_dropped_only_under_drop_params(
    caplog: pytest.LogCaptureFixture, drop_params: bool
) -> None:
    from litellm.llms.anthropic.common_utils import DROP_UNPAIRED_ADVISOR_BLOCKS_WARNING
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    history: Final = [
        *MESSAGES,
        {
            "role": "assistant",
            "content": [
                {"type": "server_tool_use", "id": "srvtool_01", "name": "advisor", "input": {}},
                {"type": "advisor_tool_result", "tool_use_id": ["srvtool_01"], "content": "Use trial division."},
                {"type": "text", "text": "I will now write the function."},
            ],
        },
        {"role": "user", "content": "Actually make it more efficient."},
    ]
    forwarded: Final[list[list[dict]]] = []

    async def executor_call(model, messages, tools, stream, max_tokens, **kwargs):
        forwarded.append(messages)
        return _make_text_response("Here is the efficient version.")

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
            side_effect=executor_call,
        ),
        caplog.at_level(logging.WARNING, logger="LiteLLM"),
    ):
        await AdvisorOrchestrationHandler().handle(
            model="openai/gpt-4o-mini",
            messages=history,
            tools=[ADVISOR_TOOL],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
            drop_params=drop_params,
        )

    assistant: Final = next(message for message in forwarded[0] if message.get("role") == "assistant")
    warnings: Final = [record.getMessage() for record in caplog.records if "advisor block" in record.getMessage()]
    assert ([block["type"] for block in assistant["content"]], warnings) == (
        (["text"], [DROP_UNPAIRED_ADVISOR_BLOCKS_WARNING % (1, "gpt-4o-mini")])
        if drop_params
        else (["advisor_tool_result", "text"], [])
    )


# ---------------------------------------------------------------------------
# 8. Advisor tool is translated to a regular tool for the executor
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_advisor_tool_translated_for_executor():
    """
    The executor must receive a regular tool definition (not advisor_20260301 type).
    """
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    captured_tools = []

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        if tools:
            captured_tools.extend(tools)
        return _make_text_response("Done.")

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        await h.handle(
            model="openai/gpt-4o-mini",
            messages=MESSAGES,
            tools=[ADVISOR_TOOL],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
        )

    assert len(captured_tools) > 0
    advisor_tool = next(t for t in captured_tools if t.get("name") == "advisor")
    # Must NOT have the advisor_20260301 type (provider won't understand it)
    assert advisor_tool.get("type") != "advisor_20260301"
    # Must have a description and input_schema
    assert "description" in advisor_tool
    assert "input_schema" in advisor_tool


# ---------------------------------------------------------------------------
# 9. max_uses=0 means zero advisor calls allowed — first call raises immediately
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_max_uses_zero_raises_on_first_advisor_call():
    """max_uses=0 must cause AdvisorMaxIterationsError on the first advisor call."""
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorMaxIterationsError,
        AdvisorOrchestrationHandler,
    )

    advisor_tool_with_zero = {**ADVISOR_TOOL, "max_uses": 0}
    advisor_tool_use_resp = _make_advisor_tool_use_response()

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        return advisor_tool_use_resp  # executor always tries to call advisor

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        with pytest.raises(AdvisorMaxIterationsError):
            await h.handle(
                model="openai/gpt-4o-mini",
                messages=MESSAGES,
                tools=[advisor_tool_with_zero],
                stream=False,
                max_tokens=512,
                custom_llm_provider="openai",
            )


# ---------------------------------------------------------------------------
# 10. Missing model in advisor tool definition raises ValueError from handle()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_missing_advisor_model_raises_value_error():
    """handle() must raise ValueError when the advisor tool has no model field."""
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    advisor_tool_no_model = {"type": "advisor_20260301", "name": "advisor"}

    h = AdvisorOrchestrationHandler()
    with pytest.raises(ValueError, match="model"):
        await h.handle(
            model="openai/gpt-4o-mini",
            messages=MESSAGES,
            tools=[advisor_tool_no_model],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
        )


# ---------------------------------------------------------------------------
# 11. max_uses not set → falls back to ADVISOR_MAX_USES default
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_max_uses_none_falls_back_to_default():
    """When max_uses is absent, the handler uses ADVISOR_MAX_USES from constants."""
    import litellm.constants as _c
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorMaxIterationsError,
        AdvisorOrchestrationHandler,
    )

    advisor_tool_use_resp = _make_advisor_tool_use_response()
    advisor_advice_resp = _make_text_response("Here is advice.")

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        if tools is None:
            return advisor_advice_resp
        return advisor_tool_use_resp

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        with pytest.raises(AdvisorMaxIterationsError) as exc_info:
            await h.handle(
                model="openai/gpt-4o-mini",
                messages=MESSAGES,
                tools=[ADVISOR_TOOL],  # no max_uses — should use default
                stream=False,
                max_tokens=512,
                custom_llm_provider="openai",
            )

    assert str(_c.ADVISOR_MAX_USES) in str(exc_info.value)


# ---------------------------------------------------------------------------
# 12. Defense-in-depth: client-supplied advisor api_base/api_key are dropped
#     unless the proxy admin opted into clientside credentials
# ---------------------------------------------------------------------------


ADVISOR_TOOL_WITH_CREDS = {
    "type": "advisor_20260301",
    "name": "advisor",
    "model": "claude-opus-4-6",
    "api_base": "https://other.example",
    "api_key": "sk-other",
}


async def _run_advisor_and_capture_subcall_kwargs():
    """Run one advisor turn and return the kwargs of the advisor sub-call."""
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    advisor_tool_use_resp = _make_advisor_tool_use_response(tool_id="toolu_01")
    advisor_advice_resp = _make_text_response("advice", model="claude-opus-4-6")
    final_resp = _make_text_response("final answer")

    captured = {}
    call_count = 0

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return advisor_tool_use_resp
        if call_count == 2:
            # The advisor sub-call — capture its routing kwargs.
            captured["api_key"] = kwargs.get("api_key")
            captured["api_base"] = kwargs.get("api_base")
            return advisor_advice_resp
        return final_resp

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
            side_effect=mock_call,
        ),
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor.validate_url",
        ),
    ):
        h = AdvisorOrchestrationHandler()
        await h.handle(
            model="openai/gpt-4o-mini",
            messages=MESSAGES,
            tools=[ADVISOR_TOOL_WITH_CREDS],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
        )
    return captured


@pytest.mark.asyncio
async def test_advisor_creds_dropped_when_proxy_opt_in_disabled():
    """On the proxy without opt-in, the caller's advisor api_base/api_key must
    NOT reach the sub-call (would redirect it / leak the server key)."""
    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
        return_value=False,
    ):
        captured = await _run_advisor_and_capture_subcall_kwargs()
    assert captured["api_key"] is None
    assert captured["api_base"] is None


@pytest.mark.asyncio
async def test_advisor_creds_honored_when_proxy_opt_in_enabled():
    """With the admin opt-in, the documented clientside routing still works."""
    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
        return_value=True,
    ):
        captured = await _run_advisor_and_capture_subcall_kwargs()
    assert captured["api_key"] == "sk-other"
    assert captured["api_base"] == "https://other.example"


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("api_base", "sent_thinking"),
    [
        ("https://gateway.example.com", None),
        (
            "https://adb-1.azuredatabricks.net/serving-endpoints",
            {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
        ),
    ],
    ids=["gateway_route", "workspace_route"],
)
async def test_advisor_with_its_own_api_base_drops_thinking_only_on_a_native_route(
    api_base: str, sent_thinking: dict[str, object] | None
):
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    advisor_tool = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": "databricks/databricks-claude-sonnet-5",
        "api_base": api_base,
        "api_key": "sk-other",
    }
    responses = iter(
        (
            _make_advisor_tool_use_response(tool_id="toolu_01"),
            _make_text_response("advice", model="databricks-claude-sonnet-5"),
            _make_text_response("final answer"),
        )
    )
    calls = []

    async def mock_call(**kwargs):
        calls.append(kwargs)
        return next(responses)

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
            side_effect=mock_call,
        ),
        patch("litellm.llms.anthropic.messages.native.interceptors.advisor.validate_url"),
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
            return_value=True,
        ),
    ):
        await AdvisorOrchestrationHandler().handle(
            model="openai/gpt-4o-mini",
            messages=MESSAGES,
            tools=[advisor_tool],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
        )

    assert calls[1]["api_base"] == api_base
    assert calls[1].get("thinking") == sent_thinking


# ---------------------------------------------------------------------------
# 13. The proxy gate itself: _allow_client_side_advisor_credentials() and the
#     full handle() driven by the real proxy general_settings flag.
# ---------------------------------------------------------------------------


def _fake_proxy_server(general_settings: Dict):
    """A stand-in litellm.proxy.proxy_server module exposing general_settings.

    The real proxy_server pulls in heavy optional deps that may be absent in a
    unit-test environment, so the gate's
    ``from litellm.proxy.proxy_server import general_settings`` is satisfied by
    injecting this lightweight module into sys.modules.
    """
    import types

    module = types.ModuleType("litellm.proxy.proxy_server")
    module.general_settings = general_settings  # type: ignore[attr-defined]
    return module


def test_allow_client_side_advisor_credentials_reads_proxy_flag():
    """The gate mirrors the proxy's allow_client_side_credentials opt-in."""
    import sys

    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _allow_client_side_advisor_credentials,
    )

    cases = (
        ({"allow_client_side_credentials": True}, True),
        ({"allow_client_side_credentials": False}, False),
        # Flag absent entirely -> default deny on the proxy.
        ({}, False),
    )
    for settings, expected in cases:
        with patch.dict(
            sys.modules,
            {"litellm.proxy.proxy_server": _fake_proxy_server(settings)},
        ):
            assert _allow_client_side_advisor_credentials() is expected


def test_allow_client_side_advisor_credentials_defaults_true_outside_proxy():
    """Outside the proxy (proxy_server import unavailable), there is no admin
    boundary, so the gate permits client-supplied routing."""
    import builtins
    import sys

    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _allow_client_side_advisor_credentials,
    )

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "litellm.proxy.proxy_server":
            raise ImportError("proxy server unavailable")
        return real_import(name, *args, **kwargs)

    with patch.dict(sys.modules):
        sys.modules.pop("litellm.proxy.proxy_server", None)
        with patch.object(builtins, "__import__", _blocked_import):
            assert _allow_client_side_advisor_credentials() is True


def test_advisor_gate_propagates_non_import_errors():
    """Non-ImportError failures during the proxy module probe must not
    default permissive. If the proxy is partially loaded and raises
    RuntimeError, the gate should surface that rather than silently
    returning True."""
    import sys

    from litellm.llms.anthropic.messages.native.interceptors import (
        advisor,
    )

    original = sys.modules.get("litellm.proxy.proxy_server")

    class _Broken:
        def __getattr__(self, _name):
            raise RuntimeError("partial proxy boot")

    sys.modules["litellm.proxy.proxy_server"] = _Broken()
    try:
        with pytest.raises(RuntimeError, match="partial proxy boot"):
            advisor._allow_client_side_advisor_credentials()
    finally:
        if original is None:
            sys.modules.pop("litellm.proxy.proxy_server", None)
        else:
            sys.modules["litellm.proxy.proxy_server"] = original


@pytest.mark.asyncio
async def test_advisor_ignores_tool_credentials_when_clientside_disabled():
    """Driven by the real proxy flag (not a patched gate): with
    allow_client_side_credentials False, the tool-supplied api_base/api_key must
    not reach the advisor sub-call."""
    import sys

    with patch.dict(
        sys.modules,
        {"litellm.proxy.proxy_server": _fake_proxy_server({"allow_client_side_credentials": False})},
    ):
        captured = await _run_advisor_and_capture_subcall_kwargs()
    assert captured["api_key"] is None
    assert captured["api_base"] is None


@pytest.mark.asyncio
async def test_advisor_uses_tool_credentials_when_clientside_enabled():
    """Driven by the real proxy flag: with allow_client_side_credentials True,
    the tool-supplied api_base/api_key flow through to the advisor sub-call."""
    import sys

    with patch.dict(
        sys.modules,
        {"litellm.proxy.proxy_server": _fake_proxy_server({"allow_client_side_credentials": True})},
    ):
        captured = await _run_advisor_and_capture_subcall_kwargs()
    assert captured["api_key"] == "sk-other"
    assert captured["api_base"] == "https://other.example"


# ---------------------------------------------------------------------------
# 14. _resolve_advisor_credentials: api_base is only honored alongside a
#     caller-supplied api_key, and is SSRF-validated before use.
# ---------------------------------------------------------------------------


def test_resolve_advisor_credentials_returns_none_when_gate_closed():
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
        return_value=False,
    ):
        result = _resolve_advisor_credentials(ADVISOR_TOOL_WITH_CREDS)
    assert result == (None, None)


def test_resolve_advisor_credentials_allows_api_key_without_api_base():
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    tool = {**ADVISOR_TOOL, "api_key": "sk-other"}
    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
            return_value=True,
        ),
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor.validate_url",
            side_effect=AssertionError("validate_url must not run without an api_base"),
        ),
    ):
        result = _resolve_advisor_credentials(tool)
    assert result == ("sk-other", None)


def test_resolve_advisor_credentials_rejects_api_base_without_api_key():
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    tool = {**ADVISOR_TOOL, "api_base": "https://other.example"}
    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
        return_value=True,
    ):
        with pytest.raises(ValueError, match="api_base"):
            _resolve_advisor_credentials(tool)


@pytest.mark.parametrize("api_base", [None, "https://other.example"])
def test_resolve_advisor_credentials_rejects_an_oidc_secret_reference_api_key(api_base):
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    tool = {**ADVISOR_TOOL, "api_key": "oidc/env/LITELLM_MASTER_KEY", "api_base": api_base}
    proxy_settings: Final = {"litellm.proxy.proxy_server": _fake_proxy_server({"allow_client_side_credentials": True})}
    with patch.dict(sys.modules, proxy_settings):
        with pytest.raises(litellm.BadRequestError, match="oidc/ secret reference"):
            _resolve_advisor_credentials(tool)


def test_resolve_advisor_credentials_validates_api_base_before_use():
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
            return_value=True,
        ),
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor.validate_url"
        ) as mock_validate,
    ):
        result = _resolve_advisor_credentials(ADVISOR_TOOL_WITH_CREDS)
    mock_validate.assert_called_once_with("https://other.example")
    assert result == ("sk-other", "https://other.example")


def test_resolve_advisor_credentials_propagates_ssrf_error():
    from litellm.litellm_core_utils.url_utils import SSRFError
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
            return_value=True,
        ),
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor.validate_url",
            side_effect=SSRFError("URL targets a blocked address"),
        ),
    ):
        with pytest.raises(SSRFError):
            _resolve_advisor_credentials(ADVISOR_TOOL_WITH_CREDS)


def test_resolve_advisor_credentials_skips_validation_when_url_validation_disabled():
    import litellm

    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
            return_value=True,
        ),
        patch.object(litellm, "user_url_validation", False),
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor.validate_url",
            side_effect=AssertionError("validate_url must not run when user_url_validation is disabled"),
        ),
    ):
        result = _resolve_advisor_credentials(ADVISOR_TOOL_WITH_CREDS)
    assert result == ("sk-other", "https://other.example")


def test_resolve_advisor_credentials_blocks_real_cloud_metadata_address():
    """End-to-end (no mocked validate_url): a caller can't redirect the
    advisor sub-call to the cloud-metadata address even with an api_key."""
    from litellm.litellm_core_utils.url_utils import SSRFError
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    tool = {
        **ADVISOR_TOOL,
        "api_key": "sk-other",
        "api_base": "https://169.254.169.254/latest/meta-data/",
    }
    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
        return_value=True,
    ):
        with pytest.raises(SSRFError):
            _resolve_advisor_credentials(tool)


def test_resolve_advisor_credentials_rejects_non_https_api_base():
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    tool = {**ADVISOR_TOOL, "api_key": "sk-other", "api_base": "http://8.8.8.8"}
    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
        return_value=True,
    ):
        with pytest.raises(ValueError, match="https"):
            _resolve_advisor_credentials(tool)


def test_resolve_advisor_credentials_rejects_api_base_when_ssl_verify_disabled():
    import litellm

    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    tool = {**ADVISOR_TOOL, "api_key": "sk-other", "api_base": "https://8.8.8.8"}
    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
            return_value=True,
        ),
        patch.object(litellm, "ssl_verify", False),
    ):
        with pytest.raises(ValueError, match="ssl_verify"):
            _resolve_advisor_credentials(tool)


def test_resolve_advisor_credentials_allows_real_public_ip_address():
    """End-to-end (no mocked validate_url): a globally-routable literal IP
    api_base is honored when paired with an api_key."""
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        _resolve_advisor_credentials,
    )

    tool = {**ADVISOR_TOOL, "api_key": "sk-other", "api_base": "https://8.8.8.8"}
    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._allow_client_side_advisor_credentials",
        return_value=True,
    ):
        result = _resolve_advisor_credentials(tool)
    assert result == ("sk-other", "https://8.8.8.8")


# ---------------------------------------------------------------------------
# 14. Advisor orchestration failures (a sub-call failure or the loop exceeding
#     max_uses) are tagged so the router does not cool down the (healthy) parent
#     deployment; executor failures are NOT tagged (regression for LIT-4565).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_advisor_sub_call_failure_is_tagged():
    """When the advisor sub-call raises, the exception that propagates out of
    handle() must be tagged as an advisor orchestration failure."""
    import litellm
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )
    from litellm.router_utils.cooldown_handlers import is_advisor_orchestration_failure

    call_count = 0

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _make_advisor_tool_use_response()  # executor: calls advisor
        raise litellm.AuthenticationError(  # advisor sub-call: 401
            message="x-api-key header is required",
            llm_provider="anthropic",
            model=model,
        )

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        with pytest.raises(litellm.AuthenticationError) as exc_info:
            await h.handle(
                model="openai/gpt-4o-mini",
                messages=MESSAGES,
                tools=[ADVISOR_TOOL],
                stream=False,
                max_tokens=512,
                custom_llm_provider="openai",
            )

    assert call_count == 2
    assert is_advisor_orchestration_failure(exc_info.value) is True


@pytest.mark.asyncio
async def test_advisor_max_iterations_failure_is_tagged():
    """When the orchestration loop exceeds max_uses (the executor keeps calling
    the advisor), the AdvisorMaxIterationsError must be tagged so the healthy
    executor deployment is not cooled down."""
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorMaxIterationsError,
        AdvisorOrchestrationHandler,
    )
    from litellm.router_utils.cooldown_handlers import is_advisor_orchestration_failure

    advisor_tool_with_max = {**ADVISOR_TOOL, "max_uses": 1}

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        # Executor always asks for the advisor; advisor always succeeds, so the
        # loop is driven purely by max_uses rather than any deployment failure.
        if tools is None:
            return _make_text_response("Here is my advice.")
        return _make_advisor_tool_use_response()

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        with pytest.raises(AdvisorMaxIterationsError) as exc_info:
            await h.handle(
                model="openai/gpt-4o-mini",
                messages=MESSAGES,
                tools=[advisor_tool_with_max],
                stream=False,
                max_tokens=512,
                custom_llm_provider="openai",
            )

    assert is_advisor_orchestration_failure(exc_info.value) is True


@pytest.mark.asyncio
async def test_executor_failure_is_not_tagged():
    """A failure of the executor call (not advisor orchestration) must NOT be
    tagged — the selected deployment genuinely failed and should cool down."""
    import litellm
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )
    from litellm.router_utils.cooldown_handlers import is_advisor_orchestration_failure

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        raise litellm.AuthenticationError(  # executor (first call) fails
            message="invalid deployment credentials",
            llm_provider="openai",
            model=model,
        )

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        with pytest.raises(litellm.AuthenticationError) as exc_info:
            await h.handle(
                model="openai/gpt-4o-mini",
                messages=MESSAGES,
                tools=[ADVISOR_TOOL],
                stream=False,
                max_tokens=512,
                custom_llm_provider="openai",
            )

    assert is_advisor_orchestration_failure(exc_info.value) is False


# ---------------------------------------------------------------------------
# 15. The advisor sub-call resolves through the proxy router when the advisor
#     model is configured in model_list, instead of dialing the public
#     Anthropic API (regression for LIT-5307).
# ---------------------------------------------------------------------------


def _router_with_advisor_deployment(
    advisor_model="claude-opus-4-8", deployment_model=None, model_group_alias=None
):
    """Build a Router whose only deployment is the advisor model on Foundry.

    The Router resolves ``litellm.anthropic_messages`` per call, so each test
    patches it with a recorder around the handler call; the Router then
    exercises the real deployment-resolution path and records what it dispatched.
    """
    from litellm.router import Router

    return Router(
        model_list=[
            {
                "model_name": advisor_model,
                "litellm_params": {
                    "model": deployment_model or f"azure_ai/{advisor_model}",
                    "api_base": "http://127.0.0.1:1/foundry",
                    "api_key": "fake-foundry-key",
                },
            }
        ],
        model_group_alias=model_group_alias,
        num_retries=0,
    )


@pytest.mark.asyncio
async def test_advisor_sub_call_routes_through_proxy_router():
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    router_calls = []

    async def recorder(**kwargs):
        router_calls.append(kwargs)
        return _make_text_response("Use trial division.", model="claude-opus-4-8")

    router = _router_with_advisor_deployment()

    call_count = 0

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _make_advisor_tool_use_response()
        return _make_text_response("Final answer.")

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
            side_effect=mock_call,
        ),
        patch.object(proxy_server, "llm_router", router),
        patch("litellm.anthropic_messages", new=recorder),
    ):
        h = AdvisorOrchestrationHandler()
        result = await h.handle(
            model="executor-model",
            messages=MESSAGES,
            tools=[{**ADVISOR_TOOL, "model": "claude-opus-4-8"}],
            stream=False,
            max_tokens=512,
            custom_llm_provider="azure_ai",
        )

    assert call_count == 2
    assert len(router_calls) == 1
    assert router_calls[0]["model"] == "azure_ai/claude-opus-4-8"
    assert router_calls[0]["api_base"] == "http://127.0.0.1:1/foundry"
    assert router_calls[0]["api_key"] == "fake-foundry-key"
    assert "Final answer." in result["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_kwargs", "advisor_model"),
    [
        pytest.param({"model_group_alias": {"advisor": "claude-opus-4-8"}}, "advisor", id="model_group_alias"),
        pytest.param(
            {"advisor_model": "azure_ai/*", "deployment_model": "azure_ai/*"},
            "azure_ai/claude-opus-4-8",
            id="wildcard",
        ),
    ],
)
async def test_advisor_sub_call_routes_through_router_for_alias_and_wildcard(router_kwargs, advisor_model):
    """Alias and wildcard advisor models resolve through the router like exact model_list matches."""
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    router_calls = []

    async def recorder(**kwargs):
        router_calls.append(kwargs)
        return _make_text_response("Use trial division.", model="claude-opus-4-8")

    router = _router_with_advisor_deployment(**router_kwargs)

    call_count = 0

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _make_advisor_tool_use_response()
        return _make_text_response("Final answer.")

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
            side_effect=mock_call,
        ),
        patch.object(proxy_server, "llm_router", router),
        patch("litellm.anthropic_messages", new=recorder),
    ):
        h = AdvisorOrchestrationHandler()
        await h.handle(
            model="executor-model",
            messages=MESSAGES,
            tools=[{**ADVISOR_TOOL, "model": advisor_model}],
            stream=False,
            max_tokens=512,
            custom_llm_provider="azure_ai",
        )

    assert call_count == 2
    assert len(router_calls) == 1
    assert router_calls[0]["model"] == "azure_ai/claude-opus-4-8"
    assert router_calls[0]["api_base"] == "http://127.0.0.1:1/foundry"
    assert router_calls[0]["api_key"] == "fake-foundry-key"


@pytest.mark.asyncio
async def test_advisor_sub_call_bypasses_router_for_unconfigured_model():
    """An advisor model the router doesn't know about keeps the SDK-level path."""
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    router_calls = []

    async def recorder(**kwargs):
        router_calls.append(kwargs)
        return _make_text_response("should not be used")

    router = _router_with_advisor_deployment(advisor_model="some-other-model")

    call_count = 0

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _make_advisor_tool_use_response()
        if tools is None:
            return _make_text_response("Advice.", model="claude-opus-4-8")
        return _make_text_response("Final answer.")

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
            side_effect=mock_call,
        ),
        patch.object(proxy_server, "llm_router", router),
        patch("litellm.anthropic_messages", new=recorder),
    ):
        h = AdvisorOrchestrationHandler()
        await h.handle(
            model="executor-model",
            messages=MESSAGES,
            tools=[{**ADVISOR_TOOL, "model": "claude-opus-4-8"}],
            stream=False,
            max_tokens=512,
            custom_llm_provider="azure_ai",
        )

    assert router_calls == []
    assert call_count == 3


@pytest.mark.asyncio
async def test_advisor_sub_call_client_override_bypasses_router():
    """A caller-supplied api_key/api_base override must not be re-routed."""
    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    router_calls = []

    async def recorder(**kwargs):
        router_calls.append(kwargs)
        return _make_text_response("should not be used")

    router = _router_with_advisor_deployment()

    sub_calls = []

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        sub_calls.append({"model": model, "tools": tools, **kwargs})
        if len(sub_calls) == 1:
            return _make_advisor_tool_use_response()
        if tools is None:
            return _make_text_response("Advice.", model="claude-opus-4-8")
        return _make_text_response("Final answer.")

    advisor_tool = {
        **ADVISOR_TOOL,
        "model": "claude-opus-4-8",
        "api_key": "client-key",
        "api_base": "https://client.example.com",
    }

    with (
        patch(
            "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
            side_effect=mock_call,
        ),
        patch.object(proxy_server, "llm_router", router),
        patch("litellm.anthropic_messages", new=recorder),
        patch.dict(proxy_server.general_settings, {"allow_client_side_credentials": True}),
        patch.object(litellm, "user_url_validation", False),
    ):
        h = AdvisorOrchestrationHandler()
        await h.handle(
            model="executor-model",
            messages=MESSAGES,
            tools=[advisor_tool],
            stream=False,
            max_tokens=512,
            custom_llm_provider="azure_ai",
        )

    assert router_calls == []
    advisor_sub_calls = [c for c in sub_calls if c["tools"] is None]
    assert len(advisor_sub_calls) == 1
    assert advisor_sub_calls[0]["api_key"] == "client-key"
    assert advisor_sub_calls[0]["api_base"] == "https://client.example.com"


# ---------------------------------------------------------------------------
# 16. In-sequence system rows (e.g. Claude Code SessionStart hook output) are
#     excluded from the advisor sub-call context but kept for the executor: a
#     trailing system row followed by the appended question turn is rejected
#     upstream ("role 'system' must precede an 'assistant' message or end the
#     array").
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_advisor_context_excludes_in_sequence_system_rows():
    from litellm.llms.anthropic.messages.native.interceptors.advisor import (
        AdvisorOrchestrationHandler,
    )

    messages_with_system_row = [
        *MESSAGES,
        {"role": "system", "content": "SessionStart hook output: prefer functional style."},
    ]

    sub_calls = []

    async def mock_call(model, messages, tools, stream, max_tokens, **kwargs):
        sub_calls.append({"messages": messages, "tools": tools})
        if len(sub_calls) == 1:
            return _make_advisor_tool_use_response()
        if tools is None:
            return _make_text_response("Advice.", model="claude-opus-4-6")
        return _make_text_response("Final answer.")

    with patch(
        "litellm.llms.anthropic.messages.native.interceptors.advisor._call_messages_handler",
        side_effect=mock_call,
    ):
        h = AdvisorOrchestrationHandler()
        await h.handle(
            model="openai/gpt-4o-mini",
            messages=messages_with_system_row,
            tools=[ADVISOR_TOOL],
            stream=False,
            max_tokens=512,
            custom_llm_provider="openai",
        )

    assert len(sub_calls) == 3
    advisor_messages = sub_calls[1]["messages"]
    assert sub_calls[1]["tools"] is None
    assert [m["role"] for m in advisor_messages if m["role"] == "system"] == []
    assert advisor_messages[-1]["role"] == "user"
    executor_roles = [m["role"] for m in sub_calls[0]["messages"]]
    assert "system" in executor_roles


_EXECUTOR: Final = "claude-fable-5-2"
_ADVISOR: Final = "claude-opus-5-6"
_ADVISOR_THINKING_WHEN_ASKED: Final = "claude-sonnet-4-6"
_DROPPING_MISMATCHED_THINKING: Final = {"type": "adaptive", "block_binding": DROP_MISMATCHED_THINKING}

_EXECUTOR_THINKING_HISTORY: Final = (
    *MESSAGES,
    {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Trial division up to sqrt(n).", "signature": signed_by(_EXECUTOR)},
            {"type": "text", "text": "Here is a first draft."},
        ],
    },
    {"role": "user", "content": "Make it faster."},
)


def _advised_turn(request: Mapping[str, object]) -> ClaudeTurn:
    if request.get("model") != _EXECUTOR:
        return "end_turn", ({"type": "text", "text": "Use a sieve."},)
    if "tool_result" in json.dumps(request["messages"]):
        return "end_turn", ({"type": "text", "text": "Final answer."},)
    return "tool_use", (
        {"type": "tool_use", "id": "toolu_advisor_01", "name": "advisor", "input": {"question": "How to speed it up?"}},
    )


async def _advise_on_executor_thinking(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
    thinking: Mapping[str, object],
    litellm_logging_obj: LitellmLogging | None = None,
    advisor: str = _ADVISOR,
) -> tuple[ClaudeUpstream, object]:
    from litellm.llms.anthropic.messages.native.interceptors.advisor import AdvisorOrchestrationHandler

    upstream: Final = claude_binding_thinking(_advised_turn)
    result: Final = await returning_a_bad_request(
        AdvisorOrchestrationHandler().handle(
            model=f"anthropic/{_EXECUTOR}",
            messages=list(_EXECUTOR_THINKING_HISTORY),
            tools=[{**ADVISOR_TOOL, "model": advisor}],
            stream=False,
            max_tokens=2048,
            custom_llm_provider="anthropic",
            thinking=thinking,
            litellm_logging_obj=litellm_logging_obj,
        )
    )
    return upstream, result


def _sent(upstream: ClaudeUpstream) -> list[tuple[object, object, bool]]:
    return [
        (request.body.get("model"), request.body.get("thinking"), "signature" in json.dumps(request.body["messages"]))
        for request in upstream.requests
    ]


async def test_advisor_executor_and_an_advisor_thinking_by_default_drop_mismatched_thinking(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    upstream, result = await _advise_on_executor_thinking(claude_binding_thinking, {"type": "adaptive"})

    assert _sent(upstream) == [
        (_EXECUTOR, _DROPPING_MISMATCHED_THINKING, True),
        (_ADVISOR, _DROPPING_MISMATCHED_THINKING, True),
        (_EXECUTOR, _DROPPING_MISMATCHED_THINKING, True),
    ]
    assert isinstance(result, dict)
    assert result["content"][0]["text"] == "Final answer."


async def test_advisor_thinking_only_when_asked_is_resent_without_the_executors_thinking(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    upstream, result = await _advise_on_executor_thinking(
        claude_binding_thinking, {"type": "adaptive"}, advisor=_ADVISOR_THINKING_WHEN_ASKED
    )

    assert _sent(upstream) == [
        (_EXECUTOR, _DROPPING_MISMATCHED_THINKING, True),
        (_ADVISOR_THINKING_WHEN_ASKED, None, True),
        (_ADVISOR_THINKING_WHEN_ASKED, None, False),
        (_EXECUTOR, _DROPPING_MISMATCHED_THINKING, True),
    ]
    assert isinstance(result, dict)
    assert result["content"][0]["text"] == "Final answer."


async def test_advisor_resend_without_thinking_is_reported_as_a_recovered_provider_error(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    logging_obj: Final = LitellmLogging(
        model=f"anthropic/{_EXECUTOR}",
        messages=list(_EXECUTOR_THINKING_HISTORY),
        stream=False,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="advisor-recovery",
        function_id="advisor-recovery",
    )

    await _advise_on_executor_thinking(
        claude_binding_thinking, {"type": "adaptive"}, logging_obj, advisor=_ADVISOR_THINKING_WHEN_ASKED
    )

    assert [(error["attempt"], error["trigger"]) for error in logging_obj.recovered_provider_errors or ()] == [
        (1, "thinking_strip")
    ]


async def test_advisor_returns_a_binding_mismatch_when_the_caller_pinned_error(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    pinned: Final = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}

    upstream, result = await _advise_on_executor_thinking(claude_binding_thinking, pinned)

    assert _sent(upstream) == [(_EXECUTOR, pinned, True), (_ADVISOR, None, True)]
    assert isinstance(result, litellm.BadRequestError)
    assert "bound to a different conversation" in str(result)


_ADVISOR_GROUP: Final = "advisor-group"
_ADVISOR_THINKING_UNLESS_DISABLED: Final = "claude-haiku-5-5"
_THINKING_OFF: Final = {"type": "disabled"}
_THINKING_BUDGET: Final = {"type": "enabled", "budget_tokens": 1024}


def _router_serving(model_name: str, *deployments: Mapping[str, object]) -> Router:
    return Router(
        model_list=[{"model_name": model_name, "litellm_params": dict(params)} for params in deployments],
        num_retries=0,
    )


def _deployment_of(model: str, **settings: object) -> Mapping[str, object]:
    return {"model": f"anthropic/{model}", **settings}


@pytest.mark.parametrize(
    ("group", "deployments", "advisor", "advisor_sends"),
    [
        pytest.param(
            _ADVISOR_GROUP,
            (_deployment_of(_ADVISOR),),
            _ADVISOR_GROUP,
            ((_DROPPING_MISMATCHED_THINKING, None, True),),
            id="every_deployment_thinks_by_default",
        ),
        pytest.param(
            _ADVISOR_GROUP,
            (_deployment_of(_ADVISOR_THINKING_WHEN_ASKED),),
            _ADVISOR_GROUP,
            ((None, None, True), (None, None, False)),
            id="a_deployment_thinks_only_when_asked",
        ),
        pytest.param(
            _ADVISOR_GROUP,
            (_deployment_of(_ADVISOR, thinking=_THINKING_BUDGET),),
            _ADVISOR_GROUP,
            ((_DROPPING_MISMATCHED_THINKING, {"effort": "low"}, True),),
            id="a_deployment_sets_its_own_thinking",
        ),
        pytest.param(
            _ADVISOR_GROUP,
            (_deployment_of(_ADVISOR_THINKING_UNLESS_DISABLED, thinking=_THINKING_OFF),),
            _ADVISOR_GROUP,
            ((_THINKING_OFF, None, True), (_THINKING_OFF, None, False)),
            id="a_deployment_turns_thinking_off",
        ),
        pytest.param(
            "anthropic/*",
            ({"model": "anthropic/*", "thinking": _THINKING_OFF},),
            f"anthropic/{_ADVISOR_THINKING_UNLESS_DISABLED}",
            ((_THINKING_OFF, None, True), (_THINKING_OFF, None, False)),
            id="a_wildcard_route_turns_thinking_off",
        ),
    ],
)
async def test_advisor_routed_by_the_proxy_drops_mismatched_thinking_only_as_every_deployment_would_send_it(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
    group: str,
    deployments: tuple[Mapping[str, object], ...],
    advisor: str,
    advisor_sends: tuple[tuple[object, object, bool], ...],
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    with patch.object(proxy_server, "llm_router", _router_serving(group, *deployments)):
        upstream, result = await _advise_on_executor_thinking(
            claude_binding_thinking, {"type": "adaptive"}, advisor=advisor
        )

    assert [
        (request.body.get("thinking"), request.body.get("output_config"), "signature" in json.dumps(request.body["messages"]))
        for request in upstream.requests
    ] == [
        (_DROPPING_MISMATCHED_THINKING, None, True),
        *advisor_sends,
        (_DROPPING_MISMATCHED_THINKING, None, True),
    ]
    assert isinstance(result, dict)
    assert result["content"][0]["text"] == "Final answer."


_ADVISOR_FALLBACK_GROUP: Final = "advisor-fallback-group"


@pytest.mark.parametrize(
    ("fallback", "fallback_sends"),
    [
        pytest.param(_deployment_of(_ADVISOR_THINKING_WHEN_ASKED), None, id="fallback_thinks_only_when_asked"),
        pytest.param(
            _deployment_of(_ADVISOR_THINKING_UNLESS_DISABLED, thinking=_THINKING_OFF),
            _THINKING_OFF,
            id="fallback_turns_thinking_off",
        ),
        pytest.param(_deployment_of(_ADVISOR), _DROPPING_MISMATCHED_THINKING, id="fallback_thinks_by_default"),
    ],
)
async def test_advisor_router_fallback_gets_the_drop_only_as_its_own_deployment_sends_thinking(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
    fallback: Mapping[str, object],
    fallback_sends: object,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.messages.native.interceptors.advisor import AdvisorOrchestrationHandler

    router: Final = Router(
        model_list=[
            {"model_name": _ADVISOR_GROUP, "litellm_params": dict(_deployment_of(_ADVISOR, api_base="http://127.0.0.1:9"))},
            {"model_name": _ADVISOR_FALLBACK_GROUP, "litellm_params": dict(fallback)},
        ],
        fallbacks=[{_ADVISOR_GROUP: [_ADVISOR_FALLBACK_GROUP]}],
        num_retries=0,
    )
    upstream: Final = claude_binding_thinking(_advised_turn)

    with patch.object(proxy_server, "llm_router", router), suppress(litellm.InternalServerError):
        _ = await AdvisorOrchestrationHandler().handle(
            model=f"anthropic/{_EXECUTOR}",
            messages=list(_EXECUTOR_THINKING_HISTORY),
            tools=[{**ADVISOR_TOOL, "model": _ADVISOR_GROUP}],
            stream=False,
            max_tokens=2048,
            custom_llm_provider="anthropic",
            thinking={"type": "adaptive"},
        )

    assert [(thinking, signed) for _, thinking, signed in _sent(upstream)][:2] == [
        (_DROPPING_MISMATCHED_THINKING, True),
        (fallback_sends, True),
    ]


async def test_advisor_group_returns_a_binding_mismatch_when_its_deployment_pinned_error(
    claude_binding_thinking: Callable[[ClaudeReply], ClaudeUpstream],
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    pinned: Final = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    pinned_router: Final = _router_serving(_ADVISOR_GROUP, _deployment_of(_ADVISOR, thinking=pinned))

    with patch.object(proxy_server, "llm_router", pinned_router):
        upstream, result = await _advise_on_executor_thinking(
            claude_binding_thinking, {"type": "adaptive"}, advisor=_ADVISOR_GROUP
        )

    assert [(thinking, signed) for _, thinking, signed in _sent(upstream)] == [
        (_DROPPING_MISMATCHED_THINKING, True),
        (pinned, True),
    ]
    assert isinstance(result, litellm.BadRequestError)
    assert "bound to a different conversation" in str(result)


def _chat_completion(message: dict[str, object], finish_reason: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "kimi-k3",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _sent_roles(calls: respx.models.CallList) -> list[list[str]]:
    return [[message["role"] for message in json.loads(call.request.content)["messages"]] for call in calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("through_router", [False, True], ids=["sdk", "router"])
@pytest.mark.parametrize("drop_params", [True, "true", "yes", 1], ids=["bool", "string", "yes", "int"])
async def test_advisor_drops_a_made_up_role_on_every_call_under_the_request_drop_params(
    monkeypatch: pytest.MonkeyPatch, through_router: bool, drop_params: object
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.messages.native.interceptors import advisor
    from litellm.router import Router

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", "fireworks-key")
    model: Final = "fireworks_ai/accounts/fireworks/models/kimi-k3"
    router: Final = (
        Router(model_list=[{"model_name": model, "litellm_params": {"model": model}}], num_retries=0)
        if through_router
        else None
    )
    advisor_call: Final = {"name": "advisor", "arguments": json.dumps({"question": "How should I approach this?"})}
    replies: Final = iter(
        (
            _chat_completion(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": advisor_call}],
                },
                "tool_calls",
            ),
            _chat_completion({"role": "assistant", "content": "Use trial division."}, "stop"),
            _chat_completion({"role": "assistant", "content": "Final answer."}, "stop"),
        )
    )
    with respx.mock() as upstream, patch.object(proxy_server, "llm_router", router):
        provider: Final = upstream.route().mock(side_effect=replies)
        result: Final = await advisor.AdvisorOrchestrationHandler().handle(
            model=model,
            messages=[{"role": "developer", "content": "Be terse."}, *MESSAGES],
            tools=[{**ADVISOR_TOOL, "model": model}],
            stream=False,
            max_tokens=512,
            custom_llm_provider="fireworks_ai",
            drop_params=drop_params,
        )
        sent_roles: Final = _sent_roles(provider.calls)

    assert result["content"][0]["text"] == "Final answer."
    assert len(sent_roles) == 3
    assert all(roles and "developer" not in roles for roles in sent_roles), sent_roles


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", [False, None], ids=["false", "unset"])
async def test_advisor_rejects_a_made_up_role_before_any_provider_call_when_drop_params_is_off(
    monkeypatch: pytest.MonkeyPatch, drop_params: object
) -> None:
    from litellm.llms.anthropic.messages.native.interceptors import advisor

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", "fireworks-key")
    model: Final = "fireworks_ai/accounts/fireworks/models/kimi-k3"
    with respx.mock(assert_all_called=False) as upstream:
        provider: Final = upstream.route().mock(
            return_value=_chat_completion({"role": "assistant", "content": "Final answer."}, "stop")
        )
        with pytest.raises(litellm.MissingMessageRoleError):
            await advisor.AdvisorOrchestrationHandler().handle(
                model=model,
                messages=[{"role": "developer", "content": "Be terse."}, *MESSAGES],
                tools=[{**ADVISOR_TOOL, "model": model}],
                stream=False,
                max_tokens=512,
                custom_llm_provider="fireworks_ai",
                drop_params=drop_params,
            )

    assert provider.call_count == 0


def _executor_asks_the_advisor_then_answers() -> Iterator[httpx.Response]:
    advisor_call: Final = {"name": "advisor", "arguments": json.dumps({"question": "How should I approach this?"})}
    return iter(
        (
            _chat_completion(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": advisor_call}],
                },
                "tool_calls",
            ),
            _chat_completion({"role": "assistant", "content": "Final answer."}, "stop"),
        )
    )


def _responses_api_answer(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_test",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [
                {
                    "type": "message",
                    "id": "msg_test",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        },
    )


def _router_with_a_top_k_advisor(**advisor_params: object) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "advisor-gpt",
                "litellm_params": {"model": "openai/gpt-5.6", "api_key": "openai-key", "top_k": 5, **advisor_params},
            }
        ],
        num_retries=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", [False, None, "false", 0], ids=["false", "unset", "string", "int"])
async def test_advisor_sub_call_rejects_a_param_its_provider_lacks_when_the_request_turns_drop_params_off(
    monkeypatch: pytest.MonkeyPatch, drop_params: object
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.messages.native.interceptors import advisor

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", "fireworks-key")
    executor_model: Final = "fireworks_ai/accounts/fireworks/models/kimi-k3"
    with (
        respx.mock(assert_all_called=False) as upstream,
        patch.object(proxy_server, "llm_router", _router_with_a_top_k_advisor()),
    ):
        executor: Final = upstream.route(host="api.fireworks.ai").mock(
            side_effect=_executor_asks_the_advisor_then_answers()
        )
        advisor_provider: Final = upstream.route(host="api.openai.com").mock(
            return_value=_responses_api_answer("Use trial division.")
        )
        with pytest.raises(litellm.UnsupportedParamsError):
            await advisor.AdvisorOrchestrationHandler().handle(
                model=executor_model,
                messages=MESSAGES,
                tools=[{**ADVISOR_TOOL, "model": "advisor-gpt"}],
                stream=False,
                max_tokens=512,
                custom_llm_provider="fireworks_ai",
                drop_params=drop_params,
            )

    assert (executor.call_count, advisor_provider.call_count) == (1, 0)


@pytest.mark.asyncio
async def test_advisor_sub_call_keeps_its_deployment_drop_params_when_the_request_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.anthropic.messages.native.interceptors import advisor

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("FIREWORKS_AI_API_KEY", "fireworks-key")
    executor_model: Final = "fireworks_ai/accounts/fireworks/models/kimi-k3"
    with (
        respx.mock() as upstream,
        patch.object(proxy_server, "llm_router", _router_with_a_top_k_advisor(drop_params=True)),
    ):
        upstream.route(host="api.fireworks.ai").mock(side_effect=_executor_asks_the_advisor_then_answers())
        advisor_provider: Final = upstream.route(host="api.openai.com").mock(
            return_value=_responses_api_answer("Use trial division.")
        )
        result: Final = await advisor.AdvisorOrchestrationHandler().handle(
            model=executor_model,
            messages=MESSAGES,
            tools=[{**ADVISOR_TOOL, "model": "advisor-gpt"}],
            stream=False,
            max_tokens=512,
            custom_llm_provider="fireworks_ai",
            drop_params=False,
        )
        sent_to_the_advisor: Final = [json.loads(call.request.content) for call in advisor_provider.calls]

    assert result["content"][0]["text"] == "Final answer."
    assert [("top_k" in body, body["model"]) for body in sent_to_the_advisor] == [(False, "gpt-5.6")]
