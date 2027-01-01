"""
Tests for the provider-agnostic chat completion agentic loop dispatcher
(`litellm/litellm_core_utils/chat_completion_agentic_loop.py`) and the
code-interpreter interception integration that drives it.

The load-bearing regression here protects a reviewer requirement: the internal
agentic/interception control fields must NEVER reach the outbound provider HTTP
request body. The relevant fields are:

    _agentic_loop_depth
    _agentic_loop_fingerprints
    _agentic_loop_api_surface
    max_agentic_loops
    _code_interpreter_interception_active
    _code_interpreter_interception_sandbox_key
    _code_interpreter_interception_converted_stream

A scrubber in gpt_transformation.py used to strip these. That scrubber was
removed, so `test_internal_control_fields_never_leak_into_provider_body` proves
they stay out of the body even without it.
"""

import asyncio
import datetime
import json
import math
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, ClassVar, Dict, Final, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
import respx
from openai._legacy_response import LegacyAPIResponse

import litellm
from litellm.caching.caching import Cache
from litellm.caching.caching_handler import (
    _PENDING_CACHE_WRITES,  # pyright: ignore[reportPrivateUsage]  # a warmed cache entry must land before it is read
)
from litellm.integrations.code_interpreter_interception.handler import (
    CodeInterpreterInterceptionLogger,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.chat_completion_agentic_loop import (
    _execute_chat_completion_agentic_plan,
    maybe_run_chat_completion_agentic_loop,
    run_chat_completion_agentic_hooks,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.integrations.custom_logger import (
    CODE_INTERPRETER_INTERCEPTION_PREFIX,
    HEADROOM_INTERCEPTION_PREFIX,
    WEBSEARCH_INTERCEPTION_PREFIX,
    AgenticLoopPlan,
    AgenticLoopRequestPatch,
    AgenticLoopSafetyError,
)
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    Function,
    Message,
    ModelResponse,
    Usage,
)

# The internal control fields that must never reach a provider request body.
_INTERNAL_CONTROL_FIELDS = (
    "_agentic_loop_depth",
    "_agentic_loop_fingerprints",
    "_agentic_loop_api_surface",
    "max_agentic_loops",
    "_code_interpreter_interception_active",
    "_code_interpreter_interception_sandbox_key",
    "_code_interpreter_interception_converted_stream",
    "_agentic_loop_tool_choice",
    "litellm_metadata",
)


@pytest.fixture
def restore_callbacks():
    """Save/restore litellm.callbacks so a registered fake logger never pollutes
    other tests in the suite."""
    saved = list(litellm.callbacks)
    try:
        yield
    finally:
        litellm.callbacks = saved


class _SandboxResult:
    def __init__(self, stdout: str) -> None:
        self.stdout = stdout
        self.error = None


class FakeSandboxConfig:
    """Injected sandbox so the interception loop runs no real network / E2B."""

    def __init__(self) -> None:
        self.created = 0
        self.deleted = 0
        self.run_codes: List[str] = []

    async def acreate_sandbox(self) -> Any:
        self.created += 1
        return MagicMock(id="sandbox-123")

    async def arun_code(self, container: Any, code: str) -> _SandboxResult:
        self.run_codes.append(code)
        return _SandboxResult(stdout="42\n")

    async def adelete_sandbox(self, container: Any) -> None:
        self.deleted += 1


def _tool_call_model_response() -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="call_abc",
                            type="function",
                            function=Function(
                                name="litellm_code_execution",
                                arguments='{"code": "print(6*7)"}',
                            ),
                        )
                    ],
                ),
            )
        ]
    )


def _custom_tool_call_model_response() -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_abc",
                            "type": "custom",
                            "custom": {"name": "litellm_code_execution", "input": "print(6*7)"},
                        }
                    ],
                ),
            )
        ]
    )


def _plain_model_response(content: str = "The answer is 42") -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                finish_reason="stop",
                message=Message(role="assistant", content=content),
            )
        ]
    )


def _raw_response_for(model_response: ModelResponse) -> MagicMock:
    """Wrap a ModelResponse as the OpenAI `with_raw_response.create` return value
    (an object exposing `.headers` and `.parse()` -> something with model_dump)."""
    parsed = MagicMock()
    parsed.model_dump.return_value = model_response.model_dump()
    raw = MagicMock(spec=LegacyAPIResponse)
    raw.headers = {}
    raw.parse.return_value = parsed
    return raw


# ---------------------------------------------------------------------------
# A) PROVIDER-PAYLOAD REGRESSION
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_internal_control_fields_never_leak_into_provider_body(restore_callbacks):
    """Drive a real acompletion with a native code_interpreter tool through the
    interception logger + agentic loop, capturing every outbound OpenAI request
    body. None of the internal control fields may appear at top-level or inside
    extra_body on ANY of the captured calls."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandboxConfig())
    litellm.callbacks = [logger]

    # First create -> model emits a code_execution tool call (triggers the loop).
    # Second create -> model returns a plain answer (loop terminates).
    create = AsyncMock(
        side_effect=[
            _raw_response_for(_tool_call_model_response()),
            _raw_response_for(_plain_model_response()),
        ]
    )
    mock_client = MagicMock()
    mock_client.post = create

    response = await litellm.acompletion(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        tools=[{"type": "code_interpreter"}],
        tool_choice={"type": "code_interpreter"},
        api_key="sk-test",
        client=mock_client,
    )

    # The loop must have actually fired (sanity: two provider calls).
    assert create.await_count == 2, (
        f"expected the agentic loop to issue a follow-up provider call; got {create.await_count} call(s)"
    )

    for idx, call in enumerate(create.await_args_list):
        body = call.kwargs
        extra_body = body.get("extra_body") or {}
        for field in _INTERNAL_CONTROL_FIELDS:
            assert field not in body, (
                f"provider call #{idx}: internal field {field!r} leaked into "
                f"top-level request body: {sorted(body.keys())}"
            )
            assert field not in extra_body, (
                f"provider call #{idx}: internal field {field!r} leaked into extra_body: {sorted(extra_body.keys())}"
            )
        # The native code_interpreter tool must have been swapped for the
        # function tool, never sent raw to OpenAI as a chat-completions request.
        for tool in body.get("tools") or []:
            assert tool.get("type") != "code_interpreter"

    # The final response is the post-loop answer, not the tool-call turn.
    assert response.choices[0].message.content == "The answer is 42"


# ---------------------------------------------------------------------------
# B) DISPATCHER UNIT TESTS
# ---------------------------------------------------------------------------


class _LoggingStub:
    """Minimal logging_obj: dispatcher only reads dynamic_success_callbacks and
    litellm_call_id off it."""

    litellm_call_id = "call-test"
    dynamic_success_callbacks: List[Any] = []


class _GateOnlyLogger(CustomLogger):
    """Overrides the gate to fire, but builds a plan from request_patch."""

    def __init__(self, plan: AgenticLoopPlan, tool_calls: Dict[str, Any]) -> None:
        super().__init__()
        self._plan = plan
        self._tool_calls = tool_calls
        self.cleanup_calls = 0

    async def async_should_run_agentic_loop(
        self,
        response: Any,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        stream: bool,
        custom_llm_provider: str,
        kwargs: Dict[str, Any],
    ) -> Tuple[bool, Dict[str, Any]]:
        return True, self._tool_calls

    async def async_build_agentic_loop_plan(
        self,
        tools: Dict[str, Any],
        model: str,
        messages: List[Dict[str, Any]],
        response: Any,
        anthropic_messages_provider_config: Any,
        anthropic_messages_optional_request_params: Dict[str, Any],
        logging_obj: Any,
        stream: bool,
        kwargs: Dict[str, Any],
    ) -> AgenticLoopPlan:
        return self._plan

    async def async_agentic_loop_cleanup_hook(self, plan: AgenticLoopPlan, kwargs: Dict[str, Any]) -> None:
        self.cleanup_calls += 1


class _RecordingGateLogger(_GateOnlyLogger):
    def __init__(self, plan: AgenticLoopPlan, tool_calls: Dict[str, Any]) -> None:
        super().__init__(plan=plan, tool_calls=tool_calls)
        self.followups: tuple[ModelResponse, ...] = ()

    async def async_post_agentic_loop_response_hook(
        self, response: object, plan: AgenticLoopPlan, kwargs: Dict[str, Any]
    ) -> object:
        assert isinstance(response, ModelResponse)
        self.followups = (*self.followups, response)
        return response


def _patched_messages() -> List[Dict[str, Any]]:
    return [
        {"role": "user", "content": "what is 6*7?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "litellm_code_execution",
                        "arguments": '{"code": "print(6*7)"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc", "content": "42\n"},
    ]


@pytest.mark.asyncio
async def test_dispatcher_returns_none_when_no_callback_gates(restore_callbacks):
    """No callback overrides the gate -> dispatcher returns None so the caller
    keeps the original response untouched."""
    litellm.callbacks = []

    result = await maybe_run_chat_completion_agentic_loop(
        response=_plain_model_response(),
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        kwargs={},
        logging_obj=_LoggingStub(),
        custom_llm_provider="openai",
        stream=False,
    )

    assert result is None


@pytest.mark.asyncio
async def test_dispatcher_runs_followup_with_incremented_depth_and_patched_messages(
    restore_callbacks,
):
    """A gating logger with a request_patch -> the dispatcher calls
    litellm.acompletion exactly once with _agentic_loop_depth == 1 and the
    patched messages. Loop-control state rides as litellm-level kwargs and is
    mirrored into litellm_metadata; the provider-surface transient
    _agentic_loop_api_surface is never forwarded. (Provider-body stripping of
    these litellm-level kwargs is asserted separately in test A.)"""
    followup = _plain_model_response("done")
    plan = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(messages=_patched_messages()),
    )
    logger = _GateOnlyLogger(plan=plan, tool_calls={"tool_calls": [{"id": "call_abc"}]})
    litellm.callbacks = [logger]

    acompletion_mock = AsyncMock(return_value=followup)
    with patch.object(litellm, "acompletion", acompletion_mock):
        result = await maybe_run_chat_completion_agentic_loop(
            response=_tool_call_model_response(),
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "what is 6*7?"}],
            optional_params={"temperature": 0.1},
            kwargs={"_code_interpreter_interception_active": True},
            logging_obj=_LoggingStub(),
            custom_llm_provider="openai",
            stream=False,
        )

    assert result is followup
    acompletion_mock.assert_awaited_once()
    call_kwargs = acompletion_mock.await_args.kwargs

    assert call_kwargs["_agentic_loop_depth"] == 1
    assert call_kwargs["messages"] == _patched_messages()
    # Preserved non-internal optional param survives the rerun.
    assert call_kwargs["temperature"] == 0.1
    # Loop-control state is carried at the litellm level for the follow-up.
    assert call_kwargs["max_agentic_loops"] >= 1
    assert "_agentic_loop_fingerprints" in call_kwargs
    # Interception markers are mirrored into litellm_metadata for the follow-up.
    assert call_kwargs["litellm_metadata"]["_code_interpreter_interception_active"] is True
    # The transient surface marker is NOT forwarded to the follow-up call.
    assert "_agentic_loop_api_surface" not in call_kwargs
    # Cleanup hook always runs.
    assert logger.cleanup_calls == 1


@pytest.mark.asyncio
async def test_dispatcher_sends_a_tuple_of_patched_messages_as_a_list():
    plan: Final = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(messages=tuple(_patched_messages())),
    )
    logger: Final = _GateOnlyLogger(plan=plan, tool_calls={"tool_calls": [{"id": "call_abc"}]})

    acompletion_mock: Final = AsyncMock(return_value=_plain_model_response("done"))
    with patch.object(litellm, "callbacks", [logger]), patch.object(litellm, "acompletion", acompletion_mock):
        await maybe_run_chat_completion_agentic_loop(
            response=_tool_call_model_response(),
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "what is 6*7?"}],
            optional_params={},
            kwargs={"_code_interpreter_interception_active": True},
            logging_obj=_LoggingStub(),
            custom_llm_provider="openai",
            stream=False,
        )

    sent_messages: Final = acompletion_mock.await_args.kwargs["messages"]
    assert isinstance(sent_messages, list)
    assert sent_messages == _patched_messages()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,custom_llm_provider,routed_model",
    [
        ("cohere/command-a-03-2025", "cohere_chat", "command-a-03-2025"),
        ("anthropic/claude-2", "anthropic_text", "claude-2"),
    ],
)
async def test_sdk_followup_keeps_a_model_whose_prefix_already_routes_to_its_provider(
    model: str, custom_llm_provider: str, routed_model: str
) -> None:
    plan: Final = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(messages=_patched_messages()),
    )
    gate: Final = _GateOnlyLogger(plan=plan, tool_calls={"tool_calls": [{"id": "call_abc"}]})
    logging_obj: Final = Logging(
        model=model,
        messages=[{"role": "user", "content": "what is 6*7?"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-prefix",
        function_id="fn-prefix",
        dynamic_success_callbacks=[gate],
    )

    followup: Final = await maybe_run_chat_completion_agentic_loop(
        response=_tool_call_model_response(),
        model=model,
        messages=[{"role": "user", "content": "what is 6*7?"}],
        optional_params={},
        kwargs={"mock_response": "done"},
        logging_obj=logging_obj,
        custom_llm_provider=custom_llm_provider,
        stream=False,
    )

    assert isinstance(followup, ModelResponse)
    assert followup.model == routed_model
    assert followup._hidden_params["custom_llm_provider"] == custom_llm_provider


@pytest.mark.asyncio
async def test_dispatcher_followup_does_not_repeat_a_request_param_found_in_request_kwargs(
    restore_callbacks,
):
    """Request kwargs that repeat a request param must not crash the follow-up
    with a duplicate keyword, whether or not the plan copies them too."""
    followup = _plain_model_response("done")
    request_kwargs = {"temperature": 0.2, "api_base": "https://a"}
    plan = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(messages=_patched_messages(), kwargs=dict(request_kwargs)),
    )
    litellm.callbacks = [_GateOnlyLogger(plan=plan, tool_calls={"tool_calls": [{"id": "call_abc"}]})]

    acompletion_mock = AsyncMock(return_value=followup)
    with patch.object(litellm, "acompletion", acompletion_mock):
        result = await maybe_run_chat_completion_agentic_loop(
            response=_tool_call_model_response(),
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "what is 6*7?"}],
            optional_params={"temperature": 0.2},
            kwargs=dict(request_kwargs),
            logging_obj=_LoggingStub(),
            custom_llm_provider="openai",
            stream=False,
        )

    assert result is followup
    acompletion_mock.assert_awaited_once()
    call_kwargs = acompletion_mock.await_args.kwargs
    assert call_kwargs["temperature"] == 0.2
    assert call_kwargs["api_base"] == "https://a"


_REFUSED_GATE_TOOL_CALLS: Final = {"tool_calls": [{"id": "call_abc", "name": "litellm_code_execution"}]}
_REFUSING_RAILS: Final = (
    {"_agentic_loop_depth": 3, "max_agentic_loops": 3},
    {
        "_agentic_loop_depth": 0,
        "max_agentic_loops": 3,
        "_agentic_loop_fingerprints": [json.dumps(_REFUSED_GATE_TOOL_CALLS, sort_keys=True, default=str)],
    },
)


def _tool_call(call_id: str, name: str) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(id=call_id, type="function", function=Function(name=name, arguments="{}"))


async def _run_refused_rerun(
    response: ModelResponse,
    rail_kwargs: Dict[str, object],
    stream: bool = False,
    gate_tool_calls: Optional[Dict[str, object]] = _REFUSED_GATE_TOOL_CALLS,
    other_hooks_tool_calls: tuple[Dict[str, object], ...] = (),
) -> Any:
    litellm.callbacks = [
        _GateOnlyLogger(plan=AgenticLoopPlan(run_agentic_loop=True), tool_calls=tool_calls)
        for tool_calls in (gate_tool_calls, *other_hooks_tool_calls)
    ]
    acompletion_mock = AsyncMock()
    with patch.object(litellm, "acompletion", acompletion_mock):
        try:
            return await maybe_run_chat_completion_agentic_loop(
                response=response,
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                optional_params={},
                kwargs=dict(rail_kwargs),
                logging_obj=_LoggingStub(),
                custom_llm_provider="openai",
                stream=stream,
            )
        finally:
            acompletion_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("rail_kwargs", _REFUSING_RAILS, ids=["max_agentic_loops", "repeated_fingerprint"])
async def test_refused_rerun_ends_the_turn_without_the_internal_tool_call(
    restore_callbacks, rail_kwargs: Dict[str, object]
):
    result = await _run_refused_rerun(_tool_call_model_response(), rail_kwargs)

    assert isinstance(result, ModelResponse)
    assert not result.choices[0].message.tool_calls
    assert result.choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_refused_rerun_keeps_the_clients_own_tool_call(restore_callbacks):
    response = ModelResponse(
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content="Running it.",
                    tool_calls=[_tool_call("call_abc", "litellm_code_execution"), _tool_call("call_client", "lookup")],
                ),
            )
        ]
    )

    result = await _run_refused_rerun(response, _REFUSING_RAILS[0])

    assert [call.id for call in result.choices[0].message.tool_calls] == ["call_client"]
    assert result.choices[0].finish_reason == "tool_calls"
    assert result.choices[0].message.content == "Running it."


def _indexed_tool_call(call_id: str, name: str, index: int) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(
        id=call_id, type="function", function=Function(name=name, arguments="{}"), index=index
    )


def _turn_with_the_internal_call_between_the_clients() -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        _indexed_tool_call("call_weather", "get_weather", 0),
                        _indexed_tool_call("call_abc", "litellm_code_execution", 1),
                        _indexed_tool_call("call_time", "get_time", 2),
                    ],
                ),
            )
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("rail_kwargs", _REFUSING_RAILS, ids=["max_agentic_loops", "repeated_fingerprint"])
async def test_refused_rerun_renumbers_the_kept_tool_calls_from_zero(restore_callbacks, rail_kwargs: Dict[str, object]):
    result = await _run_refused_rerun(_turn_with_the_internal_call_between_the_clients(), rail_kwargs)

    assert [(call.id, call.index) for call in result.choices[0].message.tool_calls] == [
        ("call_weather", 0),
        ("call_time", 1),
    ]


@pytest.mark.asyncio
async def test_refused_rerun_on_a_converted_stream_replays_the_kept_tool_calls_from_index_zero(
    restore_callbacks, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [_GateOnlyLogger(plan=AgenticLoopPlan(run_agentic_loop=True), tool_calls=_REFUSED_GATE_TOOL_CALLS)],
    )
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-refused-stream",
        function_id="fn-refused-stream",
    )

    result: Final = await maybe_run_chat_completion_agentic_loop(
        response=_turn_with_the_internal_call_between_the_clients(),
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        kwargs={**_REFUSING_RAILS[1], f"{CODE_INTERPRETER_INTERCEPTION_PREFIX}_converted_stream": True},
        logging_obj=logging_obj,
        custom_llm_provider="openai",
        stream=False,
    )

    assert isinstance(result, CustomStreamWrapper)
    deltas: Final = [chunk.choices[0].delta async for chunk in result if chunk.choices]
    streamed_calls: Final = [call for delta in deltas for call in delta.tool_calls or []]
    assert [(call.id, call.index) for call in streamed_calls] == [("call_weather", 0), ("call_time", 1)]


@pytest.mark.asyncio
async def test_refused_rerun_drops_every_hooks_internal_call_and_keeps_the_clients(restore_callbacks):
    response = ModelResponse(
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        _tool_call("call_abc", "litellm_code_execution"),
                        _tool_call("call_search", "litellm_web_search"),
                        _tool_call("call_client", "lookup"),
                    ],
                ),
            )
        ]
    )

    result = await _run_refused_rerun(
        response,
        _REFUSING_RAILS[0],
        other_hooks_tool_calls=({"tool_calls": [{"id": "call_search", "name": "litellm_web_search"}]},),
    )

    assert [call.id for call in result.choices[0].message.tool_calls] == ["call_client"]


@pytest.mark.asyncio
async def test_refused_rerun_drops_a_call_claimed_only_by_name_next_to_one_claimed_by_id(restore_callbacks):
    response: Final = ModelResponse(
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        _tool_call("call_abc", "litellm_code_execution"),
                        _tool_call("call_search", "litellm_web_search"),
                        _tool_call("call_client", "lookup"),
                    ],
                ),
            )
        ]
    )

    result: Final = await _run_refused_rerun(
        response,
        _REFUSING_RAILS[0],
        gate_tool_calls={"tool_calls": [{"id": "call_abc"}]},
        other_hooks_tool_calls=({"tool_calls": [{"name": "litellm_web_search"}]},),
    )

    assert [call.id for call in result.choices[0].message.tool_calls] == ["call_client"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, gate_tool_calls",
    [(_plain_model_response(), _REFUSED_GATE_TOOL_CALLS), (_tool_call_model_response(), None)],
    ids=["turn_has_no_tool_calls", "gate_names_no_tool_call"],
)
async def test_refused_rerun_returns_a_turn_it_cannot_match_unchanged(
    restore_callbacks, response: ModelResponse, gate_tool_calls: Optional[Dict[str, object]]
):
    result = await _run_refused_rerun(response, _REFUSING_RAILS[0], gate_tool_calls=gate_tool_calls)

    assert result.choices[0].model_dump() == response.choices[0].model_dump()


@pytest.mark.asyncio
async def test_refused_rerun_on_a_live_stream_still_raises(restore_callbacks):
    with pytest.raises(AgenticLoopSafetyError, match="max_agentic_loops"):
        await _run_refused_rerun(_tool_call_model_response(), _REFUSING_RAILS[0], stream=True)


@pytest.mark.asyncio
async def test_dispatcher_surfaces_a_failed_follow_up_instead_of_the_tool_call_turn():
    logger: Final = _GateOnlyLogger(
        plan=AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                messages=_patched_messages(), kwargs={"mock_response": "litellm.RateLimitError"}
            ),
        ),
        tool_calls={"tool_calls": [{"id": "call_abc"}]},
    )

    with pytest.raises(litellm.RateLimitError):
        await _dispatch_tool_call_turn(_tool_call_model_response(), logger)

    assert logger.cleanup_calls == 1


class _PlanRecordingLogger(_GateOnlyLogger):
    def __init__(self, plan: AgenticLoopPlan, tool_calls: Dict[str, Any]) -> None:
        super().__init__(plan=plan, tool_calls=tool_calls)
        self.logging_objs: List[Any] = []

    async def async_build_agentic_loop_plan(
        self,
        tools: Dict[str, Any],
        model: str,
        messages: List[Dict[str, Any]],
        response: Any,
        anthropic_messages_provider_config: Any,
        anthropic_messages_optional_request_params: Dict[str, Any],
        logging_obj: Any,
        stream: bool,
        kwargs: Dict[str, Any],
    ) -> AgenticLoopPlan:
        self.logging_objs.append(logging_obj)
        return self._plan


@pytest.mark.asyncio
async def test_acompletion_bills_the_first_call_on_the_failure_log_when_the_follow_up_fails(restore_callbacks):
    logger: Final = _PlanRecordingLogger(
        plan=AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                messages=_patched_messages(), kwargs={"mock_response": "litellm.RateLimitError"}
            ),
        ),
        tool_calls={"tool_calls": [{"id": "call_abc"}]},
    )
    litellm.callbacks = [logger]
    first_call: Final = ModelResponse(
        choices=_tool_call_model_response().choices, usage=Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8)
    )
    mock_client: Final = MagicMock()
    mock_client.post = AsyncMock(return_value=_raw_response_for(first_call))

    with pytest.raises(litellm.RateLimitError):
        await litellm.acompletion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "what is 6*7?"}],
            api_key="sk-test",
            client=mock_client,
            num_retries=0,
        )

    (logging_obj,) = logger.logging_objs
    price: Final = litellm.model_cost["gpt-4o-mini"]
    assert logging_obj.model_call_details["combined_usage_object"].total_tokens == 8
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(
        5 * price["input_cost_per_token"] + 3 * price["output_cost_per_token"]
    )


@respx.mock
@pytest.mark.asyncio
async def test_a_failing_follow_up_is_retried_as_litellm_num_retries_says(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "num_retries", 2)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            _GateOnlyLogger(
                plan=AgenticLoopPlan(
                    run_agentic_loop=True, request_patch=AgenticLoopRequestPatch(messages=_patched_messages())
                ),
                tool_calls={"tool_calls": [{"id": "call_abc"}]},
            )
        ],
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx.post("https://followups.test/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json=_tool_call_model_response().model_dump()),
            *(httpx.Response(500, json={"error": {"message": "boom", "type": "server_error"}}) for _ in range(10)),
        ]
    )

    with pytest.raises(litellm.InternalServerError):
        await litellm.acompletion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "what is 6*7?"}],
            api_base="https://followups.test/v1",
            api_key="unused",
            max_retries=0,
        )

    assert upstream.call_count == 4, "the tool call turn is sent once and its follow-up gets 1 attempt plus 2 retries"


async def _agentic_turn_with_follow_up(
    logger: _PlanRecordingLogger, monkeypatch: pytest.MonkeyPatch
) -> tuple[ModelResponse, Logging]:
    monkeypatch.setattr(litellm, "callbacks", [logger])
    mock_client: Final = MagicMock()
    mock_client.post = AsyncMock(return_value=_raw_response_for(_tool_call_model_response()))
    response: Final = await litellm.acompletion(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        api_key="sk-test",
        client=mock_client,
        num_retries=0,
    )
    assert isinstance(response, ModelResponse)
    (logging_obj,) = logger.logging_objs
    return response, logging_obj


def _follow_up_logger() -> _PlanRecordingLogger:
    return _PlanRecordingLogger(
        plan=AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(messages=_patched_messages(), kwargs={"mock_response": "42"}),
        ),
        tool_calls={"tool_calls": [{"id": "call_abc"}]},
    )


@pytest.mark.asyncio
async def test_acompletion_records_the_cost_breakdown_of_a_successful_follow_up(monkeypatch):
    response, logging_obj = await _agentic_turn_with_follow_up(_follow_up_logger(), monkeypatch)

    response_cost: Final = response._hidden_params["response_cost"]
    assert response_cost > 0
    assert logging_obj.cost_breakdown is not None
    assert logging_obj.cost_breakdown["total_cost"] == pytest.approx(response_cost)


async def _cache_writes_on_this_loop() -> None:
    loop: Final = asyncio.get_running_loop()
    await asyncio.gather(*[write for write in tuple(_PENDING_CACHE_WRITES) if write.get_loop() is loop])


@asynccontextmanager
async def _local_cache_answering_42_to(
    monkeypatch: pytest.MonkeyPatch, messages: Sequence[Mapping[str, object]]
) -> AsyncIterator[None]:
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    await litellm.acompletion(model="openai/gpt-4o-mini", messages=list(messages), mock_response="42")
    await _cache_writes_on_this_loop()
    try:
        yield
    finally:
        await _cache_writes_on_this_loop()


@pytest.mark.asyncio
async def test_acompletion_keeps_a_cached_follow_up_free(monkeypatch):
    async with _local_cache_answering_42_to(monkeypatch, _patched_messages()):
        response, _ = await _agentic_turn_with_follow_up(_follow_up_logger(), monkeypatch)

    assert response._hidden_params["cache_hit"] is True
    assert response._hidden_params["response_cost"] == 0


def _tool_call_turn(call_id: str, usage: Usage) -> ModelResponse:
    return ModelResponse(
        model="gpt-4o-mini",
        choices=[
            Choices(
                finish_reason="tool_calls",
                message=Message(role="assistant", content=None, tool_calls=[_tool_call(call_id, "litellm_web_search")]),
            )
        ],
        usage=usage,
    )


class _TwoRoundLogger(CustomLogger):
    def __init__(self, middle_round: ModelResponse) -> None:
        super().__init__()
        self._follow_ups: Final = (middle_round, "litellm.RateLimitError")
        self.logging_objs: tuple[object, ...] = ()

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        assert isinstance(response, ModelResponse)
        calls: Final = response.choices[0].message.tool_calls or []
        return bool(calls), {"tool_calls": [{"id": call.id} for call in calls]}

    async def async_build_agentic_loop_plan(
        self,
        tools: Mapping[str, object],
        model: str,
        messages: Sequence[Mapping[str, object]],
        response: object,
        anthropic_messages_provider_config: object,
        anthropic_messages_optional_request_params: Mapping[str, object],
        logging_obj: object,
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> AgenticLoopPlan:
        follow_up: Final = self._follow_ups[len(self.logging_objs)]
        self.logging_objs = (*self.logging_objs, logging_obj)
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(messages=_patched_messages(), kwargs={"mock_response": follow_up}),
        )


def _gpt_4o_mini_price(rounds: Sequence[tuple[int, int]]) -> float:
    price: Final = litellm.model_cost["gpt-4o-mini"]
    return sum(
        served_input * price["input_cost_per_token"] + served_output * price["output_cost_per_token"]
        for served_input, served_output in rounds
    )


class _OptedInFollowUps(CustomLogger):
    """Answers every tool-call turn with the next planned follow-up, billing every round on one request."""

    def __init__(
        self, *follow_ups: tuple[Sequence[Mapping[str, object]], Mapping[str, object]], bills_every_round: bool = True
    ):
        super().__init__()
        self._follow_ups: Final = follow_ups
        self._bills_every_round: Final = bills_every_round
        self.planned = 0
        self.success_logs: tuple[Any, ...] = ()

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        assert isinstance(response, ModelResponse)
        calls: Final = response.choices[0].message.tool_calls or []
        return bool(calls), {"tool_calls": [{"id": call.id} for call in calls]}

    async def async_build_agentic_loop_plan(
        self,
        tools: Mapping[str, object],
        model: str,
        messages: Sequence[Mapping[str, object]],
        response: object,
        anthropic_messages_provider_config: object,
        anthropic_messages_optional_request_params: Mapping[str, object],
        logging_obj: object,
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> AgenticLoopPlan:
        follow_up_messages, follow_up_kwargs = self._follow_ups[self.planned]
        self.planned += 1
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(messages=follow_up_messages, kwargs=dict(follow_up_kwargs)),
            bills_every_round=self._bills_every_round,
        )

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.success_logs = (*self.success_logs, kwargs["standard_logging_object"])

    async def success_logs_of(self, litellm_call_id: str) -> tuple[Any, ...]:
        await drain_logging_tasks(timeout=math.inf)
        await GLOBAL_LOGGING_WORKER.flush()
        return tuple(logged for logged in self.success_logs if logged["litellm_call_id"] == litellm_call_id)


async def _first_round_of_5_and_3(monkeypatch: pytest.MonkeyPatch, logger: _OptedInFollowUps) -> ModelResponse:
    mock_client: Final = MagicMock()
    mock_client.post = AsyncMock(
        return_value=_raw_response_for(
            _tool_call_turn("call_abc", Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8))
        )
    )
    monkeypatch.setattr(litellm, "callbacks", [logger])
    response: Final = await litellm.acompletion(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        api_key="sk-test",
        client=mock_client,
        num_retries=0,
        litellm_call_id="agentic-request",
    )
    assert isinstance(response, ModelResponse)
    return response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bills_every_round", "billed_rounds"),
    [(True, ((5, 3), (11, 4))), (False, ((11, 4),))],
    ids=["plan_bills_every_round", "plan_bills_its_follow_up_alone"],
)
async def test_acompletion_bills_the_round_a_follow_up_answers_only_for_a_plan_that_bills_every_round(
    monkeypatch: pytest.MonkeyPatch, bills_every_round: bool, billed_rounds: tuple[tuple[int, int], ...]
):
    follow_up: Final = ModelResponse(
        model="gpt-4o-mini",
        choices=_plain_model_response().choices,
        usage=Usage(prompt_tokens=11, completion_tokens=4, total_tokens=15),
    )
    logger: Final = _OptedInFollowUps(
        (_patched_messages(), {"mock_response": follow_up}), bills_every_round=bills_every_round
    )

    response: Final = await _first_round_of_5_and_3(monkeypatch, logger)

    assert response.choices[0].message.content == "The answer is 42"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (
        sum(served_input for served_input, _ in billed_rounds),
        sum(served_output for _, served_output in billed_rounds),
    )
    assert response._hidden_params["response_cost"] == pytest.approx(_gpt_4o_mini_price(billed_rounds))


_ONE_MORE_RUN: Final = (*_patched_messages(), {"role": "user", "content": "run it once more"})


@pytest_asyncio.fixture(loop_scope="function")
async def cached_one_more_run(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    async with _local_cache_answering_42_to(monkeypatch, _ONE_MORE_RUN):
        yield


@pytest.mark.asyncio
@pytest.mark.usefixtures("cached_one_more_run")
@pytest.mark.parametrize(
    ("follow_ups", "billed_rounds"),
    [
        (((_ONE_MORE_RUN, {"mock_response": "42"}),), ((5, 3),)),
        (
            (
                (_patched_messages(), {"mock_response": _tool_call_turn(
                        "call_next", Usage(prompt_tokens=11, completion_tokens=4, total_tokens=15)
                    )}),
                (_ONE_MORE_RUN, {"mock_response": "42"}),
            ),
            ((5, 3), (11, 4)),
        ),
    ],
    ids=["cached_follow_up", "cached_nested_follow_up"],
)
async def test_acompletion_bills_a_request_whose_last_follow_up_is_cached_as_served_fresh(
    monkeypatch: pytest.MonkeyPatch,
    follow_ups: tuple[tuple[Sequence[Mapping[str, object]], Mapping[str, object]], ...],
    billed_rounds: tuple[tuple[int, int], ...],
):
    logger: Final = _OptedInFollowUps(*follow_ups)

    response: Final = await _first_round_of_5_and_3(monkeypatch, logger)

    assert response._hidden_params["cache_hit"] is False
    assert response._hidden_params["response_cost"] == pytest.approx(_gpt_4o_mini_price(billed_rounds))
    (logged,) = await logger.success_logs_of("agentic-request")
    assert "_cache_hit" not in logged["id"]
    assert logged["response_cost"] == pytest.approx(_gpt_4o_mini_price(billed_rounds))
    assert logged["cost_breakdown"]["total_cost"] == pytest.approx(_gpt_4o_mini_price(billed_rounds))


@pytest.mark.asyncio
async def test_acompletion_bills_every_served_round_on_the_failure_log_when_a_later_follow_up_fails(
    restore_callbacks, monkeypatch: pytest.MonkeyPatch
):
    first_usage: Final = Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8)
    middle_usage: Final = Usage(prompt_tokens=11, completion_tokens=4, total_tokens=15)
    logger: Final = _TwoRoundLogger(middle_round=_tool_call_turn("call_next", middle_usage))
    monkeypatch.setattr(litellm, "callbacks", [logger])
    mock_client: Final = MagicMock()
    mock_client.post = AsyncMock(return_value=_raw_response_for(_tool_call_turn("call_abc", first_usage)))

    with pytest.raises(litellm.RateLimitError):
        await litellm.acompletion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "what is 6*7?"}],
            api_key="sk-test",
            client=mock_client,
            num_retries=0,
        )

    first_logging_obj, _ = logger.logging_objs
    assert isinstance(first_logging_obj, Logging)
    price: Final = litellm.model_cost["gpt-4o-mini"]
    billed_usage: Final = first_logging_obj.model_call_details["combined_usage_object"]
    assert (billed_usage.prompt_tokens, billed_usage.completion_tokens) == (5 + 11, 3 + 4)
    assert first_logging_obj.model_call_details["response_cost"] == pytest.approx(
        (5 + 11) * price["input_cost_per_token"] + (3 + 4) * price["output_cost_per_token"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
async def test_a_follow_up_failing_with_a_builtin_error_reaches_the_caller_unchanged(stream: bool):
    from litellm.litellm_core_utils.chat_completion_agentic_loop import bill_first_round_on_failure

    sandbox_error: Final = RuntimeError("sandbox crashed")

    async def failing_follow_up() -> ModelResponse:
        raise sandbox_error

    with pytest.raises(RuntimeError) as raised:
        await bill_first_round_on_failure(
            failing_follow_up(),
            logging_obj=Logging(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hi"}],
                stream=stream,
                call_type="acompletion",
                start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
                litellm_call_id="call-builtin-error",
                function_id="fn-builtin-error",
            ),
            response=_tool_call_turn("call_abc", Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8)),
            stream=stream,
        )

    assert raised.value is sandbox_error


class _RunOnlyLoopLogger(CustomLogger):
    def __init__(self, result: ModelResponse) -> None:
        super().__init__()
        self._result = result

    async def async_should_run_agentic_loop(
        self,
        response: Any,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        stream: bool,
        custom_llm_provider: str,
        kwargs: Dict[str, Any],
    ) -> Tuple[bool, Dict[str, Any]]:
        return True, {"tool_calls": [{"id": "call_abc"}]}

    async def async_run_agentic_loop(
        self,
        tools: Dict[str, Any],
        model: str,
        messages: List[Dict[str, Any]],
        response: Any,
        anthropic_messages_provider_config: Any,
        anthropic_messages_optional_request_params: Dict[str, Any],
        logging_obj: Any,
        stream: bool,
        kwargs: Dict[str, Any],
    ) -> Any:
        return self._result


class _LoggingWithCallbacks(_LoggingStub):
    def __init__(self, callbacks: Tuple[CustomLogger, ...]) -> None:
        self.dynamic_success_callbacks = list(callbacks)


async def _dispatch_tool_call_turn(
    response: ModelResponse, *callbacks: CustomLogger
) -> ModelResponse | CustomStreamWrapper | None:
    return await maybe_run_chat_completion_agentic_loop(
        response=response,
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        optional_params={},
        kwargs={},
        logging_obj=_LoggingWithCallbacks(callbacks),
        custom_llm_provider="openai",
        stream=False,
    )


@pytest.mark.asyncio
async def test_dispatcher_returns_the_tool_call_turn_when_the_plan_terminates():
    response: Final = _tool_call_model_response()
    terminating: Final = _GateOnlyLogger(
        plan=AgenticLoopPlan(terminate=True), tool_calls={"tool_calls": [{"id": "call_abc"}]}
    )

    assert await _dispatch_tool_call_turn(response, terminating) is response


@pytest.mark.asyncio
async def test_dispatcher_moves_past_a_plan_that_declines_the_loop():
    override: Final = _plain_model_response("from the next callback")
    tool_calls: Final = {"tool_calls": [{"id": "call_abc"}]}
    declined: Final = _GateOnlyLogger(plan=AgenticLoopPlan(run_agentic_loop=False), tool_calls=tool_calls)
    overriding: Final = _GateOnlyLogger(plan=AgenticLoopPlan(response_override=override), tool_calls=tool_calls)

    assert await _dispatch_tool_call_turn(_tool_call_model_response(), declined, overriding) is override


@pytest.mark.asyncio
async def test_dispatcher_returns_a_run_only_loops_result():
    loop_result: Final = _plain_model_response()

    assert await _dispatch_tool_call_turn(_tool_call_model_response(), _RunOnlyLoopLogger(loop_result)) is loop_result


@pytest.mark.asyncio
@pytest.mark.parametrize("include_usage", (True, False), ids=("usage_requested", "usage_not_requested"))
@pytest.mark.parametrize(
    "prefix", (WEBSEARCH_INTERCEPTION_PREFIX, CODE_INTERPRETER_INTERCEPTION_PREFIX, HEADROOM_INTERCEPTION_PREFIX)
)
async def test_converted_stream_replays_the_final_answer_with_the_requested_usage_chunk(
    include_usage: bool,
    prefix: str,
):
    """A streamed web search request runs non-streaming and is replayed as a fake
    stream at depth 0. The stream_options the interception moved out of the provider
    request decide whether the replay ends with the usage-only chunk the client asked for."""
    plan: Final = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(messages=_patched_messages()),
    )
    gate: Final = _RecordingGateLogger(plan=plan, tool_calls={"tool_calls": [{"id": "call_abc"}]})
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-websearch",
        function_id="fn-websearch",
        dynamic_success_callbacks=[gate],
    )
    stash: Final = {f"{prefix}_stream_options": {"include_usage": True}} if include_usage else {}

    result: Final = await maybe_run_chat_completion_agentic_loop(
        response=_tool_call_model_response(),
        model="gpt-4o",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        optional_params={},
        kwargs={f"{prefix}_converted_stream": True, "mock_response": "done", **stash},
        logging_obj=logging_obj,
        custom_llm_provider="azure",
        stream=False,
    )

    assert isinstance(result, CustomStreamWrapper)
    chunks: Final = [chunk async for chunk in result]
    content: Final = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    usages: Final = [chunk.usage for chunk in chunks if getattr(chunk, "usage", None) is not None]
    (followup,) = gate.followups

    assert content == "done"
    assert followup.usage.total_tokens > 0
    assert [(usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) for usage in usages] == (
        [(followup.usage.prompt_tokens, followup.usage.completion_tokens, followup.usage.total_tokens)]
        if include_usage
        else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "raw_model"),
    (
        ("databricks/dbx-endpoint", "databricks", "dbx-endpoint"),
        ("openai/gpt-4o", "openrouter", "openai/gpt-4o"),
    ),
    ids=("routing_prefix_dropped", "model_own_slash_kept"),
)
async def test_raw_model_name_drops_only_the_routing_prefix_from_a_converted_stream(
    model: str, custom_llm_provider: str, raw_model: str
):
    from litellm.proxy.proxy_server import _restamp_streaming_chunk_model

    logging_obj: Final = Logging(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        litellm_call_id="call-raw-model",
        function_id="fn-raw-model",
    )

    replay: Final = await maybe_run_chat_completion_agentic_loop(
        response=_plain_model_response("OK"),
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        kwargs={f"{WEBSEARCH_INTERCEPTION_PREFIX}_converted_stream": True},
        logging_obj=logging_obj,
        custom_llm_provider=custom_llm_provider,
        stream=False,
    )

    assert isinstance(replay, CustomStreamWrapper)
    served_models: Final = {
        restamped.model
        for restamped, _ in [
            _restamp_streaming_chunk_model(
                chunk=chunk,
                requested_model_from_client="public-alias",
                request_data={},
                model_mismatch_logged=False,
                response_model_settings={"return_raw_model_name": True},
            )
            async for chunk in replay
        ]
    }
    assert served_models == {raw_model}


class TestAgenticFollowUpKeepsTheProviderPrefix:
    @staticmethod
    async def _run_followup(
        model: str, custom_llm_provider: str, patched_model: str | None = None
    ) -> ModelResponse:
        response: Final = await _execute_chat_completion_agentic_plan(
            response=_tool_call_model_response(),
            plan=AgenticLoopPlan(
                run_agentic_loop=True,
                request_patch=AgenticLoopRequestPatch(
                    messages=[{"role": "user", "content": "hi"}], model=patched_model
                ),
            ),
            callback=CustomLogger(),
            model=model,
            optional_params={"mock_response": "ok from followup"},
            kwargs={},
            logging_obj=None,
            custom_llm_provider=custom_llm_provider,
            depth=0,
            max_loops=2,
            fingerprints=[],
            fingerprint="fp",
        )
        assert isinstance(response, ModelResponse)
        return response

    @pytest.mark.asyncio
    async def test_a_sub_path_model_still_resolves_a_provider(self) -> None:
        response: Final = await self._run_followup("mantle/anthropic.claude-sonnet-5", "bedrock")

        assert response.choices[0].message.content == "ok from followup"

    @pytest.mark.asyncio
    async def test_an_ordinary_model_still_resolves_a_provider(self) -> None:
        response: Final = await self._run_followup("gpt-4o-mini", "openai")

        assert response.choices[0].message.content == "ok from followup"

    @pytest.mark.asyncio
    async def test_a_hook_that_patches_another_providers_model_reaches_that_provider(self) -> None:
        response: Final = await self._run_followup("gpt-4o", "openai", patched_model="anthropic/claude-sonnet-4-5")

        assert response.model == "claude-sonnet-4-5"
        assert response._hidden_params["custom_llm_provider"] == "anthropic"

    @pytest.mark.asyncio
    async def test_a_hook_echoing_an_org_style_model_stays_on_the_request_provider(self) -> None:
        response: Final = await self._run_followup("openai/gpt-4o", "openrouter", patched_model="openai/gpt-4o")

        assert response._hidden_params["custom_llm_provider"] == "openrouter"


_ALLOWS_ONLY_GET_WEATHER: Final = {
    "type": "allowed_tools",
    "mode": "auto",
    "tools": [{"type": "function", "name": "get_weather"}],
}
_ALLOWS_THE_HOOKS_CALL: Final = {
    "type": "allowed_tools",
    "mode": "auto",
    "tools": [{"type": "function", "name": "litellm_code_execution"}],
}


async def _dispatch_under_the_choice(tool_choice: object, acompletion_mock: AsyncMock) -> Any:
    gate: Final = _GateOnlyLogger(
        plan=AgenticLoopPlan(
            run_agentic_loop=True, request_patch=AgenticLoopRequestPatch(messages=_patched_messages())
        ),
        tool_calls=_REFUSED_GATE_TOOL_CALLS,
    )
    with patch.object(litellm, "acompletion", acompletion_mock):
        return await maybe_run_chat_completion_agentic_loop(
            response=_tool_call_model_response(),
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "what is 6*7?"}],
            optional_params={"tool_choice": tool_choice},
            kwargs={},
            logging_obj=_LoggingWithCallbacks((gate,)),
            custom_llm_provider="openai",
            stream=False,
        )


@pytest.mark.asyncio
async def test_an_intercepted_call_the_choice_excludes_ends_the_turn_without_running(restore_callbacks):
    acompletion_mock: Final = AsyncMock()

    result: Final = await _dispatch_under_the_choice(_ALLOWS_ONLY_GET_WEATHER, acompletion_mock)

    acompletion_mock.assert_not_awaited()
    assert isinstance(result, ModelResponse)
    assert not result.choices[0].message.tool_calls
    assert result.choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_an_intercepted_call_the_choice_lists_still_runs(restore_callbacks):
    followup: Final = _plain_model_response("done")
    acompletion_mock: Final = AsyncMock(return_value=followup)

    result: Final = await _dispatch_under_the_choice(_ALLOWS_THE_HOOKS_CALL, acompletion_mock)

    acompletion_mock.assert_awaited_once()
    assert result is followup


class _ChatHookLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.runs = 0

    async def async_should_run_chat_completion_agentic_loop(
        self,
        response: object,
        model: str,
        messages: list[dict],
        tools: list[dict] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: dict,
    ) -> tuple[bool, dict]:
        return True, {"tool_calls": [{"id": "call_abc", "name": "litellm_code_execution"}]}

    async def async_run_chat_completion_agentic_loop(
        self,
        tools: dict,
        model: str,
        messages: list[dict],
        response: object,
        optional_params: dict,
        logging_obj: Any,
        stream: bool,
        kwargs: dict,
    ) -> object:
        self.runs += 1
        return _plain_model_response("ran the hook")


def _logging_with(hook: CustomLogger) -> Logging:
    return Logging(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime.now(),
        litellm_call_id="call-test",
        function_id="function-test",
        dynamic_success_callbacks=[hook],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_response", [_tool_call_model_response, _custom_tool_call_model_response])
async def test_a_chat_hook_never_runs_a_call_the_choice_excludes(model_response: Callable[[], ModelResponse]):
    hook: Final = _ChatHookLogger()

    result: Final = await run_chat_completion_agentic_hooks(
        response=model_response(),
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        optional_params={},
        kwargs={"_agentic_loop_tool_choice": _ALLOWS_ONLY_GET_WEATHER},
        logging_obj=_logging_with(hook),
        custom_llm_provider="openai",
        stream=False,
    )

    assert hook.runs == 0
    assert isinstance(result, ModelResponse)
    assert not result.choices[0].message.tool_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_response", "tool_type"),
    [(_tool_call_model_response, "function"), (_custom_tool_call_model_response, "custom")],
)
async def test_a_chat_hook_runs_a_call_the_choice_lists(model_response: Callable[[], ModelResponse], tool_type: str):
    hook: Final = _ChatHookLogger()

    result: Final = await run_chat_completion_agentic_hooks(
        response=model_response(),
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        optional_params={},
        kwargs={
            "_agentic_loop_tool_choice": {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": tool_type, "name": "litellm_code_execution"}],
            }
        },
        logging_obj=_logging_with(hook),
        custom_llm_provider="openai",
        stream=False,
    )

    assert hook.runs == 1
    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.content == "ran the hook"


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool_choice", "hook_runs"), [(_ALLOWS_ONLY_GET_WEATHER, 0), (_ALLOWS_THE_HOOKS_CALL, 1)])
async def test_acompletion_hands_the_callers_choice_to_the_chat_hooks(tool_choice: dict[str, object], hook_runs: int):
    hook: Final = _ChatHookLogger()
    mock_client: Final = MagicMock()
    mock_client.post = AsyncMock(return_value=_raw_response_for(_tool_call_model_response()))

    response: Final = await litellm.acompletion(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        tool_choice=tool_choice,
        api_key="sk-test",
        client=mock_client,
        success_callback=[hook],
    )

    assert (hook.runs, mock_client.post.await_count, response.choices[0].message.tool_calls) == (hook_runs, 1, None)



class _RetrievalHookLogger(_ChatHookLogger):
    server_fulfilled_tool_names: ClassVar[frozenset[str]] = frozenset({"litellm_code_execution"})


@pytest.mark.asyncio
@pytest.mark.parametrize("model_response", [_tool_call_model_response, _custom_tool_call_model_response])
async def test_a_chat_hook_runs_a_tool_litellm_serves_itself_that_no_choice_can_list(
    model_response: Callable[[], ModelResponse],
):
    hook: Final = _RetrievalHookLogger()

    result: Final = await run_chat_completion_agentic_hooks(
        response=model_response(),
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        optional_params={},
        kwargs={"_agentic_loop_tool_choice": _ALLOWS_ONLY_GET_WEATHER},
        logging_obj=_logging_with(hook),
        custom_llm_provider="openai",
        stream=False,
    )

    assert hook.runs == 1
    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.content == "ran the hook"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "mode": "auto", "tools": []},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "name": ["get_weather"]}]},
    ],
)
async def test_a_malformed_choice_dropped_by_drop_params_never_holds_back_the_chat_hooks(
    tool_choice: dict[str, object],
):
    hook: Final = _ChatHookLogger()
    mock_client: Final = MagicMock()
    mock_client.post = AsyncMock(return_value=_raw_response_for(_tool_call_model_response()))

    response: Final = await litellm.acompletion(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "what is 6*7?"}],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        tool_choice=tool_choice,
        drop_params=True,
        api_key="sk-test",
        client=mock_client,
        success_callback=[hook],
    )

    assert (hook.runs, response.choices[0].message.content) == (1, "ran the hook")


class _ExtraBodyGateLogger(CustomLogger):
    def __init__(self, followup_kwargs: dict[str, Any]) -> None:
        super().__init__()
        self._followup_kwargs = followup_kwargs

    async def async_should_run_chat_completion_agentic_loop(
        self,
        response: Any,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        calls = response.choices[0].message.tool_calls or [] if isinstance(response, ModelResponse) else []
        return bool(calls), {"tool_calls": [{"id": call.id} for call in calls]}

    async def async_build_chat_completion_agentic_loop_plan(
        self,
        tools: dict[str, Any],
        model: str,
        messages: list[dict[str, Any]],
        response: Any,
        optional_params: dict[str, Any],
        logging_obj: Any,
        stream: bool,
        kwargs: dict[str, Any],
    ) -> AgenticLoopPlan:
        patched = [
            {"role": "user", "content": "search please"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_search",
                        "type": "function",
                        "function": {"name": "litellm_web_search", "arguments": '{"query": "news"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_search", "content": "search results"},
        ]
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(messages=patched, kwargs=dict(self._followup_kwargs)),
        )

    async def async_should_run_agentic_loop(
        self,
        response: Any,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        return await self.async_should_run_chat_completion_agentic_loop(
            response=response,
            model=model,
            messages=messages,
            tools=tools,
            stream=stream,
            custom_llm_provider=custom_llm_provider,
            kwargs=kwargs,
        )

    async def async_build_agentic_loop_plan(
        self,
        tools: dict[str, Any],
        model: str,
        messages: list[dict[str, Any]],
        response: Any,
        anthropic_messages_provider_config: Any,
        anthropic_messages_optional_request_params: dict[str, Any],
        logging_obj: Any,
        stream: bool,
        kwargs: dict[str, Any],
    ) -> AgenticLoopPlan:
        return await self.async_build_chat_completion_agentic_loop_plan(
            tools=tools,
            model=model,
            messages=messages,
            response=response,
            optional_params=anthropic_messages_optional_request_params,
            logging_obj=logging_obj,
            stream=stream,
            kwargs=kwargs,
        )


class _OpenRouterRecorder:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        if len(self.bodies) == 1:
            payload: dict[str, Any] = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "anthropic/claude-3-haiku",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_search",
                                    "type": "function",
                                    "function": {"name": "litellm_web_search", "arguments": '{"query": "news"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }
        else:
            payload = {
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 2,
                "model": "anthropic/claude-3-haiku",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "final answer"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13},
            }
        return httpx.Response(200, json=payload)


@pytest.mark.asyncio
async def test_agentic_followup_keeps_the_requests_extra_body(restore_callbacks):
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    recorder = _OpenRouterRecorder()
    client = AsyncHTTPHandler(transport=httpx.MockTransport(recorder))
    litellm.callbacks = [
        _ExtraBodyGateLogger({"client": client, "api_key": "test-key", "api_base": "https://openrouter.ai/api/v1"})
    ]
    try:
        response = await litellm.acompletion(
            model="openrouter/anthropic/claude-3-haiku",
            messages=[{"role": "user", "content": "search please"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "litellm_web_search",
                        "description": "search",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                    },
                }
            ],
            extra_body={"provider": {"zdr": True}},
            api_key="test-key",
            api_base="https://openrouter.ai/api/v1",
            client=client,
            num_retries=0,
        )
    finally:
        await client.close()

    assert response.choices[0].message.content == "final answer"
    assert len(recorder.bodies) == 2, f"expected the agentic follow-up call to run, got {len(recorder.bodies)} call(s)"
    assert recorder.bodies[0].get("provider") == {"zdr": True}
    assert recorder.bodies[1].get("provider") == {"zdr": True}, (
        f"follow-up request dropped the original extra_body, body was {recorder.bodies[1]}"
    )
