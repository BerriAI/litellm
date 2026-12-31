"""
Unit tests for CodeInterpreterInterceptionLogger.

All sandbox dependencies are injected: a FakeSandbox stands in for the real e2b
config and records how it is called.
"""

import asyncio
import importlib
import json
import math
import time
import uuid
from concurrent.futures import Future
from datetime import datetime, timezone
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import httpx
import pytest
from pydantic import TypeAdapter
import respx
from starlette.requests import Request

import litellm

from litellm.integrations.code_interpreter_interception.handler import (
    _INTERCEPTION_ACTIVE_KEY as _ACTIVE_KEY,
)
from litellm.integrations.code_interpreter_interception.handler import (
    _SANDBOX_KEY,
    _SANDBOX_LOST_RESULT_OUTPUT,
    _SANDBOX_UNAVAILABLE_OUTPUT,
    _SESSION_IDENTITY_KEY,
    _SESSION_SCOPED_KEY,
    LITELLM_CODE_EXECUTION_TOOL_NAME,
    CodeInterpreterInterceptionLogger,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.allowed_tools_tool_choice import tool_calls_the_choice_excludes
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.chat_completion_agentic_loop import replay_billed_for_every_round
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.base_llm.sandbox.transformation import CodeExecutionResult, ContainerHandle
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.e2b.sandbox.transformation import E2BSandboxConfig
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.utils import hash_token
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import _ensure_litellm_metadata
from litellm.proxy.proxy_server import ProxyConfig
from litellm.responses.streaming_iterator import MockResponsesAPIStreamingIterator, drain_logging_tasks
from litellm.types.integrations.custom_logger import (
    CHAT_COMPLETION_AGENTIC_SURFACE,
    CODE_INTERPRETER_STREAM_OPTIONS_KEY,
    AgenticLoopPlan,
    NON_CODE_INTERPRETER_INTERCEPTION_INTERNAL_PREFIXES,
    is_interception_internal_key,
)
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import CallTypes, StandardLoggingPayload


class FakeHandle:
    def __init__(self, sandbox_id="sbx_fake"):
        self.id = sandbox_id


class FakeSandbox:
    """Records acreate_sandbox / arun_code / adelete_sandbox calls."""

    def __init__(self, stdout="42"):
        self.stdout = stdout
        self.create_calls = []
        self.run_calls = []
        self.delete_calls = []

    async def acreate_sandbox(self, **kwargs):
        self.create_calls.append(kwargs)
        return FakeHandle()

    async def arun_code(self, *, container, code, **kwargs):
        self.run_calls.append({"container": container, "code": code})
        return CodeExecutionResult(stdout=self.stdout)

    async def adelete_sandbox(self, *, container, **kwargs):
        self.delete_calls.append({"container": container})
        return True


class FakeLogging:
    def __init__(self, litellm_call_id="k1"):
        self.litellm_call_id = litellm_call_id
        self.model_call_details = {}
        self.dynamic_success_callbacks = []

    def pre_call(self, *args, **kwargs):
        return None

    def post_call(self, *args, **kwargs):
        return None


def _function_call_item(call_id="c1", name=LITELLM_CODE_EXECUTION_TOOL_NAME):
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": '{"code":"print(40 + 2)"}',
    }


def _chat_function_call_item(call_id="call_1", name=LITELLM_CODE_EXECUTION_TOOL_NAME):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": '{"code":"print(40 + 2)"}',
        },
    }


class FakeResponse:
    def __init__(self, output):
        self.output = output


def _iter_messages(plan):
    patch = plan.request_patch
    assert patch is not None, "plan.request_patch must be set"
    assert patch.messages is not None, "plan.request_patch.messages must be set"
    return patch.messages


def test_interception_internal_key_prefix_sets_preserve_code_interpreter_state():
    assert is_interception_internal_key("_code_interpreter_interception_active")
    assert not is_interception_internal_key(
        "_code_interpreter_interception_active",
        prefixes=NON_CODE_INTERPRETER_INTERCEPTION_INTERNAL_PREFIXES,
    )
    assert is_interception_internal_key(
        "_websearch_interception_converted_stream",
        prefixes=NON_CODE_INTERPRETER_INTERCEPTION_INTERNAL_PREFIXES,
    )


@pytest.mark.asyncio
async def test_build_plan_runs_code_and_feeds_output_back():
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    response = FakeResponse(output=[_function_call_item()])

    plan = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"print(40 + 2)"}',
                }
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response=response,
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id="k1"),
        stream=False,
        kwargs={"litellm_call_id": "k1", _SANDBOX_KEY: "sbxkey1"},
    )

    assert sandbox.run_calls, "sandbox.arun_code must be invoked"
    assert sandbox.run_calls[0]["code"] == "print(40 + 2)"

    messages = _iter_messages(plan)
    outputs = [m for m in messages if isinstance(m, dict) and m.get("type") == "function_call_output"]
    assert outputs, "expected a function_call_output item appended"
    output_item = next(m for m in outputs if m.get("call_id") == "c1")
    assert "42" in str(output_item["output"])


@pytest.mark.asyncio
async def test_pre_call_converts_code_interpreter_tool():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "openai",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aresponses)

    assert result is not None
    tools = result["tools"]
    assert not any(t.get("type") == "code_interpreter" for t in tools), "code_interpreter tool must be removed"
    names = [t.get("name") or (t.get("function") or {}).get("name") for t in tools]
    assert LITELLM_CODE_EXECUTION_TOOL_NAME in names


@pytest.mark.asyncio
async def test_pre_call_converts_code_interpreter_tool_for_chat_completions():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "tool_choice": {"type": "code_interpreter"},
        "custom_llm_provider": "openai",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

    assert result is not None
    tool = result["tools"][0]
    assert tool["type"] == "function"
    assert tool["function"]["name"] == LITELLM_CODE_EXECUTION_TOOL_NAME
    assert tool["function"]["parameters"]["required"] == ["code"]
    assert result["tool_choice"] == {
        "type": "function",
        "function": {"name": LITELLM_CODE_EXECUTION_TOOL_NAME},
    }
    assert result["litellm_metadata"][_ACTIVE_KEY] is True
    assert result["litellm_metadata"][_SANDBOX_KEY] == result[_SANDBOX_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "code_interpreter"},
        {"type": "hosted_tool", "name": "code_interpreter"},
    ],
)
async def test_pre_call_rewrites_forced_code_interpreter_tool_choice(tool_choice):
    """A forced tool_choice targeting the native code_interpreter tool must be
    rewritten to the generated function tool; otherwise the outbound request
    references a tool that no longer exists and the provider rejects it."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "tool_choice": tool_choice,
        "custom_llm_provider": "openai",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aresponses)

    assert result is not None
    assert result["tool_choice"] == {
        "type": "function",
        "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
    }


@pytest.mark.asyncio
async def test_pre_call_leaves_unrelated_tool_choice_untouched():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "tool_choice": "auto",
        "custom_llm_provider": "openai",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aresponses)

    assert result is not None
    assert result["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_pre_call_noop_on_non_responses():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "openai",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aembedding)

    assert result is None


@pytest.mark.asyncio
async def test_pre_call_noop_on_chat_completion_without_code_interpreter_tool():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "web_search"}],
        "custom_llm_provider": "openai",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

    assert result is None
    assert _ACTIVE_KEY not in kwargs
    assert _SANDBOX_KEY not in kwargs


@pytest.mark.asyncio
async def test_should_run_detects_only_matching_function_call():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())

    active_kwargs = {"_code_interpreter_interception_active": True}
    match = FakeResponse(output=[_function_call_item(name=LITELLM_CODE_EXECUTION_TOOL_NAME)])
    should_run, payload = await logger.async_should_run_agentic_loop(
        response=match,
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        tools=[],
        stream=False,
        custom_llm_provider="openai",
        kwargs=active_kwargs,
    )
    assert should_run is True
    assert payload.get("tool_calls")

    no_match = FakeResponse(output=[_function_call_item(name="something_else")])
    should_run2, payload2 = await logger.async_should_run_agentic_loop(
        response=no_match,
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        tools=[],
        stream=False,
        custom_llm_provider="openai",
        kwargs=active_kwargs,
    )
    assert should_run2 is False
    assert payload2 == {}


@pytest.mark.asyncio
async def test_container_reused_within_request_via_server_sandbox_key():
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    response = FakeResponse(output=[_function_call_item()])

    common = dict(
        tools={
            "tool_calls": [
                {
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"print(40 + 2)"}',
                }
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response=response,
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        stream=False,
    )

    await logger.async_build_agentic_loop_plan(
        logging_obj=FakeLogging(litellm_call_id="k1"),
        kwargs={"litellm_call_id": "k1", _SANDBOX_KEY: "server-nonce-1"},
        **common,
    )
    await logger.async_build_agentic_loop_plan(
        logging_obj=FakeLogging(litellm_call_id="k1"),
        kwargs={"litellm_call_id": "k1", _SANDBOX_KEY: "server-nonce-1"},
        **common,
    )

    assert len(sandbox.create_calls) == 1, "the sandbox is reused across loop iterations sharing one server sandbox key"


@pytest.mark.asyncio
async def test_colliding_caller_call_id_does_not_share_sandbox():
    """Two requests with the same caller-controlled litellm_call_id but distinct
    server-minted sandbox keys must NOT share a container; otherwise one user's
    code could read another in-flight request's sandbox state."""
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    common = dict(
        tools={
            "tool_calls": [
                {
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"print(1)"}',
                }
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response=FakeResponse(output=[_function_call_item()]),
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        stream=False,
    )

    await logger.async_build_agentic_loop_plan(
        logging_obj=FakeLogging(litellm_call_id="shared"),
        kwargs={"litellm_call_id": "shared", _SANDBOX_KEY: "nonce-A"},
        **common,
    )
    await logger.async_build_agentic_loop_plan(
        logging_obj=FakeLogging(litellm_call_id="shared"),
        kwargs={"litellm_call_id": "shared", _SANDBOX_KEY: "nonce-B"},
        **common,
    )

    assert len(sandbox.create_calls) == 2, (
        "distinct server sandbox keys must isolate sandboxes despite a colliding call id"
    )


@pytest.mark.asyncio
async def test_pre_call_mints_server_sandbox_key():
    """The interceptor mints a server-side sandbox key (not derived from the
    caller-controlled call id) when it activates."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "openai",
        "litellm_call_id": "caller-supplied",
        _SANDBOX_KEY: "caller-forged",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aresponses)

    assert result is not None
    assert result[_SANDBOX_KEY] not in ("caller-forged", "caller-supplied")
    assert len(result[_SANDBOX_KEY]) >= 16


@pytest.mark.asyncio
async def test_build_plan_records_code_interpreter_call_metadata():
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    plan = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"print(40 + 2)"}',
                }
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response=FakeResponse(output=[_function_call_item()]),
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id="k1"),
        stream=False,
        kwargs={"litellm_call_id": "k1", _SANDBOX_KEY: "sbxkey1"},
    )

    calls = plan.metadata["code_interpreter_calls"]
    assert calls, "build_plan must record a code_interpreter_call for re-injection"
    assert calls[0]["code"] == "print(40 + 2)"
    assert calls[0]["container_id"] == "sbx_fake"
    assert calls[0]["type"] == "code_interpreter_call"
    assert calls[0]["status"] == "completed"
    assert calls[0]["outputs"] == [{"type": "logs", "logs": "42"}], (
        "outputs must be an OpenAI-shaped logs array (not None) so clients that "
        "iterate over code_interpreter_call.outputs do not break"
    )


@pytest.mark.asyncio
async def test_build_plan_outputs_empty_array_when_no_stdout():
    """No stdout must still yield an iteration-safe empty array, never None."""
    sandbox = FakeSandbox(stdout="")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    plan = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"pass"}',
                }
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response=FakeResponse(output=[_function_call_item()]),
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id="k1"),
        stream=False,
        kwargs={"litellm_call_id": "k1", _SANDBOX_KEY: "sbxkey1"},
    )

    assert plan.metadata["code_interpreter_calls"][0]["outputs"] == []


@pytest.mark.asyncio
async def test_post_hook_injects_code_interpreter_call_matching_openai_shape():
    from litellm.types.integrations.custom_logger import AgenticLoopPlan

    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    ci_item = {
        "id": "ci_x",
        "type": "code_interpreter_call",
        "status": "completed",
        "code": "print(1)",
        "container_id": "sbx_fake",
        "outputs": [{"type": "logs", "logs": "1"}],
    }
    plan = AgenticLoopPlan(
        run_agentic_loop=True,
        metadata={"code_interpreter_calls": [ci_item]},
    )
    response = FakeResponse(output=[{"type": "message", "content": []}])

    out = await logger.async_post_agentic_loop_response_hook(response=response, plan=plan, kwargs={})

    types = [item.get("type") for item in out.output]
    assert types == ["code_interpreter_call", "message"], (
        "code_interpreter_call must be re-injected before the message, matching OpenAI's native output ordering"
    )
    assert set(out.output[0].keys()) == {
        "id",
        "type",
        "status",
        "code",
        "container_id",
        "outputs",
    }, "injected item must match OpenAI's code_interpreter_call keys exactly"


@pytest.mark.asyncio
async def test_post_hook_noop_without_recorded_calls():
    from litellm.types.integrations.custom_logger import AgenticLoopPlan

    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    response = FakeResponse(output=[{"type": "message", "content": []}])
    out = await logger.async_post_agentic_loop_response_hook(
        response=response, plan=AgenticLoopPlan(run_agentic_loop=True), kwargs={}
    )
    assert [item.get("type") for item in out.output] == ["message"]


@pytest.mark.asyncio
async def test_pre_call_forces_non_stream_for_loop():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "openai",
        "stream": True,
    }

    out = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aresponses)

    assert out is not None
    assert out["stream"] is False, "loop requires a non-streaming upstream call"
    assert out["_code_interpreter_interception_converted_stream"] is True, (
        "the converted-stream flag must be set so the final response is wrapped back into a stream for the caller"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", (CallTypes.acompletion, CallTypes.aresponses))
async def test_pre_call_moves_stream_options_off_the_forced_non_stream_call(call_type: CallTypes):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    stream_options: Final = {"include_usage": True}
    kwargs: Final[dict[str, object]] = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "azure",
        "stream": True,
        "stream_options": stream_options,
    }

    out: Final = await logger.async_pre_call_deployment_hook(kwargs, call_type)

    assert out is not None
    assert out["stream"] is False
    assert "stream_options" not in out
    assert out[CODE_INTERPRETER_STREAM_OPTIONS_KEY] == stream_options


async def _build_plan(logger, sandbox, call_id="k1", provider="openai"):
    return await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"print(40 + 2)"}',
                }
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response=FakeResponse(output=[_function_call_item()]),
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id=call_id),
        stream=False,
        kwargs={"litellm_call_id": call_id, _SANDBOX_KEY: "sbxkey1"},
    )


@pytest.mark.asyncio
async def test_gate_refuses_without_server_active_marker():
    """A forged litellm_code_execution call must not trigger the loop unless the
    pre-call hook actually converted a native code_interpreter tool."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    forged = FakeResponse(output=[_function_call_item(name=LITELLM_CODE_EXECUTION_TOOL_NAME)])

    should_run, payload = await logger.async_should_run_agentic_loop(
        response=forged,
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        tools=[],
        stream=False,
        custom_llm_provider="openai",
        kwargs={},
    )

    assert should_run is False
    assert payload == {}


@pytest.mark.asyncio
async def test_gate_rechecks_provider_scope():
    """enabled_providers must be re-enforced at the gate, not only in pre-call."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox(), enabled_providers=["openai"])
    response = FakeResponse(output=[_function_call_item(name=LITELLM_CODE_EXECUTION_TOOL_NAME)])

    should_run, _ = await logger.async_should_run_agentic_loop(
        response=response,
        model="claude-x",
        messages=[{"role": "user", "content": "x"}],
        tools=[],
        stream=False,
        custom_llm_provider="anthropic",
        kwargs={_ACTIVE_KEY: True},
    )

    assert should_run is False


@pytest.mark.asyncio
async def test_chat_completion_gate_detects_code_execution_tool_call():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    response = {"choices": [{"message": {"tool_calls": [_chat_function_call_item(call_id="call_123")]}}]}

    should_run, payload = await logger.async_should_run_agentic_loop(
        response=response,
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        tools=[],
        stream=False,
        custom_llm_provider="openai",
        kwargs={
            _ACTIVE_KEY: True,
            "_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE,
        },
    )

    assert should_run is True
    assert payload["tool_calls"][0]["id"] == "call_123"
    assert payload["tool_calls"][0]["arguments"] == '{"code":"print(40 + 2)"}'


@pytest.mark.asyncio
async def test_chat_completion_gate_refuses_without_server_active_marker():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    response = {"choices": [{"message": {"tool_calls": [_chat_function_call_item()]}}]}

    should_run, payload = await logger.async_should_run_agentic_loop(
        response=response,
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        tools=[],
        stream=False,
        custom_llm_provider="openai",
        kwargs={"_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE},
    )

    assert should_run is False
    assert payload == {}


@pytest.mark.asyncio
async def test_chat_completion_build_plan_runs_code_and_appends_tool_message():
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    native_chat_tool = {"type": "code_interpreter", "container": {"type": "auto"}}

    plan = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "id": "call_1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"print(40 + 2)"}',
                }
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response={"choices": [{"message": {"tool_calls": [_chat_function_call_item()]}}]},
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={
            "tools": [native_chat_tool],
            "tool_choice": {"type": "code_interpreter", "container": {"type": "auto"}},
            "temperature": 0,
        },
        logging_obj=FakeLogging(litellm_call_id="k1"),
        stream=False,
        kwargs={
            "acompletion": True,
            "litellm_call_id": "k1",
            _ACTIVE_KEY: True,
            _SANDBOX_KEY: "sbxkey1",
            "_code_interpreter_interception_converted_stream": True,
            "_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE,
        },
    )

    assert sandbox.run_calls[0]["code"] == "print(40 + 2)"
    patch = plan.request_patch
    assert patch is not None
    assert patch.tools == [
        {
            "type": "function",
            "function": {
                "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                "description": "Execute python code in a sandbox and return stdout.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        }
    ]
    assert patch.optional_params == {"temperature": 0}
    assert patch.kwargs == {
        "litellm_call_id": "k1",
        _ACTIVE_KEY: True,
        _SANDBOX_KEY: "sbxkey1",
        "_code_interpreter_interception_converted_stream": True,
        "_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE,
    }
    assert patch.messages is not None
    assert patch.messages[-2]["role"] == "assistant"
    assert patch.messages[-2]["tool_calls"][0]["id"] == "call_1"
    assert patch.messages[-1] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "42",
    }
    assert plan.metadata["code_interpreter_calls"][0]["code"] == "print(40 + 2)"


@pytest.mark.asyncio
async def test_chat_completion_build_plan_keeps_an_allowed_tools_choice_without_forcing_another_call():
    allowed: Final = [
        {"type": "function", "function": {"name": LITELLM_CODE_EXECUTION_TOOL_NAME}},
        {"type": "function", "function": {"name": "get_time"}},
    ]
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox(stdout="42"))

    plan: Final = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {"id": "call_1", "name": LITELLM_CODE_EXECUTION_TOOL_NAME, "arguments": '{"code":"print(1)"}'}
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response={"choices": [{"message": {"tool_calls": [_chat_function_call_item()]}}]},
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={
            "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
            "tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": allowed}},
        },
        logging_obj=FakeLogging(litellm_call_id="k1"),
        stream=False,
        kwargs={
            "acompletion": True,
            "litellm_call_id": "k1",
            _ACTIVE_KEY: True,
            _SANDBOX_KEY: "sbxkey1",
            "_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE,
        },
    )

    assert plan.request_patch is not None
    assert plan.request_patch.optional_params == {
        "tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": allowed}}
    }


@pytest.mark.asyncio
async def test_pre_call_strips_client_forged_marker_on_initial_request():
    """A client cannot pre-set the active marker on the original request: with no
    native code_interpreter tool, any client-supplied interception markers in
    litellm_metadata are scrubbed and the active flag in kwargs is cleared."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "web_search"}],
        "custom_llm_provider": "openai",
        _ACTIVE_KEY: True,
        "litellm_metadata": {
            _ACTIVE_KEY: True,
            _SANDBOX_KEY: "client-forged",
            "safe_user_value": "kept",
        },
    }

    await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aresponses)

    assert _ACTIVE_KEY not in kwargs, (
        "no native code_interpreter tool was present, so a client-supplied active marker must be cleared"
    )
    assert kwargs["litellm_metadata"] == {"safe_user_value": "kept"}


@pytest.mark.asyncio
async def test_pre_call_strips_forged_loop_controls_then_mints_own_markers():
    """On an INITIAL request (no server-set _agentic_loop_depth) a client cannot
    smuggle loop-control state: forged _agentic_loop_depth / max_agentic_loops and
    interception markers in litellm_metadata are stripped before the interceptor
    activates, so the only interception markers that survive are the ones the
    server mints for the converted code_interpreter tool."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "openai",
        "litellm_metadata": {
            _ACTIVE_KEY: True,
            _SANDBOX_KEY: "client-forged",
            "_agentic_loop_depth": 99,
            "max_agentic_loops": 999,
            "safe_user_value": "kept",
        },
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

    assert result is not None
    metadata = result["litellm_metadata"]
    assert metadata["safe_user_value"] == "kept"
    assert "_agentic_loop_depth" not in metadata, "forged loop depth must be stripped"
    assert "max_agentic_loops" not in metadata, "forged loop cap must be stripped"
    assert metadata[_ACTIVE_KEY] is True
    assert metadata[_SANDBOX_KEY] == result[_SANDBOX_KEY]
    assert metadata[_SANDBOX_KEY] != "client-forged", (
        "the surviving sandbox key must be the server-minted one, not the forged value the client supplied"
    )


@pytest.mark.asyncio
async def test_pre_call_preserves_marker_on_server_followup():
    """On a server-driven followup (depth>0) the marker is trusted and kept."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "function", "name": LITELLM_CODE_EXECUTION_TOOL_NAME}],
        "custom_llm_provider": "openai",
        "_agentic_loop_depth": 1,
        _ACTIVE_KEY: True,
    }

    await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aresponses)

    assert kwargs.get(_ACTIVE_KEY) is True, (
        "the server-set marker must survive followup requests so multi-round code execution keeps working"
    )


@pytest.mark.asyncio
async def test_sandbox_deleted_after_loop_completes():
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    plan = await _build_plan(logger, sandbox, call_id="k1")
    assert sandbox.create_calls, "sandbox must be created during the loop"
    assert not sandbox.delete_calls, "sandbox must outlive the loop until the final hook"

    await logger.async_post_agentic_loop_response_hook(
        response=FakeResponse(output=[{"type": "message", "content": []}]),
        plan=plan,
        kwargs={},
    )

    assert len(sandbox.delete_calls) == 1, (
        "the sandbox must be deleted once the final response is assembled, otherwise it keeps running and billing"
    )
    assert "sbxkey1" not in logger._container_cache


@pytest.mark.asyncio
async def test_post_hook_delete_is_idempotent_across_loop_levels():
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    plan = await _build_plan(logger, sandbox, call_id="k1")
    response = FakeResponse(output=[{"type": "message", "content": []}])

    await logger.async_post_agentic_loop_response_hook(response=response, plan=plan, kwargs={})
    await logger.async_post_agentic_loop_response_hook(response=response, plan=plan, kwargs={})

    assert len(sandbox.delete_calls) == 1, (
        "deleting an already-removed container must be a no-op so unwinding loop levels do not double-delete"
    )


@pytest.mark.asyncio
async def test_a_failed_code_run_still_deletes_its_sandbox_once_the_loop_ends():
    class RaisingSandbox(FakeSandbox):
        async def arun_code(self, *, container, code, **kwargs):
            raise ValueError("output exceeded cap")

    sandbox = RaisingSandbox()
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    plan = await _build_plan(logger, sandbox, call_id="k1")
    await logger.async_agentic_loop_cleanup_hook(plan=plan, kwargs={})

    assert len(sandbox.create_calls) == 1
    assert len(sandbox.delete_calls) == 1
    assert "sbxkey1" not in logger._container_cache


@pytest.mark.asyncio
async def test_cleanup_hook_deletes_sandbox():
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    plan = await _build_plan(logger, sandbox, call_id="k1")

    await logger.async_agentic_loop_cleanup_hook(plan=plan, kwargs={})

    assert len(sandbox.delete_calls) == 1, (
        "the cleanup hook must delete the sandbox so a rerun failure cannot leak a running container"
    )
    assert "sbxkey1" not in logger._container_cache


@pytest.mark.asyncio
async def test_cleanup_hook_is_idempotent_with_post_hook():
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    plan = await _build_plan(logger, sandbox, call_id="k1")

    await logger.async_post_agentic_loop_response_hook(
        response=FakeResponse(output=[{"type": "message", "content": []}]),
        plan=plan,
        kwargs={},
    )
    await logger.async_agentic_loop_cleanup_hook(plan=plan, kwargs={})

    assert len(sandbox.delete_calls) == 1, (
        "cleanup running in finally after the success-path post hook already deleted the sandbox must not double-delete"
    )


@pytest.mark.asyncio
async def test_responses_plan_cleans_up_sandbox_when_followup_raises():
    """If the agentic rerun fails, _execute_responses_agentic_plan must still
    invoke the cleanup hook so the sandbox is not left running."""
    import litellm
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
    from litellm.types.integrations.custom_logger import (
        AgenticLoopPlan,
        AgenticLoopRequestPatch,
    )

    cleanup_calls = []

    class CleanupCallback(CustomLogger):
        async def async_post_agentic_loop_response_hook(self, response, plan, kwargs):
            return response

        async def async_agentic_loop_cleanup_hook(self, plan, kwargs):
            cleanup_calls.append(plan)

    plan = AgenticLoopPlan(
        run_agentic_loop=True,
        request_patch=AgenticLoopRequestPatch(model="gpt-5", messages=[{"role": "user", "content": "x"}]),
        metadata={"sandbox_key": "sbxkey1"},
    )

    original = litellm.aresponses

    async def _boom(*args, **kwargs):
        raise RuntimeError("upstream blew up")

    litellm.aresponses = _boom
    try:
        with pytest.raises(RuntimeError, match="upstream blew up"):
            await BaseLLMHTTPHandler()._execute_responses_agentic_plan(
                plan=plan,
                model="gpt-5",
                response_api_optional_request_params={},
                logging_obj=FakeLogging(litellm_call_id="k1"),
                kwargs={},
                depth=0,
                max_loops=3,
                fingerprints=[],
                fingerprint="fp",
                callback=CleanupCallback(),
            )
    finally:
        litellm.aresponses = original

    assert cleanup_calls == [plan], (
        "cleanup hook must run in finally even when the rerun raises, otherwise "
        "the sandbox keeps running until the prune TTL"
    )


@pytest.mark.asyncio
async def test_run_code_does_not_re_resolve_registry(monkeypatch):
    """Params resolved once at create time must be reused for running code, so a
    registry clear between create and run cannot turn into a create-then-fail."""
    import litellm
    from litellm.sandbox import sandbox_tools

    sandbox_tools.register_sandbox_tools(
        [
            {
                "sandbox_tool_name": "e2b_default",
                "litellm_params": {"sandbox_provider": "e2b", "api_key": "sk-x"},
            }
        ]
    )

    create_kwargs = {}
    run_kwargs = {}

    async def fake_acreate_sandbox(**kwargs):
        create_kwargs.update(kwargs)
        return FakeHandle()

    async def fake_arun_code(**kwargs):
        run_kwargs.update(kwargs)
        return CodeExecutionResult(stdout="ok")

    monkeypatch.setattr(litellm, "acreate_sandbox", fake_acreate_sandbox)
    monkeypatch.setattr(litellm, "arun_code", fake_arun_code)

    logger = CodeInterpreterInterceptionLogger(sandbox_tool_name="e2b_default")
    try:
        container, params = await logger._get_or_create_container(cache_key="k1")
        assert params is not None and params["sandbox_provider"] == "e2b"

        sandbox_tools.clear_sandbox_tools()

        stdout = await logger._run_tool_call(container=container, params=params, arguments='{"code":"print(1)"}')
    finally:
        sandbox_tools.clear_sandbox_tools()

    assert stdout == "ok", "run must succeed using the params captured at create time"
    assert run_kwargs["provider"] == "e2b"


@pytest.mark.asyncio
async def test_run_tool_call_surfaces_execution_error():
    """A sandbox execution error must be fed back to the model as a labelled
    string, not raised, so the agentic loop can react to it."""

    class ErroringSandbox(FakeSandbox):
        async def arun_code(self, *, container, code, **kwargs):
            self.run_calls.append({"container": container, "code": code})
            return CodeExecutionResult(stdout="", error={"name": "ValueError", "value": "boom"})

    sandbox = ErroringSandbox()
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    container = await logger._create_container()

    stdout = await logger._run_tool_call(
        container=container[0], params=None, arguments='{"code":"raise ValueError(1)"}'
    )

    assert stdout == "[execution error] boom"


@pytest.mark.asyncio
async def test_run_tool_call_reports_unparseable_arguments():
    """Malformed tool arguments must produce a parse error string the model can
    see rather than crashing the interceptor."""
    sandbox = FakeSandbox()
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    container = await logger._create_container()

    stdout = await logger._run_tool_call(container=container[0], params=None, arguments="not-json")

    assert stdout == "[invalid tool arguments: could not parse code]"
    assert not sandbox.run_calls, "code must not run when arguments cannot be parsed"


@pytest.mark.asyncio
async def test_pre_call_skips_provider_outside_scope():
    """enabled_providers must filter the pre-call conversion so a request to an
    out-of-scope provider is left untouched."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox(), enabled_providers=["openai"])
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "anthropic",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.aresponses)

    assert result is None
    assert kwargs["tools"][0]["type"] == "code_interpreter", "tool must be untouched"
    assert _ACTIVE_KEY not in kwargs


@pytest.mark.asyncio
async def test_resolve_provider_falls_back_to_model_lookup():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())

    assert logger._resolve_provider({"custom_llm_provider": "openai"}) == "openai"
    assert logger._resolve_provider({"model": "gpt-5"}) == "openai"
    assert logger._resolve_provider({"model": 123}) is None
    assert logger._resolve_provider({"model": "no-such-provider-xyz"}) is None


@pytest.mark.asyncio
async def test_create_container_without_sandbox_raises():
    """The registry path must raise a clear error when no sandbox is resolvable
    instead of silently creating nothing."""
    logger = CodeInterpreterInterceptionLogger(sandbox_tool_name="missing")

    with pytest.raises(ValueError, match="no sandbox available"):
        await logger._create_container()


@pytest.mark.asyncio
async def test_run_code_without_params_raises():
    logger = CodeInterpreterInterceptionLogger(sandbox_tool_name="missing")

    with pytest.raises(ValueError, match="no sandbox available to run code"):
        await logger._run_code(container=FakeHandle(), params=None, code="print(1)")


@pytest.mark.asyncio
async def test_delete_container_swallows_errors():
    """A delete failure must not propagate; the request already succeeded."""

    class FailingDeleteSandbox(FakeSandbox):
        async def adelete_sandbox(self, *, container, **kwargs):
            raise RuntimeError("e2b unreachable")

    sandbox = FailingDeleteSandbox()
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    container, params = await logger._create_container()

    await logger._delete_container(container=container, params=params)


@pytest.mark.asyncio
async def test_prune_expired_cache_deletes_underlying_container():
    """Expired cache entries must have their sandbox deleted, not just dropped,
    otherwise an orphaned sandbox keeps running."""
    import litellm.integrations.code_interpreter_interception.handler as handler_mod

    sandbox = FakeSandbox()
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    container, params = await logger._create_container()
    logger._container_cache["old"] = (
        container,
        params,
        time.time() - handler_mod._CACHE_TTL_SECONDS - 1,
        None,
    )

    await logger._prune_expired_cache()

    assert "old" not in logger._container_cache
    assert len(sandbox.delete_calls) == 1, "expired sandbox must be deleted"


@pytest.mark.asyncio
async def test_normalize_messages_handles_str_and_unknown():
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())

    assert logger._normalize_messages("hi") == [{"role": "user", "content": "hi"}]
    assert logger._normalize_messages([{"role": "user"}]) == [{"role": "user"}]
    assert logger._normalize_messages(42) == []


def test_from_config_yaml_reads_fields():
    cfg = {
        "enabled": False,
        "enabled_providers": ["openai"],
        "sandbox_tool_name": "e2b_default",
    }
    logger = CodeInterpreterInterceptionLogger.from_config_yaml(cfg)

    assert logger.enabled is False
    assert logger.enabled_providers == ["openai"]
    assert logger.sandbox_tool_name == "e2b_default"


def test_initialize_from_proxy_config_prefers_litellm_settings():
    logger = CodeInterpreterInterceptionLogger.initialize_from_proxy_config(
        litellm_settings={
            "code_interpreter_interception_params": {
                "enabled_providers": ["openai"],
                "sandbox_tool_name": "e2b_default",
            }
        },
        callback_specific_params={},
    )

    assert logger.enabled_providers == ["openai"]
    assert logger.sandbox_tool_name == "e2b_default"


@pytest.mark.asyncio
async def test_build_plan_handles_dict_shaped_response():
    """A responses payload delivered as a plain dict (not an object) must flow
    through detection, execution, and re-injection the same as the typed form."""
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    dict_response = {"output": [_function_call_item()]}

    plan = await logger.async_build_agentic_loop_plan(
        tools={"tool_calls": logger._extract_code_execution_tool_calls(dict_response)},
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response=dict_response,
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id="k1"),
        stream=False,
        kwargs={"litellm_call_id": "k1", _SANDBOX_KEY: "sbxkey1"},
    )

    assert sandbox.run_calls, "code must run for a dict-shaped response"
    assert plan.metadata["code_interpreter_calls"][0]["code"] == "print(40 + 2)"

    out = await logger.async_post_agentic_loop_response_hook(
        response={"output": [{"type": "message", "content": []}]},
        plan=plan,
        kwargs={},
    )

    assert [item.get("type") for item in out["output"]] == [
        "code_interpreter_call",
        "message",
    ], "the dict-shaped response must get the code_interpreter_call re-injected"


@pytest.mark.asyncio
async def test_extract_tool_calls_reads_object_attributes():
    """Detection must work when output items are objects with attributes, not
    only dicts."""

    class Item:
        def __init__(self):
            self.type = "function_call"
            self.name = LITELLM_CODE_EXECUTION_TOOL_NAME
            self.call_id = "c9"
            self.arguments = '{"code":"print(1)"}'

    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    calls = logger._extract_code_execution_tool_calls(FakeResponse(output=[Item()]))

    assert len(calls) == 1
    assert calls[0]["call_id"] == "c9"
    assert calls[0]["arguments"] == '{"code":"print(1)"}'


# ---------------------------------------------------------------------------
# Sticky session tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "tool_choice"),
    [
        (CallTypes.aresponses, {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "code_interpreter"}]}),
        (
            CallTypes.acompletion,
            {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "code_interpreter"}]}},
        ),
    ],
)
async def test_pre_call_lets_an_allowed_tools_choice_listing_code_interpreter_allow_the_run(
    call_type: CallTypes, tool_choice: dict[str, object]
):
    logger: Final = CodeInterpreterInterceptionLogger()

    result: Final = TypeAdapter(dict[str, object]).validate_python(
        await logger.async_pre_call_deployment_hook(
            {
                "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
                "tool_choice": tool_choice,
                "custom_llm_provider": "openai",
            },
            call_type,
        )
    )

    assert tool_calls_the_choice_excludes(result["tool_choice"], (LITELLM_CODE_EXECUTION_TOOL_NAME, "get_weather")) == (
        "get_weather",
    )


@pytest.mark.asyncio
async def test_pre_call_uses_session_id_from_metadata_as_sandbox_key():
    """When session_id is in request metadata, it becomes the sandbox key so the
    container is shared across requests in the same session."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_id = "conv-abc-123"
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "openai",
        "metadata": {"session_id": session_id},
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

    assert result is not None
    assert result[_SANDBOX_KEY] == session_id
    assert result[_SESSION_SCOPED_KEY] is True
    assert result["litellm_metadata"][_SANDBOX_KEY] == session_id
    assert result["litellm_metadata"][_SESSION_SCOPED_KEY] is True


@pytest.mark.asyncio
async def test_pre_call_uses_session_id_from_litellm_metadata():
    """session_id in litellm_metadata also works as the sticky key."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_id = "sess-xyz-789"
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "openai",
        "litellm_metadata": {"session_id": session_id},
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

    assert result is not None
    assert result[_SANDBOX_KEY] == session_id
    assert result[_SESSION_SCOPED_KEY] is True


@pytest.mark.asyncio
async def test_pre_call_without_session_id_still_mints_random_key():
    """Requests without a session_id still get a server-minted random sandbox key."""
    logger = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    kwargs = {
        "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
        "custom_llm_provider": "openai",
    }

    result = await logger.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

    assert result is not None
    assert _SESSION_SCOPED_KEY not in result or result[_SESSION_SCOPED_KEY] is False
    assert len(result[_SANDBOX_KEY]) >= 16


@pytest.mark.asyncio
async def test_session_scoped_sandbox_survives_agentic_loop_cleanup():
    """A session-scoped sandbox must NOT be deleted by the cleanup or post hooks;
    it needs to persist across requests within the same session."""
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    session_id = "conv-persist-me"

    plan = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"x = 10"}',
                }
            ]
        },
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "set x"}],
        response=FakeResponse(output=[_function_call_item()]),
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id="k1"),
        stream=False,
        kwargs={
            "litellm_call_id": "k1",
            _SANDBOX_KEY: session_id,
            _SESSION_SCOPED_KEY: True,
        },
    )

    assert plan.metadata["is_session_scoped"] is True

    await logger.async_post_agentic_loop_response_hook(
        response=FakeResponse(output=[{"type": "message", "content": []}]),
        plan=plan,
        kwargs={},
    )
    await logger.async_agentic_loop_cleanup_hook(plan=plan, kwargs={})

    assert not sandbox.delete_calls, (
        "session-scoped sandbox must not be deleted after a single agentic loop; "
        "it must persist for the next request in the session"
    )
    assert session_id in logger._container_cache, "session-scoped container must remain in cache after loop ends"


@pytest.mark.asyncio
async def test_session_scoped_sandbox_reused_across_sequential_requests():
    """Two sequential requests with the same session_id must share one container,
    confirming state (e.g. assigned variables) can persist across HTTP requests."""
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    session_id = "conv-reuse-me"

    common_plan_args = dict(
        tools={
            "tool_calls": [
                {
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"print(1)"}',
                }
            ]
        },
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "x"}],
        response=FakeResponse(output=[_function_call_item()]),
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        stream=False,
    )
    session_kwargs = {_SANDBOX_KEY: session_id, _SESSION_SCOPED_KEY: True}

    plan1 = await logger.async_build_agentic_loop_plan(
        logging_obj=FakeLogging(litellm_call_id="req1"),
        kwargs={"litellm_call_id": "req1", **session_kwargs},
        **common_plan_args,
    )
    await logger.async_post_agentic_loop_response_hook(
        response=FakeResponse(output=[{"type": "message", "content": []}]),
        plan=plan1,
        kwargs={},
    )

    plan2 = await logger.async_build_agentic_loop_plan(
        logging_obj=FakeLogging(litellm_call_id="req2"),
        kwargs={"litellm_call_id": "req2", **session_kwargs},
        **common_plan_args,
    )
    await logger.async_post_agentic_loop_response_hook(
        response=FakeResponse(output=[{"type": "message", "content": []}]),
        plan=plan2,
        kwargs={},
    )

    assert len(sandbox.create_calls) == 1, (
        "a single container must serve both requests in the same session; "
        "two creates means state cannot persist between requests"
    )
    assert len(sandbox.delete_calls) == 0, "the session container must still be alive after both requests complete"


@pytest.mark.asyncio
async def test_non_session_sandbox_still_deleted_after_loop():
    """Without a session_id, the existing per-request ephemeral behavior is unchanged."""
    sandbox = FakeSandbox(stdout="42")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    plan = await _build_plan(logger, sandbox, call_id="k1")
    await logger.async_post_agentic_loop_response_hook(
        response=FakeResponse(output=[{"type": "message", "content": []}]),
        plan=plan,
        kwargs={},
    )

    assert len(sandbox.delete_calls) == 1, "non-session sandbox must still be cleaned up after each request"


_PROXY_ROUTES: Final = (
    pytest.param(
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "run it"}]},
        CallTypes.acompletion,
        id="chat_completions",
    ),
    pytest.param("/v1/responses", {"input": "run it"}, CallTypes.aresponses, id="responses"),
)


_KEY_A: Final = UserAPIKeyAuth(api_key="hash-key-a")
_KEY_B: Final = UserAPIKeyAuth(api_key="hash-key-b")


def _proxy_request(route: str, headers: tuple[tuple[bytes, bytes], ...] = ()) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "path": route,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), *headers],
            "client": ("127.0.0.1", 50000),
            "server": ("localhost", 4000),
        }
    )


async def _proxy_hooked_kwargs(
    logger: CodeInterpreterInterceptionLogger,
    route: str,
    body: Mapping[str, object],
    call_type: CallTypes,
    caller: UserAPIKeyAuth,
) -> dict[str, object]:
    data: Final = await add_litellm_data_to_request(
        data={
            "model": "gpt-5",
            "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
            "custom_llm_provider": "openai",
            **body,
        },
        request=_proxy_request(route),
        user_api_key_dict=caller,
        proxy_config=ProxyConfig(),
        general_settings={},
    )
    hooked: Final = await logger.async_pre_call_deployment_hook(data, call_type)
    assert hooked is not None
    return hooked


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_proxy_keys_sharing_a_session_id_get_separate_sandboxes(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}

    key_a: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, _KEY_A)
    key_a_again: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, _KEY_A)
    key_b: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, _KEY_B)

    assert key_a[_SESSION_SCOPED_KEY] is True and key_b[_SESSION_SCOPED_KEY] is True
    assert key_a[_SANDBOX_KEY] == key_a_again[_SANDBOX_KEY]
    assert key_a[_SANDBOX_KEY] != key_b[_SANDBOX_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_a_key_and_session_id_that_join_into_another_callers_pair_get_a_separate_sandbox(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())

    async def sandbox_key(api_key: str, session_id: str) -> object:
        session_body: Final = {**body, "metadata": {"session_id": session_id}}
        caller: Final = UserAPIKeyAuth(api_key=api_key)
        return (await _proxy_hooked_kwargs(logger, route, session_body, call_type, caller))[_SANDBOX_KEY]

    assert await sandbox_key("tenant:a", "notebook") != await sandbox_key("tenant", "a:notebook")


@pytest.mark.asyncio
async def test_direct_sdk_calls_passing_different_user_api_key_hashes_get_separate_session_sandboxes():
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())

    async def sandbox_key(user_api_key_hash: str) -> object:
        hooked: Final = await logger.async_pre_call_deployment_hook(
            {
                "tools": [{"type": "code_interpreter"}],
                "custom_llm_provider": "openai",
                "metadata": {"session_id": "same-session-id"},
                "user_api_key_hash": user_api_key_hash,
            },
            CallTypes.acompletion,
        )
        assert hooked is not None
        return hooked[_SANDBOX_KEY]

    tenant_a: Final = await sandbox_key("hash-for-tenant-a")

    assert await sandbox_key("hash-for-tenant-a") == tenant_a
    assert await sandbox_key("hash-for-tenant-b") != tenant_a


class _SandboxKeyRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.sandbox_keys: list[object] = []

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        self.sandbox_keys.append(kwargs.get(_SANDBOX_KEY))
        return None


@pytest.mark.asyncio
async def test_every_queued_call_gets_a_fresh_sandbox_whoever_sends_the_session_id(
    monkeypatch: pytest.MonkeyPatch,
):
    from starlette.responses import Response

    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import async_queue_request

    recorder: Final = _SandboxKeyRecorder()
    interception: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    monkeypatch.setattr(litellm, "callbacks", [interception, recorder])
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "queued-model",
                    "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "unused", "mock_response": "ok"},
                }
            ],
            num_retries=0,
        ),
    )
    body: Final = json.dumps(
        {
            "model": "queued-model",
            "messages": [{"role": "user", "content": "run it"}],
            "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
            "metadata": {"session_id": "notebook"},
            "priority": 0,
        }
    ).encode()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def queue(caller: UserAPIKeyAuth) -> None:
        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/queue/chat/completions",
                "headers": [(b"content-type", b"application/json")],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
                "root_path": "",
            },
            receive,
        )
        await async_queue_request(request=request, fastapi_response=Response(), user_api_key_dict=caller)

    def key(api_key: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key=api_key, user_id="admin-1", user_role=LitellmUserRoles.PROXY_ADMIN)

    def login(user_id: str) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            token=f"session-of-{user_id}",
            key_alias="one-alias-for-every-login",
            is_session_token=True,
            user_id=user_id,
            user_role=LitellmUserRoles.PROXY_ADMIN,
        )

    for caller in (key("hash-key-a"), key("hash-key-a"), key("hash-key-b"), login("admin-1"), login("admin-2")):
        await queue(caller)

    assert all(isinstance(sandbox_key, str) and sandbox_key != "notebook" for sandbox_key in recorder.sandbox_keys)
    assert len(set(recorder.sandbox_keys)) == len(recorder.sandbox_keys) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_a_raw_bearer_token_stays_out_of_the_code_interpreter_request_metadata(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "notebook"}}
    raw_token: Final = "raw-bearer-token-on-an-open-proxy"
    caller: Final = UserAPIKeyAuth(api_key=raw_token)

    hooked: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, caller)
    stamped: Final = as_str_mapping(hooked["litellm_metadata"])

    assert stamped is not None and stamped[_SESSION_SCOPED_KEY] is True
    assert raw_token not in json.dumps([stamped[_SANDBOX_KEY], stamped[_SESSION_IDENTITY_KEY]])


def _cli_login(user_id: str) -> UserAPIKeyAuth:
    login: Final = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(
        ExperimentalUIJWTToken.get_cli_jwt_auth_token(
            LiteLLM_UserTable(user_id=user_id, user_email=user_id, user_role="internal_user")
        )
    )
    assert login is not None
    return login


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_two_cli_logins_of_one_user_sharing_a_session_id_get_separate_sandboxes(
    route: str, body: Mapping[str, object], call_type: CallTypes, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LITELLM_SALT_KEY", "salt-for-cli-login-tests")
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}
    first_login: Final = _cli_login("same-user")
    second_login: Final = _cli_login("same-user")

    first: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, first_login)
    first_again: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, first_login)
    second: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, second_login)

    assert first_login.key_alias == second_login.key_alias
    assert first[_SESSION_SCOPED_KEY] is True and second[_SESSION_SCOPED_KEY] is True
    assert first[_SANDBOX_KEY] == first_again[_SANDBOX_KEY]
    assert first[_SANDBOX_KEY] != second[_SANDBOX_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_jwt_callers_reuse_their_session_sandbox_per_user_and_team(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}

    async def sandbox_key(user_id: str, team_id: str) -> object:
        caller: Final = UserAPIKeyAuth(api_key=None, user_id=user_id, team_id=team_id)
        return (await _proxy_hooked_kwargs(logger, route, session_body, call_type, caller))[_SANDBOX_KEY]

    first: Final = await sandbox_key("jwt-user-1", "team-x")

    assert await sandbox_key("jwt-user-1", "team-x") == first
    assert await sandbox_key("jwt-user-1", "team-y") != first
    assert await sandbox_key("jwt-user-2", "team-x") != first


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_a_mapped_user_header_does_not_move_a_jwt_caller_into_another_users_sandbox(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())

    async def sandbox_key(user_id: str, attributed_user: str | None) -> object:
        headers: Final = () if attributed_user is None else ((b"x-openwebui-user-id", attributed_user.encode()),)
        data: Final = await add_litellm_data_to_request(
            data={
                "model": "gpt-5",
                "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
                "custom_llm_provider": "openai",
                **body,
                "metadata": {"session_id": "shared-session"},
            },
            request=_proxy_request(route, headers),
            user_api_key_dict=UserAPIKeyAuth(api_key=None, user_id=user_id, team_id="team-x"),
            proxy_config=ProxyConfig(),
            general_settings={
                "user_header_mappings": [{"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"}]
            },
        )
        hooked: Final = await logger.async_pre_call_deployment_hook(data, call_type)
        assert hooked is not None
        return hooked[_SANDBOX_KEY]

    first: Final = await sandbox_key("jwt-user-1", None)

    assert await sandbox_key("jwt-user-2", "jwt-user-1") != first
    assert await sandbox_key("jwt-user-1", "jwt-user-2") == first


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
@pytest.mark.parametrize("team_id", ("team-x", None))
async def test_jwt_callers_without_a_mapped_user_get_a_sandbox_per_token_subject(
    route: str, body: Mapping[str, object], call_type: CallTypes, team_id: str | None
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}

    async def sandbox_key(issuer: str, subject: str) -> object:
        caller: Final = UserAPIKeyAuth(api_key=None, team_id=team_id, jwt_claims={"iss": issuer, "sub": subject})
        return (await _proxy_hooked_kwargs(logger, route, session_body, call_type, caller))[_SANDBOX_KEY]

    first: Final = await sandbox_key("https://idp-one.example", "person-1")

    assert first is not None
    assert await sandbox_key("https://idp-one.example", "person-1") == first
    assert await sandbox_key("https://idp-one.example", "person-2") != first
    assert await sandbox_key("https://idp-two.example", "person-1") != first


def _oauth2_introspected(access_token: str, user_id: str | None, team_id: str | None) -> UserAPIKeyAuth:
    auth: Final = UserAPIKeyAuth(api_key=hash_token(access_token), user_id=user_id, team_id=team_id)
    auth.via_oauth2_introspection = True
    return auth


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_an_oauth2_user_keeps_their_session_sandbox_across_access_token_refreshes(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}

    async def sandbox_key(caller: UserAPIKeyAuth) -> object:
        return (await _proxy_hooked_kwargs(logger, route, session_body, call_type, caller))[_SANDBOX_KEY]

    first: Final = await sandbox_key(_oauth2_introspected("access-token-1", "oauth-user-1", "team-x"))

    assert await sandbox_key(_oauth2_introspected("access-token-2", "oauth-user-1", "team-x")) == first
    assert await sandbox_key(_oauth2_introspected("access-token-3", "oauth-user-2", "team-x")) != first


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_an_oauth2_token_with_no_mapped_user_or_team_keeps_a_sandbox_per_token(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}

    async def sandbox_key(access_token: str) -> object:
        caller: Final = _oauth2_introspected(access_token, None, None)
        return (await _proxy_hooked_kwargs(logger, route, session_body, call_type, caller))[_SANDBOX_KEY]

    first: Final = await sandbox_key("access-token-1")

    assert await sandbox_key("access-token-1") == first
    assert await sandbox_key("access-token-2") != first


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
@pytest.mark.parametrize("field", ("user_email", "org_id"))
async def test_a_caller_known_only_by_email_or_org_keeps_a_session_sandbox_of_its_own(
    route: str, body: Mapping[str, object], call_type: CallTypes, field: str
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}

    async def sandbox_key(value: str) -> object:
        caller: Final = UserAPIKeyAuth.model_validate({"api_key": None, field: value})
        return (await _proxy_hooked_kwargs(logger, route, session_body, call_type, caller))[_SANDBOX_KEY]

    first: Final = await sandbox_key("first@example.com")

    assert await sandbox_key("first@example.com") == first
    assert await sandbox_key("second@example.com") != first


@pytest.mark.asyncio
async def test_a_guardrail_adding_litellm_metadata_keeps_a_keys_chat_session_sandbox():
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())

    async def sandbox_key(caller: UserAPIKeyAuth, *, guarded: bool) -> object:
        data: Final = await add_litellm_data_to_request(
            data={
                "model": "gpt-5",
                "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}],
                "custom_llm_provider": "openai",
                "messages": [{"role": "user", "content": "run it"}],
                "metadata": {"session_id": "shared-session"},
            },
            request=_proxy_request("/v1/chat/completions"),
            user_api_key_dict=caller,
            proxy_config=ProxyConfig(),
            general_settings={},
        )
        if guarded:
            _ensure_litellm_metadata(data, caller)
        hooked: Final = await logger.async_pre_call_deployment_hook(data, CallTypes.acompletion)
        assert hooked is not None
        return hooked[_SANDBOX_KEY]

    unguarded: Final = await sandbox_key(_KEY_A, guarded=False)

    assert await sandbox_key(_KEY_A, guarded=True) == unguarded
    assert await sandbox_key(_KEY_B, guarded=True) != unguarded


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_a_key_hash_in_the_request_body_does_not_pick_the_sandbox(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox())
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}
    forged_body: Final = {
        **body,
        "user_api_key_hash": "hash-key-a",
        "metadata": {
            "session_id": "shared-session",
            "user_api_key_hash": "hash-key-a",
            "user_api_key_auth": {"api_key": "hash-key-a"},
        },
        "litellm_metadata": {"user_api_key_hash": "hash-key-a", "user_api_key_auth": {"api_key": "hash-key-a"}},
    }

    honest: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, _KEY_B)
    forged: Final = await _proxy_hooked_kwargs(logger, route, forged_body, call_type, _KEY_B)

    assert forged[_SANDBOX_KEY] == honest[_SANDBOX_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_a_proxy_call_without_a_key_identity_gets_a_fresh_sandbox(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    sandbox: Final = FakeSandbox()
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    session_body: Final = {**body, "metadata": {"session_id": "shared-session"}}

    first: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, UserAPIKeyAuth())
    second: Final = await _proxy_hooked_kwargs(logger, route, session_body, call_type, UserAPIKeyAuth())

    assert first[_SANDBOX_KEY] != second[_SANDBOX_KEY]
    plan: Final = await _build_plan_from_kwargs(logger, first)
    await logger.async_post_agentic_loop_response_hook(
        response=FakeResponse(output=[{"type": "message", "content": []}]), plan=plan, kwargs={}
    )
    assert len(sandbox.delete_calls) == 1


class _NumberedSandbox(FakeSandbox):
    async def acreate_sandbox(self, **kwargs: object):
        self.create_calls.append(kwargs)
        return FakeHandle(sandbox_id=f"sbx_{len(self.create_calls)}")


async def _build_plan_from_kwargs(logger: CodeInterpreterInterceptionLogger, kwargs: dict[str, object]):
    return await logger.async_build_agentic_loop_plan(
        tools={"tool_calls": [_function_call_item()]},
        model="gpt-5",
        messages=[{"role": "user", "content": "run it"}],
        response=FakeResponse(output=[_function_call_item()]),
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id=uuid.uuid4().hex),
        stream=False,
        kwargs=kwargs,
    )


def _plan_container_id(plan: AgenticLoopPlan) -> object:
    return plan.metadata["code_interpreter_calls"][0]["container_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_another_keys_session_churn_does_not_evict_a_keys_session_sandbox(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    from litellm.integrations.code_interpreter_interception.handler import _SESSION_SCOPED_PER_WORKER_CAP

    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=_NumberedSandbox())
    loop_surface: Final = (
        {"_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE} if call_type == CallTypes.acompletion else {}
    )

    async def session_container(caller: UserAPIKeyAuth, session_id: str) -> object:
        kwargs: Final = await _proxy_hooked_kwargs(
            logger, route, {**body, "metadata": {"session_id": session_id}}, call_type, caller
        )
        return _plan_container_id(await _build_plan_from_kwargs(logger, {**kwargs, **loop_surface}))

    first: Final = await session_container(_KEY_A, "a-session")
    for index in range(_SESSION_SCOPED_PER_WORKER_CAP):
        await session_container(_KEY_B, f"b-session-{index}")

    assert await session_container(_KEY_A, "a-session") == first


async def _responses_session_container(
    logger: CodeInterpreterInterceptionLogger, caller: UserAPIKeyAuth, session_id: str
) -> object:
    kwargs: Final = await _proxy_hooked_kwargs(
        logger,
        "/v1/responses",
        {"input": "run it", "metadata": {"session_id": session_id}},
        CallTypes.aresponses,
        caller,
    )
    return _plan_container_id(await _build_plan_from_kwargs(logger, kwargs))


@pytest.mark.asyncio
async def test_a_key_switching_sessions_on_a_full_worker_keeps_both_while_another_key_holds_the_most():
    sandbox: Final = _NumberedSandbox()
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    a_oldest: Final = await _responses_session_container(logger, _KEY_A, "a-session-0")
    for index in range(1, 9):
        await _responses_session_container(logger, _KEY_A, f"a-session-{index}")
    b_first: Final = await _responses_session_container(logger, _KEY_B, "b-session-1")
    b_second: Final = await _responses_session_container(logger, _KEY_B, "b-session-2")

    assert await _responses_session_container(logger, _KEY_B, "b-session-1") == b_first
    assert await _responses_session_container(logger, _KEY_B, "b-session-2") == b_second
    assert len(sandbox.create_calls) == 11
    assert [call["container"].id for call in sandbox.delete_calls] == [a_oldest]


@pytest.mark.asyncio
async def test_a_key_at_an_even_share_of_a_full_worker_replaces_its_own_oldest_session():
    sandbox: Final = _NumberedSandbox()
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    a_sessions: Final = tuple(
        [await _responses_session_container(logger, _KEY_A, f"a-session-{index}") for index in range(5)]
    )
    b_oldest: Final = await _responses_session_container(logger, _KEY_B, "b-session-0")
    for index in range(1, 6):
        await _responses_session_container(logger, _KEY_B, f"b-session-{index}")

    assert [call["container"].id for call in sandbox.delete_calls] == [b_oldest]
    assert tuple(
        [await _responses_session_container(logger, _KEY_A, f"a-session-{index}") for index in range(5)]
    ) == a_sessions



class _NumberedSandboxWithAHeldRun(_NumberedSandbox):
    def __init__(self) -> None:
        super().__init__()
        self.held_container_id: str | None = None
        self.held_run_started = asyncio.Event()
        self.release_held_run = asyncio.Event()

    async def arun_code(self, *, container: FakeHandle, code: str, **kwargs: object) -> CodeExecutionResult:
        if container.id == self.held_container_id:
            self.held_run_started.set()
            await self.release_held_run.wait()
        if any(call["container"] is container for call in self.delete_calls):
            raise TimeoutError("sandbox was deleted")
        return await super().arun_code(container=container, code=code)


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "body", "call_type"), _PROXY_ROUTES)
async def test_a_full_worker_evicts_an_idle_session_sandbox_before_one_still_running_code(
    route: str, body: Mapping[str, object], call_type: CallTypes
):
    sandbox: Final = _NumberedSandboxWithAHeldRun()
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    loop_surface: Final = (
        {"_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE} if call_type == CallTypes.acompletion else {}
    )

    async def run_in_session(caller: UserAPIKeyAuth, session_id: str) -> AgenticLoopPlan:
        kwargs: Final = await _proxy_hooked_kwargs(
            logger, route, {**body, "metadata": {"session_id": session_id}}, call_type, caller
        )
        return await _build_plan_from_kwargs(logger, {**kwargs, **loop_surface})

    a_sessions: Final = tuple(
        [_plan_container_id(await run_in_session(_KEY_A, f"a-session-{index}")) for index in range(9)]
    )
    await run_in_session(_KEY_B, "b-session-1")
    sandbox.held_container_id = a_sessions[0]
    long_run: Final = asyncio.create_task(run_in_session(_KEY_A, "a-session-0"))
    await sandbox.held_run_started.wait()
    for index in range(1, 9):
        await run_in_session(_KEY_A, f"a-session-{index}")
    await run_in_session(_KEY_B, "b-session-2")
    sandbox.release_held_run.set()
    long_plan: Final = await long_run

    assert [call["container"].id for call in sandbox.delete_calls] == [a_sessions[1]]
    assert long_plan.metadata["code_interpreter_calls"][0]["status"] == "completed"

    await run_in_session(_KEY_B, "b-session-3")

    assert [call["container"].id for call in sandbox.delete_calls] == [a_sessions[1], a_sessions[0]]


@pytest.mark.asyncio
async def test_eleven_keys_on_one_worker_keep_at_most_ten_live_session_sandboxes():
    worker_ceiling: Final = 10
    sandbox: Final = _NumberedSandbox()
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    async def open_session(key_hash: str) -> object:
        kwargs: Final = await _proxy_hooked_kwargs(
            logger,
            "/v1/responses",
            {"input": "run it", "metadata": {"session_id": "session-0"}},
            CallTypes.aresponses,
            UserAPIKeyAuth(api_key=key_hash),
        )
        return _plan_container_id(await _build_plan_from_kwargs(logger, kwargs))

    oldest: Final = await open_session("hash-key-0")
    for key_index in range(1, worker_ceiling):
        await open_session(f"hash-key-{key_index}")
    assert sandbox.delete_calls == []

    await open_session("hash-key-new")

    assert len(sandbox.create_calls) == worker_ceiling + 1
    assert len(sandbox.delete_calls) == 1
    assert await open_session("hash-key-0") != oldest


class _E2BService:
    """An in-memory e2b API: sandboxes keep files and answer 404 once their lifetime ends."""

    def __init__(self) -> None:
        self.now: float = 1_000.0
        self.expires_at: dict[str, float] = {}
        self.deleted: list[str] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            self.deleted.append(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(204)
        if request.url.host == "api.e2b.app":
            sandbox_id: Final = f"sbx{len(self.expires_at) + 1}"
            self.expires_at[sandbox_id] = self.now + json.loads(request.content)["timeout"]
            return httpx.Response(201, json={"sandboxID": sandbox_id, "envdAccessToken": "envd"})
        running_id: Final = request.url.host.split(".")[0].split("-", 1)[1]
        if running_id in self.deleted or self.now >= self.expires_at[running_id]:
            return httpx.Response(404, json={"message": "sandbox not found"})
        return httpx.Response(200, content=json.dumps({"type": "stdout", "text": running_id}).encode())


class _E2BOverTransport:
    def __init__(self, service: _E2BService) -> None:
        self.client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(service.respond))
        self.config: Final = E2BSandboxConfig()

    async def acreate_sandbox(self, **kwargs: object):
        return await self.config.acreate_sandbox(api_key="e2b_key", client=self.client)

    async def arun_code(self, *, container: ContainerHandle, code: str, **kwargs: object) -> CodeExecutionResult:
        return await self.config.arun_code(container=container, code=code, client=self.client)

    async def adelete_sandbox(self, *, container: ContainerHandle, **kwargs: object) -> bool:
        return await self.config.adelete_sandbox(container=container, client=self.client)


@pytest.mark.asyncio
async def test_a_full_worker_replaces_other_keys_expired_sandboxes_before_a_keys_live_one(
    monkeypatch: pytest.MonkeyPatch,
):
    service: Final = _E2BService()
    monkeypatch.setattr(time, "time", lambda: service.now)
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=_E2BOverTransport(service))

    others: Final = tuple(
        [
            await _responses_session_container(logger, UserAPIKeyAuth(api_key=f"hash-other-{index}"), "session")
            for index in range(9)
        ]
    )
    service.now += 301
    sessions: Final = tuple(f"a-session-{index}" for index in range(4))
    first_turn: Final = tuple([await _responses_session_container(logger, _KEY_A, session) for session in sessions])
    second_turn: Final = tuple([await _responses_session_container(logger, _KEY_A, session) for session in sessions])

    assert second_turn == first_turn
    assert tuple(service.deleted) == others[:3]


@pytest.mark.asyncio
async def test_a_caller_at_the_worker_cap_evicts_its_own_lru_session():
    """When a single identity holds the cap limit of session sandboxes and opens a
    new one, the least-recently-used session is evicted so the allocation stays
    bounded.  Without this, rotating session IDs is an unbounded sandbox leak."""
    from litellm.integrations.code_interpreter_interception.handler import _SESSION_SCOPED_PER_WORKER_CAP

    sandbox = FakeSandbox(stdout="ok")
    logger = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)
    identity = "hash-for-identity-x"

    for i in range(_SESSION_SCOPED_PER_WORKER_CAP):
        await logger._get_or_create_container(
            cache_key=f"{identity}:session-{i}",
            identity=identity,
        )
        logger._container_cache[f"{identity}:session-{i}"] = (
            logger._container_cache[f"{identity}:session-{i}"][0],
            logger._container_cache[f"{identity}:session-{i}"][1],
            float(i),
            identity,
        )

    assert len(logger._container_cache) == _SESSION_SCOPED_PER_WORKER_CAP

    await logger._get_or_create_container(
        cache_key=f"{identity}:session-new",
        identity=identity,
    )

    assert len(logger._container_cache) == _SESSION_SCOPED_PER_WORKER_CAP, (
        "adding a new session beyond the cap must evict one entry so total stays bounded"
    )
    assert f"{identity}:session-0" not in logger._container_cache, (
        "the entry with the oldest last_accessed timestamp must be evicted first (LRU)"
    )
    assert len(sandbox.delete_calls) == 1, "evicted sandbox must be deleted, not just removed from cache"


class _SandboxThatCannotStart(FakeSandbox):
    async def acreate_sandbox(self, **kwargs):
        raise ConnectionError("sandbox provider unreachable")


class _SandboxThatCannotRunCode(FakeSandbox):
    async def arun_code(self, *, container, code, **kwargs):
        raise TimeoutError("sandbox run timed out")


_SANDBOX_FAILURES: Final = (
    pytest.param(None, _SANDBOX_UNAVAILABLE_OUTPUT, id="no_sandbox"),
    pytest.param(_SandboxThatCannotStart(), _SANDBOX_UNAVAILABLE_OUTPUT, id="create_fails"),
    pytest.param(_SandboxThatCannotRunCode(), _SANDBOX_LOST_RESULT_OUTPUT, id="run_fails"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("sandbox", "expected_output"), _SANDBOX_FAILURES)
async def test_a_sandbox_failure_answers_the_responses_tool_call_with_a_fixed_failure(sandbox, expected_output):
    plan: Final = await _build_plan(CodeInterpreterInterceptionLogger(sandbox_config=sandbox), sandbox)

    outputs: Final = [message for message in _iter_messages(plan) if message.get("type") == "function_call_output"]
    assert plan.run_agentic_loop is True
    assert [(output["call_id"], output["output"]) for output in outputs] == [("c1", expected_output)]
    assert [call["status"] for call in plan.metadata["code_interpreter_calls"]] == ["failed"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("sandbox", "expected_output"), _SANDBOX_FAILURES)
async def test_a_sandbox_failure_answers_the_chat_tool_call_with_a_fixed_failure(sandbox, expected_output):
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    plan: Final = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {"id": "call_1", "name": LITELLM_CODE_EXECUTION_TOOL_NAME, "arguments": '{"code":"print(40 + 2)"}'}
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response={"choices": [{"message": {"tool_calls": [_chat_function_call_item()]}}]},
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id="k1"),
        stream=False,
        kwargs={
            "litellm_call_id": "k1",
            _ACTIVE_KEY: True,
            _SANDBOX_KEY: "sbxkey1",
            "_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE,
        },
    )

    tool_messages: Final = [message for message in _iter_messages(plan) if message.get("role") == "tool"]
    assert plan.run_agentic_loop is True
    assert [(message["tool_call_id"], message["content"]) for message in tool_messages] == [
        ("call_1", expected_output)
    ]
    assert [call["status"] for call in plan.metadata["code_interpreter_calls"]] == ["failed"]


_SESSION_PLAN_SURFACES: Final = (
    pytest.param({}, FakeResponse(output=[_function_call_item()]), id="responses"),
    pytest.param(
        {_ACTIVE_KEY: True, "_agentic_loop_api_surface": CHAT_COMPLETION_AGENTIC_SURFACE},
        {"choices": [{"message": {"tool_calls": [_chat_function_call_item()]}}]},
        id="chat",
    ),
)


async def _build_session_plan(
    logger: CodeInterpreterInterceptionLogger,
    request_id: str,
    surface_kwargs: Mapping[str, object] | None = None,
    response: object | None = None,
) -> AgenticLoopPlan:
    return await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "id": "call_1",
                    "call_id": "c1",
                    "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                    "arguments": '{"code":"print(1)"}',
                }
            ]
        },
        model="gpt-5",
        messages=[{"role": "user", "content": "x"}],
        response=response or FakeResponse(output=[_function_call_item()]),
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={"tools": []},
        logging_obj=FakeLogging(litellm_call_id=request_id),
        stream=False,
        kwargs={
            "litellm_call_id": request_id,
            _SANDBOX_KEY: "conv-1",
            _SESSION_SCOPED_KEY: True,
            **(surface_kwargs or {}),
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("surface_kwargs", "response"), _SESSION_PLAN_SURFACES)
async def test_a_session_sandbox_whose_code_run_fails_is_not_reused_by_the_next_request(
    surface_kwargs: Mapping[str, object], response: object
) -> None:
    sandbox: Final = _SandboxThatCannotRunCode()
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    await _build_session_plan(logger, "req1", surface_kwargs, response)
    await _build_session_plan(logger, "req2", surface_kwargs, response)

    assert len(sandbox.create_calls) == 2
    assert len(sandbox.delete_calls) == 2


class _SandboxWhoseFirstContainerDies(FakeSandbox):
    def __init__(self) -> None:
        super().__init__()
        self.handles: list[FakeHandle] = []
        self.first_run_started = asyncio.Event()
        self.first_run_may_finish = asyncio.Event()

    async def acreate_sandbox(self, **kwargs: object) -> FakeHandle:
        self.create_calls.append(kwargs)
        handle: Final = FakeHandle(sandbox_id=f"sbx_{len(self.handles)}")
        self.handles.append(handle)
        return handle

    async def arun_code(self, *, container: FakeHandle, code: str, **kwargs: object) -> CodeExecutionResult:
        self.run_calls.append({"container": container, "code": code})
        if len(self.run_calls) == 1:
            self.first_run_started.set()
            await self.first_run_may_finish.wait()
        if container is self.handles[0]:
            raise TimeoutError("sandbox expired")
        return CodeExecutionResult(stdout=self.stdout)


@pytest.mark.asyncio
async def test_a_late_failure_on_a_dead_session_sandbox_keeps_its_healthy_replacement() -> None:
    sandbox: Final = _SandboxWhoseFirstContainerDies()
    logger: Final = CodeInterpreterInterceptionLogger(sandbox_config=sandbox)

    slow_request: Final = asyncio.create_task(_build_session_plan(logger, "req-slow"))
    await sandbox.first_run_started.wait()
    await _build_session_plan(logger, "req-fails-fast")
    await _build_session_plan(logger, "req-gets-replacement")
    sandbox.first_run_may_finish.set()
    await slow_request
    await _build_session_plan(logger, "req-after")

    assert [call["container"] for call in sandbox.delete_calls] == [sandbox.handles[0]]
    assert [call["container"] for call in sandbox.run_calls[-2:]] == [sandbox.handles[1], sandbox.handles[1]]


def _anthropic_message(content: list[dict[str, object]], stop_reason: str) -> dict[str, object]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


@pytest.mark.asyncio
async def test_a_responses_request_bridged_to_claude_runs_the_code_and_ends_without_the_internal_call(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    sandbox: Final = FakeSandbox(stdout="42")
    monkeypatch.setattr(litellm, "callbacks", [CodeInterpreterInterceptionLogger(sandbox_config=sandbox)])
    provider: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        side_effect=[
            httpx.Response(
                200,
                json=_anthropic_message(
                    [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
                            "input": {"code": "print(40 + 2)"},
                        }
                    ],
                    "tool_use",
                ),
            ),
            httpx.Response(200, json=_anthropic_message([{"type": "text", "text": "The answer is 42."}], "end_turn")),
        ]
    )

    response: Final = await litellm.aresponses(
        model="anthropic/claude-sonnet-5-5",
        input="compute 40 + 2",
        api_key="sk-test",
        tools=[{"type": "code_interpreter", "container": {"type": "auto"}}],
    )

    assert provider.call_count == 2
    assert [run["code"] for run in sandbox.run_calls] == ["print(40 + 2)"]
    assert not [item for item in response.output if getattr(item, "type", None) == "function_call"]


_VLLM_API_BASE: Final = "https://fake-vllm.test/v1"
_INPUT_COST_PER_TOKEN: Final = 0.001
_OUTPUT_COST_PER_TOKEN: Final = 0.002
_ROUND_USAGES: Final = ((111, 75), (254, 60), (300, 40))
_CODE_INTERPRETER_TOOLS: Final = ({"type": "code_interpreter", "container": {"type": "auto"}},)


def _usage_of_every_round(rounds: Sequence[tuple[int, int]]) -> tuple[int, int]:
    return sum(served_input for served_input, _ in rounds), sum(served_output for _, served_output in rounds)


def _price_of_every_round(rounds: Sequence[tuple[int, int]]) -> float:
    return sum(
        served_input * _INPUT_COST_PER_TOKEN + served_output * _OUTPUT_COST_PER_TOKEN
        for served_input, served_output in rounds
    )


def _code_arguments(round_number: int) -> str:
    return json.dumps({"code": f"print({round_number})"})


def _chat_round(round_number: int, is_last: bool, usage: tuple[int, int]) -> httpx.Response:
    tool_call: Final = {
        "id": f"call_{round_number}",
        "type": "function",
        "function": {"name": LITELLM_CODE_EXECUTION_TOOL_NAME, "arguments": _code_arguments(round_number)},
    }
    message: Final = (
        {"role": "assistant", "content": "done"}
        if is_last
        else {"role": "assistant", "content": None, "tool_calls": [tool_call]}
    )
    return httpx.Response(
        200,
        json={
            "id": f"chatcmpl-{round_number}",
            "object": "chat.completion",
            "created": 1,
            "model": "served-model",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop" if is_last else "tool_calls"}],
            "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)},
        },
    )


def _responses_round(round_number: int, is_last: bool, usage: tuple[int, int]) -> httpx.Response:
    answer: Final = {
        "type": "message",
        "id": f"msg_{round_number}",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "done", "annotations": []}],
    }
    code_call: Final = {
        "type": "function_call",
        "id": f"fc_{round_number}",
        "call_id": f"call_{round_number}",
        "name": LITELLM_CODE_EXECUTION_TOOL_NAME,
        "arguments": _code_arguments(round_number),
        "status": "completed",
    }
    return httpx.Response(
        200,
        json={
            "id": f"resp_{round_number}",
            "object": "response",
            "created_at": 1,
            "model": "served-model",
            "status": "completed",
            "output": [answer if is_last else code_call],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1], "total_tokens": sum(usage)},
        },
    )


def _provider_replies(
    reply: Callable[[int, bool, tuple[int, int]], httpx.Response], rounds: Sequence[tuple[int, int]]
) -> list[httpx.Response]:
    return [reply(number, number == len(rounds) - 1, usage) for number, usage in enumerate(rounds)]


def _output_item_type(item: object) -> object:
    return item.get("type") if isinstance(item, dict) else getattr(item, "type", None)


class _SuccessLogRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[tuple[object, StandardLoggingPayload], ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.logged = (*self.logged, (kwargs.get("litellm_call_id"), kwargs["standard_logging_object"]))

    async def success_logs_of(self, litellm_call_id: str) -> tuple[StandardLoggingPayload, ...]:
        await drain_logging_tasks(timeout=math.inf)
        await GLOBAL_LOGGING_WORKER.flush()
        return tuple(payload for logged_call_id, payload in self.logged if logged_call_id == litellm_call_id)


def _intercepting_with_recorder(monkeypatch: pytest.MonkeyPatch) -> _SuccessLogRecorder:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _SuccessLogRecorder()
    monkeypatch.setattr(
        litellm, "callbacks", [CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox()), recorder]
    )
    return recorder


_ROUNDS_SERVED: Final = pytest.mark.parametrize(
    "rounds", [_ROUND_USAGES[:2], _ROUND_USAGES], ids=["one_follow_up", "nested_follow_ups"]
)


@pytest.mark.asyncio
@_ROUNDS_SERVED
@pytest.mark.parametrize("metadata", [{"k": "v"}, None], ids=["with_metadata", "without_metadata"])
async def test_a_chat_completion_logs_every_model_call_of_the_code_interpreter_loop_once(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    rounds: Sequence[tuple[int, int]],
    metadata: Mapping[str, str] | None,
):
    recorder: Final = _intercepting_with_recorder(monkeypatch)
    provider: Final = respx_mock.post(f"{_VLLM_API_BASE}/chat/completions").mock(
        side_effect=_provider_replies(_chat_round, rounds)
    )
    litellm_call_id: Final = f"ci-chat-{len(rounds)}-{metadata is not None}"

    response: Final = await litellm.acompletion(
        model="hosted_vllm/served-model",
        api_base=_VLLM_API_BASE,
        api_key="transport-only",
        messages=[{"role": "user", "content": "compute"}],
        tools=list(_CODE_INTERPRETER_TOOLS),
        litellm_call_id=litellm_call_id,
        input_cost_per_token=_INPUT_COST_PER_TOKEN,
        output_cost_per_token=_OUTPUT_COST_PER_TOKEN,
        num_retries=0,
        max_retries=0,
        **({} if metadata is None else {"metadata": dict(metadata)}),
    )

    assert provider.call_count == len(rounds)
    assert response.choices[0].message.content == "done"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == _usage_of_every_round(rounds)
    (logged,) = await recorder.success_logs_of(litellm_call_id)
    assert (logged["prompt_tokens"], logged["completion_tokens"]) == _usage_of_every_round(rounds)
    assert logged["response_cost"] == pytest.approx(_price_of_every_round(rounds))
    assert response._hidden_params["response_cost"] == pytest.approx(_price_of_every_round(rounds))


@pytest.mark.asyncio
async def test_a_streamed_chat_completion_reports_and_logs_every_model_call_of_the_code_interpreter_loop_once(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    recorder: Final = _intercepting_with_recorder(monkeypatch)
    rounds: Final = _ROUND_USAGES[:2]
    respx_mock.post(f"{_VLLM_API_BASE}/chat/completions").mock(side_effect=_provider_replies(_chat_round, rounds))

    stream: Final = await litellm.acompletion(
        model="hosted_vllm/served-model",
        api_base=_VLLM_API_BASE,
        api_key="transport-only",
        messages=[{"role": "user", "content": "compute"}],
        tools=list(_CODE_INTERPRETER_TOOLS),
        stream=True,
        stream_options={"include_usage": True},
        litellm_call_id="ci-chat-stream",
        input_cost_per_token=_INPUT_COST_PER_TOKEN,
        output_cost_per_token=_OUTPUT_COST_PER_TOKEN,
        num_retries=0,
        max_retries=0,
    )
    chunks: Final = [chunk async for chunk in stream]

    usage: Final = next(chunk.usage for chunk in reversed(chunks) if getattr(chunk, "usage", None))
    assert (usage.prompt_tokens, usage.completion_tokens) == _usage_of_every_round(rounds)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "done"
    (logged,) = await recorder.success_logs_of("ci-chat-stream")
    assert (logged["prompt_tokens"], logged["completion_tokens"]) == _usage_of_every_round(rounds)
    assert logged["response_cost"] == pytest.approx(_price_of_every_round(rounds))


@pytest.mark.asyncio
@_ROUNDS_SERVED
async def test_a_native_responses_request_logs_every_model_call_of_the_code_interpreter_loop_once(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, rounds: Sequence[tuple[int, int]]
):
    recorder: Final = _intercepting_with_recorder(monkeypatch)
    provider: Final = respx_mock.post(f"{_VLLM_API_BASE}/responses").mock(
        side_effect=_provider_replies(_responses_round, rounds)
    )
    litellm_call_id: Final = f"ci-responses-{len(rounds)}"

    response: Final = await litellm.aresponses(
        model="hosted_vllm/served-model",
        api_base=_VLLM_API_BASE,
        api_key="transport-only",
        input="compute",
        tools=list(_CODE_INTERPRETER_TOOLS),
        litellm_call_id=litellm_call_id,
        input_cost_per_token=_INPUT_COST_PER_TOKEN,
        output_cost_per_token=_OUTPUT_COST_PER_TOKEN,
    )

    assert provider.call_count == len(rounds)
    output_types: Final = [_output_item_type(item) for item in response.output]
    assert output_types.count("code_interpreter_call") == len(rounds) - 1
    assert output_types[-1] == "message"
    assert (response.usage.input_tokens, response.usage.output_tokens) == _usage_of_every_round(rounds)
    assert response.usage.cost == pytest.approx(_price_of_every_round(rounds))
    (logged,) = await recorder.success_logs_of(litellm_call_id)
    assert (logged["prompt_tokens"], logged["completion_tokens"]) == _usage_of_every_round(rounds)
    assert logged["response_cost"] == pytest.approx(_price_of_every_round(rounds))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rounds",
    [((150_000, 10),), ((150_000, 10), (150_000, 10))],
    ids=["no_code_run", "rounds_under_the_long_context_tier"],
)
async def test_a_streamed_native_responses_request_prices_each_model_call_of_the_code_interpreter_loop_at_its_own_tier(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, rounds: Sequence[tuple[int, int]]
):
    litellm.register_model(
        {
            "hosted_vllm/tiered-model": {
                "litellm_provider": "hosted_vllm",
                "mode": "chat",
                "input_cost_per_token": _INPUT_COST_PER_TOKEN,
                "input_cost_per_token_above_200k_tokens": _INPUT_COST_PER_TOKEN * 10,
                "output_cost_per_token": _OUTPUT_COST_PER_TOKEN,
            }
        }
    )
    recorder: Final = _intercepting_with_recorder(monkeypatch)
    respx_mock.post(f"{_VLLM_API_BASE}/responses").mock(side_effect=_provider_replies(_responses_round, rounds))
    litellm_call_id: Final = f"ci-responses-stream-{len(rounds)}"

    stream: Final = await litellm.aresponses(
        model="hosted_vllm/tiered-model",
        api_base=_VLLM_API_BASE,
        api_key="transport-only",
        input="compute",
        tools=list(_CODE_INTERPRETER_TOOLS),
        stream=True,
        litellm_call_id=litellm_call_id,
    )
    events: Final = [event async for event in stream]

    completed: Final = next(event for event in events if getattr(event, "type", None) == "response.completed")
    usage: Final = completed.response.usage
    assert (usage.input_tokens, usage.output_tokens) == _usage_of_every_round(rounds)
    assert usage.cost == pytest.approx(_price_of_every_round(rounds))
    (logged,) = await recorder.success_logs_of(litellm_call_id)
    assert (logged["prompt_tokens"], logged["completion_tokens"]) == _usage_of_every_round(rounds)
    assert logged["response_cost"] == pytest.approx(_price_of_every_round(rounds))


class _SyncSuccessLogRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[tuple[object, StandardLoggingPayload], ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"])
        self.logged = (*self.logged, (kwargs.get("litellm_call_id"), payload))


class _InlineExecutor:
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        future: Final = Future[object]()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.mark.parametrize(
    "rounds",
    [((150_000, 10),), ((150_000, 10), (150_000, 10))],
    ids=["no_code_run", "rounds_under_the_long_context_tier"],
)
def test_a_sync_streamed_native_responses_request_prices_each_model_call_of_the_code_interpreter_loop_at_its_own_tier(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, rounds: Sequence[tuple[int, int]]
):
    litellm.register_model(
        {
            "hosted_vllm/tiered-model": {
                "litellm_provider": "hosted_vllm",
                "mode": "chat",
                "input_cost_per_token": _INPUT_COST_PER_TOKEN,
                "input_cost_per_token_above_200k_tokens": _INPUT_COST_PER_TOKEN * 10,
                "output_cost_per_token": _OUTPUT_COST_PER_TOKEN,
            }
        }
    )
    for module in ("litellm.utils", "litellm.litellm_core_utils.streaming_handler", "litellm.responses.streaming_iterator"):
        monkeypatch.setattr(importlib.import_module(module), "executor", _InlineExecutor())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _SyncSuccessLogRecorder()
    monkeypatch.setattr(litellm, "callbacks", [CodeInterpreterInterceptionLogger(sandbox_config=FakeSandbox()), recorder])
    respx_mock.post(f"{_VLLM_API_BASE}/responses").mock(side_effect=_provider_replies(_responses_round, rounds))
    litellm_call_id: Final = f"ci-sync-responses-stream-{len(rounds)}"

    stream: Final = litellm.responses(
        model="hosted_vllm/tiered-model",
        api_base=_VLLM_API_BASE,
        api_key="transport-only",
        input="compute",
        tools=list(_CODE_INTERPRETER_TOOLS),
        stream=True,
        litellm_call_id=litellm_call_id,
    )
    events: Final = list(stream)

    completed: Final = next(event for event in events if getattr(event, "type", None) == "response.completed")
    usage: Final = completed.response.usage
    assert (usage.input_tokens, usage.output_tokens) == _usage_of_every_round(rounds)
    assert usage.cost == pytest.approx(_price_of_every_round(rounds))
    (logged,) = tuple(payload for logged_call_id, payload in recorder.logged if logged_call_id == litellm_call_id)
    assert (logged["prompt_tokens"], logged["completion_tokens"]) == _usage_of_every_round(rounds)
    assert logged["response_cost"] == pytest.approx(_price_of_every_round(rounds))


@pytest.mark.asyncio
async def test_a_replay_of_every_round_whose_terminal_response_has_no_usage_is_handed_back_unbilled(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    _intercepting_with_recorder(monkeypatch)
    respx_mock.post(f"{_VLLM_API_BASE}/responses").mock(
        side_effect=_provider_replies(_responses_round, _ROUND_USAGES[:2])
    )
    billed: Final = await litellm.aresponses(
        model="hosted_vllm/served-model",
        api_base=_VLLM_API_BASE,
        api_key="transport-only",
        input="compute",
        tools=list(_CODE_INTERPRETER_TOOLS),
        input_cost_per_token=_INPUT_COST_PER_TOKEN,
        output_cost_per_token=_OUTPUT_COST_PER_TOKEN,
    )
    logging_obj: Final = Logging(
        model="served-model",
        messages=[{"role": "user", "content": "compute"}],
        stream=True,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="ci-replay",
        function_id="ci-replay",
    )
    reply: Final = _responses_round(1, True, (0, 0)).json()
    reply_without_usage: Final = {key: value for key, value in reply.items() if key != "usage"}
    replay: Final = MockResponsesAPIStreamingIterator(
        response=httpx.Response(200, json=reply_without_usage),
        model="served-model",
        responses_api_provider_config=litellm.HostedVLLMResponsesAPIConfig(),
        logging_obj=logging_obj,
        custom_llm_provider="hosted_vllm",
    )

    assert replay_billed_for_every_round(replay, billed, logging_obj) is replay
    terminal: Final = replay.completed_response.response
    assert terminal.usage is None
    assert "response_cost" not in terminal.hidden_params
    assert logging_obj.cost_breakdown is None
